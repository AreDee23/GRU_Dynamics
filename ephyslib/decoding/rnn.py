import copy
import numpy as np
import torch
import wandb
from torch import nn
from torch.nn.functional import cross_entropy


def get_default_gru_config(input_size, n_classes):
    """
    returns dict with default config for GRU_Decoder
    """
    hidden_size = 64

    return dict(
        proj_dim=32,
        dropout_p=0.3,
        patience=500,
        loss_at_last_timestep=True,
        device="cpu",
        rnn_params=dict(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=1,
            bias=True,
            batch_first=True,
            dropout=0.0,
        ),
        classifier_params=dict(
            in_features=hidden_size, out_features=len(np.unique(n_classes)), bias=True
        ),
    )


class GRU_Decoder(nn.Module):
    def __init__(
        self,
        rnn_params,
        classifier_params,
        proj_dim=32,
        dropout_p=0.4,
        loss_at_last_timestep=True,
        device="cpu",
        patience=1000,
    ):
        super().__init__()

        self.init_kwargs = dict(
            rnn_params=rnn_params,
            classifier_params=classifier_params,
            proj_dim=proj_dim,
            dropout_p=dropout_p,
            loss_at_last_timestep=loss_at_last_timestep,
            device=device,
            patience=patience,
        )

        self.loss_at_last_timestep = loss_at_last_timestep
        self.device = device
        self.patience = patience

        input_dim = rnn_params["input_size"]

        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.Dropout(dropout_p),
        )

        rnn_params = rnn_params.copy()
        rnn_params["input_size"] = proj_dim
        self.gru = nn.GRU(**rnn_params)

        self.post_rnn_norm = nn.Sequential(
            nn.Dropout(dropout_p), nn.LayerNorm(rnn_params["hidden_size"])
        )

        # ----- classifier
        self.classifier = nn.Linear(**classifier_params)

    def forward(self, x):
        # x: [batch, time, channels]
        b, t, _ = x.shape

        # project inputs
        x = self.input_proj(x)

        # GRU
        rnn_out, _ = self.gru(x)  # [batch, time, hidden]

        # normalize hidden state
        rnn_out = self.post_rnn_norm(rnn_out)

        # flatten time for classification
        rnn_out_flat = rnn_out.reshape(b * t, rnn_out.shape[-1])
        preds_flat = self.classifier(rnn_out_flat)

        preds = preds_flat.reshape(b, t, -1)
        return preds

    def loss_func(self, x_seq, y):
        """
        x_seq has predictions for each time step shape [batch x time x n_classes]
        y has the label indices
        """
        # transpose time last
        preds = torch.moveaxis(x_seq, 1, 2)

        # same class for each time step, stack
        ytime = y[:, None].repeat(1, preds.shape[2])
        crossent_per_time = cross_entropy(preds, ytime, reduction="none").mean(
            axis=0
        )  # reduce batch dim
        return crossent_per_time

    def compute_losses(self, x, y, return_pred=False):
        x = x.to(self.device)
        y = y.to(self.device)
        preds = self.forward(x)
        losses = self.loss_func(preds, y)
        if not return_pred:
            return losses
        else:
            return losses, preds

    def step(self, x, y, step_idx, optimizer):
        # ---- forward
        optimizer.zero_grad()
        losses = self.compute_losses(x, y)

        # ---- loss processing and logging
        self.losses[step_idx] = losses.detach().cpu()

        if self.loss_at_last_timestep:
            loss = losses[-1]
        else:
            loss = losses.mean()

        self.loss[step_idx] = loss.detach().cpu()

        # ---- backward
        loss.backward()
        optimizer.step()

    def validate(self, val_loader):
        losses_per_batch = []
        accs_per_batch = []
        with torch.no_grad():
            self.eval()  # switch off dropout

            for xbatch, ybatch in val_loader:
                # --- compute loss
                losses, preds = self.compute_losses(xbatch, ybatch, return_pred=True)
                losses_per_batch.append(losses)
                # --- compute accuracy
                pred_label = torch.argmax(
                    preds.detach().cpu(), dim=2
                )  # highest logit over class axis
                correct = torch.eq(ybatch[:, None], pred_label)
                acc = correct.sum(axis=0) / correct.shape[0]
                accs_per_batch.append(acc)
        losses_per_batch = torch.stack(losses_per_batch)
        accs_per_batch = torch.stack(accs_per_batch)
        return losses_per_batch.mean(axis=0), accs_per_batch.mean(axis=0)

    def train_model(self, train_loader, val_loader, n_epochs, optimizer):
        # set up logging
        nsample, ntime, nchan = train_loader.dataset.X.shape
        nbatch = len(train_loader)

        self.losses = torch.zeros((nbatch * n_epochs, ntime))
        self.loss = torch.zeros((nbatch * n_epochs,))
        self.val_losses = torch.zeros((n_epochs, ntime))
        self.val_accs = torch.zeros((n_epochs, ntime))
        self.epochs_since_best = 0

        # store best val acc and weights
        self.best_val = 0
        self.best_val_params = None

        for i_ep in range(n_epochs):
            self.train()  # switch on dropout
            # train
            for i_batch, (xbatch, ybatch) in enumerate(train_loader):
                batch_idx = (nbatch * i_ep) + i_batch
                self.step(xbatch, ybatch, batch_idx, optimizer)

            # validate
            val_losses, val_accs = self.validate(val_loader)
            self.val_losses[i_ep] = val_losses
            self.val_accs[i_ep] = val_accs

            train_loss_ep = self.loss[(nbatch * i_ep) : (nbatch * (i_ep + 1))].mean()
            val_loss_ep = (
                val_losses[-1] if self.loss_at_last_timestep else val_losses.mean()
            )
            val_acc_ep = val_accs[-1] if self.loss_at_last_timestep else val_accs.mean()

            if val_acc_ep > self.best_val:
                self.best_val = val_acc_ep
                self.best_val_params = copy.deepcopy(self.state_dict())
                self.epochs_since_best = 0
            else:
                self.epochs_since_best += 1

            wandb.log(
                {
                    "epoch": i_ep + 1,
                    "train_loss": train_loss_ep.item(),
                    "val_loss": val_loss_ep.item(),
                    "val_accuracy": val_acc_ep.item(),
                    "best_val": self.best_val.item(),
                }
            )
            print(
                f">>> EPOCH {i_ep + 1}/{n_epochs} - train loss: {train_loss_ep:.4f} - val loss: {val_loss_ep:.4f} - val acc: {val_acc_ep:.4f} - epochs since best {str(self.epochs_since_best).zfill(4)} / {str(self.patience).zfill(4)} ({self.best_val:.4f})",
                end="\r",
            )

            if self.epochs_since_best > self.patience:
                print("Patience limit reached. Stopping training.")
                break

        if self.best_val_params is not None:
            self.load_state_dict(self.best_val_params)
        self.eval()

import torch
from torch.utils.data import Dataset


class LabelEncoder:
    def __init__(self, labels):
        self.classes = sorted(set(labels))
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}

    def encode(self, labels):
        return torch.tensor([self.class_to_idx[l] for l in labels], dtype=torch.long)


class TrialDataset(Dataset):
    def __init__(self, X, y, shuffle_time=False, label_encoder=None):
        """
        X: numpy array [trials, dims, time]
        y: list of strings
        shuffle_time: shuffle time (axis 0) every time a trial is accessed
        label_encoder: optional pre-built LabelEncoder; if None one is built from y.
            Pass a shared encoder built on the full label set to ensure consistent
            class-to-index mapping across train and test splits.
        """
        assert len(X) == len(y)

        self.X = torch.from_numpy(X).float()

        if label_encoder is None:
            label_encoder = LabelEncoder(y)
        self.label_encoder = label_encoder
        self.y = self.label_encoder.encode(y)
        self.shuffle_time = shuffle_time

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = self.X[idx]
        if self.shuffle_time:
            perm = torch.randperm(x.shape[0])
            x = x[perm]
        return x, self.y[idx]

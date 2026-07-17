import torch
import os
from os import path

ROOT = "/share/klab/danthes/rdaubert/GRU/results/rnn_decoding"

roi_dirs = {
    'V1': 'monkeyF_rnn_lfp_bigT_V1',
    'V4': 'monkeyF_rnn_lfp_bigT_V4',
    'IT': 'monkeyF_rnn_lfp_bigT_IT',
}

for roi_name, roi_dir in roi_dirs.items():
    roi_path = path.join(ROOT, roi_dir)
    if not path.isdir(roi_path):
        print(f"{roi_name}: directory not found at {roi_path}")
        continue

    fold0_candidates = [f for f in os.listdir(roi_path) if f.endswith("-fold_0.pt")]
    if not fold0_candidates:
        print(f"{roi_name}: no fold_0 checkpoint found in {roi_path}")
        continue

    model_file = path.join(roi_path, fold0_candidates[0])
    model = torch.load(model_file, map_location="cpu", weights_only=False)

    # Find the first Linear layer (input_proj) to read its expected in_features
    first_linear = None
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear):
            first_linear = (name, module)
            break

    if first_linear is None:
        print(f"{roi_name}: could not find a Linear layer in the model — inspect manually:")
        print(model)
        continue

    name, module = first_linear
    print(f"{roi_name}: expects {module.in_features} input channels "
          f"(first Linear layer '{name}', weight shape {tuple(module.weight.shape)})")
    print(f"  checkpoint file: {fold0_candidates[0]}")
"""Training utilities and standard 19-channel montage lookup."""
import os
import tempfile

import torch

# Existing notebooks import these names through utils.tools.
from utils.metrics import calculate_subject_level_metrics, compute_avg_std, format_cm_mean_pm_std


_CHANNELS = (
    "Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T3", "C3", "Cz",
    "C4", "T4", "T5", "P3", "Pz", "P4", "T6", "O1", "O2",
)
_CHANNEL_INDEX = {name: index for index, name in enumerate(_CHANNELS)}
_CHANNEL_INDEX.update(T7=7, T8=11, P7=12, P8=16)


def get_channel_index(channel_name):
    return _CHANNEL_INDEX.get(channel_name)


class EarlyStopping:
    def __init__(self, patience=7, verbose=False, delta=0):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = float("inf")
        self.delta = delta

    def __call__(self, val_loss, model, path):
        score = -val_loss
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model, path)
        elif score < self.best_score + self.delta:
            self.counter += 1
            print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model, path)
            self.counter = 0

    def save_checkpoint(self, val_loss, model, path):
        if self.verbose:
            print(f'Metric score decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}).  Saving model ...\n')
        with tempfile.NamedTemporaryFile(dir=path, suffix=".pth", delete=False) as temp:
            tmp_path = temp.name
        try:
            torch.save(model.state_dict(), tmp_path)
            os.replace(tmp_path, os.path.join(path, "checkpoint.pth"))
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
        self.val_loss_min = val_loss

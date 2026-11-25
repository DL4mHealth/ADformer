from importlib import import_module
from pathlib import Path

import torch
from torch import nn


# Only import the selected backbone. Some baselines need optional dependencies.
MODEL_MODULES = {
    'ADformer', 'Medformer', 'Transformer', 'Conformer', 'BIOT', 'MedGNN',
    'EEGNet', 'EEGInception', 'ManualFeature', 'ModernTCN',
}


class Exp_Basic:
    def __init__(self, args):
        self.args = args
        self.device = torch.device(f'cuda:{args.gpu}' if args.use_gpu else 'cpu')
        print(f'Using {self.device}')
        self.model = self._build_model().to(self.device)
        if args.use_gpu and args.use_multi_gpu and len(args.device_ids) > 1:
            self.model = nn.DataParallel(self.model, device_ids=args.device_ids)

    def _build_model(self):
        name = self.args.model
        if name == 'EEGConformer':
            name = 'Conformer'
        if name not in MODEL_MODULES:
            raise ValueError(f'Unknown model {name!r}. Available models: {sorted(MODEL_MODULES)}')
        return import_module(f'models.{name}').Model(self.args).float()

    def _experiment_dir(self, root):
        args = self.args
        return Path(root) / args.method / args.task_name / args.model / args.model_id

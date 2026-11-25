from time import monotonic

import numpy as np
import torch
from torch import nn, optim
from torch.nn.modules.utils import consume_prefix_in_state_dict_if_present
from torch.optim.swa_utils import AveragedModel

from data_provider.data_factory import data_provider
from exp.exp_basic import Exp_Basic
from utils.metrics import average_dataset_metrics, calculate_subject_level_metrics, classification_metrics
from utils.tools import EarlyStopping


def _format_metrics(metrics):
    names = ('Accuracy', 'Precision', 'Sensitivity', 'Specificity', 'F1', 'AUROC', 'AUPRC')
    return ', '.join(f'{name}: {metrics[name]:.5f}' if metrics[name] >= 0 else f'{name}: N/A'
                     for name in names)


def _format_results(validation, testing):
    val_loss, val_sample, val_subject = validation
    test_loss, test_sample, test_subject = testing
    return (
        f'Sample-level results: \n'
        f'Validation results --- Loss: {val_loss:.5f}, {_format_metrics(val_sample)}\n'
        f'Test results --- Loss: {test_loss:.5f}, {_format_metrics(test_sample)}\n'
        f'Subject-level results after majority voting: \n'
        f'Validation results, {_format_metrics(val_subject)}\n'
        f'Test results, {_format_metrics(test_subject)}'
    )


class Exp_Supervised(Exp_Basic):
    def __init__(self, args):
        self._datasets = {}
        super().__init__(args)
        self.swa_model = AveragedModel(self.model) if args.swa else None

    @property
    def evaluation_model(self):
        return self.swa_model if self.swa_model is not None else self.model

    def _get_data(self, flag):
        if flag not in self._datasets:
            self._datasets[flag] = data_provider(self.args, flag)
        return self._datasets[flag]

    def _build_model(self):
        start = monotonic()
        print(f"Preparing subject splits (method={self.args.cross_val}, seed={self.args.seed})...", flush=True)
        dataset, _ = self._get_data('TRAIN')
        self.args.seq_len = dataset.max_seq_len
        self.args.enc_in = dataset.enc_in
        self.args.num_class = dataset.num_class
        self.args.pred_len = 0
        self._get_data('VAL')
        self._get_data('TEST')
        print(f"Subject splitting and window indexing complete for TRAIN, VAL and TEST "
              f"({monotonic() - start:.2f} s).", flush=True)
        print("\nSplit summary")
        print(f"{'Split':<5}  {'Samples':>8}  {'Subjects':>8}")
        for split in ('TRAIN', 'VAL', 'TEST'):
            split_data, _ = self._datasets[split]
            print(f"{split:<5}  {len(split_data):>8}  {split_data.num_subjects:>8}", flush=True)
        return super()._build_model()

    def _forward(self, model, samples, padding_mask):
        samples = samples.to(self.device, dtype=torch.float32, non_blocking=True)
        padding_mask = padding_mask.to(self.device, dtype=torch.float32, non_blocking=True)
        return model(samples, padding_mask, None, None)

    @torch.no_grad()
    def vali(self, vali_data, vali_loader, criterion):
        model = self.evaluation_model
        model.eval()
        scores, labels = [], []
        total_loss = 0.0
        for samples, label_ids, padding_mask in vali_loader:
            logits = self._forward(model, samples, padding_mask)
            targets = label_ids[:, 0].to(self.device, dtype=torch.long, non_blocking=True)
            total_loss += criterion(logits, targets).item() * len(targets)
            scores.append(logits.softmax(dim=-1).cpu().numpy())
            labels.append(label_ids.cpu().numpy())
        if not scores:
            raise ValueError('The evaluation split contains no EEG windows.')
        probs = np.concatenate(scores)
        true_labels, subject_ids, dataset_ids = np.concatenate(labels).T
        predictions = probs.argmax(axis=1)
        sample_metrics, subject_metrics = [], []
        with_confusion = self.args.cross_val != 'loso'
        for dataset_id in np.unique(dataset_ids):
            mask = dataset_ids == dataset_id
            pred, true = predictions[mask], true_labels[mask]
            sample_metrics.append(classification_metrics(
                pred, true, probs[mask], self.args.num_class, with_confusion, binary_positive=False))
            subject_metrics.append(calculate_subject_level_metrics(
                pred, true, subject_ids[mask], self.args.num_class, with_confusion))
        return total_loss / len(predictions), average_dataset_metrics(sample_metrics), average_dataset_metrics(subject_metrics)

    def _train_epoch(self, loader, optimizer, criterion):
        self.model.train()
        total_loss = count = 0
        for samples, label_ids, padding_mask in loader:
            targets = label_ids[:, 0].to(self.device, dtype=torch.long, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = self._forward(self.model, samples, padding_mask)
            loss = criterion(logits, targets)
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=4.0)
            optimizer.step()
            total_loss += loss.detach().item() * len(targets)
            count += len(targets)
        if not count:
            raise ValueError('No training batches. Check the available EEG windows and batch size.')
        if self.swa_model is not None:
            self.swa_model.update_parameters(self.model)
        return total_loss / count

    def _load_checkpoint(self, path):
        if not path.is_file():
            raise FileNotFoundError(path)
        model = self.evaluation_model
        state = torch.load(path, map_location=self.device, weights_only=True)
        if state.keys() == model.state_dict().keys():
            model.load_state_dict(state)
            return
        target = model
        count = None
        while state:
            if isinstance(model, AveragedModel) and 'n_averaged' in state:
                count = state.pop('n_averaged')
            if not all(key.startswith('module.') for key in state):
                break
            consume_prefix_in_state_dict_if_present(state, 'module.')
        if isinstance(model, AveragedModel):
            if count is None or count.shape != model.n_averaged.shape:
                raise RuntimeError(f"Invalid SWA checkpoint {path}: expected scalar n_averaged")
            target = model.module
        while isinstance(target, nn.DataParallel):
            target = target.module
        target.load_state_dict(state)
        if count is not None:
            model.n_averaged.copy_(count)

    def train(self, setting):
        _, train_loader = self._get_data('TRAIN')
        val_data, val_loader = self._get_data('VAL')
        test_data, test_loader = self._get_data('TEST')
        checkpoint_dir = self._experiment_dir('checkpoints') / setting
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        checkpoint = checkpoint_dir / 'checkpoint.pth'
        epochs = self.args.train_epochs
        if epochs < 1:
            raise ValueError('train_epochs must be positive.')
        optimizer = optim.AdamW(self.model.parameters(), lr=self.args.learning_rate)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        criterion = nn.CrossEntropyLoss()
        # LOSO uses the final epoch; its held-out labels never select weights.
        stopper = None if self.args.cross_val == 'loso' else EarlyStopping(
            patience=self.args.patience, verbose=True, delta=1e-5)
        for epoch in range(1, epochs + 1):
            start = monotonic()
            loss = self._train_epoch(train_loader, optimizer, criterion)
            print(f'Epoch: {epoch} cost time: {monotonic() - start}')
            validation = self.vali(val_data, val_loader, criterion)
            testing = self.vali(test_data, test_loader, criterion)
            print(f'Epoch: {epoch}, Steps: {len(train_loader)}, | Train Loss: {loss:.5f} | '
                  f'Learning Rate: {scheduler.get_last_lr()[0]:.5e}')
            print(_format_results(validation, testing), end='\n\n')
            if stopper is not None:
                stopper(-validation[1]['F1'], self.evaluation_model, str(checkpoint_dir))
                if stopper.early_stop:
                    print('Early stopping')
                    break
            scheduler.step()
        if stopper is None:
            torch.save(self.evaluation_model.state_dict(), checkpoint)
        else:
            self._load_checkpoint(checkpoint)
        return self.evaluation_model

    def test(self, setting, test=0):
        if test:
            self._load_checkpoint(self._experiment_dir('checkpoints') / setting / 'checkpoint.pth')
        criterion = nn.CrossEntropyLoss()
        validation = self.vali(*self._get_data('VAL'), criterion)
        testing = self.vali(*self._get_data('TEST'), criterion)
        report = f'Model Setting: {setting}\n{_format_results(validation, testing)}'
        result_dir = self._experiment_dir('results')
        result_dir.mkdir(parents=True, exist_ok=True)
        with (result_dir / 'results.txt').open('a', encoding='utf-8') as stream:
            stream.write(report + '\n\n')
        print(report)
        params = sum(p.numel() for p in self.model.parameters())
        return validation[1], validation[2], testing[1], testing[2], params

"""Full-label, from-scratch Standard baseline: one seed, four independent domains."""

import argparse
import csv
import fcntl
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
DOMAINS = ['uci_har', 'motion_sense', 'hhar_phone', 'hhar_watch']
CLASSES = ['Walking', 'Upstairs', 'Downstairs', 'Sitting', 'Standing']


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--processed-root', type=Path, default=PROJECT / 'data/processed')
    parser.add_argument('--output', type=Path, default=PROJECT / 'outputs_evaluation/supervised_in_domain')
    parser.add_argument('--domains', nargs='+', choices=DOMAINS, default=DOMAINS)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--patience', type=int, default=15)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--device', choices=['auto', 'cuda', 'cpu'], default='auto')
    parser.add_argument('--cpu-threads', type=int, default=4)
    parser.add_argument('--dry-run', action='store_true', help='Validate all requested splits/model, without training or writing outputs.')
    args = parser.parse_args()
    if min(args.epochs, args.patience, args.batch_size, args.cpu_threads) < 1 or args.seed < 0:
        parser.error('Epochs, patience, batch size, threads must be positive; seed nonnegative.')
    if not math.isfinite(args.lr) or args.lr <= 0 or not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error('LR must be positive and weight decay nonnegative, both finite.')
    if len(set(args.domains)) != len(args.domains):
        parser.error('Duplicate domains are not allowed.')
    return args


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def load_split(path):
    import torch
    data = torch.load(path, map_location='cpu', weights_only=True)
    x, y = data['samples'], data['labels'].reshape(-1)
    if len(x) != len(y) or not torch.isfinite(y).all() or not torch.equal(y, y.long().to(y.dtype)):
        raise ValueError(f'Invalid labels/sample count: {path}')
    mask = (y >= 0) & (y < len(CLASSES))
    dropped = int((~mask).sum())
    x, y = x[mask].float(), y[mask].long()
    if x.ndim == 3 and tuple(x.shape[1:]) == (128, 6):
        x = x.transpose(1, 2).contiguous()
    if x.ndim != 3 or tuple(x.shape[1:]) != (6, 128) or not torch.isfinite(x).all():
        raise ValueError(f'Expected finite (N,6,128) samples: {path}, got {tuple(x.shape)}')
    counts = torch.bincount(y, minlength=len(CLASSES)).tolist()
    if min(counts) == 0:
        raise ValueError(f'Each split must contain all five common classes: {path}: {counts}')
    subjects = None
    if 'subjects' in data:
        subject_tensor = data['subjects'].reshape(-1)
        if len(subject_tensor) != len(mask):
            raise ValueError(f'Subject/sample count mismatch: {path}')
        subjects = sorted(set(subject_tensor[mask].tolist()))
    metadata = {'path': str(path.resolve()), 'sha256': sha256(path), 'samples': len(y),
                'class_counts': dict(zip(CLASSES, counts)), 'excluded_noncommon_samples': dropped,
                'subjects': subjects}
    return (x, y), metadata


def prepare(args):
    """Validate all 12 splits before any expensive training starts."""
    datasets, metadata = {}, {}
    for domain in args.domains:
        folder = args.processed_root / ('hhar/' + domain if domain.startswith('hhar_') else domain)
        paths = {split: folder / f'{split}.pt' for split in ['train', 'val', 'test']}
        missing = [str(p) for p in paths.values() if not p.is_file()]
        if missing:
            raise FileNotFoundError('Missing splits (no automatic resplitting): ' + ', '.join(missing))
        datasets[domain], metadata[domain] = {}, {}
        for split, path in paths.items():
            datasets[domain][split], metadata[domain][split] = load_split(path)
        for left, right in [('train', 'val'), ('train', 'test'), ('val', 'test')]:
            a, b = metadata[domain][left]['subjects'], metadata[domain][right]['subjects']
            if a is not None and b is not None and set(a) & set(b):
                raise ValueError(f'{domain}: overlapping subjects between {left}/{right}: {set(a) & set(b)}')
        sizes = ', '.join(f'{s}={m["samples"]}' for s, m in metadata[domain].items())
        verified = all(m['subjects'] is not None for m in metadata[domain].values())
        print(f'INPUT {domain}: {sizes}; subject separation verified={verified}', flush=True)
    return datasets, metadata


def epoch_pass(model, loader, device, optimizer=None):
    import numpy as np
    import torch
    from sklearn.metrics import accuracy_score, f1_score
    model.train(optimizer is not None)
    total_loss, targets, predictions = 0.0, [], []
    with torch.set_grad_enabled(optimizer is not None):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = torch.nn.functional.cross_entropy(logits, y)
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite loss encountered; no result will be reported.')
            if optimizer is not None:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(y)
            targets.extend(y.detach().cpu().tolist())
            predictions.extend(logits.detach().argmax(dim=1).cpu().tolist())
    result = {'loss': total_loss / len(targets),
              'accuracy': 100 * accuracy_score(targets, predictions),
              'macro_f1': 100 * f1_score(targets, predictions, labels=list(range(5)), average='macro', zero_division=0)}
    return result, np.asarray(targets), np.asarray(predictions)


def save_figures(folder, history, cm, domain):
    import matplotlib.pyplot as plt
    import numpy as np
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for split in ['train', 'val']:
        for ax, key in zip(axes, ['loss', 'macro_f1']):
            ax.plot([r['epoch'] for r in history], [r[f'{split}_{key}'] for r in history], label=split)
            ax.set_xlabel('Epoch')
            ax.set_ylabel('Cross-entropy loss' if key == 'loss' else 'Macro F1 (%)')
            ax.legend()
            ax.grid(alpha=0.2)
    fig.suptitle(f'{domain} — supervised scratch, Standard')
    fig.tight_layout()
    fig.savefig(folder / 'training_curves.png', dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(cm, cmap='Blues')
    for i, j in np.ndindex(cm.shape):
        ax.text(j, i, str(cm[i, j]), ha='center', va='center', color='white' if cm[i, j] > cm.max() / 2 else 'black')
    ax.set_xticks(range(5), CLASSES, rotation=30, ha='right')
    ax.set_yticks(range(5), CLASSES)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    ax.set_title(f'{domain} — test confusion matrix (best validation checkpoint)')
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(folder / 'confusion_matrix.png', dpi=180)
    plt.close(fig)


def train_domain(args, domain, data, input_metadata, device):
    import numpy as np
    import torch
    from sklearn.metrics import classification_report, confusion_matrix
    from torch.utils.data import DataLoader, TensorDataset
    from models.encoders.cnn1d import StandardSensorEncoder1D
    from models.har_classifier import HARClassifier

    folder = args.output / 'standard' / domain / f'seed_{args.seed}'
    folder.mkdir(parents=True, exist_ok=True)
    # Hold a lock for the entire domain run, including checkpoint and completion marker.
    with (folder / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config = {'schema_version': 1, 'experiment': 'supervised_in_domain_from_scratch',
                  'backbone': 'standard', 'classes': CLASSES, 'domain': domain, 'seed': args.seed,
                  'epochs': args.epochs, 'patience': args.patience, 'batch_size': args.batch_size,
                  'lr': args.lr, 'weight_decay': args.weight_decay, 'optimizer': 'AdamW',
                  'scheduler': 'ReduceLROnPlateau(max, factor=0.5, patience=5)',
                  'selection': 'best_val_macro_f1_strict_improvement', 'device': str(device),
                  'cpu_threads': args.cpu_threads, 'input': input_metadata,
                  'initialization': 'random_no_SSL', 'label_budget': 'all_train',
                  'metric_unit': 'percent', 'torch_version': str(torch.__version__),
                  'numpy_version': np.__version__,
                  'code_sha256': {str(p.relative_to(PROJECT)): sha256(p) for p in [
                      Path(__file__), PROJECT / 'models/encoders/cnn1d.py',
                      PROJECT / 'models/har_classifier.py', PROJECT / 'models/heads/classifier.py']}}
        config_path = folder / 'config.json'
        if config_path.exists() and json.loads(config_path.read_text()) != config:
            raise RuntimeError(f'Configuration/input/code changed: use a new --output directory. {folder}')
        if (folder / 'test_summary.json').is_file() and (folder / 'best_model.pt').is_file():
            print(f'SKIP completed domain: {domain}', flush=True)
            return json.loads((folder / 'test_summary.json').read_text())
        if config_path.exists():
            print(f'Incomplete run: restarting {domain} from scratch with the same configuration.', flush=True)
        write_json(config_path, config)
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        generator = torch.Generator().manual_seed(args.seed)
        train_loader = DataLoader(TensorDataset(*data['train']), batch_size=args.batch_size,
                                  shuffle=True, generator=generator, num_workers=0)
        val_loader = DataLoader(TensorDataset(*data['val']), batch_size=args.batch_size, shuffle=False)
        model = HARClassifier(encoder=StandardSensorEncoder1D(in_channels=6, feature_dim=128), num_classes=5).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)
        best_f1, best_epoch, stale, history = -1.0, 0, 0, []
        started = time.perf_counter()
        with (folder / 'training_history.csv').open('w', newline='') as stream:
            fields = ['epoch', 'train_loss', 'train_accuracy', 'train_macro_f1', 'val_loss', 'val_accuracy', 'val_macro_f1', 'lr']
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for epoch in range(1, args.epochs + 1):
                train, _, _ = epoch_pass(model, train_loader, device, optimizer)
                val, _, _ = epoch_pass(model, val_loader, device)
                row = {'epoch': epoch, 'lr': optimizer.param_groups[0]['lr'],
                       **{f'train_{k}': v for k, v in train.items()}, **{f'val_{k}': v for k, v in val.items()}}
                history.append(row)
                writer.writerow(row)
                stream.flush()
                if val['macro_f1'] > best_f1:
                    best_f1, best_epoch, stale = val['macro_f1'], epoch, 0
                    temp = folder / 'best_model.pt.tmp'
                    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, temp)
                    temp.replace(folder / 'best_model.pt')
                else:
                    stale += 1
                scheduler.step(val['macro_f1'])
                print(f'{domain} epoch {epoch:03d}/{args.epochs}: train F1={train["macro_f1"]:.2f}% '
                      f'val F1={val["macro_f1"]:.2f}% best={best_f1:.2f}% @ {best_epoch}', flush=True)
                if stale >= args.patience:
                    print(f'EARLY STOP {domain}: {stale} epochs without validation improvement.', flush=True)
                    break
        train_time = time.perf_counter() - started
        # Test predictions happen once, after validation-based checkpoint selection.
        model.load_state_dict(torch.load(folder / 'best_model.pt', map_location=device, weights_only=True), strict=True)
        test_loader = DataLoader(TensorDataset(*data['test']), batch_size=args.batch_size, shuffle=False)
        started = time.perf_counter()
        test, targets, predictions = epoch_pass(model, test_loader, device)
        inference_time = time.perf_counter() - started
        report = classification_report(targets, predictions, labels=list(range(5)), target_names=CLASSES, output_dict=True, zero_division=0)
        cm = confusion_matrix(targets, predictions, labels=list(range(5)))
        save_figures(folder, history, cm, domain)
        np.savez_compressed(folder / 'test_predictions.npz', y_true=targets, y_pred=predictions)
        write_json(folder / 'classification_report.json', {'metric_unit': 'fraction (0-1)', 'report': report})
        summary = {'experiment': config['experiment'], 'domain': domain, 'backbone': 'standard',
                   'seed': args.seed, 'num_seeds_tested': 1, 'metric_unit': 'percent',
                   'best_epoch': best_epoch, 'epochs_run': len(history), 'best_val_macro_f1': best_f1,
                   'test_macro_f1': test['macro_f1'], 'test_accuracy': test['accuracy'], 'test_loss': test['loss'],
                   'per_class_f1': {c: 100 * report[c]['f1-score'] for c in CLASSES},
                   'confusion_matrix': cm.tolist(), 'class_names': CLASSES,
                   'train_time_sec': train_time, 'test_time_sec': inference_time,
                   'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
                   'samples': {s: m['samples'] for s, m in input_metadata.items()},
                   'checkpoint_selection': 'validation macro-F1 only', 'initialization': 'random_no_SSL'}
        # Completion marker is written last. No fabricated std from a single seed.
        write_json(folder / 'test_summary.json', summary)
        print(f'RESULT {domain}: test macro-F1={test["macro_f1"]:.2f}% accuracy={test["accuracy"]:.2f}%', flush=True)
        del model
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        return summary


def aggregate(args, results):
    import matplotlib.pyplot as plt
    fields = ['domain', 'backbone', 'seed', 'best_epoch', 'epochs_run', 'best_val_macro_f1',
              'test_macro_f1', 'test_accuracy', 'train_time_sec']
    # Different selections get different aggregate names; per-domain files are authoritative.
    suffix = '' if set(args.domains) == set(DOMAINS) else '_' + '_'.join(args.domains)
    prefix = f'summary_seed_{args.seed}{suffix}'
    write_json(args.output / f'{prefix}.json', results)
    with (args.output / f'{prefix}.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(results)
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar([r['domain'] for r in results], [r['test_macro_f1'] for r in results], color='#3478ad')
    ax.bar_label(bars, fmt='%.2f', padding=3)
    ax.set_ylim(0, 105)
    ax.set_ylabel('Test macro F1 (%)')
    ax.set_title(f'Supervised in-domain, Standard, full train, seed {args.seed} (one run/domain)')
    fig.tight_layout()
    fig.savefig(args.output / f'{prefix}.png', dpi=180)
    plt.close(fig)
    print('\nDOMAIN             TEST F1 (%)   ACCURACY (%)   BEST EPOCH')
    for r in results:
        print(f'{r["domain"]:18} {r["test_macro_f1"]:10.2f} {r["test_accuracy"]:14.2f} {r["best_epoch"]:12}')
    print(f'Saved: {args.output.resolve()}', flush=True)


def main():
    args = arguments()
    import matplotlib
    matplotlib.use('Agg')
    import torch
    from models.encoders.cnn1d import StandardSensorEncoder1D
    from models.har_classifier import HARClassifier
    torch.set_num_threads(args.cpu_threads)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable. Enable a Kaggle GPU or explicitly use --device cpu.')
    print(f'{len(args.domains)} independent fits | seed={args.seed} | Standard | full train | device={device}', flush=True)
    datasets, metadata = prepare(args)
    model = HARClassifier(encoder=StandardSensorEncoder1D(6, 128), num_classes=5).eval()
    with torch.no_grad():
        assert tuple(model(torch.zeros(2, 6, 128)).shape) == (2, 5)
    del model
    if args.dry_run:
        print('DRY RUN OK: inputs and model validated; no training and no outputs written.', flush=True)
        return
    results = [train_domain(args, domain, datasets[domain], metadata[domain], device) for domain in args.domains]
    aggregate(args, results)


if __name__ == '__main__':
    main()

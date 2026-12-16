"""Locate and validate Kaggle inputs, then stage symlinks for source-only runs.

No training, downloads or changes to Kaggle Input. Expects extracted .pt files.
Ambiguous inputs must be resolved explicitly with --overrides (JSON key -> path).
"""
import argparse
import json
from pathlib import Path
import shutil
import sys

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from utils.checkpoint_paths import ssl_checkpoint_name

DOMAINS = ['uci_har', 'motion_sense', 'hhar_phone', 'hhar_watch']
TAGS = {'tstcc': 'ts3', 'swav': 'bs64', 'pcl': '', 'crosshar': '',
        'tstcc_swav': '', 'tstcc_pcl': ''}


def select_file(files, filename, parent, key, overrides):
    if key in overrides:
        path = Path(overrides[key]).resolve()
        if not path.is_file():
            raise FileNotFoundError(f'{key}: override does not exist: {path}')
        return path
    candidates = sorted({p.resolve() for p in files if p.name == filename})
    preferred = [p for p in candidates if p.parent.name == parent]
    candidates = preferred or candidates
    if len(candidates) != 1:
        listing = '\n'.join(str(p) for p in candidates) or '(none)'
        raise ValueError(f'{key}: expected one input, found {len(candidates)}.\n{listing}\n'
                         'Use --overrides JSON to specify this key. Upload/extract .pt files if none were found.')
    return candidates[0]


def stage_link(destination, source):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_symlink():
        if destination.resolve() == source.resolve():
            return
        raise FileExistsError(f'Different input already staged: {destination}. Use a new --stage directory.')
    if destination.exists():
        raise FileExistsError(f'Will not overwrite existing file: {destination}')
    destination.symlink_to(source.resolve())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-root', type=Path, default=Path('/kaggle/input'))
    parser.add_argument('--stage', type=Path, default=Path('/kaggle/working/direct_inputs'))
    parser.add_argument('--overrides', type=Path, help='JSON mapping e.g. data/uci_har/train or checkpoint/tstcc/uci_har to an absolute .pt path')
    parser.add_argument('--methods', nargs='+', choices=list(TAGS), default=list(TAGS))
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    args = parser.parse_args()
    overrides = json.loads(args.overrides.read_text()) if args.overrides else {}
    if not args.input_root.is_dir():
        raise FileNotFoundError(args.input_root)
    files = list(args.input_root.rglob('*.pt'))
    if not files:
        raise FileNotFoundError('No extracted .pt files under Input. Attach datasets or extract uploaded archives first.')
    data, checkpoints = {}, {}
    for domain in DOMAINS:
        for split in ['train', 'test']:
            key = f'data/{domain}/{split}'
            # Train/test filenames repeat; restrict to the actual domain folder.
            domain_files = [p for p in files if p.parent.name == domain]
            data[(domain, split)] = select_file(domain_files, f'{split}.pt', domain, key, overrides)
    for method in args.methods:
        tag = TAGS[method]
        variant = 'standard' + (f'_{tag}' if tag else '')
        for domain in DOMAINS:
            key = f'checkpoint/{method}/{domain}'
            checkpoints[(method, domain)] = select_file(
                files, ssl_checkpoint_name(method, 'standard', domain), variant, key, overrides)
    # Resolve every path before loading dependencies or writing a stage manifest.
    import matplotlib
    matplotlib.use('Agg')
    import torch
    from engines.transfer.finetune_trainer import train_and_eval_finetune  # check complete training dependencies
    from engines.transfer.model_builder import build_transfer_model
    from models.encoders.builder import build_encoder
    from utils.data_io import load_data
    print('PyTorch:', torch.__version__, '| CUDA runtime:', torch.version.cuda)
    print('CUDA available:', torch.cuda.is_available())
    if args.device == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('Enable a Kaggle GPU before running. For CPU checks use --device cpu.')
        print('GPU:', torch.cuda.get_device_name(0))
        # Check that the installed build actually executes kernels on this GPU.
        value = torch.ones(2, 2, device='cuda') @ torch.ones(2, 2, device='cuda')
        if value.sum().item() != 8:
            raise RuntimeError('GPU matrix multiplication check failed')
    samples = {}
    manifest = {'data': {}, 'checkpoints': {}}
    for (domain, split), path in data.items():
        x, y = load_data(path, 5)
        if x.ndim != 3 or tuple(x.shape[1:]) != (6, 128) or len(x) != len(y):
            raise ValueError(f'{path}: invalid shape {tuple(x.shape)} / {tuple(y.shape)}')
        if not torch.isfinite(x).all().item():
            raise ValueError(f'{path}: NaN/Inf in signals')
        counts = torch.bincount(y, minlength=5)
        minimum = 100 if split == 'train' else 1
        if (counts < minimum).any().item():
            raise ValueError(f'{domain}/{split}: class counts {counts.tolist()}, need >= {minimum} each')
        if split == 'train':
            samples[domain] = x[:2].clone()
        print(f'DATA {domain}/{split}: {tuple(x.shape)}, counts={counts.tolist()}')
        manifest['data'][f'{domain}/{split}'] = {'path': str(path), 'samples': len(y), 'class_counts': counts.tolist()}
        del x, y
    for (method, domain), checkpoint in checkpoints.items():
        # Same strict loader used by the runner; an encoder mismatch fails here.
        model = build_transfer_model(checkpoint, encoder=build_encoder('standard', 6), num_classes=5, device='cpu')
        model.eval()
        with torch.no_grad():
            prediction = model(samples[domain])
        if tuple(prediction.shape) != (2, 5) or not torch.isfinite(prediction).all().item():
            raise ValueError(f'Invalid forward result: {checkpoint}')
        config_path = checkpoint.parent / 'config.json'
        config = json.loads(config_path.read_text()) if config_path.is_file() else None
        data_path = config.get('data_path') if config else None
        if data_path and Path(data_path).name != 'dataset_all.pt':
            raise ValueError(f'{checkpoint}: config refers to {data_path}, not all-source SSL. Select the intended checkpoint explicitly.')
        print(f'CHECKPOINT OK {method}/{domain}: {checkpoint}')
        if not data_path:
            print('  Note: no SSL data_path in config; all-source provenance cannot be verified from weights alone.')
        manifest['checkpoints'][f'{method}/{domain}'] = {'path': str(checkpoint), 'ssl_config': config}
        del model
    # Only stage after validation; all links point to read-only originals.
    stage = args.stage
    for (domain, split), path in data.items():
        folder = stage / 'processed'
        folder = folder / 'hhar' / domain if domain.startswith('hhar_') else folder / domain
        stage_link(folder / f'{split}.pt', path)
    for (method, domain), checkpoint in checkpoints.items():
        tag = TAGS[method]
        folder = stage / 'ssl_pretrain' / method / domain / ('standard' + (f'_{tag}' if tag else ''))
        stage_link(folder / ssl_checkpoint_name(method, 'standard', domain), checkpoint)
        for filename in ['config.json', 'tc_config.json']:
            source = checkpoint.parent / filename
            if source.is_file():
                stage_link(folder / filename, source)
    stage.mkdir(parents=True, exist_ok=True)
    (stage / 'input_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    output = Path('/kaggle/working/outputs_evaluation/direct_transfer')
    output.mkdir(parents=True, exist_ok=True)
    available_gb = shutil.disk_usage(output).free / 1024**3
    print(f'Writable result directory: {output}; free disk: {available_gb:.1f} GiB')
    print(f'READY: {len(data)} data splits and {len(checkpoints)} SSL checkpoints validated. No training performed.')
    print('CHECKPOINT_ROOT=' + str(stage / 'ssl_pretrain'))
    print('PROCESSED_ROOT=' + str(stage / 'processed'))


if __name__ == '__main__':
    main()

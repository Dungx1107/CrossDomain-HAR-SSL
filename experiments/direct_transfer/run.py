"""Source-only adaptation of existing SSL checkpoints; never train on target data.

Use --dry-run to check input paths without importing PyTorch or writing outputs.
The same source-trained encoder AND head are evaluated on every target.
"""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from utils.checkpoint_paths import ssl_checkpoint_name

DOMAINS = ['uci_har', 'motion_sense', 'hhar_phone', 'hhar_watch']
METHODS = ['tstcc', 'swav', 'pcl', 'crosshar', 'tstcc_swav', 'tstcc_pcl']
CLASSES = ['Walking', 'Upstairs', 'Downstairs', 'Sitting', 'Standing']
FREEZE = {'ft': 'none', 'lp': 'full'}
PROTOCOL = {'ft': 'full_finetuning', 'lp': 'linear_probing'}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint-root', type=Path, default=PROJECT / 'checkpoints/ssl_pretrain',
                        help='Directory containing method/source/backbone_tag/*.pt')
    parser.add_argument('--processed-root', type=Path,
                        help='Optional processed data root; otherwise use the repository registry')
    parser.add_argument('--output', type=Path, default=Path('/kaggle/working/outputs_evaluation/direct_transfer'))
    parser.add_argument('--methods', nargs='+', choices=METHODS, default=METHODS)
    parser.add_argument('--sources', nargs='+', choices=DOMAINS, default=DOMAINS)
    parser.add_argument('--budgets', nargs='+', default=['100', 'all'], help='Samples per class, or all (source-train only)')
    parser.add_argument('--modes', nargs='+', choices=FREEZE, default=['ft'])
    parser.add_argument('--seeds', nargs='+', type=int, default=[42, 100, 2024, 7, 99])
    parser.add_argument('--tags', nargs='*', default=[], help='Override tags: tstcc=ts3 swav=bs64 pcl=')
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--eval-batch-size', type=int, default=64)
    parser.add_argument('--device', default='cuda', choices=['cuda', 'cpu'])
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    for field in ['methods', 'sources', 'budgets', 'modes', 'seeds']:
        values = getattr(args, field)
        if len(set(values)) != len(values):
            parser.error(f'Duplicate values in --{field}')
    for budget in args.budgets:
        if budget != 'all' and (not budget.isdigit() or int(budget) < 1 or str(int(budget)) != budget):
            parser.error('--budgets must contain positive integers without leading zeroes, or all')
    if min(args.epochs, args.batch_size, args.eval_batch_size) < 1 or min(args.seeds) < 0:
        parser.error('Epochs/batch sizes must be positive; seeds must be nonnegative')
    tags = {'tstcc': 'ts3', 'swav': 'bs64'}
    for item in args.tags:
        method, separator, tag = item.partition('=')
        if not separator or method not in METHODS or '/' in tag or '\\' in tag or tag in {'.', '..'}:
            parser.error(f'Invalid method=tag: {item}')
        tags[method] = tag
    args.tags = tags
    return args


def data_paths(processed_root):
    if processed_root is None:
        from config.datasets.registry import DATASETS
        return {d: {split: Path(DATASETS[d][split]) for split in ['train', 'test']} for d in DOMAINS}
    paths = {}
    for domain in DOMAINS:
        folder = processed_root / 'hhar' / domain if domain.startswith('hhar_') else processed_root / domain
        paths[domain] = {split: folder / f'{split}.pt' for split in ['train', 'test']}
    return paths


def build_plan(args, paths):
    jobs = []
    missing = set()
    for method in args.methods:
        tag = args.tags.get(method, '')
        variant = 'standard' + (f'_{tag}' if tag else '')
        for source in args.sources:
            checkpoint = args.checkpoint_root / method / source / variant / ssl_checkpoint_name(method, 'standard', source)
            required = [checkpoint, paths[source]['train']] + [paths[d]['test'] for d in DOMAINS]
            missing.update(str(p) for p in required if not p.is_file())
            for budget in args.budgets:
                for mode in args.modes:
                    jobs.append({'method': method, 'source': source, 'variant': variant,
                                 'budget': budget, 'mode': mode, 'checkpoint': checkpoint})
    if missing:
        raise FileNotFoundError('Missing input files (nothing trained):\n' + '\n'.join(sorted(missing)))
    return jobs


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(path)


def fingerprint(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return {'path': str(path.resolve()), 'sha256': digest.hexdigest()}


@contextmanager
def group_lock(folder):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / '.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f'Another process is using {folder}') from None
        yield


def run_group(args, job, paths, hashes):
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    from engines.evaluation.few_shot_report import evaluate_model, save_k_shot_report
    from engines.transfer.finetune_trainer import train_and_eval_finetune
    from models.encoders.builder import build_encoder
    from models.har_classifier import HARClassifier
    from utils.data_io import load_data
    from utils.reproducibility import seed_everything, dataloader_seed_kwargs
    from utils.sampling import sample_k_shot

    source, budget, mode = job['source'], job['budget'], job['mode']
    budget_name = 'all_source_train' if budget == 'all' else f'{budget}_shot'
    protocol = PROTOCOL[mode]
    folder = args.output / job['method'] / job['variant'] / source / budget_name / protocol
    targets = [d for d in DOMAINS if d != source]
    manifest = {
        'experiment_type': 'source_only_direct_transfer', 'schema_version': 1,
        'method': job['method'], 'source': source, 'backbone_tag': job['variant'],
        'budget': budget, 'protocol': protocol, 'seeds': args.seeds, 'targets': targets,
        'epochs': args.epochs, 'batch_size': args.batch_size, 'device': args.device,
        'selection': 'fixed_epoch_last', 'backbone_lr': 1e-4, 'head_lr': 1e-3,
        'weight_decay': 1e-4, 'class_names': CLASSES,
        'ssl_checkpoint': hashes[job['checkpoint']],
        'source_train': hashes[paths[source]['train']],
        'test_data': {d: hashes[paths[d]['test']] for d in DOMAINS},
        'lp_semantics': 'Strict LP: frozen encoder parameters, BN statistics and dropout',
        'seed_policy': 'python_numpy_torch_per_fit_loader_rng_v1',
    }
    with group_lock(folder):
        manifest_path = folder / 'manifest.json'
        if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
            raise RuntimeError(f'Configuration/input changed: use a new --output directory. {manifest_path}')
        write_json(manifest_path, manifest)
        # Only source-train is read for optimization. Targets are read below for inference.
        source_x, source_y = load_data(paths[source]['train'], len(CLASSES))
        if source_x.ndim != 3 or tuple(source_x.shape[1:]) != (6, 128):
            raise ValueError(f'Invalid source tensor shape: {tuple(source_x.shape)}')
        if set(source_y.tolist()) != set(range(len(CLASSES))):
            raise ValueError(f'{source}: source-train must contain all five common classes')
        results = {d: {} for d in DOMAINS}
        for seed in args.seeds:
            seed_dir = folder / 'seeds' / str(seed)
            seed_dir.mkdir(parents=True, exist_ok=True)
            result_path = seed_dir / 'evaluations.json'
            completed = json.loads(result_path.read_text()) if result_path.exists() else {}
            model_path = seed_dir / 'source_model.pt'
            metadata_path = seed_dir / 'training_metadata.json'
            if set(completed) == set(DOMAINS) and model_path.is_file() and metadata_path.is_file():
                print(f'RESUME: {job["method"]}/{source}/{budget_name}/{protocol}/seed={seed}')
            else:
                seed_everything(seed)
                if model_path.is_file() and metadata_path.is_file():
                    model = HARClassifier(encoder=build_encoder('standard', 6), num_classes=5,
                                          normalize_input=job['method'] == 'crosshar').to(args.device)
                    model.load_state_dict(torch.load(model_path, map_location=args.device, weights_only=True), strict=True)
                    metadata = json.loads(metadata_path.read_text())
                else:
                    # Drop partial evaluations if training was not committed successfully.
                    completed = {}
                    train_x, train_y = (source_x, source_y) if budget == 'all' else sample_k_shot(source_x, source_y, int(budget), seed, 5)
                    train_loader = DataLoader(TensorDataset(train_x, train_y), batch_size=min(args.batch_size, len(train_y)), shuffle=True,
                                              **dataloader_seed_kwargs(seed))
                    test_x, test_y = load_data(paths[source]['test'], 5)
                    source_test = DataLoader(TensorDataset(test_x, test_y), batch_size=args.eval_batch_size, shuffle=False,
                                             **dataloader_seed_kwargs(0))
                    _, _, model, metadata = train_and_eval_finetune(
                        train_loader=train_loader, val_loader=None, test_loader=source_test,
                        encoder_checkpoint_path=job['checkpoint'], encoder=build_encoder('standard', 6),
                        num_classes=5, in_channels=6, epochs=args.epochs, freeze_mode=FREEZE[mode],
                        backbone_lr=1e-4, head_lr=1e-3, weight_decay=1e-4, device=args.device)
                    metadata['train_samples_used'] = len(train_y)
                    metadata['training_domain'] = source
                    temporary_model = model_path.with_suffix('.pt.tmp')
                    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, temporary_model)
                    temporary_model.replace(model_path)
                    # Metadata is the commit marker for a reusable trained model.
                    write_json(metadata_path, metadata)
                for domain in [source] + targets:
                    if domain in completed:
                        continue
                    test_x, test_y = load_data(paths[domain]['test'], 5)
                    loader = DataLoader(TensorDataset(test_x, test_y), batch_size=args.eval_batch_size, shuffle=False)
                    model.eval()
                    result = evaluate_model(model, loader, args.device, CLASSES, metadata)
                    result['train_samples_used'] = metadata['train_samples_used']
                    result['confusion_matrix'] = result['confusion_matrix'].tolist()
                    completed[domain] = result
                    write_json(result_path, completed)
                    print(f'{source} -> {domain} | {budget_name} | seed={seed} | F1={result["macro_f1"]:.2f}%')
                del model
                if args.device == 'cuda':
                    torch.cuda.empty_cache()
            for domain in DOMAINS:
                result = dict(completed[domain])
                result['confusion_matrix'] = np.asarray(result['confusion_matrix'])
                results[domain][seed] = result
        for domain, seed_results in results.items():
            destination = folder / ('source_test' if domain == source else f'{source}_to_{domain}')
            summary = save_k_shot_report(destination, protocol, budget_name,
                                         None if budget == 'all' else int(budget), seed_results, CLASSES)
            summary.update({'experiment_type': 'source_only_direct_transfer',
                            'training_domain': source, 'evaluation_domain': domain,
                            'target_labels_used_for_training': False, 'manifest': '../manifest.json'})
            write_json(destination / f'summary_{protocol}_{budget_name}.json', summary)


def main():
    args = parse_args()
    paths = data_paths(args.processed_root)
    jobs = build_plan(args, paths)
    fits = len(jobs) * len(args.seeds)
    print(f'{len(args.methods)} methods | {len(args.sources)} sources | {args.budgets} budgets | {args.modes} modes')
    print(f'{fits} source fits, {fits * 3} cross-domain test evaluations, {fits} source-test diagnostics')
    for method in args.methods:
        for source in args.sources:
            job = next(j for j in jobs if j['method'] == method and j['source'] == source)
            print(f'CHECKPOINT {method}/{source}: {job["checkpoint"]}')
    if args.dry_run:
        print('DRY RUN OK: input paths exist. No training, no output written, no PyTorch loaded.')
        return
    import torch
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable. Enable a Kaggle GPU or use --device cpu explicitly.')
    inputs = {job['checkpoint'] for job in jobs}
    inputs.update(paths[s]['train'] for s in args.sources)
    inputs.update(paths[d]['test'] for d in DOMAINS)
    hashes = {path: fingerprint(path) for path in sorted(inputs)}
    for job in jobs:
        run_group(args, job, paths, hashes)


if __name__ == '__main__':
    main()

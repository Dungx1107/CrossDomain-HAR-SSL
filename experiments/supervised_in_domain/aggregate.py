"""Aggregate existing Standard full-label runs (no training; fail on missing seeds)."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, pstdev

DOMAINS = ['uci_har', 'motion_sense', 'hhar_phone', 'hhar_watch']
SEEDS = [42, 100, 2024, 7, 99]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parents[2] / 'outputs_evaluation/supervised_in_domain')
    args = parser.parse_args()
    rows, details = [], []
    for domain in DOMAINS:
        results, reference = [], None
        for seed in SEEDS:
            folder = args.output / 'standard' / domain / f'seed_{seed}'
            config = json.loads((folder / 'config.json').read_text())
            config.pop('seed')
            if reference is None:
                reference = config
            if config != reference:
                raise ValueError(f'Configuration/input/code differs across seeds: {folder}')
            result = json.loads((folder / 'test_summary.json').read_text())
            assert (result['domain'], result['seed'], result['backbone']) == (domain, seed, 'standard')
            results.append(result)
            details.append({'domain': domain, 'seed': seed, 'test_macro_f1': result['test_macro_f1'],
                            'test_accuracy': result['test_accuracy'], 'best_epoch': result['best_epoch']})
        rows.append({'domain': domain, 'num_seeds': 5, 'std_ddof': 0,
                     'test_macro_f1_mean': mean(r['test_macro_f1'] for r in results),
                     'test_macro_f1_std': pstdev(r['test_macro_f1'] for r in results),
                     'test_accuracy_mean': mean(r['test_accuracy'] for r in results),
                     'test_accuracy_std': pstdev(r['test_accuracy'] for r in results),
                     'train_time_mean_sec': mean(r['train_time_sec'] for r in results)})
    for name, values in [('summary_five_seeds', rows), ('all_seed_results', details)]:
        with (args.output / f'{name}.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(values[0]))
            writer.writeheader()
            writer.writerows(values)
        (args.output / f'{name}.json').write_text(json.dumps(values, indent=2), encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(DOMAINS, [r['test_macro_f1_mean'] for r in rows],
                  yerr=[r['test_macro_f1_std'] for r in rows], capsize=4, color='#3478ad')
    ax.bar_label(bars, fmt='%.2f', padding=5)
    ax.set_ylim(0, 105)
    ax.set_ylabel('Test macro F1 (%)')
    ax.set_title('Supervised Standard, full train: mean ± SD over five seeds')
    fig.tight_layout()
    fig.savefig(args.output / 'summary_five_seeds.png', dpi=180)
    plt.close(fig)
    for r in rows:
        print(f'{r["domain"]}: {r["test_macro_f1_mean"]:.2f} ± {r["test_macro_f1_std"]:.2f}%')


if __name__ == '__main__':
    main()

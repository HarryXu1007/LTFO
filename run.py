"""Run the fixed-budget experiments. All paths are relative to this repository."""
import argparse
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent
CFG = json.loads((ROOT / 'inputs/settings.json').read_text(encoding='utf-8'))
DATASETS = list(CFG['divisors'])
SUITES = ['main', 'shared', 'ablation']
PROGRAM = dict(main='compare', shared='shared', ablation='ablation')


def task(dataset, group, repeat, suite, args):
    dst = args.out_dir / dataset / f'g{group}' / f'r{repeat}' / suite
    if (dst / 'COMPLETE').is_file():
        print('Already complete:', dst)
        return
    if dst.exists():
        raise SystemExit(f'Incomplete or busy task {dst}. Inspect it or select a new --out-dir.')
    settings = CFG['settings']
    options = {k: v for k, v in settings.items() if k != 'repeats'}
    options.update(graph=args.graph_dir / f'{dataset}.txt',
                   seeds=Path('inputs/seeds') / f'{dataset}_{group}.txt',
                   output=dst, group=group, repeat=repeat)
    if suite == 'main':
        pilot = CFG['main_pilot_overrides'].get(f'{dataset}_{group}', {})
        options['divisor'] = CFG['divisors'][dataset]
        options['linear-pair'] = int(dataset in CFG['linear_greedy_pair'])
        options['pilot-train-rng'] = pilot.get('training_rng', 101000 + group)
        options['pilot-eval-rng'] = pilot.get('evaluation_rng', 202000 + group)
    exe = (args.bin_dir / (PROGRAM[suite] + ('.exe' if os.name == 'nt' else ''))).resolve()
    if not exe.is_file():
        raise SystemExit('Build first with python3 build.py')
    cmd = [exe]
    for key, value in options.items():
        cmd.extend(['--' + key, str(value)])
    print('Running', dst, flush=True)
    subprocess.run(cmd, check=True)


def main():
    os.chdir(ROOT)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('dataset', type=str.upper, choices=DATASETS + ['ALL'])
    ap.add_argument('--suite', choices=SUITES + ['all'], default='all')
    ap.add_argument('--group', type=int, choices=range(1, CFG['groups'] + 1),
                    help='Default: all five input seed sets')
    ap.add_argument('--repeat', type=int, choices=range(1, CFG['settings']['repeats'] + 1),
                    help='Default: all three independent repeats')
    ap.add_argument('--bin-dir', type=Path, default=Path('build'))
    ap.add_argument('--graph-dir', type=Path, default=Path('work/graphs'))
    ap.add_argument('--out-dir', type=Path, default=Path('work/fixed'))
    args = ap.parse_args()
    for dataset in DATASETS if args.dataset == 'ALL' else [args.dataset]:
        if not (args.graph_dir / f'{dataset}.txt').is_file():
            ap.error(f'Missing graph. Run python3 data/prepare.py {dataset} first.')
        for group in [args.group] if args.group else range(1, CFG['groups'] + 1):
            for repeat in [args.repeat] if args.repeat else range(1, CFG['settings']['repeats'] + 1):
                for suite in SUITES if args.suite == 'all' else [args.suite]:
                    task(dataset, group, repeat, suite, args)


if __name__ == '__main__':
    main()

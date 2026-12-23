"""Compile the single-threaded C++17 programs from the repository root."""
import argparse
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent
SOURCES = {
    'compare': 'src/compare.cpp',
    'ablation': 'src/ablation.cpp',
    'shared': 'src/fixed_ltfo_shared.cpp',
    'sweep': 'sweep/src/sweep.cpp',
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cxx', default=os.environ.get('CXX', 'g++'),
                        help='A compiler executable with unsigned __int128 support')
    parser.add_argument('--bin-dir', type=Path, default=Path('build'))
    args = parser.parse_args()
    os.chdir(ROOT)
    args.bin_dir.mkdir(parents=True, exist_ok=True)
    flags = ['-std=c++17', '-O3', '-Wall', '-Wextra', '-Wno-unused-function', '-I', 'src']
    ext = '.exe' if os.name == 'nt' else ''
    if os.name == 'nt':
        flags.append('-static')
    subprocess.run([args.cxx, '--version'], check=True)
    for name, src in SOURCES.items():
        print('Building', name, flush=True)
        subprocess.run([args.cxx, *flags, src, '-o', args.bin_dir / (name + ext)], check=True)
    subprocess.run([(args.bin_dir / ('sweep' + ext)).resolve(), '--test'], check=True)


if __name__ == '__main__':
    main()

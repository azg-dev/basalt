"""Check a local Omega Turbo GGUF set and optionally convert it to a new pack."""
import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
HEADROOM = 40 * 2**30
SIZES = {'Q2_K': 332348124320, 'Q4_K_M': 357501469920}


def manifest(quant):
    return [(digest, name) for digest, name in
            (line.split(maxsplit=1) for line in (HERE / f'{quant}.sha256').read_text().splitlines())]


def hashes(root, entries):
    for expected, name in entries:
        path = root / name
        if not path.is_file():
            raise ValueError(f'missing shard: {path}')
        h = hashlib.sha256()
        with path.open('rb') as f:
            for chunk in iter(lambda: f.read(8 * 2**20), b''):
                h.update(chunk)
        if h.hexdigest() != expected:
            raise ValueError(f'SHA-256 mismatch: {path}')
        print(f'OK {name}', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--quant', choices=SIZES, default='Q2_K')
    p.add_argument('--source', type=Path, required=True, help='folder containing all 7 shards')
    p.add_argument('--out', type=Path, required=True, help='new .basalt path on the scratch mount')
    p.add_argument('--convert', action='store_true', help='after checks, launch the pinned converter; default is checks only')
    a = p.parse_args()
    try:
        source = a.source.resolve(strict=True)
        if a.out.is_symlink() or a.out.suffix != '.basalt':
            raise ValueError('use a new regular filename ending in .basalt')
        out = a.out.resolve()
        if out.exists() or any(out.parent.glob(f'.{out.name}.*.partial')):
            raise ValueError('output already exists; choose a new path')
        if not out.parent.is_dir():
            raise ValueError('output directory must already exist')
        entries = manifest(a.quant)
        if len(entries) != 7:
            raise ValueError('manifest must list exactly seven shards')
        size = sum((source / name).stat().st_size for _, name in entries)
        if size != SIZES[a.quant]:
            raise ValueError(f'incomplete shard set: {size} of {SIZES[a.quant]} bytes')
        free = shutil.disk_usage(out.parent).free
        if free < size + HEADROOM:
            raise ValueError(f'output mount has {free / 2**30:.1f} GiB free; after input download allow at least {(size + HEADROOM) / 2**30:.1f} GiB here')
        hashes(source, entries)
        if not a.convert:
            print('Input and free-space gate passed; conversion not started.')
            return
        args = [sys.executable, str(HERE.parent / 'convert' / 'convert.py'),
                '--gguf', str(source / entries[0][1]), '--no-vision', '--out', str(out)]
        subprocess.run(args, check=True)
        if not out.is_file() or out.stat().st_size <= 65536:
            raise ValueError('no candidate pack found after converter exit')
        print(f'Converted {out}; no model or parity test was run.')
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        p.exit(1, f'Stopped: {exc}\n')


if __name__ == '__main__':
    main()

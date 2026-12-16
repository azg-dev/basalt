"""Verify local files against the pinned Hugging Face size and SHA-256 manifest."""
import argparse
import hashlib
import json
from pathlib import Path


def verify(root, manifest):
    ok = True
    for shard in manifest['shards']:
        path = root / shard['path']
        if not path.is_file() or path.stat().st_size != shard['size']:
            print(f'FAIL {shard["path"]}: missing file or wrong size')
            ok = False
            continue
        digest = hashlib.sha256()
        with path.open('rb') as file:
            for chunk in iter(lambda: file.read(4 * 1024 * 1024), b''):
                digest.update(chunk)
        matched = digest.hexdigest() == shard['sha256']
        print(f'{"OK" if matched else "FAIL (SHA-256)"} {shard["path"]}')
        ok &= matched
    return ok


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, help='snapshot root containing IQ2_XXS/')
    args = parser.parse_args()
    manifest = json.loads(Path(__file__).with_name('weights.json').read_text())
    raise SystemExit(0 if verify(args.root, manifest) else 1)

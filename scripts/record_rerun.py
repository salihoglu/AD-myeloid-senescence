"""Hash inputs, sources, models and outputs; retain one receipt per run."""
from pathlib import Path
import argparse
import datetime
import gzip
import hashlib
import json
import platform


def sha256(path, decompressed=False):
    digest = hashlib.sha256()
    opener = gzip.open if decompressed else open
    with opener(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--status', choices=['started', 'completed', 'failed'], required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    rows = []
    for folder in ('data', 'config', 'src', 'scripts', 'review', 'results',
                   'review_outputs', 'models', 'figures'):
        for path in sorted((root / folder).rglob('*')):
            if path.is_file() and '__pycache__' not in path.parts:
                record = {'path': str(path.relative_to(root)), 'bytes': path.stat().st_size,
                          'sha256': sha256(path)}
                if path.suffix == '.gz':
                    record['decompressed_sha256'] = sha256(path, True)
                rows.append(record)
    for name in ('environment.yml', 'requirements.txt', 'Makefile', 'run_full_rerun.sh', 'SHA256SUMS'):
        path = root / name
        rows.append({'path': name, 'bytes': path.stat().st_size, 'sha256': sha256(path)})
    logs = root / 'logs'
    logs.mkdir(exist_ok=True)
    (logs / f'{args.run_id}_{args.status}_manifest.json').write_text(json.dumps({
        'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'status': args.status, 'python': platform.python_version(),
        'platform': platform.platform(), 'files': rows}, indent=2) + '\n')


if __name__ == '__main__':
    main()

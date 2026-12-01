"""Download pinned reproduction assets and verify files before extracting data."""
import argparse
import hashlib
import json
import shutil
import tarfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 2**20), b''):
            h.update(block)
    return h.hexdigest()


def relative_file(root, name):
    part = PurePosixPath(name)
    if not name or part.is_absolute() or '..' in part.parts or '\\' in name:
        raise ValueError('Unsafe asset path')
    root = Path(root).resolve()
    path = root.joinpath(*part.parts)
    if not path.resolve().is_relative_to(root):
        raise ValueError('Asset path escapes destination')
    if path.is_symlink():
        raise ValueError('Asset must be a regular file')
    return path


def verify_rows(root, rows):
    seen = set()
    for row in rows:
        if row['path'] in seen:
            raise ValueError('Duplicate asset path')
        seen.add(row['path'])
        path = relative_file(root, row['path'])
        if not path.is_file() or path.stat().st_size != row['size'] or sha256(path) != row['sha256']:
            raise ValueError('Asset verification failed: ' + row['path'])


def verify_package(root, record):
    path = relative_file(root, 'manifest.json')
    if sha256(path) != record['manifest_sha256']:
        raise ValueError('Asset manifest differs from pinned release')
    manifest = json.loads(path.read_text())
    verify_rows(root, manifest['files'])
    return manifest


def extract_verified(root, manifest):
    """Extract only indexed regular members; no tar links, traversal or overwrites of links."""
    if not manifest.get('archives'):
        return
    content = json.loads(relative_file(root, manifest['content_manifest']).read_text())
    expected = {row['path']: row for row in content['files']}
    if len(expected) != len(content['files']):
        raise ValueError('Duplicate content manifest path')
    seen = set()
    for archive in manifest['archives']:
        with tarfile.open(relative_file(root, archive), 'r:') as stream:
            for member in stream:
                if not member.isfile() or member.name not in expected or member.name in seen:
                    raise ValueError('Unexpected archive member')
                row = expected[member.name]
                if member.size != row['size']:
                    raise ValueError('Archive member size mismatch')
                target = relative_file(root, member.name)
                target.parent.mkdir(parents=True, exist_ok=True)
                # Exclusive temporary files avoid following a pre-existing staging symlink.
                import tempfile
                with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as output:
                    temporary = Path(output.name)
                    try:
                        with stream.extractfile(member) as source:
                            shutil.copyfileobj(source, output, 8 * 2**20)
                        output.flush()
                        if sha256(temporary) != row['sha256']:
                            raise ValueError('Archive member hash mismatch')
                        temporary.replace(target)
                    finally:
                        temporary.unlink(missing_ok=True)
                seen.add(member.name)
    if seen != set(expected):
        raise ValueError('Archive set is incomplete')
    verify_rows(root, content['files'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--asset', choices=['all', 'rollouts', 'reward', 'reset-task1', 'reset-task2', 'language'], default='all')
    parser.add_argument('--destination', type=Path, required=True,
                        help='Root directory; each asset is stored in its own named subdirectory')
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    records = json.loads((ROOT / 'assets.json').read_text())['assets']
    names = list(records) if args.asset == 'all' else [args.asset]
    for name in names:
        record = records[name]
        if not record.get('public') or not record.get('revision'):
            raise ValueError('Asset is not published')
        directory = args.destination / name
        if not args.verify_only:
            from huggingface_hub import snapshot_download
            snapshot_download(record['repo_id'], repo_type=record['repo_type'],
                              revision=record['revision'], local_dir=directory)
        manifest = verify_package(directory, record)
        if args.verify_only and manifest.get('content_manifest'):
            content = json.loads(relative_file(directory, manifest['content_manifest']).read_text())
            verify_rows(directory, content['files'])
        elif not args.verify_only:
            extract_verified(directory, manifest)
        print(name + ': verified')


if __name__ == '__main__':
    main()

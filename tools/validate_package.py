"""Validate distributed files and Python syntax without executing analyses."""
from pathlib import Path
import argparse, ast, csv, hashlib, sys

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--hash', action='store_true', help='Verify every payload SHA-256')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    errors = []
    with (root / 'metadata/file_manifest.csv').open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        path = root / row['path']
        if not path.is_file():
            errors.append(f"Missing: {row['path']}")
            continue
        if path.stat().st_size != int(row['bytes']):
            errors.append(f"Size mismatch (possibly an LFS pointer): {row['path']}")
        if args.hash:
            digest = hashlib.sha256()
            with path.open('rb') as stream:
                for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                    digest.update(block)
            if digest.hexdigest() != row['sha256']:
                errors.append(f"Hash mismatch: {row['path']}")
        if path.suffix == '.py':
            try:
                ast.parse(path.read_text(encoding='utf-8-sig'))
            except (SyntaxError, UnicodeError) as error:
                errors.append(f"Syntax/encoding: {row['path']}: {error}")
    for error in errors:
        print(error)
    print(f"Checked {len(rows)} files; {len(errors)} errors.")
    return bool(errors)

if __name__ == '__main__':
    sys.exit(main())

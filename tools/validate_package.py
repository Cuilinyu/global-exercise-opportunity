"""Validate syntax, English comments, portable paths, registry scope and checksums without fitting models."""
from pathlib import Path
import argparse
import ast
import csv
import hashlib
import io
import json
import re
import tokenize

ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open('rb') as source:
        while chunk := source.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hash', action='store_true')
    args = parser.parse_args()
    count = 0
    for p in (ROOT / 'code').rglob('*.py'):
        source = p.read_text(encoding='utf-8')
        tree = ast.parse(source, filename=str(p))
        for t in tokenize.generate_tokens(io.StringIO(source).readline):
            assert not (t.type == tokenize.COMMENT and re.search('[\u4e00-\u9fff]', t.string)), (p, t.start, 'Non-English comment')
        for n in ast.walk(tree):
            if isinstance(n, ast.Constant) and isinstance(n.value, str):
                assert not re.match(r'(?:[A-Z]:[\\/]|/home/|/usr/local/software/anaconda)', n.value), (p, n.lineno, 'Machine-specific path')
        count += 1
    registry = ROOT / 'data/accessibility/registry/global_country_registry.csv'
    with registry.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 186 and len({r['country_id'] for r in rows}) == 186
    assert all(r['decision'] == 'APPROVE' for r in rows)
    manifest = ROOT / 'metadata/file_manifest.csv'
    if manifest.exists():
        with manifest.open(encoding='utf-8', newline='') as f:
            for row in csv.DictReader(f):
                p = ROOT / row['path']
                assert p.is_file() and p.stat().st_size == int(row['bytes']), row['path']
                if args.hash:
                    assert sha256_file(p) == row['sha256'], row['path']
    print(json.dumps({'python_files': count, 'approved_countries': len(rows), 'syntax': 'PASS',
                      'comments': 'PASS', 'paths': 'PASS', 'manifest': 'PASS' if manifest.exists() else 'not yet generated',
                      'full_model_rerun': False}, indent=2))


if __name__ == '__main__':
    main()

"""Resolve path templates; optionally copy packaged statistics to a working output tree."""
from pathlib import Path
import argparse
import json
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from repo_paths import repository_path


def expand(value):
    """Expand only explicit repository paths; leave scientific values unchanged."""
    if isinstance(value, str) and value.startswith(('inputs/', 'outputs/', 'code/')):
        return repository_path(value)
    if isinstance(value, list):
        return [expand(x) for x in value]
    if isinstance(value, dict):
        return {k: expand(v) for k, v in value.items()}
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed-results', action='store_true', help='Copy small published snapshots to outputs; never overwrite existing files.')
    args = parser.parse_args()
    for path in (ROOT / 'config_templates').glob('*.json'):
        destination = ROOT / 'code' / path.stem / 'config.json'
        destination.write_text(json.dumps(expand(json.loads(path.read_text())), indent=2), encoding='utf-8')
        print('Configured', destination.relative_to(ROOT))
    if args.seed_results:
        mapping = {'paper': 'SEOA_paper_updated_5km_v2', 'accessibility': 'SEOA_radius_sensitivity_v1',
                   'sensitivity': 'CSEOA_radius_sensitivity_v1/integration_v2',
                   'duplicate_resolution': 'CSEOA_radius_sensitivity_v1/duplicate_resolution',
                   'facility_ratio': 'total_sports_facility_ratio'}
        count = 0
        for source, target in mapping.items():
            for p in (ROOT / 'data' / source).rglob('*'):
                if not p.is_file():
                    continue
                q = Path(repository_path('outputs/' + target)) / p.relative_to(ROOT / 'data' / source)
                if q.exists():
                    continue
                q.parent.mkdir(parents=True, exist_ok=True)
                if p.suffix == '.json':
                    q.write_text(json.dumps(expand(json.loads(p.read_text(encoding='utf-8-sig'))), ensure_ascii=False, indent=2), encoding='utf-8')
                elif p.suffix in ('.csv', '.tsv'):
                    import csv
                    delimiter = '\t' if p.suffix == '.tsv' else ','
                    with p.open(encoding='utf-8-sig', newline='') as f:
                        rows = [[expand(cell) for cell in row] for row in csv.reader(f, delimiter=delimiter)]
                    with q.open('w', encoding='utf-8', newline='') as f:
                        csv.writer(f, delimiter=delimiter).writerows(rows)
                else:
                    shutil.copy2(p, q)
                count += 1
        print('Seeded', count, 'small result files; no research calculation was run.')


if __name__ == '__main__':
    main()

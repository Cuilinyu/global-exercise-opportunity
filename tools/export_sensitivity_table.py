"""Export the current five-column Supplementary Table 2 from saved full-precision statistics."""
from pathlib import Path
import csv
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from repo_paths import repository_path


def main():
    source = ROOT / 'data/sensitivity/table_data/supplementary_table.csv'
    with source.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 10 and all(int(r['n_countries']) == 186 for r in rows)
    output = Path(repository_path('outputs/manuscript_tables'))
    output.mkdir(parents=True, exist_ok=True)
    definitions = {
        '2a': (['Scheme', 'Radius (km)', 'Country ρ', 'Grid ρ', 'Grid MAE'],
               ['country_cseoa_spearman_vs5km', 'grid_population_weighted_spearman_vs5km', 'grid_MAE_vs5km']),
        '2b': (['Scheme', 'Radius (km)', 'Mean change', 'Gini rank ρ', 'Mean country rank shift'],
               ['grid_mean_change_vs5km', 'gini_rank_spearman_vs5km', 'mean_abs_gini_rank_shift'])}
    for suffix, (header, keys) in definitions.items():
        table = [header]
        for row in rows:
            values = []
            for key in keys:
                value = float(row[key])
                values.append(f'{0.0 if abs(value) < 0.0005 else value:.3f}')
            table.append([row['scheme'].capitalize(), str(int(float(row['radius_km'])))] + values)
        with (ROOT / f'data/manuscript_tables/Supplementary_Table_{suffix}.csv').open(encoding='utf-8', newline='') as f:
            assert table == list(csv.reader(f)), 'Saved statistics differ from manuscript snapshot; review before replacement.'
        with (output / f'Supplementary_Table_{suffix}.csv').open('w', encoding='utf-8', newline='') as f:
            csv.writer(f).writerows(table)
    print('PASS: Supplementary Table 2a/2b exactly match the current manuscript cells.')


if __name__ == '__main__':
    main()

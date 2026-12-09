"""Check the NHB 4.0 Gini results from the saved accessibility coefficients."""
import csv
import json
from collections import defaultdict
from math import isclose
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parents[1]
INTENSITIES = ('H', 'M', 'L')


def read_csv(path):
    with (ROOT / path).open(encoding='utf-8-sig', newline='') as source:
        return list(csv.DictReader(source))


def check_close(actual, expected, label):
    if not isclose(float(actual), expected, rel_tol=0, abs_tol=1e-12):
        raise ValueError(f'{label}: {actual} differs from {expected}')


def main():
    fit = json.loads((ROOT / 'data/sensitivity/parameters/fit_5km.json').read_text())
    weights = fit['weights']
    if tuple(fit['intensity_order']) != INTENSITIES or len(weights) != len(INTENSITIES):
        raise ValueError('Expected 5-km PCA weights in H/M/L order')
    check_close(sum(weights), 1.0, 'Sum of PCA weights')

    source = read_csv('data/accessibility/summary/global_national_seoa_gini.csv')
    five_km = [row for row in source if int(row['radius_m']) == 5000]
    coefficients = {(row['country_id'], row['intensity']): float(row['gini']) for row in five_km}
    baseline = read_csv('data/sensitivity/statistics/countries_baseline_5km.csv')
    national_rows = read_csv('data/paper/04_Gini/national_composite_gini_R05km.csv')
    national = {row['country_id']: row for row in national_rows}
    if len(baseline) != 186 or len(national_rows) != 186 or len(national) != 186:
        raise ValueError('Expected 186 distinct countries in the 5-km tables')
    if {row['country_id'] for row in baseline} != national.keys():
        raise ValueError('National and baseline country IDs differ')
    if len(five_km) != 558 or coefficients.keys() != {(c, k) for c in national for k in INTENSITIES}:
        raise ValueError('Expected one 5-km Gini coefficient per country and intensity')

    groups = defaultdict(list)
    for row in baseline:
        country = row['country_id']
        published = national[country]
        values = [coefficients[country, k] for k in INTENSITIES]
        composite = sum(weight * value for weight, value in zip(weights, values))
        for k, value in zip(INTENSITIES, values):
            check_close(row[f'{k}_gini'], value, f'{country} baseline {k}')
            check_close(published[f'{k}_gini'], value, f'{country} paper {k}')
        check_close(row['composite_gini'], composite, f'{country} baseline composite')
        check_close(published['composite_gini'], composite, f'{country} paper composite')
        if row['continent'] != published['continent']:
            raise ValueError(f'{country}: baseline and paper continents differ')
        groups[published['continent']].append(composite)
        groups['Global'].append(composite)

    summaries = read_csv('data/paper/04_Gini/gini_group_summary_R05km.csv')
    displayed_path = ROOT / 'data/nhb_4_manuscript_tables/Table_1.csv'
    with displayed_path.open(encoding='utf-8-sig', newline='') as source:
        rows = csv.reader(source)
        header = next(rows)
        # Six fine-grained columns precede the composite Gini after the continent.
        gini_column = 7
        if 'Mean composite spatial Gini coefficient' not in header:
            raise ValueError('Missing composite Gini heading in Table 1')
        next(rows)  # Second header row
        displayed = {row[0]: row[gini_column] for row in rows if row}

    saved_means = {
        row['region']: row for row in summaries
        if row['metric'] == 'composite_gini' and row['level'] in {'continent', 'global'}
    }
    if len(groups) != 7 or groups.keys() != displayed.keys() or groups.keys() != saved_means.keys():
        raise ValueError('Expected the same six continents and global row in the Gini tables')
    for name, values in groups.items():
        expected = mean(values)
        check_close(saved_means[name]['value'], expected, f'{name} group mean')
        if int(saved_means[name]['n_countries']) != len(values) or displayed[name] != f'{expected:.4f}':
            raise ValueError(f'{name}: country count or displayed Gini differs')

    print('PASS: 558 intensity-specific Gini values, 186 national composites and 7 Table 1 means.')


if __name__ == '__main__':
    main()

"""Run a single explicit analysis stage from the repository root."""
from pathlib import Path
import argparse
import os
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]
STAGES = {'accessibility': 'accessibility/run.py', 'cseoa': 'cseoa/pipeline.py',
          'paper': 'paper/run_pipeline.py', 'figures': 'figures/run_figures.py',
          'supplementary-table-2b': 'radius_settlement_health/export_table_2b.py',
          'development-pc1-health': 'paper/development_pc1_health.py',
          'radius-settlement-health': 'radius_settlement_health/run_extension.py',
          'radius-csdi-common-support': 'radius_settlement_health/common_csdi.py',
          'radius-validate-baseline': 'radius_settlement_health/verify_baseline.py',
          'tables': 'tables/table_pipeline.py', 'robustness': 'robustness/run_targeted_robustness.py'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=STAGES)
    p.add_argument('arguments', nargs=argparse.REMAINDER)
    args = p.parse_args()
    if os.name != 'posix' and args.stage in ['paper', 'figures', 'robustness', 'radius-settlement-health',
                                              'radius-csdi-common-support', 'radius-validate-baseline']:
        p.error('This scheduler requires Linux (fcntl/resource); use Linux or WSL.')
    for key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'GDAL_NUM_THREADS']:
        os.environ[key] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.environ['MPLBACKEND'] = 'Agg'
    script = ROOT / 'code' / STAGES[args.stage]
    os.chdir(ROOT)
    sys.path[:0] = [str(script.parent), str(ROOT), str(ROOT / 'code/paper')]
    sys.argv = [str(script)] + args.arguments
    runpy.run_path(str(script), run_name='__main__')


if __name__ == '__main__':
    main()

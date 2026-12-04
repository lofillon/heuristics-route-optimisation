"""Check the final report inputs against the dataset and checker."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analysis_data import FINAL, ROOT, checker_valid, load_inputs, parameter_summary
from bank_robber import BankProblem


def validate(directory: Path, data_path: Path) -> int:
    data = load_inputs(directory)
    metadata = data['metadata']
    if hashlib.sha256(data_path.read_bytes()).hexdigest() != metadata['dataset']['sha256']:
        raise ValueError('Dataset hash does not match the report inputs')
    for name, expected in metadata['input_sha256'].items():
        if hashlib.sha256((directory / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Input hash does not match: {name}')
    problem = BankProblem(pd.read_csv(data_path))
    runs = data['runs']
    for index, row in runs.iterrows():
        route = list(map(int, str(row['route']).split()))
        stats = problem.stats(route)
        checked, score = checker_valid(route, problem)
        if not stats.valid or not checked:
            raise ValueError(f'Invalid route in row {index}')
        for column in ('money', 'robbery_time', 'interbank_travel_time',
                       'escape_time', 'total_time', 'banks_visited', 'valid'):
            if not np.isclose(getattr(stats, column), row[column], rtol=0, atol=1e-8):
                raise ValueError(f'Incorrect {column} in row {index}')
        if not np.isclose(score, row['checker_score'], rtol=0, atol=1e-8):
            raise ValueError(f'Incorrect checker score in row {index}')
        diagnostic = json.loads(row['diagnostics'])
        if diagnostic:
            assert sum(diagnostic['proposals'].values()) == row['iterations']
            for move in diagnostic['proposals']:
                assert 0 <= diagnostic['accepted'][move] <= diagnostic['feasible'][move] <= diagnostic['proposals'][move]
    settings = metadata['protocol']
    for method, group in runs.groupby('method', sort=False):
        seeds = group['seed'].dropna().astype(int).tolist()
        if seeds:
            assert seeds == settings['comparison_seeds'], (method, 'seeds')
        else:
            assert len(group) == 1, (method, 'deterministic runs')
    tuning = parameter_summary(data['parameter_runs'])
    for method, key in (('VNS', 'vns'), ('Simulated annealing', 'simulated_annealing')):
        ranked = tuning[tuning.method == method].sort_values(
            ['mean_money', 'mean_time'], ascending=[False, True], kind='stable',
        )
        assert ranked.iloc[0]['config'] == settings['parameters'][key]['config'], (method, 'selection')
    records = data['parameter_runs']
    assert records['valid'].all(), 'Invalid parameter-selection record'
    assert (records['budget_seconds'] == settings['tuning_seconds']).all()
    assert not records.duplicated(['method', 'config', 'seed']).any()
    for _, group in records.groupby(['method', 'config'], sort=False):
        assert group['seed'].astype(int).tolist() == settings['tuning_seeds']
    print(f"Parameter selection verified from {len(records)} tuning records")
    return len(runs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'bank_data.csv')
    parser.add_argument('--results', type=Path, default=FINAL)
    args = parser.parse_args()
    print(f'{validate(args.results, args.data)} routes verified')

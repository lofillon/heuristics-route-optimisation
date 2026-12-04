"""Read and summarise the records used in the report."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path

import pandas as pd

from bank_robber import BankProblem
from check_solution import check_solution


ROOT = Path(__file__).resolve().parent
FINAL = ROOT / 'results' / 'final'


def load_inputs(directory: Path = FINAL) -> dict:
    data = {name: pd.read_csv(directory / f'{name}.csv', float_precision='round_trip')
            for name in ('runs', 'parameter_runs')}
    data['metadata'] = json.loads((directory / 'metadata.json').read_text())
    if 'protocol' not in data['metadata'] or any('study' in data[name] for name in ('runs', 'parameter_runs')):
        raise ValueError('Expected records for one final evaluation protocol')
    return data


def checker_valid(route: list[int], problem: BankProblem) -> tuple[bool, float]:
    if not route:
        return True, 0.0
    try:
        with redirect_stdout(io.StringIO()):
            score = float(check_solution(route, problem.df, speed=problem.speed))
    except (AssertionError, IndexError, KeyError, TypeError):
        return False, 0.0
    return abs(score - problem.stats(route).money) < 1e-8, score


def comparison_table(results: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for method, frame in results.groupby('method', sort=False):
        rows.append({
            'Method': method,
            'Runs': len(frame),
            'Mean money': frame['money'].mean(),
            'Best money': frame['money'].max(),
            'Money std.': frame['money'].std(ddof=0),
            'Mean runtime (s)': frame['runtime_seconds'].mean(),
            'Mean robbery (h)': frame['robbery_time'].mean(),
            'Mean travel (h)': frame['interbank_travel_time'].mean(),
            'Mean escape (h)': frame['escape_time'].mean(),
            'Mean total (h)': frame['total_time'].mean(),
            'Best total time (h)': frame.loc[frame['money'].idxmax(), 'total_time'],
            'Mean banks': frame['banks_visited'].mean(),
            'All valid': bool(frame['valid'].all()),
        })
    return pd.DataFrame(rows)


def parameter_summary(runs: pd.DataFrame) -> pd.DataFrame:
    return runs.groupby(['method', 'config'], sort=False).agg(
        runs=('money', 'size'),
        mean_money=('money', 'mean'),
        mean_time=('total_time', 'mean'),
    ).reset_index()

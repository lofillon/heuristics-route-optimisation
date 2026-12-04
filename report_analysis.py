"""Build report tables and the route map from results.

Plotting dependencies are listed in requirements-report.txt.
"""

import json
import os
from pathlib import Path

# Store plot caches beside the source files.
cache = Path(__file__).resolve().parent / '.report-cache'
cache.mkdir(exist_ok=True)
os.environ.setdefault('XDG_CACHE_HOME', str(cache))
os.environ.setdefault('MPLCONFIGDIR', str(cache / 'matplotlib'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from bank_robber import BankProblem
from analysis_data import checker_valid, comparison_table, load_inputs

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results' / 'report'
NAMES = {
    'Richest feasible bank first': 'Richest first',
    'Money / robbery time': 'Money / robbery time',
    'Money / (robbery + travel time)': 'Travel-aware greedy',
    'Travel-aware greedy + 2-opt': 'Greedy + 2-opt',
    'Travel-aware greedy + 2-opt + insertion': 'Greedy + local search',
    'Improved greedy route + VNS': 'VNS',
    'Improved greedy route + simulated annealing': 'Annealing',
}


def number(value):
    return f'{value:,.0f}'


def table(path, caption, label, columns, headers, rows, placement='htbp'):
    lines = [r'\begin{table}[' + placement + ']', r'\centering\small',
             r'\caption{' + caption + '}', r'\label{' + label + '}',
             r'\setlength{\tabcolsep}{4pt}',
             r'\begin{tabularx}{\textwidth}{@{}' + columns + '@{}}',
             r'\toprule', ' & '.join(headers) + r' \\', r'\midrule']
    lines.extend(' & '.join(row) + r' \\' for row in rows)
    lines.extend([r'\bottomrule', r'\end{tabularx}', r'\end{table}', ''])
    path.write_text('\n'.join(lines), encoding='utf-8')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(ROOT / 'bank_data.csv')
    problem = BankProblem(data)
    inputs = load_inputs()
    runs = inputs['runs']
    comparison = comparison_table(runs)

    # Average travel over all distinct bank pairs in blocks, without storing
    # the full distance matrix. These averages describe the supplied data.
    n = len(problem.ids)
    distance_sum = 0.0
    for start in range(0, n, 200):
        distance_sum += np.hypot(
            problem.x[start:start + 200, None] - problem.x[None, :],
            problem.y[start:start + 200, None] - problem.y[None, :],
        ).sum()
    mean_robbery_minutes = float(problem.robbery.mean() * 60)
    mean_travel_minutes = float(distance_sum / (n * (n - 1)) / problem.speed * 60)
    mean_escape_minutes = float(problem.escape.mean() * 60)
    average_time_bank_count = (
        24 * 60 + mean_travel_minutes - mean_escape_minutes
    ) / (mean_robbery_minutes + mean_travel_minutes)
    numeric = data[list(BankProblem.REQUIRED_COLUMNS)].to_numpy(dtype=float)
    data_checks = {
        'bank_records': len(data),
        'required_fields_present': len(set(BankProblem.REQUIRED_COLUMNS) & set(data.columns)),
        'missing_entries': int(data.isna().sum().sum()),
        'non_finite_numeric_entries': int((~np.isfinite(numeric)).sum()),
        'duplicate_identifiers': int(data['id'].duplicated().sum()),
        'identifiers_not_matching_row_positions': int((data['id'].to_numpy() != problem.ids).sum()),
        'negative_rewards': int((problem.money < 0).sum()),
        'non_positive_robbery_times': int((problem.robbery <= 0).sum()),
    }

    dataset_rows = []
    for col, label in [('money', 'Money (units)'), ('time (hr)', 'Time to rob (min)')]:
        s = data[col] if col == 'money' else data[col] * 60
        if col == 'money':
            values = [number(x) for x in [s.min(), s.median(), s.mean(), s.max()]]
        else:
            mantissa, exponent = f'{s.min():.1e}'.split('e')
            minimum = f'${mantissa}\\times10^{{{int(exponent)}}}$'
            values = [minimum] + [f'{x:.4f}' for x in [s.median(), s.mean(), s.max()]]
        dataset_rows.append([label, *values])
    dataset_rows.append([r'\midrule\multicolumn{4}{@{}l}{Time estimates at 30 km/h}', 'Estimate'])
    for label, value in [
        ('Mean travel between distinct banks (min)', f'{mean_travel_minutes:.1f}'),
        ('Mean escape to the helicopter (min)', f'{mean_escape_minutes:.1f}'),
        ('Banks in 24 hours using average times', number(average_time_bank_count)),
        ('Time per bank for 5,000 visits (s)', f'{24 * 60 * 60 / 5000:.1f}'),
    ]:
        dataset_rows.append([r'\multicolumn{4}{@{}l}{' + label + '}', value])
    dataset_rows.append([r'\midrule\multicolumn{4}{@{}l}{Dataset checks}', 'Result'])
    for label, value in [
        ('Bank records', number(data_checks['bank_records'])),
        ('Required fields present', f"{data_checks['required_fields_present']} of {len(BankProblem.REQUIRED_COLUMNS)}"),
        ('Missing / non-finite numeric entries', f"{data_checks['missing_entries']} / {data_checks['non_finite_numeric_entries']}"),
        ('Duplicate / incorrectly indexed identifiers', f"{data_checks['duplicate_identifiers']} / {data_checks['identifiers_not_matching_row_positions']}"),
        ('Negative rewards / non-positive robbery times', f"{data_checks['negative_rewards']} / {data_checks['non_positive_robbery_times']}"),
    ]:
        dataset_rows.append([r'\multicolumn{4}{@{}l}{' + label + '}', value])
    table(OUT / 'dataset_table.tex',
          'Dataset summary, time estimates and data checks. Values are rounded.',
          'tab:data', 'Xrrrr', ['Variable', 'Minimum', 'Median', 'Mean', 'Maximum'],
          dataset_rows, placement='H')

    rows = [[NAMES[r['Method']] + (' (insertion + 2-opt)'
             if r['Method'] == 'Travel-aware greedy + 2-opt + insertion' else ''),
             number(r['Mean money']), number(r['Mean banks']),
             f"{r['Mean total (h)']:.3f}", f"{r['Mean runtime (s)']:.3f}"]
            for _, r in comparison.iloc[:5].iterrows()]
    table(OUT / 'construction_table.tex', 'Deterministic construction and local search. Each method is run once.',
          'tab:construction', 'Xrrrr', ['Method', 'Money', 'Banks', 'Time (h)', 'Runtime (s)'], rows)

    rows = []
    for _, r in comparison.iterrows():
        std = '--' if r['Runs'] == 1 else number(r['Money std.'])
        rows.append([NAMES[r['Method']], number(r['Runs']), number(r['Mean money']),
                     number(r['Best money']), std, number(r['Mean banks'])])
    table(OUT / 'comparison_table.tex',
          'Final comparison with three seeds and ten seconds of improvement per metaheuristic. Deterministic methods use one run. Mean bank counts are rounded to the nearest whole bank.',
          'tab:comparison', 'Xrrrrr', ['Method', 'Runs', 'Mean money', 'Best money', 'Std. dev.', 'Mean banks visited'], rows)

    rows = [[NAMES[r['Method']], f"{r['Mean robbery (h)']:.3f}",
             f"{r['Mean travel (h)']:.3f}", f"{r['Mean escape (h)']:.3f}",
             f"{r['Mean total (h)']:.3f}", f"{r['Mean runtime (s)']:.3f}"]
            for _, r in comparison.iterrows()]
    table(OUT / 'time_table.tex',
          'Mean route-time composition and algorithm runtime. Runtime includes construction and improvement.',
          'tab:times', 'Xrrrrr', ['Method', 'Robbery (h)', 'Travel (h)', 'Escape (h)', 'Total (h)', 'Runtime (s)'], rows)

    counts = {k: {m: 0 for m in ('insert', 'delete', 'replace')}
              for k in ('proposals', 'feasible', 'accepted')}
    accepted_worse = 0
    for _, r in runs[runs.method.str.contains('annealing')].iterrows():
        d = json.loads(r.diagnostics)
        assert sum(d['proposals'].values()) == r.iterations
        accepted_worse += d['accepted_worse']
        for k in counts:
            for move in counts[k]:
                counts[k][move] += d[k][move]
    rows = [[move.capitalize(), *[number(counts[k][move]) for k in counts]]
            for move in ('insert', 'delete', 'replace')]
    table(OUT / 'move_table.tex', 'Annealing moves aggregated over the three ten-second comparison runs.',
          'tab:moves', 'Xrrr', ['Move', 'Proposed', 'Feasible', 'Accepted'], rows)

    # Fractional-knapsack relaxation: remove travel and allow fractions of banks.
    assert np.all(problem.robbery > 0)
    order = np.lexsort((problem.ids, -problem.money / problem.robbery))
    remaining, bound = 24.0, 0.0
    for bank in order:
        fraction = min(1.0, remaining / problem.robbery[bank])
        bound += fraction * problem.money[bank]
        remaining -= fraction * problem.robbery[bank]
        if remaining <= 1e-12:
            break
    best = runs.sort_values(['money', 'total_time'], ascending=[False, True]).iloc[0]
    route = list(map(int, best.route.split()))
    assert checker_valid(route, problem)[0]
    stats = problem.stats(route)
    summary = {
        'dataset_context': {
            'mean_robbery_minutes': mean_robbery_minutes,
            'mean_pairwise_travel_minutes': mean_travel_minutes,
            'mean_escape_minutes': mean_escape_minutes,
            'bank_count_using_average_times': average_time_bank_count,
            'seconds_per_bank_for_5000_visits': 24 * 60 * 60 / 5000,
            'data_checks': data_checks,
        },
        'fractional_bound_ignoring_travel': bound,
        'best_method': str(best['method']),
        'best_seed': int(best['seed']),
        'best_banks': stats.banks_visited,
        'best_money': stats.money,
        'best_total_hours': stats.total_time,
        'best_to_bound_ratio': stats.money / bound,
        'best_robbery_hours': stats.robbery_time,
        'best_travel_hours': stats.interbank_travel_time,
        'best_escape_hours': stats.escape_time,
        'annealing_moves': counts,
        'annealing_accepted_losses': accepted_worse,
    }
    (OUT / 'analysis.json').write_text(json.dumps(summary, indent=2) + '\n')

    plt.rcParams.update({'font.size': 9, 'pdf.fonttype': 42, 'ps.fonttype': 42})
    fig, ax = plt.subplots(figsize=(5.6, 4.5), constrained_layout=True)
    ax.scatter(problem.x, problem.y, s=2, color='#b7bcc2', alpha=.32, rasterized=True, label='All banks')
    ax.plot(problem.x[route], problem.y[route], color='#225d85', lw=.65, alpha=.8, zorder=2, label=f"{len(route)}-bank {NAMES[best['method']]} route")
    ax.scatter(problem.x[route], problem.y[route], s=5, color='#225d85', zorder=3)
    ax.plot([problem.x[route[-1]], 0], [problem.y[route[-1]], 0], '--', color='#b65329', lw=1, zorder=4)
    ax.scatter([problem.x[route[0]]], [problem.y[route[0]]], marker='^', s=55, color='#307847', edgecolor='white', lw=.5, zorder=5, label='First bank')
    ax.scatter([0], [0], marker='*', s=110, color='#b65329', edgecolor='white', lw=.5, zorder=6, label='Helicopter')
    ax.set(xlabel='x coordinate (km)', ylabel='y coordinate (km)', xlim=(-5.15, 5.15), ylim=(-5.15, 5.15))
    ax.set_aspect('equal')
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(loc='upper center', bbox_to_anchor=(.5, -.14), ncol=2, frameon=False, fontsize=8)
    fig.savefig(OUT / 'best_route.pdf', bbox_inches='tight')
    plt.close(fig)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()

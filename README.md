# Bank robbery route optimisation

Choose banks and their visit order to maximise money within 24 hours, including
escape to the helicopter at `(0, 0)`. Travel uses Euclidean distance at 30 km/h.
There is no travel charge before the first bank. The dataset is `bank_data.csv`.

## Rebuild the report analysis

```bash
python3 -m pip install -r requirements-report.txt
python3 validate_results.py
python3 report_analysis.py
pdflatex report.tex
pdflatex report.tex
```

All report inputs are in `results/final/`:

| File | Contents |
| --- | --- |
| `runs.csv` | 11 comparison records, including routes and annealing diagnostics |
| `parameter_runs.csv` | 36 parameter-selection records |
| `metadata.json` | Budgets, seeds, selected parameters, available environment details and input hashes |

The final comparison uses the same locally improved starting route, seeds
0-2 and ten seconds of improvement per metaheuristic. The five deterministic
methods each have one run. Parameters are selected from 36 tuning records
using separate seeds 1000-1002 and three seconds per run. Annealing uses
guided proposals and temperatures calibrated from feasible reward losses.

Annealing averages 15,066,633 and reaches 15,090,800 at best. VNS averages
14,742,600. These are three-seed, ten-second results.

`report_analysis.py` reads these records and the bank dataset to rebuild the
report tables, best-route map and fractional-knapsack upper bound. Outputs
are in `results/report/`; `analysis.json` contains the numerical summary.
The rebuild does not run new searches.

`validate_results.py` checks the dataset and input hashes, evaluates the saved
routes against the reference checker, and verifies parameter selection.

## Run the algorithm

```bash
python3 -m pip install -r requirements.txt
python3 -m unittest -v
```

```python
import pandas as pd
from solution import robber_algorithm

banks = pd.read_csv('bank_data.csv')
route = robber_algorithm(banks)
```

The default call builds a route with greedy construction and local search,
then runs VNS for 60 seconds. Construction time is additional. Pass zero to
skip VNS, or choose another improvement budget:

```python
route = robber_algorithm(banks, improvement_seconds=0)
route = robber_algorithm(banks, improvement_seconds=10, seed=0)
```

The returned integers are DataFrame row positions. The dataset's `id` column
must match those positions. `check_solution.py` is the reference checker.
The wrapper used by the analysis treats an empty route as a zero-score solution.

## Source files

- `bank_robber.py`: route evaluation and search algorithms.
- `solution.py`: `robber_algorithm(df)`.
- `check_solution.py`: reference checker.
- `test_bank_robber.py`: timing, move and search tests.
- `analysis_data.py`: final-input loading and aggregation.
- `validate_results.py`: final-input checks.
- `report_analysis.py`: report tables, dataset checks, route map and upper bound.

`submission_60607.zip` contains the report and the files needed to reproduce
and verify the final analysis.

# Bank robbery route optimisation

Choose banks and their visit order to maximise money within 24 hours, including
escape to the helicopter at `(0, 0)`. Travel uses Euclidean distance at 30 km/h.
The timer starts at the first bank. The dataset is `bank_data.csv`.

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


`report_analysis.py` reads these records and the bank dataset to rebuild the
report tables, best-route map and upper bound. Outputs are in `results/report/` and `analysis.json` contains the analysis of the results.

`validate_results.py` checks the dataset and input hashes, evaluates the saved
routes against the reference checker, and verifies parameter selection.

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

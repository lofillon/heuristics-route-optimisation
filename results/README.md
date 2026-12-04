# Report analysis

`final/` contains the records used for the numbers in the report:

- `runs.csv`: eleven comparison records with full routes and diagnostics;
- `parameter_runs.csv`: 36 tuning records supporting parameter selection;
- `metadata.json`: the evaluation budget, seeds, selected parameters,
  environment details, dataset hash and input hashes.

The final evaluation uses seeds 0-2 and ten seconds of improvement for both
VNS and annealing, from the same locally improved starting route. The five
deterministic methods are each run once. Tuning uses separate seeds 1000-1002
and three seconds per run.

`report/` contains tables, the best-route map and `analysis.json`. Rebuild these
files with `python3 report_analysis.py`, after checking the saved inputs with
`python3 validate_results.py`.

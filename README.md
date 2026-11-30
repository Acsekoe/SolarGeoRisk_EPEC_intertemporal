# Market Power and Strategic Price Formation in the Global Solar PV Supply Chain: An EPEC Framework

Intertemporal EPEC model comparing strategic regional behavior against a global welfare-maximizing planner across six regions (CH, EU, US, APAC, AF, ROW) over 2025–2040.

## Requirements

**Python packages** (Python 3.10 or newer)

```bash
pip install -r requirements.txt
```

**GAMSPy + IPOPT**

Each regional MPEC is solved with IPOPT through [GAMSPy](https://gamspy.readthedocs.io/). Install the solver with

```bash
gamspy install solver ipopt
```

A GAMS/GAMSPy license that permits the model size may be required.

## Repository structure

```
inputs/
  input_data_intertemporal_corrected_20260915_131409.xlsx  # all model parameters (demand, costs, capacities, shipping)
model/
  run_gs.py                 # RunConfig + run(): one Gauss-Seidel EPEC run
  gauss_seidel.py           # Gauss-Seidel diagonalization with adaptive damping and proximal regularization
  model_main.py             # per-region MPEC formulation (GAMSPy)
  model_llp_planner.py      # centralized welfare-maximizing benchmark
  data_prep.py              # input parsing, demand calibration check, learning-by-doing cost schedule
  results_writer.py         # Excel output writer
  plot_results.py           # default diagnostic plots
scripts/
  run_corrected_cold_start.py            # Stage 1: penalized candidate generation from a cold start
  run_clean_stage2_factorial.py          # Stage 2: unpenalized restarts + unilateral deviation audits
  undercut_screen.py                     # Stage 2: undercutting screen of accepted profiles
  nested_market_audit.py                 # lower-level market clearing (Clarabel) and best responses
  audit_selected_equilibrium.py          # \
  continue_selected_equilibrium.py       #  | helpers used by the Stage-2 runner
  run_local_paper_equilibrium_experiment.py  # |
  search_nested_equilibrium.py           # /
```

All commands below are run from the repository root.

## Reproducing the equilibrium search

The equilibria are computed in two stages.

### Stage 1: candidate generation

Penalized Gauss-Seidel diagonalization (adaptive damping, proximal regularization) from a deterministic cold start, one run per player update order:

```bash
python scripts/run_corrected_cold_start.py \
    --input inputs/input_data_intertemporal_corrected_20260915_131409.xlsx \
    --output-dir outputs/stage1/ch-af-apac-eu-row-us \
    --order ch,af,apac,eu,row,us
```

The results workbook is written to `<output-dir>/results/`. Candidates in the paper come from the update orders `ch-af-apac-eu-row-us`, `af-eu-us-apac-row-ch` and `eu-us-af-row-apac-ch`.

### Stage 2: equilibrium verification

Each Stage-1 candidate is restarted in 12 configurations (initial export offers of 0.8, 1.0 or 1.2 times manufacturing cost; initial capacity pathways of 0.5 or 1.0 times the candidate; damping 0.3 or 0.4) with unpenalized Gauss-Seidel iterations. After every iteration, each region solves a unilateral best response against the frozen profile; a profile is accepted if no region gains more than 1%.

Point the runner at the Stage-1 workbooks with a JSON file that maps each update order to the workbook(s) and sweep to start from. Workbooks are looked up at `<stage1-root>/<sequence>/<file>`:

```json
{
  "ch-af-apac-eu-row-us": {
    "order": ["ch", "af", "apac", "eu", "row", "us"],
    "global_sweep": 26,
    "replay": [["results_<run_id>.xlsx", 26]]
  }
}
```

```bash
python scripts/run_clean_stage2_factorial.py \
    --stage1-root outputs/stage1 \
    --stage1-specs stage1_specs.json
```

Results are written to `outputs/new_equilibria/clean_stage2_factorial_<timestamp>/` (override with `--output-root`). Each branch folder contains `status.json` (accepted or not), the sweep checkpoints, and the deviation audits.

Finally, profiles that pass the local test are screened for discrete undercutting: on routes with idle capacity, single export offers are lowered by 1, 5 and 20 USD/kW below the price-setting level and along an 11-point grid down to manufacturing cost.

```bash
python scripts/undercut_screen.py outputs/new_equilibria/clean_stage2_factorial_<timestamp>
```

This writes `results.csv` and `summary.csv` to `<run>/undercut_screen/`.

## Other entry points

**Single EPEC run.** Edit `PLAYER_ORDER` and `RunConfig` in [model/run_gs.py](model/run_gs.py), then run

```bash
python -m model.run_gs
```

Output is written to `outputs/` as a timestamped Excel file. The Stage-1 script above sets the configuration used in the paper (e.g. terminal salvage value of 50% and the terminal 2045 capacity-state period).

**Centralized benchmark.**

```bash
python -m model.model_llp_planner --terminal-salvage-fraction 0.5
```

writes `outputs/llp_planner_results.xlsx`.

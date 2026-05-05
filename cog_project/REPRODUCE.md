# Reproducing Experimental Results

## Quick verification (no re-running needed)

All results are pre-computed in `results/metrics/`. Run from `cog_project/`:

```
python collect_results.py
```

Expected output:

```
Condition    PAWM   Correct  Total    Accuracy
--------------------------------------------------
Explicit     off    38       49       77.6%
Implicit     off    42       49       85.7%
Absent       off    36       49       73.5%
Explicit     v1     42       49       85.7%
Implicit     v1     41       49       83.7%
Absent       v1     45       49       91.8%
Explicit     v2     37       49       75.5%
Implicit     v2     41       49       83.7%
Absent       v2     36       49       75.5%  (effective no-op; see note below)
```

---

## Re-running from scratch

### Environment

```
cd model/
export OPENAI_API_KEY=<your key>
```

### PAWM off (baseline)

```bash
python ProbSolver.py --automated --dataset_name "BigToM_bbfb_explicit" \
    --back_inference --reduce_hypotheses --seed 42

python ProbSolver.py --automated --dataset_name "BigToM_bbfb_implicit" \
    --back_inference --reduce_hypotheses --seed 42

python ProbSolver.py --automated --dataset_name "BigToM_bbfb_absent" \
    --back_inference --reduce_hypotheses --seed 42
```

Produces result files matching `*_back1_reduce1_seed42_metrics.json`
(without `_pawm_` in the name).

### PAWM v2 (structural, 0 LLM calls — current `pawm.py`)

```bash
python ProbSolver.py --automated --dataset_name "BigToM_bbfb_explicit" \
    --back_inference --reduce_hypotheses --seed 42 --use_pawm

python ProbSolver.py --automated --dataset_name "BigToM_bbfb_implicit" \
    --back_inference --reduce_hypotheses --seed 42 --use_pawm

python ProbSolver.py --automated --dataset_name "BigToM_bbfb_absent" \
    --back_inference --reduce_hypotheses --seed 42 --use_pawm
```

The `--use_pawm` flag appends `_pawm_v2` to the episode name.
Produces result files matching `*_pawm_v2_back1_reduce1_seed42_metrics.json`.

### PAWM v1 (semantic, 1 LLM call — `pawm_old.py`)

PAWM v1 was implemented in `model/pawm_old.py` (archived).
The v1 results in `results/metrics/` were generated with an earlier
version of the codebase where:

1. `pawm_old.py` was the active `pawm.py`, and
2. `ProbSolver.py` appended only `_pawm` (not `_pawm_v2`) to the
   episode name.

The pre-computed v1 result files therefore have the pattern
`*_pawm_back1_reduce1_seed42_metrics.json` (no `_v2_`), which is
what `collect_results.py` matches for the v1 column.

**Re-running v1 from scratch with the current codebase is not directly
supported** without also reverting `ProbSolver.py` line 637
(`_pawm_v2` → `_pawm`). Since the pre-computed results are present and
verifiable via `collect_results.py`, re-running v1 is not required for
result verification. The archived implementation is in `model/pawm_old.py`
for inspection.

---

## Note on Absent-v2 result

Absent-v2 (75.5%) is effectively indistinguishable from Absent-off
(73.5%). Inspection of v2 logs confirms PAWM returned no-op on all 49
Absent vignettes: passive-voice rewrites leave no structural agent-
absence signal in the extracted Observation/Action variables, so Path A
(POMDP belief tracking) finds nothing to correct. The 1-vignette
difference (37 vs 36 correct) comes from API non-determinism when
AutoToM's information extraction re-ran under a new episode_name suffix,
not from any PAWM correction.

---

## Vignette corpus

The three stimulus corpora (Explicit / Implicit / Absent) are in:

```
benchmarks/full_data_formatted/BigToM_bbfb_explicit.csv
benchmarks/full_data_formatted/BigToM_bbfb_implicit.csv
benchmarks/full_data_formatted/BigToM_bbfb_absent.csv
```

The source vignettes and per-condition rewrites are in
`cog_project/vignettes_final.json` (50 entries × 3 conditions).

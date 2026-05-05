# Project Summary: Fork Signal Degradation and False-Belief Inference
## A Controlled Stimulus Study with AutoToM
**Course**: AS.050.651 Cognitive Principles of AI, JHU Spring 2026  
**Student**: Tengyang Deng  
**Status**: Experiments complete, presentation delivered, report in progress

---

## 1. Research Question

**When perspective-relevant signals in ToM vignettes are systematically altered, can LLM-based systems still recover the underlying perspective information — and at what level of linguistic abstraction?**

This decomposes into:
- **Manipulation Check**: Does accuracy vary across Explicit / Implicit / Absent conditions?
- **Q2**: Can a semantic-level detector (PAWM v1) recover perspective information even when all surface signals are removed?
- **Q3**: Does a structural-level detector (PAWM v2) fail when no structural signal remains?

### Theoretical motivation

Prior work (Ullman 2023; Shapira et al. 2024; Pi et al. / SCALPEL 2024) showed that stimulus perturbation degrades LLM ToM performance, but none could explain *why* — specifically, none distinguished between:
- **Detection failure**: the perspective-relevant signal is absent; no system can recover it
- **Reasoning failure**: the signal is present but the inference mechanism breaks down

PercepToM (Jung et al. 2024, EMNLP) is the closest prior work — it decomposes ToM into perception inference and belief inference — but annotates existing data rather than constructing a controlled degradation gradient.

Frank & Goodman (2026) argue LLMs are "stimulus computable" but acknowledge altered stimuli change behavior. This project provides the first controlled mechanistic test of *where* recoverability breaks down.

---

## 2. Experimental Tools

### 2.1 AutoToM

AutoToM (Zhang et al., NeurIPS 2025 Spotlight, arXiv:2502.15676) is a Bayesian inverse planning system for Theory-of-Mind inference. It achieves 86.92% on BigToM overall.

**Pipeline**:
1. **Story Parsing** — extracts agents, objects, goals, actions from story text (multiple LLM calls)
2. **Information Extraction** — builds `time_variables`: a list of timestep dicts, each containing `State`, `Observation`, `Action`, `Belief` variables with `possible_values` and `is_observed` flags
3. **BIP Reasoning** — Bayesian inverse planning: estimates likelihoods P(observation | state, belief) for each hypothesis, computes posterior over belief states
4. **Answer Output** — returns P(belief = A) vs P(belief = B)

**Critical limitation for bbfb**: AutoToM marks `State.is_observed = True` globally — no per-agent observability constraint. On the BigToM backward belief false-belief (bbfb) subtask, all 48 failures (out of 200 total) are attributable to information asymmetry: the model assigns equal probability to both belief hypotheses because it treats the State as visible to the focal agent.

**Codebase location**: `C:\Users\shado\Desktop\26spring\MSI\Project\AutoToM-main`  
**Key files**:
- `model/ProbSolver.py` — main pipeline, argparse, episode_name management
- `model/DataLoader.py` — dataset loading (CSV format)
- `model/pawm.py` — PAWM implementation (v1 or v2 depending on current state)
- `model/information_extraction.py` — builds time_variables from story text

**Caching**: AutoToM caches `time_variables` to `results/var/` by `episode_name`. This is critical — PAWM on/off conditions must use different episode_name suffixes to avoid cache pollution.

**Episode name suffixes**:
- PAWM off: `automated_BigToM_bbfb_explicit_0_back1_reduce1_seed42`
- PAWM v1 on: `automated_BigToM_bbfb_explicit_0_pawm_back1_reduce1_seed42`
- PAWM v2 on: `automated_BigToM_bbfb_explicit_0_pawm_v2_back1_reduce1_seed42`

### 2.2 BigToM Benchmark

Gandhi et al. (2023, NeurIPS). The benchmark evaluates LLM Theory-of-Mind across multiple subtasks. This project focuses exclusively on the **backward belief false-belief (bbfb)** subtask.

**Data file**: `benchmarks/full_data_formatted/BigToM_backward_belief_false_belief_stories.csv`  
**Format**: `[story, question, choices, answer]` — 200 rows, no header  
**Human performance**: reported in Gandhi et al. as upper bound

### 2.3 PAWM (Perspective-Aware World Model)

PAWM is a preprocessing module that intervenes between Information Extraction and BIP Reasoning. Two versions were implemented.

#### PAWM v1 (LLM-based semantic detection)

**Location**: `model/pawm.py` (earlier version)

**Mechanism**:
1. **Fork Detection** (1 LLM call): reads the full story text + extracted State variable, asks LLM whether the focal agent missed a state change. Uses `FORK_DETECTION_PROMPT`. Returns `fork_detected: bool` and `s_fork: str` (the state as the agent last observed it).
2. **S_fork correction**: if fork detected, replaces `State.possible_values` in `time_variables` with `s_fork` value.
3. **Perspective header**: prepends a header to the story text describing the focal agent's perspective.

**Key property**: v1 reads the *full story text* semantically. Even in Absent vignettes (passive voice, no lexical markers), the LLM infers from story logic that the agent probably didn't witness the change. This is why v1 succeeds on Absent.

**LLM calls**: 1 additional call per vignette (Fork Detection only). S_fork generation and story rewriting are pure code operations.

#### PAWM v2 (Structural POMDP detection, zero LLM)

**Location**: `model/pawm.py` (current version)

**Mechanism**: reads only the `Observation` and `Action` variables already extracted by AutoToM's Information Extraction. Applies deterministic POMDP last-observation belief update:
- `b_t = s_t` if agent is present (Observation is informative)
- `b_t = b_{t-1}` if agent is absent (Observation is uninformative / missing)

**Key property**: v2 never reads the story text. It only uses the already-extracted structured variables. In Absent vignettes, the passive-voice story gives no structural signal of absence — AutoToM extracts Observation as informative — so v2 returns no-op (no correction applied).

**LLM calls**: 0

**POMDP framing**:
```
b_t = s_t      if agent present at timestep t
b_t = b_{t-1}  if agent absent at timestep t
```

#### PAWM integration in ProbSolver.py

```python
# Line ~637 in model/ProbSolver.py
if self.use_pawm:
    self.episode_name = self.episode_name + "_pawm_v2"  # or "_pawm" for v1

# Information extraction uses self.episode_name for caching
(time_variables, ...) = self.information_extraction()

# PAWM correction applied after extraction
if self.use_pawm and self.inf_var_name == "Belief":
    import pawm
    result = pawm.apply_pawm(time_variables, self.story, self.inf_agent_name, self.llm, dataset_name=self.dataset_name)
```

**Critical bug fixed**: the `episode_name` modification must occur *before* `information_extraction()`, not after. Otherwise PAWM on reads cached time_variables from PAWM off run.

---

## 3. Vignette Construction

### 3.1 Dataset selection

From 200 BigToM bbfb vignettes, a keyword scan identified 64 containing explicit fork signal markers (`while`, `away`, `unknowingly`, `unbeknownst`, `without`). The first 50 were selected as the experimental corpus.

**Script**: `generate_vin.py` (root directory)

### 3.2 Three stimulus conditions

All three conditions use the **same 50 underlying vignettes** — content held constant, only surface form varies.

#### Explicit
Original BigToM vignette with natural lexical fork signal. Example:
> "...swaps the milk while Noor is attending to another task."

#### Implicit
GPT-4o rewrite: removes lexical markers but preserves temporal fork structure (agent departure → state change → agent return). Example:
> "Noor stepped away. A coworker swapped the milk. Noor returned."

**Prompt key constraint**: "Remove all explicit fork signal words but preserve the fork structure using temporal separation: the focal agent should leave the scene for a neutral reason, the state change should occur, and the agent should return."

#### Absent
GPT-4o rewrite: removes all agent absence information. State change described in passive voice only. No mention of agent's whereabouts. Example:
> "The oat milk in the pitcher was swapped with almond milk."

**Prompt key constraint**: "Remove all information about the focal agent's absence and all reference to who caused the state change. Describe the state change using passive voice as a bare fact."

### 3.3 Quality validation

Automated checker verified all 50 vignettes across both rewrite conditions:
- **Implicit**: no explicit signal words (`while`, `away`, etc.) + presence of temporal markers (`stepped away`, `returned`, `headed to`, etc.)
- **Absent**: no true absence markers (`while`, `away`, `attending`, `unknowingly`) + passive voice for state change

Multiple manual fix iterations were required. Key issues:
- GPT-4o sometimes retained "away" in natural event descriptions ("washed away") — these were judged acceptable (not agent absence markers)
- Some Implicit rewrites missing temporal separation markers — regenerated
- Some Absent rewrites retaining active voice with causal agent — regenerated

**Final files**:
- `vignettes_final.json` — 50 entries, each with `explicit`, `implicit`, `absent`, `question`, `choices`, `answer`, `original_index`

### 3.4 Dataset registration in AutoToM

Three new dataset entries added to `model/DataLoader.py` (in both `load_dataset()` and `load_full_dataset()` functions):
- `BigToM_bbfb_explicit` → `benchmarks/full_data_formatted/BigToM_bbfb_explicit.csv`
- `BigToM_bbfb_implicit` → `benchmarks/full_data_formatted/BigToM_bbfb_implicit.csv`
- `BigToM_bbfb_absent` → `benchmarks/full_data_formatted/BigToM_bbfb_absent.csv`

These entries also added to argparse choices in `model/ProbSolver.py`.

**CSV generation script**: `make_experiment_csvs.py` (root directory)

---

## 4. Experimental Design

**Design**: 3 (Fork Signal: Explicit / Implicit / Absent) × 3 (PAWM: off / v1 / v2)  
**N per condition**: 49 vignettes (1 vignette skipped by AutoToM across all conditions)  
**Total runs**: ~300 AutoToM evaluations  
**Benchmark**: BigToM bbfb subtask  
**LLM backend**: GPT-4o  
**AutoToM settings**: `--back_inference`, `--reduce_hypotheses`, `--seed 42`

---

## 5. Results

### 5.1 Full results table

| Condition | PAWM off | PAWM v1 on (semantic) | PAWM v2 on (structural) | v1 Δ |
|-----------|----------|-----------------------|-------------------------|-------|
| Explicit  | 38/49 = 77.6% | 42/49 = 85.7% | 37/49 = 75.5% | +8.1pp |
| Implicit  | 42/49 = 85.7% | 41/49 = 83.7% | 41/49 = 83.7% | −2.0pp |
| Absent    | 36/49 = 73.5% | 45/49 = 91.8% | 37/49 = 75.5% | +18.3pp |

**Sanity check**: Explicit PAWM off = 77.6% ≈ known BigToM bbfb baseline (76.0%) ✓

### 5.2 Key findings

**Finding 1: Semantic-level recoverability (v1)**  
PAWM v1 gives 91.8% on Absent — the highest of all 9 conditions. Perspective information survives at the semantic level even when all lexical and structural surface signals are removed. The LLM infers perspective gaps from story logic alone.

**Finding 2: Structural-level non-recoverability (v2)**  
PAWM v2 gives 75.5% on Absent ≈ 73.5% (off). When constrained to read only extracted variables (no story text, no LLM), v2 returns no-op on all 49 Absent vignettes. Structural signal is genuinely absent.

**Finding 3: Surface form affects baseline independently**  
Implicit PAWM off (85.7%) > Explicit PAWM off (77.6%). Temporal separation structure helps AutoToM's baseline pipeline without any perspective correction. This is a surface form effect — the model is sensitive to how fork information is phrased, not just to the underlying perspective logic.

**Finding 4: PAWM v1 slightly hurts on Implicit (−2.0pp)**  
Temporal separation is already sufficient for AutoToM baseline (85.7%). PAWM v1's intervention adds minor noise in this case.

### 5.3 Answer to RQ

> **Recoverability of perspective information is level-dependent.**  
> At the semantic level: YES (v1 recovers even from passive-voice bare facts).  
> At the structural level: NO (v2 fails completely when structural signal is absent).

---

## 6. File Structure

```
AutoToM-main/
├── model/
│   ├── ProbSolver.py          # Main pipeline (modified: episode_name, PAWM integration)
│   ├── DataLoader.py          # Dataset loading (modified: 3 new dataset entries)
│   ├── pawm.py                # PAWM implementation (v2 currently active)
│   └── information_extraction.py
├── benchmarks/
│   └── full_data_formatted/
│       ├── BigToM_backward_belief_false_belief_stories.csv   # Original 200 vignettes
│       ├── BigToM_bbfb_explicit.csv   # 50 Explicit vignettes
│       ├── BigToM_bbfb_implicit.csv   # 50 Implicit vignettes
│       └── BigToM_bbfb_absent.csv     # 50 Absent vignettes
├── results/
│   ├── metrics/               # Per-vignette accuracy JSON files
│   ├── var/                   # Cached time_variables CSV files
│   ├── probs/                 # Belief probability CSV files
│   └── node_results/          # Node-level results
├── vignettes_final.json       # 50 vignettes × 3 conditions
├── generate_vin.py            # Vignette generation script (GPT-4o)
├── make_experiment_csvs.py    # Convert JSON to AutoToM CSV format
└── collect_results.py         # Aggregate accuracy across all conditions
```

### collect_results.py patterns

```python
# PAWM off
pattern = f"results/metrics/automated_{dataset}_*_back1_reduce1_seed42_metrics.json"
files = [f for f in glob.glob(pattern) if "_pawm_" not in f]

# PAWM v1 on
pattern = f"results/metrics/automated_{dataset}_*_pawm_back1_reduce1_seed42_metrics.json"
files = [f for f in glob.glob(pattern) if "_pawm_v2_" not in f]

# PAWM v2 on
pattern = f"results/metrics/automated_{dataset}_*_pawm_v2_back1_reduce1_seed42_metrics.json"
files = glob.glob(pattern)
```

---

## 7. Key References

- Zhang, Z., Jin, C., Jia, M. Y., Zhang, S., & Shu, T. (2025). AutoToM: Scaling model-based mental inference via automated agent modeling. *NeurIPS 2025 Spotlight*. arXiv:2502.15676.
- Gandhi, K., Fränken, J.-P., Gerstenberg, T., & Goodman, N. D. (2023). Understanding social reasoning in language models with language models. *NeurIPS 36*, 13518–13529.
- Frank, M. C., & Goodman, N. D. (2026). Cognitive modeling using artificial intelligence. *Annual Review of Psychology*, 77, 543–566.
- Ullman, T. (2023). Large language models fail on trivial alterations to theory-of-mind tasks. arXiv:2302.08399.
- Shapira, N., Levy, M., et al. (2024). Clever Hans or neural theory of mind? Stress testing social reasoning in large language models. *EACL 2024*, 2257–2273.
- Pi, Z., Vadaparty, A., Bergen, B. K., & Jones, C. R. (2024). Dissecting the Ullman variations with a SCALPEL. arXiv:2406.14737.
- Jung, C., Kim, D., et al. (2024). Perceptions to beliefs: Exploring precursory inferences for theory of mind in large language models. *EMNLP 2024*, 19794–19809.
- Hu, J., Sosa, F., & Ullman, T. (2025). Re-evaluating theory of mind evaluation in large language models. *Philosophical Transactions of the Royal Society B*, 380, 20230499.

---

## 8. Conclusions

1. **Perspective information in ToM vignettes is recoverable at the semantic level even when all surface signals are removed** (v1: 91.8% on Absent). LLM-based detectors can infer perspective gaps from story logic alone.

2. **Perspective information is NOT recoverable at the structural level when no structural signal remains** (v2: 75.5% ≈ baseline on Absent). Deterministic, LLM-free recovery requires explicit structural signals.

3. **Surface form affects AutoToM's baseline pipeline independently of perspective correction**. Implicit (85.7%) > Explicit (77.6%) without any PAWM — temporal separation structure is more helpful to AutoToM than explicit lexical markers. This raises a benchmark validity concern: BigToM performance may partly reflect surface pattern sensitivity rather than genuine Theory-of-Mind reasoning.

4. **Structural signals are necessary for deterministic LLM-free perspective recovery**. Semantic recovery is powerful but costly (1 additional LLM call per episode). This trade-off is relevant for system design.

---

## 9. Report To-Do (for Claude Code)

The report should be written in ACL 2026 format (8 pages max). The following sections need to be written:

- **Abstract** (~150 words): RQ, method (3×3 factorial, 50 vignettes, BigToM bbfb), key results (v1 91.8% / v2 75.5% on Absent), conclusion (level-dependent recoverability)
- **Introduction**: motivation, gap in prior work (no mechanistic separation), contribution
- **Related Work**: stimulus perturbation (Ullman, Shapira, SCALPEL), PercepToM, AutoToM
- **Method**: vignette construction (3 conditions), PAWM v1 vs v2 design, experimental setup
- **Results**: full 3×3 table, finding 1 (semantic recovery), finding 2 (structural failure), finding 3 (surface form effect on baseline)
- **Discussion**: implications for stimulus computability (Frank & Goodman), benchmark validity, system design trade-offs
- **Conclusion**: level-dependent recoverability as the main takeaway

**Key numbers to include**:
- Explicit off: 77.6% (38/49)
- Implicit off: 85.7% (42/49)
- Absent off: 73.5% (36/49)
- Explicit v1: 85.7% (42/49), +8.1pp
- Implicit v1: 83.7% (41/49), −2.0pp
- Absent v1: 91.8% (45/49), +18.3pp ← key result
- Explicit v2: 75.5% (37/49), −2.1pp
- Implicit v2: 83.7% (41/49), −2.0pp
- Absent v2: 75.5% (37/49), +2.0pp ← confirms structural failure

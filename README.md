# AI-assisted MCDM thesis evaluation

This repository contains the experimental implementation used to evaluate a
stakeholder-oriented multi-criteria decision-making (MCDM) workflow. It combines
deterministic Analytic Hierarchy Process (AHP) weighting, TOPSIS ranking, controlled
sensitivity experiments, and optional AI-generated interpretation of the resulting
evidence.

The evaluation uses a synthetic municipal transportation scenario. It is designed
to make calculations and AI outputs reproducible and auditable; it does not use
real participant data.

The full evaluation design and mathematical conventions are documented in
[`evaluation.md`](evaluation.md).

## What the project does

The experiment pipeline:

1. Loads and validates versioned experiment definitions and their referenced data.
2. Builds participant pairwise-comparison matrices.
3. Aggregates judgments within stakeholder groups and across groups with normalized
   voting power.
4. Derives criterion weights with AHP and ranks alternatives with TOPSIS.
5. Calculates consistency, sensitivity, comparison, and provenance records.
6. Optionally runs three AI stages: data comprehension, explanatory reporting, and
   policy decision advisory.
7. Saves structured artifacts that can be inspected in the Streamlit dashboard.

The deterministic implementation is independent of the application being evaluated.
Its results provide a comparison reference, but do not by themselves establish the
correctness of an external application.

## Repository contents

| Path | Purpose |
|---|---|
| `main.py` | Command-line entry point for validation and execution |
| `app.py` | Streamlit entry point for reviewing saved results |
| `src/mcdm/` | AHP, TOPSIS, consistency, and sensitivity calculations |
| `src/experiments/` | Experiment loading, preparation, execution, and artifact storage |
| `src/ai/` | AI configuration, prompts, validation, orchestration, and audit records |
| `dashboard/` | Read-only result viewer and run comparison pages |
| `experiments/` | Main experiment definitions (45 prepared runs across S00–S13) |
| `experiments-ai/` | Scenario-context ablation definitions (AI00–AI05) |
| `criteria/`, `alternative/`, `datasets/` | Versioned experiment resources |
| `results/` | Saved experiment batches available to the dashboard |
| `evaluation.md` | Thesis evaluation plan and methodology |

## Requirements

- Python 3.12 or later
- Internet access and provider credentials only when running the optional AI stages

Create an isolated environment and install the project dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate the environment with:

```powershell
.venv\Scripts\Activate.ps1
```

Run all commands below from the repository root.

## Validate the experiment definitions

Validation loads the experiment files, resolves their resources, expands repetitions
and variations, and checks dependencies without running calculations or making AI
requests:

```bash
python main.py validate --experiments experiments
python main.py validate --experiments experiments-ai
```

## Run the numerical experiments

Run the main experiment set without AI calls:

```bash
python main.py run --experiments experiments --output results
```

Use `--scenario` to run one scenario or variation together with any required
dependencies:

```bash
python main.py run --experiments experiments --scenario S07 --output results
python main.py run --experiments experiments --scenario S08/add_dominated --output results
```

Scenario selectors accept either padded or unpadded numbers where applicable (for
example, `S08` and `S8`). Each invocation creates a new batch directory; existing
batches are not overwritten.

## Run the optional AI stages

Copy the environment template and add the configuration for the selected provider:

```bash
cp .env.example .env
```

At minimum, set `AI_PROVIDER`, `AI_MODEL`, and the matching provider key in `.env`.
Supported providers are `openrouter`, `openai`, and `ollama`. The `.env` file is
ignored by Git and must not be committed.

Run an AI experiment with:

```bash
python main.py run \
  --ai \
  --experiments experiments-ai \
  --scenario AI00 \
  --output results
```

The `--ai` option makes external model requests and may incur provider charges. The
CLI performs a short model-access check before creating a batch. AI responses must
pass the project's structured-output and evidence-reference validation before they
are accepted.

## Review saved results

Start the local Streamlit dashboard:

```bash
streamlit run app.py -- --results results
```

The dashboard is read-only and does not execute experiments. It provides four views:

- **Runs** — batch status, experiment metadata, and available artifacts.
- **MCDM results** — participant, group, and session calculations; rankings;
  diagnostics; assertions; and provenance.
- **AI interpretation** — comprehension, reporting, and advisory artifacts with
  links to cited evidence.
- **Compare runs** — aligned numerical and AI comparisons between two saved runs.

The viewer can be used without provider credentials. Keep it local when reviewing
artifacts that may contain sensitive source material.

## Experiment sets

The main definitions in `experiments/` cover neutral and extreme preferences,
minority stakeholder behavior, competing priorities, voting-power and participation
changes, removal of alternatives or criteria, weight perturbations, dominated
alternatives, inconsistent judgments, and selected AI interpretation interventions.

The definitions in `experiments-ai/` hold the numerical setup constant while varying
the amount of authored scenario context supplied to the AI pipeline. This supports
controlled comparison of how context affects generated interpretation.

Experiment files use schema version 3.0. Resource paths inside an experiment file
are resolved relative to that file, making each definition portable within the
repository.

## Saved artifacts and reproducibility

Every run stores the requested and resolved inputs, intermediate matrices, derived
weights, rankings, diagnostics, comparisons, assertions, and provenance. AI-enabled
runs additionally retain validated stage artifacts and request/response audit records
according to the configured save policy. A batch-level `manifest.json` records the
planned runs and their final statuses.

The experiment definitions use explicit seeds, versioned inputs, pinned Python
dependencies, and immutable batch directories. Generated numerical values retain
full precision in the saved JSON artifacts; display formatting in the dashboard does
not alter the stored results.

## Additional documentation

- [`evaluation.md`](evaluation.md) — evaluation design, scenario definitions, and
  mathematical methodology.
- [`DCL_IMPLEMENTATION.md`](DCL_IMPLEMENTATION.md) — implementation notes for the
  Data Comprehension Layer.
- [`docs/`](docs/) — experiment-loading, execution, prompt, and integration notes.

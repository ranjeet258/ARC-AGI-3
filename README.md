# ARC-AGI-3 · Interactive Reasoning Agent

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Kaggle](https://img.shields.io/badge/Runtime-Kaggle%20RTX%20PRO%206000-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3)
[![License](https://img.shields.io/badge/License-Apache%202.0-green)](LICENSE)
[![Validation](https://github.com/ranjeet258/ARC-AGI-3/actions/workflows/validate.yml/badge.svg)](https://github.com/ranjeet258/ARC-AGI-3/actions/workflows/validate.yml)

An ARC Prize 2026 notebook archive and evaluation toolkit for agents that discover game rules through observation, Python tools, and interaction. The project records a **best public leaderboard score of 33.46**, alongside execution repairs and a matched development comparison.

The best-scoring notebook is a reproduction of **Daniel Franzen's Milestone 2 solution**, built on **Jeroen Cottaar and Tufa Labs' Duck harness**. This repository preserves that attribution and separates the upstream solver from the runtime and evaluation work added here.

**[Open the best-scoring notebook](notebooks/arc3-best-public-33.46.ipynb)** · **[Explore the repair experiment](notebooks/arc3-v26-execution-repair.ipynb)** · **[Inspect recorded results](results/official-submissions.json)**

## Competition leaders

The public leaderboard and final private standings had different leaders. ARC-AGI-3 scores reward level completion and action efficiency relative to humans. [Kaggle leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard) · [Official results](https://arcprize.org/blog/arc-prize-2026-results-analysis)

| Team | Leaderboard result | Released notebook |
| :--- | :--- | :--- |
| Tufa Labs | **72.56 private, 1st overall** | [Tufa Labs ARC3 final solution](https://www.kaggle.com/code/jeroencottaar/tufa-labs-arc3-final-solution) |
| Yi-Chia Chen @ Fields Model | **75.56 public, 1st at deadline**. 71.16 private, 2nd overall | [arc-code-hs110-click, version 362591255](https://www.kaggle.com/code/threerabbits/arc-code-hs110-click?scriptVersionId=362591255) |

- **Tufa Labs** packages its solver and runtime in the notebook and uses a separate vLLM fork. The agent can write an emulator from observed game behavior and test a plan before spending moves in the real game. [Solution write-up](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/general-approaches-now-beat-domain-specific-tricks) · [Released source](https://github.com/Tufalabs/arc-prize-2026)
- **Fields Model** stages a coding agent and serves Qwen3.8-Flash-Next through SGLang on a single RTX PRO 6000. Its paper distinguishes the 75.56 run from a separate configuration with a moving-camera toolkit, game cards, and a late switch to RL weights. [Technical report](https://arxiv.org/abs/2612.07885)

## Project results and progress

Selected runs in chronological order, verified through the Kaggle submissions API on **10 December 2026**. The private column shows individual submission scores. The team’s official placement depends on its selected entries. [Submission records](results/official-submissions.json)

| Entry | Public | Private | Submission |
| :--- | ---: | ---: | :--- |
| Franzen Milestone 2 reproduction | 33.46 | 34.52 | [57183771](https://www.kaggle.com/code/dfranzen/arc-agi-3-milestone-2-solution?scriptVersionId=354090904) |
| v19 solved-level memory | 32.50 | 29.89 | [57489227](https://www.kaggle.com/code/ranjeet258/arc3-v19?scriptVersionId=360833755) |
| Franzen reproduction rerun | 23.81 | 34.98 | [57631097](https://www.kaggle.com/code/dfranzen/arc-agi-3-milestone-2-solution?scriptVersionId=354090904) |
| v24 loading and startup changes | 26.33 | 31.02 | [57741593](https://www.kaggle.com/code/ranjeet258/arc3-v24-public-best?scriptVersionId=363209056) |
| v24 rerun | 31.62 | 30.03 | [57853593](https://www.kaggle.com/code/ranjeet258/arc3-v24-public-best?scriptVersionId=363209056) |
| v24 final-day rerun | 23.27 | 33.11 | [57887010](https://www.kaggle.com/code/ranjeet258/arc3-v24-public-best?scriptVersionId=363209056) |
| v26 namespace and clock repair | 22.90 | 30.03 | [57920405](https://www.kaggle.com/code/ranjeet258/arc3-v26-repair?scriptVersionId=364687841) |

The **33.46** entry used [upstream immutable version 354090904](https://www.kaggle.com/code/dfranzen/arc-agi-3-milestone-2-solution?scriptVersionId=354090904). Its downloaded notebook exactly matched the saved local source before publication cleanup. All code cells remain unchanged; [the manifest](results/artifact-manifest.json) records source, published-file, and individual code-cell hashes.

### Matched public development comparison

The v26 repair was compared with its frozen control across **25 public game families**, with **1,500 seconds per admitted game**, **10 concurrent sessions**, and one draw per arm. Server readiness preceded game timing.

| Metric | Control | Execution repair |
| :--- | ---: | ---: |
| Mean recorded development score | 24.85 | **28.15** |
| Completed levels | 72 | **76** |

The paired mean difference was **+3.30**; 11 families improved, 3 worsened, and 11 tied. The descriptive family-bootstrap 95% interval was **[-2.57, +9.12]**. This resamples families, not repeated stochastic runs. It does not establish a reliable hidden-game gain. The completed public result of **22.90** demonstrates why a local improvement cannot be treated as a leaderboard prediction. See [per-family evidence](results/paired-validation.json).

## Architecture

The featured notebook uses a single feedback loop per game. TAAF schedules those loops across games and passes the observations and available actions into the agent's Python tool environment. The agent uses grids, action history and animation data to form and test hypotheses about the rules. SGLang serves the quantized target and draft models across concurrent sessions.

```mermaid
flowchart LR
    G[ARC game] -->|Grid observation| A[Tool-using agent]
    A <-->|Reasoning and code generation| M[Qwen3.8-Flash-Next]
    A --> P[Python tool sandbox]
    P -->|Actions| G
    G -->|State and progress| A
    S[SGLang serving with MTP draft model] --> M
```

The agent observes the board, forms hypotheses about mechanics, and uses Python tools to inspect state or execute actions. Subsequent observations provide feedback for planning and revising those hypotheses. The inherited harness coordinates games and runtime budgets; an offline wheelhouse and model inputs support Kaggle execution with internet disabled.

The serving stack uses **Intel AutoRound W4A16 Qwen3.8-Flash-Next**, an **Albucino MTP draft checkpoint**, and **Pennyroyal/SGLang** on an **RTX PRO 6000**. Model weights and source bundles are attached through Kaggle rather than stored in Git.

## Engineering work in this project

- **Input and startup handling:** the later experimental line resolves Kaggle input locations, waits for inference readiness, and starts offline game budgets after admission.
- **Sandbox compatibility:** v26 allows `globals()` within the model's existing sandbox namespace. It does not expose the notebook's host namespace or replay previously executed actions.
- **Fresh budget information:** v26 appends the remaining runtime after scheduling and before request snapshots, preserving the preceding message history.
- **Comparable evaluation:** the included comparator reads recorded final scores, checks family coverage, flags timing and readiness problems, and reports paired differences. A short smoke run cannot pass as the full validation protocol.

These changes belong to the **experimental repair notebook**. The featured best-score reproduction retains its original code. The readable [execution patch](tools/final_execution_patch.py) documents the repair's implementation; the notebook already includes its installer.

## Challenges and lessons

| Challenge | What worked | What the evidence showed |
| :--- | :--- | :--- |
| Loading offline inputs and sharing GPU time | Resolve mounted paths, wait for server readiness, and start each development session’s timer after admission | Both v26 arms played all 25 families. Earlier short runs could leave games without a turn. |
| Execution failures after actions | Enable sandbox-scoped Python introspection and refresh the clock before each model request | v26 repaired two tool/runtime defects and finished four more levels in the paired development run. Its competition scores were 22.90 public and 30.03 private. |
| Sampling variance | Retain exact notebook versions and compare repeated runs | The same Franzen source scored 33.46 and 23.81 on public, while the corresponding private scores were 34.52 and 34.98. |
| Optional planning tools | Instrument tool use before using scores to judge the planner | The optional search helper saw zero executions across 615 recorded Python calls in the earlier experiment, leaving planning quality unmeasured. |
| Repeated actions | Audit exact state/action matches against recorded runs | Only one eligible repeat of a known no-op appeared across 2,787 logged actions under the existing level gate. The final v26 candidate left this guard disabled. |
| Animation tool contract | Handle unavailable timelines and standard dictionary methods consistently | An audit found 14 failures across 1,505 tool results. The separate v27 repair passed 10 local contract tests. This README records no competition score for v27. |

The development runs had little room to improve action efficiency at their existing level counts. Progress into further levels mattered more. The winner's emulator suggests a concrete experiment for this project: automatically record observed transitions, test candidate mechanics against held-out transitions from the same game, then execute short plans and check the next observation. An evaluation should record actual planner use, prediction errors and completed levels across repeated equal-budget runs.

## Run on Kaggle

1. Open [the featured notebook](notebooks/arc3-best-public-33.46.ipynb) and download the raw `.ipynb`, then import it into a Kaggle notebook.
2. Select **Python** and an **RTX PRO 6000** GPU. Keep **internet disabled**.
3. Attach the competition, both source datasets, and both model version-1 inputs listed below. Accept any required competition or model access terms in your account.
4. Run **Save & Run All**. Ordinary notebook execution uses offline development environments; a historical competition rerun uses the Kaggle competition API.

| Input | Kaggle reference |
| :--- | :--- |
| Competition | `arc-prize-2026-arc-agi-3` |
| Offline serving wheelhouse | `dfranzen/pennyroyal-v253` |
| Harness source bundle | `dfranzen/taaf-kaggle-source-bundle-copy` |
| Target model | `dfranzen/intel-qwen3.8-flash-next-w4a16-autoround/Transformers/default/1` |
| Draft model | `dfranzen/albucino-qwen3-8-flash-next-drafter/Transformers/default/1` |

The [Kaggle metadata template](kaggle/best-public/kernel-metadata.json) records the original container digest, accelerator, and dependencies. For CLI upload, set its `id` to your own Kaggle username and slug, authenticate locally, and run from the repository root:

```bash
kaggle kernels push -p kaggle/best-public
```

The template creates a private notebook. Competition gateway access and historical inputs depend on Kaggle availability; this archive does not recreate a closed competition's live evaluation. The featured upstream notebook uses its original offline settings; the 25-family, 1,500-second comparison above belongs specifically to v26.

## Inspect and validate locally

Local checks require no GPU, model weights, or Kaggle credentials:

```bash
git clone https://github.com/ranjeet258/ARC-AGI-3.git
cd ARC-AGI-3
python -m pip install -r requirements-dev.txt
python tools/verify_release.py
python -m unittest discover -s tests -v
```

The verifier checks notebook schema, clean outputs, code-cell hashes, and transformed Python syntax. These checks do not run model inference. To compare your own downloaded benchmark output directories:

```bash
python tools/evaluate_final_pair.py control_outputs repair_outputs --output paired-comparison.json
```

This command compares existing outputs; it does not launch Kaggle runs. Full inference is intended for the recorded Kaggle GPU environment.

## Repository layout

```text
notebooks/     Best-score reproduction and v26 execution-repair experiment
kaggle/        Kaggle upload metadata template
results/       Recorded scores, paired family results, and artifact hashes
tools/         Evaluation comparator, readable repair, and release verifier
tests/         Comparator regression tests
.github/       CPU-only validation workflow
```

## Attribution and license

Maintained by [Ranjeet Gupta](https://github.com/ranjeet258). The recorded team submissions include work by the Kaggle team shown in the results file; the best reproduction was submitted by `nilshenrik`.

- **Daniel Franzen:** [Milestone 2 solver and notebook](https://github.com/da-fr/arc-agi-3-solution).
- **Jeroen Cottaar / Tufa Labs:** [Duck harness and TAAF](https://github.com/Tufalabs/duck-harness).
- **Qwen, Intel, and Albucino:** model, AutoRound quantization, and MTP checkpoint.
- **John Pezzulli**, **Mamy Ratsimbazafy**, and **Gabriel Olympie:** serving forks and patches credited in the upstream notebook.

Code is distributed under [Apache 2.0](LICENSE); see [NOTICE](NOTICE) for provenance. Original notebook credits are retained. Externally attached code, model weights, and datasets retain their own licenses and access conditions.

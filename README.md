# PhoenixML — Autonomous Continual Learning Framework

**A self-healing machine learning prototype that detects concept drift, adapts deployed neural networks, and reuses previously learned models when concepts recur.**

PhoenixML investigates a practical ML engineering problem: how can a model maintain predictive reliability when the relationship between its inputs and targets changes after deployment?

The project combines statistical monitoring, continual learning, champion–challenger validation, a versioned model archive, and an interactive Voilà dashboard. Rather than retraining on a fixed schedule, PhoenixML monitors prediction errors and chooses whether to retrain or restore an archived model based on newly observed labeled data.

> **Detect. Adapt. Remember. Recover.**

## Key results

| Result | Measured outcome |
|---|---:|
| Abrupt drift: fewer prediction errors than a frozen baseline | **63.84%** |
| Recurring drift: accuracy improvement from archived model reuse | **78.60% → 84.84%** |
| Recurring drift: fewer errors than the original retraining policy | **29.18%** |
| Recurring drift: reduction in challenger training events | **80% (5 → 1)** |
| Successful archive redeployment: post-alarm decision delay | **320 → 100 observations** |

Results are from controlled synthetic experiments with a fixed random seed and 4,500 evaluated streaming observations per run. They are not claims about performance on real-world production data.

## Problem and approach

Conventional supervised learning often assumes that the relationship learned during training remains useful at prediction time. Under **concept drift**, that relationship changes:

```math
P_{\mathrm{train}}(Y\mid X) \neq P_{\mathrm{stream}}(Y\mid X)
```

PhoenixML creates a controllable, nonstationary classification environment in which the distribution of the input features stays fixed while the decision boundary changes over time. The simulator supports abrupt, gradual, incremental, and recurring drift.

The deployed model predicts each incoming observation before its label becomes available to the learning mechanism. Prediction errors then feed a monitoring system, which can trigger adaptation without access to the simulator's true drift onset or concept identity.

## System architecture

```mermaid
flowchart TD
    A["Synthetic labeled data stream"] --> B["Deployed PyTorch MLP"]
    B --> C["Prequential evaluation and error monitoring"]
    C --> D{"Drift alarm?"}
    D -->|No| B
    D -->|Yes| E{"Eligible archived models?"}
    E -->|Yes| F["Screen archive on fresh labeled observations"]
    F --> G{"Selected model passes separate validation?"}
    G -->|Yes| H["Redeploy archived weights"]
    G -->|No| I["Collect training data and fit challenger"]
    E -->|No| I
    I --> J{"Challenger beats current model on fresh validation?"}
    J -->|No| B
    J -->|Yes| K["Promote new model version"]
    H --> L["Post-deployment safety guard"]
    K --> L
    L -->|Pass| M["Retain model and archive eligible version"]
    L -->|Fail| N["Rollback to previous version"]
    M --> B
    N --> B
```

### Core components

| Component | Implementation |
|---|---|
| Streaming environment | NumPy-generated observations, configurable label noise, boundary rotation, and drift patterns |
| Baseline models | Static logistic regression, random forest, scheduled retraining, and online SGD |
| Drift monitoring | ADWIN, Page–Hinkley, CUSUM, KS tests, and kernel MMD; integrated alarm voting and a rolling-error health rule |
| Neural network | PyTorch multilayer perceptron with 2 input features, hidden layers of 32 and 16 units, and a binary logit output |
| Continual learning | Naive fine-tuning, reservoir-sampled experience replay, and diagonal empirical Fisher EWC |
| Autonomous adaptation | Candidate training, independent validation, model promotion, and a post-deployment rollback guard |
| Model archive | In-memory registry of previously deployed weights and corresponding EWC anchors; selection and validation before redeployment |
| Dashboard | Jupyter, ipywidgets, Matplotlib, and Voilà; interactive drift injection, monitoring, playback, and export |

The integrated system uses prediction-error monitoring and a rolling-error safety rule. The measured alarm events in the reported experiments came from that safety rule, not agreement between the ADWIN, Page–Hinkley, and CUSUM detectors. KS and MMD are explored separately for input-distribution drift.

## Continual learning and model reuse

Three adaptation methods share the same initial architecture and are evaluated under matching simulated environments:

- **Naive fine-tuning:** update a copy of the current model using recent labeled observations.
- **Experience replay:** train on recent observations together with historical samples from a bounded reservoir buffer.
- **Elastic Weight Consolidation (EWC):** penalize changes to parameters with high empirical Fisher importance relative to an earlier model anchor.

The implemented EWC penalty is

```math
L_{\mathrm{EWC}}(\theta)
= L_{\mathrm{new}}(\theta)
+ \frac{\lambda}{2}\sum_i \widehat F_i(\theta_i-\theta_i^*)^2.
```

The archive extension addresses a limitation discovered during recurring-drift testing: retraining from scratch or fine-tuning after every concept transition consumes a substantial portion of each regime.

| Stage | Retrain-only policy | Successful archive reuse |
|---|---:|---:|
| Training / selection | 160 new training observations | 40 screening observations |
| Independent validation | 160 observations | 60 observations |
| Post-alarm decision latency | 320 observations | 100 observations |
| Post-deployment guard | 120 observations | 120 observations |

An archived candidate must first pass screening and then beat the current champion on a disjoint validation window by the configured minimum gain. If no archived model qualifies, the system falls back to fresh challenger training. A successfully redeployed model retains its original version ID; the previous model remains available for rollback during the guard window.

## Experimental results

### Experimental protocol

- 5,000 total synthetic observations; first 500 used for initial training, remaining 4,500 evaluated sequentially.
- Seed: 42; independent label noise: 2%.
- Drift onset: observation 1,500; severity: 50% (90° rotation).
- Recurring drift alternates between the original and new concepts every 800 observations.
- Minimum challenger improvement: 3 percentage points of validation accuracy.
- Replay buffer capacity: 500; 40 replay samples combined with 160 new samples per retraining event.
- EWC regularization strength: 10 for the dashboard comparison.

For clarity, accuracy on a full stream is the percentage of correct prequential predictions. Final accuracy refers to the last 100 evaluated observations. Error reduction is relative to the stated comparison baseline.

### 1. Abrupt drift: adaptation strategies

| Metric | Frozen baseline | Naive fine-tuning | Experience replay | EWC |
|---|---:|---:|---:|---:|
| Overall accuracy | 61.96% | 82.56% | **86.24%** | 83.42% |
| Post-drift accuracy | 51.83% | 78.31% | **83.06%** | 79.43% |
| Final 100 accuracy | 53% | 84% | **89%** | 85% |
| Total prediction errors | 1,712 | 785 | **619** | 746 |
| Error reduction vs. frozen | — | 54.15% | **63.84%** | 56.43% |

In this run, drift was detected 29 observations after injection. Experience replay's challenger achieved **86.88%** accuracy on 160 fresh validation observations, compared with **53.13%** for the incumbent.

A separate no-drift control run finished with 99% accuracy over the last 100 observations, no drift alarms, and no model promotions.

### 2. Recurring drift: archived model reuse

The original adaptation policy was less effective when old concepts returned: it repeatedly spent observations collecting training data and validating challengers. Reusing archived models reduced that delay.

| Metric | Frozen baseline | Original experience replay | Archived model reuse |
|---|---:|---:|---:|
| Overall accuracy | 77.64% | 78.60% | **84.84%** |
| Post-drift accuracy | 72.00% | 73.23% | **81.26%** |
| Final 100 accuracy | 53% | 53% | **89%** |
| Cumulative prediction errors | 1,006 | 963 | **682** |
| Error reduction vs. frozen | — | 4.27% | **32.21%** |
| Challenger training events | 0 | 5 | **1** |
| Archived redeployments | 0 | 0 | **4** |

In the archived-model run, all five drift transitions were detected, one new model was trained, and four archived redeployments passed validation and the post-deployment guard. The original run made four new deployments, with a fifth trained challenger still undergoing validation when the stream ended.

```mermaid
flowchart LR
    A["v0: original concept"] -->|"First shift: train"| B["v1: new concept"]
    B -->|"Return to original: reuse"| C["v0"]
    C -->|"New concept returns: reuse"| D["v1"]
    D -->|"Original returns: reuse"| E["v0"]
    E -->|"New concept returns: reuse"| F["v1"]
```

The archive policy reduced errors by **29.18% relative to retrain-only experience replay** (963 → 682) and reduced successful reuse decision latency from 320 to 100 post-alarm observations (68.75% fewer). The latter is measured in observations, not wall-clock system latency.

## Interactive dashboard

The dashboard provides:

- Adjustable drift type, severity, onset, duration, label noise, and seed.
- Selection of continual learning algorithm and archive-reuse policy.
- Play, pause, step, reset, and manual drift injection.
- Actual rolling accuracy against a frozen baseline.
- Active model version history, drift alarms, new deployments, archive reuses, and rollbacks.
- Export of prediction history, model events, environment records, configuration, summary metrics, and active model weights.

<!-- Optional: add a screenshot or GIF of the running Notebook 7 dashboard here.
Example: ![PhoenixML dashboard](assets/dashboard.png)
Only add this link after committing the actual screenshot to assets/dashboard.png. -->

## Getting started

### Prerequisites

- Python in a Jupyter-compatible environment.
- The seven project notebooks in the repository root.
- Install dependencies in the same environment used to run Jupyter.

```bash
python -m pip install numpy pandas scipy scikit-learn matplotlib torch river joblib jupyterlab ipywidgets voila
```

Open JupyterLab from the project directory:

```bash
jupyter lab
```

Run the notebooks in order to generate the synthetic datasets and reusable modules. Notebook 3 exports the detection engine, Notebook 4 exports the continual learning components, Notebook 5 exports the adaptation engine, and Notebook 7 exports the archive extension.

### Launch the standalone dashboard

From the project root:

```bash
python -m voila 07_archived_model_reuse.ipynb
```

Open the local URL printed by Voilà (normally `http://localhost:8866`).

The original dashboard, without archive reuse, remains available:

```bash
python -m voila 06_interactive_dashboard.ipynb
```

Stop the server with Ctrl+C. A publicly hosted instance would also require a Python runtime and the project dependencies; the notebook is not a static HTML page.

### Reproduce the archived-model experiment

1. Open the Notebook 7 dashboard.
2. Select recurring drift, severity 50%, duration 800, onset 1,500, seed 42, and label noise 0.02.
3. Choose experience replay, replay buffer 500, and minimum gain 0.03.
4. Enable archived reuse, with screening 40 and validation 60.
5. Initialize and run the entire stream. Export the results.
6. Reset, disable archive reuse, and rerun with all other settings unchanged.

Notebook 7 also includes an optional automated A/B benchmark cell. Set `RUN_BENCHMARK = True` in Jupyter to compare and export both policies without manual playback.

## Repository structure

```text
PhoenixML/
├── 01_data_generation.ipynb
├── 02_baseline_models.ipynb
├── 03_drift_detection.ipynb
├── 04_continual_learning.ipynb
├── 05_autonomous_adaptation.ipynb
├── 06_interactive_dashboard.ipynb
├── 07_archived_model_reuse.ipynb
├── src/
│   ├── __init__.py
│   ├── drift.py
│   ├── continual.py
│   ├── adaptation.py
│   └── archive_adaptation.py
├── data/                    # Generated synthetic streams
├── models/                  # Generated PyTorch and baseline weights
├── results/                 # Predictions and event logs
│   ├── dashboard_runs/
│   └── archive_runs/
└── README.md
```

Generated folders and modules are created by the notebooks. Commit the source notebooks and reusable modules; select representative results for the repository rather than committing every generated model or run.

## Limitations and next steps

- The reported experiments use a synthetic binary classification stream and one fixed random seed; validation across additional seeds and real streaming datasets is needed.
- Experience replay uses more training samples per adaptation than naive fine-tuning or EWC, so their compute budgets are not identical.
- The drift monitoring thresholds, archive selection windows, and acceptance margins are configurable heuristics, not universally calibrated guarantees.
- The shorter archive screening and validation windows trade latency against statistical confidence. Failed archive checks can add delay before conventional retraining.
- Labels are assumed to arrive immediately, and adaptation runs synchronously in the local Python kernel.
- The archive is in memory during a run. Exported model weights do not preserve the complete archive, optimizer, and detector state for exact resumption.
- Rollback logic is implemented, but the reported successful experiments did not exercise a rollback.
- Next steps include multi-seed benchmarking, delayed-label experiments, persistent model storage, end-to-end latency profiling, an explicit rollback test, and a hosted containerized demo.

## Technologies

**Python · PyTorch · scikit-learn · River · NumPy · pandas · SciPy · Matplotlib · Jupyter · ipywidgets · Voilà**

## Author

Anish Mandava

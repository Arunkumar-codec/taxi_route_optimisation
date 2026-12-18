# Intelligent Taxi Fleet Management and Optimisation Using Reinforcement Learning

An academic simulation prototype that dispatches and repositions a 10-taxi
fleet on a 10 × 10 city grid, compares Reinforcement Learning agents with
two baselines, and exposes the whole workflow through a five-section
Streamlit application.

The project is simulation-based. It does not use real taxi data, and its
results are research measurements rather than production claims.

## What is implemented

| Area | Implementation |
|---|---|
| City and routing | 100-intersection grid, 180 roads, 16 zones, Dijkstra and A* |
| Simulation | 10 taxis, Poisson passenger arrivals, assignment, pickup, journeys, cancellations |
| Traffic | Low/medium/high road conditions, traffic-aware routing and travel times |
| RL environment | 35-feature state, 18 actions, action masking, event-based reward |
| Q-Learning | Tabular agent with epsilon-greedy selection, masking, JSON persistence |
| DQN | PyTorch 35-64-64-18 network, replay buffer, target network, checkpoints |
| Training | Full-episode Q-Learning and DQN trainers with per-episode metrics |
| Application | Streamlit interface with Overview, Training, Live Simulation, Inference and Evaluation |
| Evaluation | Random, Nearest Taxi, Q-Learning and DQN compared on identical scenes, with CSV export |

All state, action, reward, routing and traffic definitions are unchanged
from the phases in which they were approved.

## Project structure

```text
taxi_route_optimisation/
├── app.py                     Streamlit entry point (five sections)
├── config.py                  Central simulation, RL and training parameters
├── routing/                   City graph, zones, Dijkstra and A*
├── simulation/                Taxis, requests, fleet simulator, traffic
├── environment/               TaxiFleetEnv, 18 actions, masking, reward
├── agents/                    Q-Learning agent and DQN agent/network
├── training/                  Q-Learning and DQN training/inference loops
├── application/               UI-independent evaluation and SVG rendering
├── evaluation/                Phase 8 offline comparison runner
├── models/
│   ├── q_learning/            Original and refined Q-Learning checkpoints
│   └── dqn/                   Original and refined DQN checkpoints
├── results/phase8_evaluation/ Aggregate/per-episode CSV, metadata, report
├── tests/                     238 automated tests
├── requirements.txt
├── IMPLEMENTATION_STATUS.md   Phase-by-phase status and measured results
├── PROJECT_OVERVIEW.md
├── PHASE_DEVELOPMENT_GUIDE.md
├── ROADMAP.md
└── DEVELOPMENT_RULES.md
```

## Requirements

- Linux or WSL2 (the verified environment is WSL2 Debian with Python 3.12.16).
- Python 3.10+ with `venv`; the project was tested with Python 3.12.
- Packages in `requirements.txt`:
  - `networkx>=3.0`, `numpy>=1.24`, `pytest>=8.0`
  - `torch>=2.0` (CPU is sufficient; no GPU is used)
  - `streamlit>=1.30` (installs pandas and Altair automatically)
- No external services, databases or network access are needed at runtime.

PyTorch may not load under the Windows Python interpreter on machines with
Smart App Control because of unsigned DLL blocking. Run the project in
WSL2/Linux, as the verified environment does. The non-PyTorch test suite can
still run on Windows, but the DQN tests skip themselves if `torch` cannot
be imported.

## Installation

```bash
cd /path/to/taxi_route_optimisation

python3 -m venv ~/.venvs/taxi
source ~/.venvs/taxi/bin/activate

# Only needed if the virtual environment has no pip.
python -m ensurepip --upgrade

python -m pip install -r requirements.txt
```

For a CPU-only PyTorch wheel, install it explicitly first:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

The commands below use the verified interpreter path
`~/.venvs/taxi/bin/python`; any equivalent virtual environment works.

## Run the Streamlit application

```bash
source ~/.venvs/taxi/bin/activate
streamlit run app.py
```

Streamlit prints a local URL (default `http://localhost:8501`). In a
headless environment, the same command works; add
`--server.headless true` to suppress browser launching.

The application contains exactly five sections:

1. **Overview Dashboard** — real simulation metrics, fleet status, traffic
   and configuration.
2. **RL Training** — train Q-Learning or DQN with configurable parameters;
   shows actual episode rewards, moving average, trips, cancellations,
   utilisation, epsilon and DQN loss. In-app runs are ephemeral and never
   overwrite saved checkpoints.
3. **Live Fleet Simulation** — actual 10 × 10 grid, taxi positions
   interpolated along current roads, remaining routes, traffic conditions,
   waiting/assigned requests and live tables. Step, run-10 and animated
   play controls advance real environment transitions.
4. **Trained Model Inference** — load original or refined Q-Learning/DQN
   checkpoints and run a fresh greedy episode. Parameters are checked
   before and after inference.
5. **Evaluation and Reports** — compare Random, Nearest Taxi, Q-Learning
   and DQN on identical seeds; shows comparison charts and exports
   aggregate and per-episode CSV files.

## Run the tests

```bash
source ~/.venvs/taxi/bin/activate
python -m pytest tests/ -q
```

Expected result for the completed project:

```text
238 passed
```

The suite covers city/routing, simulation, traffic, the RL environment,
reward refinement, Q-Learning, DQN, the Phase 7 application support and
`AppTest` smoke coverage, and the Phase 8 evaluator.

## Reproduce the Phase 8 evaluation

The evaluated command is:

```bash
cd /path/to/taxi_route_optimisation
PYTHONPATH=. ~/.venvs/taxi/bin/python -m evaluation.phase8_evaluation
```

It reuses the same `application.simulation_runner` code as the Streamlit
Evaluation section and writes:

```text
results/phase8_evaluation/
├── aggregate.csv        Means per configuration
├── per_episode.csv      All metrics for all 60 episodes
├── metadata.json        Seeds, scenario, configurations, checkpoint hashes
└── REPORT.md            Setup, tables, integrity, observations, limitations
```

Configuration: 10 unseen seeds (501–510), 240-minute episodes,
0.5 requests/min, 1-minute decisions, 20-minute maximum wait, traffic
enabled, six configurations (Random, Nearest Taxi, Q-Learning original and
refined, DQN original and refined), 60 episodes in total, greedy inference.

### Measured results

Mean values over the 10 seeds:

| Configuration | Trips | Cancelled | Avg wait (min) | Utilisation | Empty km | Total km | Reward |
|---|---|---|---|---|---|---|---|
| Random | 10.50 | 97.40 | 27.50 | 0.08 | 795.65 | 869.33 | -2781.22 |
| Nearest Taxi | 70.00 | 30.70 | 26.62 | 0.51 | 471.48 | 959.58 | -1796.82 |
| Q-Learning (original) | 17.80 | 89.20 | 27.85 | 0.16 | 601.06 | 720.62 | -2435.27 |
| Q-Learning (refined) | 9.90 | 97.20 | 25.83 | 0.10 | 621.60 | 688.78 | -2516.39 |
| DQN (original) | 0.00 | 108.50 | n/a | 0.00 | 1.40 | 1.40 | -1671.55 |
| DQN (refined) | 0.70 | 107.80 | 13.00* | 0.29 | 3.50 | 8.40 | -1664.55 |

*Based on only 7 completed trips across all 10 episodes.

**No claim is made that RL outperforms the baseline.** In this evaluation,
Nearest Taxi completed far more trips and had fewer cancellations than any
RL checkpoint on every seed. The original Q-Learning checkpoint was
stronger than the refined one. Both DQN checkpoints served almost no
passengers. DQN shows the least negative reward because idling avoids
distance and waiting penalties, so reward alone must not be used to rank
service quality. Full per-seed results and standard deviations are in
`results/phase8_evaluation/REPORT.md`.

## Model checkpoints and integrity

| Variant | File | Size | SHA-256 |
|---|---|---|---|
| Q-Learning original | `models/q_learning/q_learning_seed123_ep60.json` | 173,235 B | `99549AFFCA8A16AF13119EA1B9D474D67E903FB4BC51A8789958695E1CE77B37` |
| Q-Learning refined | `models/q_learning/q_learning_refined_seed123.json` | 171,968 B | `5843FFED6DD6908B265F2B12C76EC5D180301D9B3406FFB848F12C14764FBA23` |
| DQN original | `models/dqn/dqn_seed123_ep60.pt` | 71,649 B | `1677B70DCCB83BBE869DCF48AD30CC471B2B1F0362214E6FC82434BB81B7AD6B` |
| DQN refined | `models/dqn/dqn_refined_seed123.pt` | 72,407 B | `68FE816D88476CFFBF6B1CF1BC0FC04FC8EBDD7FEDF304EC4EE2475EFAF013CB` |

Verify them at any time:

```bash
sha256sum models/q_learning/*.json models/dqn/*.pt
```

All four files are read-only inputs to training/inference. Loading a model
never writes to it, and every model episode verifies that the loaded
parameters are unchanged.

## Metrics used

- **Completed trips / cancelled / pending requests**: request lifecycle
  outcomes at the end of an episode.
- **Average waiting time**: request creation to pickup, over completed
  trips only.
- **Average journey time**: pickup to destination, over completed trips
  only.
- **Fleet utilisation**: occupied kilometres ÷ total driven kilometres
  (0 when the fleet does not drive).
- **Empty distance**: kilometres driven without a passenger, including
  repositioning.
- **Total distance**: all driven kilometres.
- **Operating cost**: total kilometres × the configured operating-cost
  reward weight (0.5).
- **Total reward**: the environment's actual event-based reward with the
  Phase 6A incremental waiting accounting.

## Known limitations

- All checkpoints are 60-episode demonstration runs and are not converged.
- The Phase 8 evaluation uses 10 seeds of one saturated scenario; results
  are descriptive, with no confidence intervals or significance tests.
- Demand of 0.5 requests/min exceeds fleet capacity, so cancellations
  dominate and reward magnitude largely reflects exposure to unserved
  demand.
- Nearest Taxi is the strongest evaluated policy on completed trips and
  cancellations in this scenario; neither RL checkpoint improves on it.
- Refined Q-Learning performed below the original checkpoint on the
  evaluation seeds.
- Both DQN checkpoints wait on most decisions and serve almost nobody.
- Waiting and journey averages cover completed trips only; policies with
  very few trips can show misleadingly low or undefined values.
- Utilisation can be high or zero on a tiny distance sample; read it with
  total and empty distance.
- Traffic conditions are independently resampled per road with no spatial
  correlation; taxis do not re-route mid-journey.
- Zone bands are unequal in size because 10 does not divide evenly into 4.
- The DQN uses CPU-only PyTorch in this project; no GPU tuning was done.
- In-app training is ephemeral and does not save or overwrite checkpoints.

## Documentation map

- `IMPLEMENTATION_STATUS.md` — phase-by-phase implementation, tests and
  measured results.
- `results/phase8_evaluation/REPORT.md` — full evaluation report.
- `PROJECT_OVERVIEW.md` — project goals and scope.
- `PHASE_DEVELOPMENT_GUIDE.md` — phase requirements.
- `ROADMAP.md` — development roadmap.
- `DEVELOPMENT_RULES.md` — architectural and coding rules.

## Scope

This is an academic, simulation-based prototype. It does not claim
real-world optimality, production readiness or RL superiority over
classical dispatch heuristics. Any further work should be evaluated on new,
pre-declared scenarios before drawing stronger conclusions.

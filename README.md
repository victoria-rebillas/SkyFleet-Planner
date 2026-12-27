# Flight demand and fleet planning

Simulate daily flights from Barcelona, compare demand models, and assign aircraft
to maximize expected profit for one planning day. All fares and costs are in euros.

## Run

Tested with Python 3.13 on Linux. From the repository root, run

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py
```

PuLP 4.4.0 uses the CBC solver installed by the `cbc` extra. The default run
regenerates the dataset, model and nine PNG charts. No display is required.

| Command | Input | Output |
| --- | --- | --- |
| `python main.py generate` | Simulation settings | `data/flights.csv` and two charts |
| `python main.py train` | Generated CSV | `models/demand.pkl`, validation metrics and four charts |
| `python main.py optimize` | CSV and saved model | Route forecasts, fleet allocation, financial summary and three charts |
| `python -m unittest discover -v` | Synthetic fixtures | Unit test results |

Charts are saved in `reports/figures/`. Generated files are ignored by Git.
Use only trusted model files with Joblib. Regenerate and retrain after changing
the data schema or simulation settings.

## Project layout

- `main.py` handles commands, file access and stage execution.
- `config/settings.py` contains dates, paths, holidays, training route and random seed.
- `config/fleet.py` defines aircraft availability, seat counts, costs and flight hours.
- `src/data/` generates reproducible synthetic observations.
- `src/prediction/` builds shared features, trains models and forecasts demand.
- `src/optimization/` solves the binary fleet problem and evaluates fare scenarios.
- `src/visualization/` creates figures for each stage.
- `tests/` covers simulation, forecasting, pricing and fleet constraints.

## Assumptions and interpretation

The default dataset contains 365 days and ten destinations in 2023. The models
train on BCN–PMI before October 1 and are evaluated on the remaining dates.
Linear regression, random forest and XGBoost are compared. The pipeline always
saves XGBoost to preserve the original experiment.

The December 1 simulation applies that same model to all destinations using
full-year average fares and assuming no special events. Other routes have no
independent validation. Full-year averages include future dates, so this is a
retrospective simulation. For prospective planning, restrict fare history to
information available before departure and validate predictions per route.

Each aircraft can fly once and each route can receive at most one aircraft.
Revenue is fare times the smaller of forecast demand and available seats.
Operating cost is flight hours times hourly cost. The solver can leave routes
unserved. Unserved demand includes passengers exceeding assigned capacity.

The pricing charts compare ten fares in each scenario. The training example
holds the competitor fare fixed. The busiest route scenario sets the competitor
fare 10% above each tested fare. These estimates use unconstrained demand and
do not change the fleet assignment.

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "flights.csv"
MODEL_FILE = ROOT / "models" / "demand.pkl"
FIGURES = ROOT / "reports" / "figures"

SEED = 42
ORIGIN = "BCN"
TRAINING_DESTINATION = "PMI"
START_DATE = "2023-01-01"
END_DATE = "2023-12-31"
SPLIT_DATE = "2023-10-01"
ANALYSIS_DATE = "2023-12-01"
HOLIDAYS = {
    "2023-01-01", "2023-01-06", "2023-04-07", "2023-04-10",
    "2023-05-01", "2023-08-15", "2023-10-12", "2023-11-01",
    "2023-12-06", "2023-12-08", "2023-12-25",
}

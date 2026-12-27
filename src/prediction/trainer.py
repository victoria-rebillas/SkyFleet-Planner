import logging
from tempfile import TemporaryDirectory

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from config.settings import SEED, SPLIT_DATE
from src.prediction.preprocessing import features


def train_model(route: pd.DataFrame) -> tuple[Pipeline, pd.DataFrame]:
    """Compare three regressors chronologically and return the XGBoost pipeline."""
    train = route["date"] < SPLIT_DATE
    inputs = features(route)
    target = route["actual_demand"]
    evaluation = route.loc[~train, ["date", "actual_demand"]].copy()
    models = {
        "Linear regression": LinearRegression(),
        "Random forest": RandomForestRegressor(random_state=SEED, min_samples_leaf=1, max_features=1.0),
        "XGBoost": XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=SEED),
    }
    pipelines = {}
    with TemporaryDirectory() as cache:
        for name, estimator in models.items():
            pipeline = Pipeline(
                [("scale", StandardScaler()), ("regressor", estimator)], memory=cache
            )
            pipeline.fit(inputs[train], target[train])
            pipeline.memory = None
            predicted = pipeline.predict(inputs[~train])
            actual = target[~train]
            logging.info(
                "%s: MAE %.2f | RMSE %.2f | R² %.4f", name,
                mean_absolute_error(actual, predicted),
                root_mean_squared_error(actual, predicted), r2_score(actual, predicted),
            )
            pipelines[name] = pipeline
            evaluation[name] = predicted
    return pipelines["XGBoost"], evaluation

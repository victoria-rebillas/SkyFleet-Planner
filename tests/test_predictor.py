import unittest

from sklearn.dummy import DummyRegressor

from src.data.generator import generate_flight_data
from src.prediction.predictor import predict_demand
from src.prediction.preprocessing import features


class PredictorTests(unittest.TestCase):
    def test_calendar_and_nonnegative_forecast(self):
        flights = generate_flight_data("2023-04-06", "2023-04-06")
        model = DummyRegressor(strategy="constant", constant=-1)
        model.fit(features(flights), flights.actual_demand)
        rows = predict_demand(model, flights, "2023-04-06", "BCN")
        self.assertEqual(len(rows), len(flights))
        self.assertTrue((rows.demand == 0).all())
        self.assertTrue((rows.season == 0.7).all())
        self.assertTrue((rows.holiday == 1).all())

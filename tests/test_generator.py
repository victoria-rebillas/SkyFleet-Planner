import unittest

import pandas as pd

from config.fleet import FLIGHT_HOURS
from src.data.generator import generate_flight_data


class GeneratorTests(unittest.TestCase):
    def test_reproducible_daily_routes(self):
        flights = generate_flight_data(end_date="2023-01-02")
        pd.testing.assert_frame_equal(flights, generate_flight_data(end_date="2023-01-02"))
        self.assertEqual(len(flights), 2 * len(FLIGHT_HOURS))
        self.assertFalse(flights.duplicated(["date", "destination"]).any())
        self.assertTrue((flights.actual_demand >= 0).all())

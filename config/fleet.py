from dataclasses import dataclass


@dataclass(frozen=True)
class Aircraft:
    capacity: int
    count: int
    hourly_cost: float


FLEET = {
    "A320": Aircraft(180, 5, 4500),
    "A319": Aircraft(156, 3, 4000),
    "A321": Aircraft(220, 2, 5000),
}
FLIGHT_HOURS = {
    "PMI": 0.75, "IBZ": 1.0, "MAH": 0.85, "ALC": 1.0, "SVQ": 1.25,
    "BIO": 1.25, "OVD": 1.5, "VLC": 0.85, "AGP": 1.3, "TFS": 3.0,
}

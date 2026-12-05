from dataclasses import dataclass, field, asdict
from typing import List


@dataclass
class BusSpec:

    bus_id: str
    capacity: int
    bus_type: str = "Medium School Bus"
    fuel_consumption_l_per_100km: float = 28.0

    def __post_init__(self):

        if self.capacity <= 0:
            raise ValueError("Bus capacity must be positive.")

        if self.fuel_consumption_l_per_100km <= 0:
            raise ValueError("Fuel consumption must be positive.")


@dataclass
class StudentJourney:

    student_id: str
    pickup_location_id: str
    bus_id: str
    pickup_order: int

    pickup_arrival_seconds: float
    pickup_departure_seconds: float
    school_arrival_seconds: float

    ride_time_minutes: float
    direct_travel_time_minutes: float
    max_allowed_ride_time_minutes: float

    pickup_time: str
    school_arrival_time: str

    within_ride_time_limit: bool

    def to_dict(self):

        return asdict(self)


@dataclass
class BusRoute:

    route_id: str
    bus_id: str
    bus_type: str
    bus_capacity: int

    stop_sequence: List[int]
    location_sequence: List[str]

    student_count: int
    total_demand: int

    distance_km: float
    driving_time_minutes: float
    pickup_service_minutes: float
    operation_time_minutes: float

    departure_time: str
    arrival_time: str

    mean_ride_time_minutes: float
    max_ride_time_minutes: float
    occupancy_percent: float

    fuel_consumption_l_per_100km: float

    is_feasible: bool

    violations: List[str] = field(
        default_factory=list
    )

    student_journeys: List[StudentJourney] = field(
        default_factory=list
    )

    def to_dict(self):

        return asdict(self)


@dataclass
class RoutingSolution:

    algorithm: str
    status: str

    student_count: int
    assigned_student_count: int

    available_bus_count: int
    used_bus_count: int

    total_distance_km: float
    total_driving_time_minutes: float
    total_operation_time_minutes: float

    mean_student_ride_time_minutes: float
    max_student_ride_time_minutes: float

    fleet_occupancy_percent: float
    computation_time_seconds: float

    is_feasible: bool

    routes: List[BusRoute] = field(
        default_factory=list
    )

    unassigned_students: List[str] = field(
        default_factory=list
    )

    violations: List[str] = field(
        default_factory=list
    )

    def to_dict(self):

        return asdict(self)
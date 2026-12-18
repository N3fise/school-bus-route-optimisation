from dataclasses import dataclass


# ============================================================
# SCENARIO DEFINITION
# ============================================================

@dataclass(frozen=True)
class DisruptionScenario:

    scenario_id: str
    name: str
    category: str

    unavailable_buses: int = 0
    traffic_delay_pct: int = 0
    demand_increase_pct: int = 0

    @property
    def travel_time_multiplier(self):

        return 1.0 + self.traffic_delay_pct / 100

    def resolve(self, base_students, base_buses):

        if base_students <= 0:
            raise ValueError("Student count must be positive.")

        if base_buses <= 0:
            raise ValueError("Fleet size must be positive.")

        if self.unavailable_buses > base_buses:
            raise ValueError(
                "Unavailable buses exceed the base fleet size."
            )

        # Integer ceiling avoids floating-point rounding errors.
        student_count = (
            base_students * (100 + self.demand_increase_pct) + 99
        ) // 100

        available_buses = (
            base_buses - self.unavailable_buses
        )

        return {
            "scenario_id": self.scenario_id,
            "name": self.name,
            "category": self.category,
            "student_count": student_count,
            "available_buses": available_buses,
            "unavailable_buses": self.unavailable_buses,
            "traffic_delay_pct": self.traffic_delay_pct,
            "travel_time_multiplier": self.travel_time_multiplier,
            "demand_increase_pct": self.demand_increase_pct,
        }


# ============================================================
# SCENARIO MANIFEST
# ============================================================

def build_scenarios():

    return (
        DisruptionScenario(
            scenario_id="baseline",
            name="Normal Operation",
            category="Baseline",
        ),

        DisruptionScenario(
            scenario_id="breakdown_1",
            name="Single Bus Breakdown",
            category="Fleet Disruption",
            unavailable_buses=1,
        ),

        DisruptionScenario(
            scenario_id="breakdown_2",
            name="Double Bus Breakdown",
            category="Fleet Disruption",
            unavailable_buses=2,
        ),

        DisruptionScenario(
            scenario_id="traffic_10",
            name="Light Traffic Delay",
            category="Traffic",
            traffic_delay_pct=10,
        ),

        DisruptionScenario(
            scenario_id="traffic_20",
            name="Moderate Traffic Delay",
            category="Traffic",
            traffic_delay_pct=20,
        ),

        DisruptionScenario(
            scenario_id="traffic_30",
            name="Heavy Traffic Delay",
            category="Traffic",
            traffic_delay_pct=30,
        ),

        DisruptionScenario(
            scenario_id="demand_10",
            name="Student Demand +10%",
            category="Student Demand",
            demand_increase_pct=10,
        ),

        DisruptionScenario(
            scenario_id="demand_20",
            name="Student Demand +20%",
            category="Student Demand",
            demand_increase_pct=20,
        ),

        DisruptionScenario(
            scenario_id="combined",
            name="Combined Disruption",
            category="Combined",
            unavailable_buses=1,
            traffic_delay_pct=20,
            demand_increase_pct=10,
        ),
    )


# ============================================================
# MANIFEST VALIDATION
# ============================================================

def validate_scenarios(scenarios):

    scenarios = tuple(scenarios)

    if not scenarios:
        raise ValueError("No scenarios defined.")

    ids = [scenario.scenario_id for scenario in scenarios]

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate scenario IDs.")

    for scenario in scenarios:

        for value in (
            scenario.unavailable_buses,
            scenario.traffic_delay_pct,
            scenario.demand_increase_pct,
        ):

            if type(value) is not int or value < 0:
                raise ValueError(
                    f"Invalid scenario parameters: "
                    f"{scenario.scenario_id}"
                )

    baselines = [
        scenario for scenario in scenarios
        if scenario.category == "Baseline"
    ]

    if len(baselines) != 1:
        raise ValueError("Exactly one baseline is required.")

    baseline = baselines[0]

    if (
        baseline.unavailable_buses != 0
        or baseline.traffic_delay_pct != 0
        or baseline.demand_increase_pct != 0
    ):
        raise ValueError("Baseline must be undisrupted.")

    return True


# ============================================================
# SMOKE TEST
# ============================================================

def main():

    import pandas as pd

    scenarios = build_scenarios()

    validate_scenarios(scenarios)

    manifest = pd.DataFrame([
        scenario.resolve(
            base_students=80,
            base_buses=4,
        )
        for scenario in scenarios
    ])

    print("\n===== DISRUPTION SCENARIO MANIFEST =====\n")

    columns = [
        "scenario_id",
        "student_count",
        "available_buses",
        "traffic_delay_pct",
        "travel_time_multiplier",
    ]

    print(manifest[columns].to_string(index=False))

    print("\nTotal scenarios:", len(manifest))
    print("Unique scenario IDs: PASS")
    print("Parameter validation: PASS")
    print("DISRUPTION SCENARIOS: SUCCESS")


if __name__ == "__main__":
    main()
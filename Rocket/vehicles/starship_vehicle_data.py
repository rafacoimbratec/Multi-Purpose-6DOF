"""Rafa-Sim: public Starship vehicle specification registry.

SI units throughout. A value of None is deliberately unspecified: obtain
independent evidence or introduce a documented simulation assumption before
using it in a high-fidelity dynamics model.

This is a vehicle-data module, NOT a validated Starship flight dynamics model.
Vehicle generations must not be mixed; V3 is the baseline.
"""

from dataclasses import dataclass
from math import pi
from typing import Optional


G0 = 9.80665  # conventional standard gravity [m/s^2]
TF_TO_N = 1000.0 * G0
T_TO_KG = 1000.0

SOURCES = {
    "generation_comparison": (
        "https://www.nationalacademies.org/cdn/materials/"
        "a1f3af75-9ea8-40f0-a966-3ae70c7112e0#page=20"
    ),
    "vehicle_overview": "https://www.spacex.com/vehicles/starship",
    "v3_design": "https://www.spacex.com/updates/starship-testing-may-2026",
    "v3_first_flight": "https://www.spacex.com/launches/starship-flight-12",
    "v3_prospectus": (
        "https://content.spacex.com/cms-assets/"
        "FINAL_Documents%20and%20Updates/"
        "SpaceX%20-%20EU%20Prospectus%20%28Approved%20by%20Bafin%29"
        "%20-%20June%205%2C%202026.pdf"
    ),
}


@dataclass(frozen=True)
class StageSpec:
    generation: str
    name: str
    length_m: float
    diameter_m: float
    propellant_capacity_kg: float
    published_stage_thrust_N: float
    engine_count: Optional[int] = None
    sea_level_engine_count: Optional[int] = None
    vacuum_engine_count: Optional[int] = None
    control_surface_count: Optional[int] = None
    # Publicly unspecified at the required vehicle/flight fidelity:
    dry_mass_kg: Optional[float] = None
    cg_dry_from_base_m: Optional[float] = None
    cg_wet_from_base_m: Optional[float] = None
    # Axes follow Rafa-Sim: longitudinal +X, transverse Y/Z.
    inertia_dry_kg_m2: Optional[tuple] = None
    inertia_wet_kg_m2: Optional[tuple] = None

    @property
    def reference_area_m2(self) -> float:
        """Derived circular frontal reference area; not the side-on area."""
        return pi * (self.diameter_m / 2.0) ** 2

    @property
    def reference_length_m(self) -> float:
        """Explicit initial aerodynamic normalization convention."""
        return self.length_m

    @property
    def cylindrical_side_area_m2(self) -> float:
        """Projected rectangular cylinder envelope, not CAD/wetted area."""
        return self.diameter_m * self.length_m


@dataclass(frozen=True)
class EngineSpec:
    name: str
    propellants: tuple
    published_rated_thrust_N: float
    engine_mass_kg: Optional[float] = None
    isp_sea_level_s: Optional[float] = None
    isp_vacuum_s: Optional[float] = None
    min_throttle_fraction: Optional[float] = None
    max_gimbal_deg: Optional[float] = None
    max_gimbal_rate_deg_s: Optional[float] = None


# SpaceX V3 design update: published rated thrust figures by variant.
# These are NOT complete ambient-pressure/throttle performance maps.
RAPTOR_3_SL = EngineSpec(
    name="Raptor 3 sea-level",
    propellants=("LOX", "LCH4"),
    published_rated_thrust_N=250.0 * TF_TO_N,
    engine_mass_kg=1525.0,
)

RAPTOR_3_VAC = EngineSpec(
    name="Raptor 3 vacuum",
    propellants=("LOX", "LCH4"),
    published_rated_thrust_N=275.0 * TF_TO_N,
)

# SpaceX generation-comparison presentation (see SOURCES).
# V4 is a published future design, not an as-flown vehicle.
# Stage thrust values are the reported stage ratings. They need not equal
# the simple sum of individual rated engine thrust values.
_GENERATIONS = {
    # generation: booster height, ship height, booster propellant [t],
    # ship propellant [t], booster thrust [tf], ship thrust [tf],
    # ship SL engine count, ship vacuum engine count.
    "V1": (71.0, 50.3, 3250, 1200, 7100, 1250, 3, 3),
    "V2": (71.0, 52.1, 3250, 1500, 7100, 1400, 3, 3),
    "V3": (72.3, 52.1, 3650, 1600, 8240, 1600, 3, 3),
    "V4": (81.0, 61.0, 4050, 2300, 10000, 2700, 3, 6),
}


def get_stage_specs(generation: str = "V3") -> tuple[StageSpec, StageSpec]:
    """Return (Super Heavy, Starship) for the requested generation."""
    gen = generation.upper()
    if gen not in _GENERATIONS:
        raise ValueError(f"Unknown generation {gen!r}; expected V1-V4.")
    hb, hs, pb, ps, tb, ts, ns, nv = _GENERATIONS[gen]
    booster_count = 33 if gen in ("V1", "V2", "V3") else None
    booster_fins = 3 if gen == "V3" else (
        4 if gen in ("V1", "V2") else None
    )
    ship_flaps = 4 if gen in ("V1", "V2", "V3") else None

    return (
        StageSpec(
            generation=gen, name="Super Heavy", length_m=hb,
            diameter_m=9.0, propellant_capacity_kg=pb*T_TO_KG,
            published_stage_thrust_N=tb*TF_TO_N,
            engine_count=booster_count,
            sea_level_engine_count=booster_count,
            vacuum_engine_count=0,
            control_surface_count=booster_fins,
        ),
        StageSpec(
            generation=gen, name="Starship", length_m=hs,
            diameter_m=9.0, propellant_capacity_kg=ps*T_TO_KG,
            published_stage_thrust_N=ts*TF_TO_N,
            engine_count=ns+nv, sea_level_engine_count=ns,
            vacuum_engine_count=nv, control_surface_count=ship_flaps,
        ),
    )


SUPER_HEAVY_V3, STARSHIP_V3 = get_stage_specs("V3")

# SpaceX June 2026 prospectus: aggregate system figure, not a basis for
# uniquely deducing separate stage dry masses or payload.
PUBLISHED_V3_STACK_MASS_KG = 5_533_000.0


if __name__ == "__main__":
    for generation in _GENERATIONS:
        booster, ship = get_stage_specs(generation)
        print(f"{generation}: {booster.length_m + ship.length_m:.1f} m stack")
        for stage in (booster, ship):
            print(
                f"  {stage.name:12s} "
                f"propellant={stage.propellant_capacity_kg/1000:,.0f} t, "
                f"published thrust={stage.published_stage_thrust_N/1e6:.2f} MN, "
                f"frontal reference area={stage.reference_area_m2:.2f} m^2"
            )

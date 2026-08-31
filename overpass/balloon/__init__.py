"""High-altitude balloon mode.

A balloon is not orbiting, but everything downstream of "here is a position
over time" is shared with the satellite path: look angles, horizon crossings
found by root-finding, link margin, Doppler.
:class:`~overpass.balloon.trajectory.BalloonTrajectory` satisfies the same
:class:`~overpass.propagate.source.PositionSource` protocol as
:class:`~overpass.propagate.sgp4_wrapper.SGP4Propagator`, which is what makes
that reuse structural rather than coincidental.
"""

from .atmosphere import (
    AtmosphericConditions,
    balloon_diameter_m,
    burst_altitude_m,
    conditions,
    density_kg_m3,
    density_ratio,
    parachute_area_for_landing_speed,
    pressure_pa,
    temperature_k,
    terminal_velocity_m_s,
)
from .chase import ChaseProfile, ChaseSnapshot, best_chase_position, chase_profile
from .flight import (
    FlightProfile,
    FlightSummary,
    WindLayer,
    WindProfile,
    predict,
    summarise,
)
from .horizon import (
    altitude_for_range_km,
    compare_with_exact,
    horizon_distance_km,
    radio_horizon_km,
)
from .trajectory import BalloonTrajectory, Fix, OutsideFlight

__all__ = [
    "BalloonTrajectory", "Fix", "OutsideFlight",
    "FlightProfile", "FlightSummary", "WindProfile", "WindLayer",
    "predict", "summarise",
    "chase_profile", "best_chase_position", "ChaseProfile", "ChaseSnapshot",
    "radio_horizon_km", "horizon_distance_km", "altitude_for_range_km",
    "compare_with_exact",
    "conditions", "AtmosphericConditions", "temperature_k", "pressure_pa",
    "density_kg_m3", "density_ratio", "balloon_diameter_m", "burst_altitude_m",
    "terminal_velocity_m_s", "parachute_area_for_landing_speed",
]

"""Station geometry: look angles, horizon masks, pass finding, illumination."""

from .illumination import (
    Illumination,
    Shadow,
    Twilight,
    illumination,
    shadow_state,
    solar_elevation,
    sun_position_teme,
)
from .lookangles import LookAngles, azimuth_to_compass, look_angles, look_angles_at
from .passes import Pass, PassFinder, PassPoint, find_passes, format_pass_table
from .station import (
    AzimuthMask,
    FlatHorizon,
    HorizonMask,
    Station,
    load_stations,
)

__all__ = [
    "Station",
    "load_stations",
    "HorizonMask",
    "FlatHorizon",
    "AzimuthMask",
    "LookAngles",
    "look_angles",
    "look_angles_at",
    "azimuth_to_compass",
    "Pass",
    "PassPoint",
    "PassFinder",
    "find_passes",
    "format_pass_table",
    "Illumination",
    "Twilight",
    "Shadow",
    "illumination",
    "shadow_state",
    "solar_elevation",
    "sun_position_teme",
]

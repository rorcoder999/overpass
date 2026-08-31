"""Ground station definition and horizon masks.

The horizon mask is the reason this module is more than a named lat/lon. A real
ground station does not see down to 0 degrees: there are buildings, trees, a
ridge line, the neighbour's chimney. A predictor that reports a 4-degree
maximum-elevation pass the antenna physically cannot see is worse than useless,
because the operator gets up at 3 a.m. for it.

So the mask is azimuth-dependent by default (CLAUDE.md rule 6). Survey the
skyline once with a compass and a clinometer -- or a phone -- write down
azimuth/elevation pairs, and every prediction afterwards is honest. A scalar
minimum elevation is supported as the special case it is, not as the default.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from ..propagate.frames import geodetic_to_ecef

TWO_PI = 2.0 * math.pi


class HorizonMask:
    """Minimum usable elevation as a function of azimuth."""

    def elevation_at(self, azimuth):
        """Mask elevation in radians for azimuth(s) in radians."""
        raise NotImplementedError

    def clearance(self, azimuth, elevation):
        """How far above the mask a target is, radians. Negative means blocked.

        This is the function the pass finder brackets and root-finds on, which
        is why it is a first-class method rather than something the caller
        assembles: a pass begins and ends where clearance crosses zero, not
        where elevation crosses some fixed number.
        """
        return np.asarray(elevation, dtype=float) - self.elevation_at(azimuth)

    def is_visible(self, azimuth, elevation):
        return self.clearance(azimuth, elevation) >= 0.0

    @property
    def minimum_elevation(self) -> float:
        """Lowest elevation the mask ever permits, radians."""
        raise NotImplementedError

    @property
    def maximum_elevation(self) -> float:
        """Highest elevation the mask demands, radians -- the worst obstruction."""
        raise NotImplementedError


@dataclass(frozen=True)
class FlatHorizon(HorizonMask):
    """A single minimum elevation in every direction.

    Useful for comparing against other tools (which almost all assume this) and
    for a station on a hilltop with genuinely clear sightlines. The default is
    10 degrees rather than 0: at 0 degrees a LEO signal is grazing several
    hundred kilometres of atmosphere and the link budget will say so.
    """

    min_elevation: float = math.radians(10.0)

    @classmethod
    def from_degrees(cls, degrees: float) -> "FlatHorizon":
        return cls(math.radians(degrees))

    def elevation_at(self, azimuth):
        return np.full(np.shape(np.asarray(azimuth, dtype=float)),
                       self.min_elevation)

    @property
    def minimum_elevation(self) -> float:
        return self.min_elevation

    @property
    def maximum_elevation(self) -> float:
        return self.min_elevation

    @property
    def min_elevation_deg(self) -> float:
        return math.degrees(self.min_elevation)

    def __repr__(self) -> str:
        return f"FlatHorizon({math.degrees(self.min_elevation):.1f} deg)"


@dataclass(frozen=True)
class AzimuthMask(HorizonMask):
    """Surveyed skyline: azimuth/elevation pairs, linearly interpolated.

    Azimuths are stored sorted and wrap cyclically, so a mask surveyed at 30
    degree intervals interpolates correctly across due north instead of
    producing a discontinuity exactly where most antennas point.
    """

    azimuths: np.ndarray        # rad, sorted, in [0, 2pi)
    elevations: np.ndarray      # rad
    name: str = ""

    def __post_init__(self) -> None:
        az = np.mod(np.atleast_1d(np.asarray(self.azimuths, dtype=float)), TWO_PI)
        el = np.atleast_1d(np.asarray(self.elevations, dtype=float))
        if az.shape != el.shape:
            raise ValueError("azimuth and elevation arrays must be the same length")
        if az.size < 2:
            raise ValueError(
                "a surveyed mask needs at least two points; use FlatHorizon for "
                "a constant minimum elevation")
        if np.any(el < -math.pi / 2) or np.any(el > math.pi / 2):
            raise ValueError("mask elevations must be within +/- 90 degrees")
        order = np.argsort(az)
        if np.any(np.diff(az[order]) == 0.0):
            raise ValueError("duplicate azimuths in the mask")
        object.__setattr__(self, "azimuths", az[order])
        object.__setattr__(self, "elevations", el[order])

    @classmethod
    def from_pairs(cls, pairs: Iterable[tuple[float, float]], *,
                   degrees: bool = True, name: str = "") -> "AzimuthMask":
        az, el = zip(*pairs)
        if degrees:
            az = [math.radians(a) for a in az]
            el = [math.radians(e) for e in el]
        return cls(np.array(az), np.array(el), name=name)

    @classmethod
    def from_file(cls, path: Path | str, *, degrees: bool = True) -> "AzimuthMask":
        """Read a survey file: one ``azimuth elevation`` pair per line.

        Blank lines and ``#`` comments are ignored, and commas are accepted as
        separators so a spreadsheet export works without editing.
        """
        path = Path(path)
        pairs = []
        for lineno, raw in enumerate(path.read_text().splitlines(), start=1):
            line = raw.split("#", 1)[0].strip().replace(",", " ")
            if not line:
                continue
            parts = line.split()
            if len(parts) != 2:
                raise ValueError(
                    f"{path}:{lineno}: expected 'azimuth elevation', got {raw!r}")
            try:
                pairs.append((float(parts[0]), float(parts[1])))
            except ValueError as exc:
                raise ValueError(f"{path}:{lineno}: {raw!r} is not numeric") from exc
        return cls.from_pairs(pairs, degrees=degrees, name=path.stem)

    def elevation_at(self, azimuth):
        az = np.mod(np.asarray(azimuth, dtype=float), TWO_PI)
        # Wrap one point around each end so np.interp closes the circle.
        xs = np.concatenate(([self.azimuths[-1] - TWO_PI], self.azimuths,
                             [self.azimuths[0] + TWO_PI]))
        ys = np.concatenate(([self.elevations[-1]], self.elevations,
                             [self.elevations[0]]))
        return np.interp(az, xs, ys)

    @property
    def minimum_elevation(self) -> float:
        return float(np.min(self.elevations))

    @property
    def maximum_elevation(self) -> float:
        return float(np.max(self.elevations))

    def worst_direction_deg(self) -> tuple[float, float]:
        """(azimuth, elevation) of the tallest obstruction, in degrees."""
        i = int(np.argmax(self.elevations))
        return math.degrees(self.azimuths[i]), math.degrees(self.elevations[i])

    def __repr__(self) -> str:
        az, el = self.worst_direction_deg()
        return (f"AzimuthMask({len(self.azimuths)} points, "
                f"{math.degrees(self.minimum_elevation):.1f}-"
                f"{math.degrees(self.maximum_elevation):.1f} deg, "
                f"worst {el:.1f} deg at az {az:.0f})")


@dataclass(frozen=True)
class Station:
    """A ground station: where it is and what it can see.

    Angles are radians internally (CLAUDE.md rule 9); use
    :meth:`from_degrees` at the boundary, which is where the club's coordinates
    arrive from a phone or a map.
    """

    name: str
    latitude: float          # rad, geodetic
    longitude: float         # rad, east positive
    altitude_km: float = 0.0  # above the WGS84 ellipsoid
    horizon: HorizonMask = field(default_factory=FlatHorizon)

    @classmethod
    def from_degrees(cls, name: str, latitude_deg: float, longitude_deg: float,
                     altitude_m: float = 0.0,
                     horizon: HorizonMask | float | None = None) -> "Station":
        if horizon is None:
            horizon = FlatHorizon()
        elif isinstance(horizon, (int, float)):
            horizon = FlatHorizon.from_degrees(float(horizon))
        if not -90.0 <= latitude_deg <= 90.0:
            raise ValueError(f"latitude {latitude_deg} out of range")
        if not -180.0 <= longitude_deg <= 360.0:
            raise ValueError(f"longitude {longitude_deg} out of range")
        return cls(name=name,
                   latitude=math.radians(latitude_deg),
                   longitude=math.radians(((longitude_deg + 180.0) % 360.0) - 180.0),
                   altitude_km=altitude_m / 1000.0,
                   horizon=horizon)

    @property
    def latitude_deg(self) -> float:
        return math.degrees(self.latitude)

    @property
    def longitude_deg(self) -> float:
        return math.degrees(self.longitude)

    @property
    def altitude_m(self) -> float:
        return self.altitude_km * 1000.0

    @property
    def ecef_km(self) -> np.ndarray:
        """Earth-fixed position, shape ``(3,)``. WGS84, not a spherical Earth."""
        return geodetic_to_ecef(self.latitude, self.longitude,
                                self.altitude_km)[0]

    @property
    def sez_matrix(self) -> np.ndarray:
        """Rows are the South, East and Zenith unit vectors in ITRF.

        ``ROT2(pi/2 - lat) @ ROT3(lon)``, written out because it is short and
        because seeing the three rows is more informative than the composition.
        """
        sin_lat, cos_lat = math.sin(self.latitude), math.cos(self.latitude)
        sin_lon, cos_lon = math.sin(self.longitude), math.cos(self.longitude)
        return np.array([
            [sin_lat * cos_lon, sin_lat * sin_lon, -cos_lat],   # South
            [-sin_lon,          cos_lon,           0.0],        # East
            [cos_lat * cos_lon, cos_lat * sin_lon, sin_lat],    # Zenith
        ])

    def radio_horizon_km(self, target_altitude_km: float, *,
                         k_factor: float = 1.0) -> float:
        """Line-of-sight horizon to a target at that height.

        ``d ~= 3.57 (sqrt(h1) + sqrt(h2))`` with heights in metres and the
        result in km. That constant is ``sqrt(2 R_earth)``, so this is the
        **geometric** horizon -- it is often quoted as though it included
        atmospheric refraction, and it does not. Standard refraction uses an
        effective Earth radius of 4/3 R, which makes the constant 4.12 and adds
        about 15% of range; pass ``k_factor=4/3`` for that.

        Geometric is the default because a plan built on the optimistic number
        loses the signal earlier than it expected to.

        From a 30 km balloon this is several hundred kilometres, which
        surprises people. See :mod:`overpass.balloon.horizon`, and note that
        the exact answer is already available: the elevation angle from
        :func:`~overpass.observe.look_angles` is computed through the WGS84
        ellipsoid, and elevation above zero *is* line of sight.
        """
        from ..balloon.horizon import radio_horizon_km as _horizon

        return float(_horizon(max(self.altitude_m, 0.0),
                              max(target_altitude_km * 1000.0, 0.0),
                              k_factor=k_factor))

    @classmethod
    def from_config(cls, entry: dict, *, base_dir: Path | None = None) -> "Station":
        """Build a station from one entry of a TOML config.

        ``horizon_file`` wins over ``min_elevation`` when both are present,
        because a surveyed skyline is strictly better information than a
        guessed threshold and silently preferring the guess would be the wrong
        way round.
        """
        horizon: HorizonMask
        if entry.get("horizon_file"):
            path = Path(entry["horizon_file"])
            if base_dir is not None and not path.is_absolute():
                path = base_dir / path
            horizon = AzimuthMask.from_file(path)
        else:
            horizon = FlatHorizon.from_degrees(
                float(entry.get("min_elevation", 10.0)))
        return cls.from_degrees(
            entry["name"], float(entry["latitude"]), float(entry["longitude"]),
            float(entry.get("altitude_m", 0.0)), horizon=horizon)

    def __repr__(self) -> str:
        ns = "N" if self.latitude >= 0 else "S"
        ew = "E" if self.longitude >= 0 else "W"
        return (f"Station({self.name!r}, {abs(self.latitude_deg):.4f}{ns} "
                f"{abs(self.longitude_deg):.4f}{ew}, {self.altitude_m:.0f} m, "
                f"{self.horizon!r})")


def load_stations(path: Path | str) -> dict[str, Station]:
    """Read a TOML station file into ``{name: Station}``.

    ::

        [[station]]
        name          = "Club roof"
        latitude      = 12.9716      # degrees, north positive
        longitude     = 77.5946      # degrees, east positive
        altitude_m    = 920
        horizon_file  = "roofline.txt"   # or: min_elevation = 10.0

    Keeping the site in a file rather than in code is what makes the
    validation scripts re-runnable for a different station without touching
    anything else.
    """
    import tomllib

    path = Path(path)
    with path.open("rb") as fh:
        document = tomllib.load(fh)
    entries = document.get("station", [])
    if not entries:
        raise ValueError(f"{path}: no [[station]] entries")
    stations = {}
    for entry in entries:
        try:
            station = Station.from_config(entry, base_dir=path.parent)
        except KeyError as exc:
            raise ValueError(f"{path}: station entry missing {exc}") from exc
        if station.name in stations:
            raise ValueError(f"{path}: duplicate station name {station.name!r}")
        stations[station.name] = station
    return stations

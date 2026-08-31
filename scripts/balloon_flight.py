"""Predict a balloon flight and plot the chase view.

    python scripts/balloon_flight.py

Writes ``dev_plots/balloon_flight.png``.

Everything below the trajectory is the satellite code. The look angles come
from :func:`overpass.observe.look_angles`, the horizon crossings from the same
Brent refinement that finds AOS and LOS, the margin from
:func:`overpass.link.sweep_look_angles`. Nothing in the plotting knows it is
looking at a balloon rather than a spacecraft.

The wind profile is a hand-entered stand-in. A real prediction needs a gridded
forecast (NOAA GFS, which is what habhub and the CUSF predictor use); the
landing point is only ever as good as that input, and this one is a guess.
"""

from __future__ import annotations

import argparse
import math
import sys
import warnings
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from overpass.balloon import (                                        # noqa: E402
    FlightProfile,
    density_ratio,
    WindLayer,
    WindProfile,
    chase_profile,
    conditions,
    predict,
    radio_horizon_km,
)
from overpass.link import PRESETS                                     # noqa: E402
from overpass.observe import Station                                  # noqa: E402
from overpass.propagate.frames import ecef_to_geodetic                # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "dev_plots" / "balloon_flight.png"

INK = "#1b1f23"
MUTED = "#8a9199"
GRID = "#dfe3e6"
ACCENT = "#c8501e"
COOL = "#2f6f8f"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--samples", type=int, default=400)
    args = parser.parse_args()
    warnings.simplefilter("ignore")

    # PLACEHOLDER wind. Replace with a forecast sounding for the launch day.
    wind = WindProfile((
        WindLayer.from_meteorological(0, 4.0, 250.0),
        WindLayer.from_meteorological(3000, 12.0, 260.0),
        WindLayer.from_meteorological(10000, 28.0, 270.0),
        WindLayer.from_meteorological(16000, 15.0, 280.0),
        WindLayer.from_meteorological(20000, 6.0, 90.0),     # the reversal
        WindLayer.from_meteorological(30000, 14.0, 95.0),
    ))

    profile = FlightProfile()
    launch_time = datetime(2026, 9, 5, 3, 30, tzinfo=timezone.utc)
    flight = predict(profile, launch_time, 12.9716, 77.5946,
                     launch_altitude_m=920.0, wind=wind, name="Nebula-1")

    car = Station.from_degrees("chase car (PLACEHOLDER)", 12.90, 77.75, 900.0,
                               horizon=1.0)
    link = PRESETS["balloon-lora"]()
    chase = chase_profile(flight, car, link=link, samples=args.samples)

    print()
    print(profile.summary())
    print()
    print(chase.summary())
    print()
    print("Atmosphere along the way:")
    for altitude in (0, 5000, 11000, 20000, 30000):
        print(f"  {conditions(altitude)}")
    print()
    print("Chase brief, 20 minutes after burst:")
    print(chase.drive_brief(flight.burst_time + timedelta(minutes=20)))

    span = (flight.stop - flight.start).total_seconds()
    times = [flight.start + timedelta(seconds=span * i / (args.samples - 1))
             for i in range(args.samples)]
    minutes = np.array([(t - flight.start).total_seconds() / 60.0 for t in times])
    ground = ecef_to_geodetic(flight.at_many(times).position_km)
    altitude_km = np.array([flight.altitude_m(t) / 1000.0 for t in times])
    vertical = np.array([flight.vertical_rate_m_s(t) for t in times])
    burst_minutes = (flight.burst_time - flight.start).total_seconds() / 60.0

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "monospace",
        "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "figure.facecolor": "white",
    })
    # The ground track spans both columns on its own row: a true-scale map of
    # a flight that goes 70 km east and 2 km north is a wide, short thing, and
    # squeezing it into a square panel would either distort it or waste it.
    fig = plt.figure(figsize=(12.5, 10.5))
    grid = fig.add_gridspec(3, 2, height_ratios=(1.0, 1.0, 0.62), hspace=0.62,
                            wspace=0.42)
    ax_altitude = fig.add_subplot(grid[0, 0])
    ax_look = fig.add_subplot(grid[0, 1])
    ax_margin = fig.add_subplot(grid[1, 0])
    ax_atmos = fig.add_subplot(grid[1, 1])
    ax_ground = fig.add_subplot(grid[2, :])

    # Altitude and vertical rate.
    ax = ax_altitude
    ax.plot(minutes, altitude_km, color=ACCENT, lw=1.8)
    ax.axvline(burst_minutes, color=INK, lw=0.9, ls=":")
    ax.annotate(f"burst {flight.apogee[1] / 1000:.1f} km",
                xy=(burst_minutes, flight.apogee[1] / 1000),
                xytext=(-8, -14), textcoords="offset points",
                ha="right", fontsize=8, color=INK)
    ax.set_ylabel("altitude [km]")
    ax.set_xlabel("minutes from launch")
    ax.set_title(f"{flight.name}: predicted flight", loc="left", fontsize=11)
    twin = ax.twinx()
    twin.plot(minutes, vertical, color=MUTED, lw=1.0, ls="--")
    twin.set_ylabel("vertical rate [m/s]", color=MUTED)
    twin.tick_params(axis="y", colors=MUTED)
    twin.grid(False)

    # Ground track.
    ax = ax_ground
    ax.plot(ground.longitude_deg, ground.latitude_deg, color=ACCENT, lw=1.5)
    launch, landing = flight.fixes[0], flight.fixes[-1]
    ax.scatter([launch.longitude_deg], [launch.latitude_deg], s=40,
               color=INK, zorder=3, label="launch")
    burst_point = ecef_to_geodetic(flight.at(flight.burst_time).position_km)
    ax.scatter([float(burst_point.longitude_deg[0])],
               [float(burst_point.latitude_deg[0])], s=40, marker="^",
               color=ACCENT, zorder=3, label="burst")
    ax.scatter([landing.longitude_deg], [landing.latitude_deg], s=60,
               marker="X", color=ACCENT, zorder=3, label="landing")
    ax.scatter([car.longitude_deg], [car.latitude_deg], s=40, marker="s",
               color=COOL, zorder=3, label="chase car")
    ax.set_xlabel("longitude [deg]")
    ax.set_ylabel("latitude [deg]")
    ax.set_title("ground track (placeholder wind)", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=4)
    # True scale: one degree of longitude is cos(latitude) of one degree of
    # latitude on the ground, and a map that ignores that lies about the drift.
    ax.set_aspect(1.0 / math.cos(math.radians(float(launch.latitude_deg))))
    # Include the chase car in the extent, or the one marker the driver cares
    # about ends up outside the panel.
    lats = np.concatenate([np.asarray(ground.latitude_deg), [car.latitude_deg]])
    lat_mid = float((lats.max() + lats.min()) / 2)
    lat_half = max(float(lats.max() - lats.min()) * 0.6, 0.03)
    ax.set_ylim(lat_mid - lat_half, lat_mid + lat_half)

    # Look angles from the chase car.
    ax = ax_look
    ax.plot(minutes, chase.look.elevation_deg, color=COOL, lw=1.5,
            label="elevation")
    ax.axhline(math.degrees(car.horizon.minimum_elevation), color=INK, lw=0.9,
               ls="--")
    ax.set_ylabel("elevation from chase car [deg]")
    ax.set_xlabel("minutes from launch")
    twin = ax.twinx()
    twin.plot(minutes, chase.look.range_km, color=MUTED, lw=1.2, ls=":")
    twin.set_ylabel("slant range [km]", color=MUTED)
    twin.tick_params(axis="y", colors=MUTED)
    twin.grid(False)
    for when, kind in chase.horizon_crossings:
        ax.axvline((when - flight.start).total_seconds() / 60.0,
                   color=ACCENT, lw=0.9, ls=":")
    ax.legend(frameon=False, fontsize=8, loc="upper left")

    # Link margin.
    ax = ax_margin
    if chase.link is not None:
        ax.plot(minutes, chase.link.margin_db, color=ACCENT, lw=1.6)
        ax.fill_between(minutes, 0.0, chase.link.margin_db,
                        where=chase.link.margin_db >= 0.0,
                        color=ACCENT, alpha=0.12, lw=0)
    ax.axhline(0.0, color=INK, lw=1.0)
    ax.set_ylabel("LoRa SF9 link margin [dB]")
    ax.set_xlabel("minutes from launch")
    horizon = float(radio_horizon_km(car.altitude_m, flight.apogee[1]))
    ax.set_title(f"radio horizon at burst: {horizon:.0f} km geometric",
                 loc="left", fontsize=11)

    # Atmosphere: the thing that sets the whole flight profile.
    ax = ax_atmos
    heights = np.linspace(0.0, 32000.0, 400)
    ax.plot(np.asarray(density_ratio(heights)) * 100.0, heights / 1000.0,
            color=COOL, lw=1.5)
    ax.set_xlabel("density [% of sea level]")
    ax.set_ylabel("altitude [km]")
    ax.set_xscale("log")
    ax.set_title("why descent is fast at the top", loc="left", fontsize=11,
                 pad=34)
    descent = profile.descent_rate_m_s(heights)
    twin = ax.twiny()
    twin.plot(descent, heights / 1000.0, color=ACCENT, lw=1.5, ls="--")
    twin.set_xlabel("descent rate under canopy [m/s]", color=ACCENT)
    twin.tick_params(axis="x", colors=ACCENT)
    twin.grid(False)

    fig.text(0.01, 0.005,
             "Placeholder wind profile, chase position and radio parameters. "
             "Every look angle, horizon crossing and margin below the "
             "trajectory is the satellite code, unchanged.",
             fontsize=7.5, color=MUTED)
    fig.subplots_adjust(left=0.07, right=0.94, top=0.95, bottom=0.075)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print()
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

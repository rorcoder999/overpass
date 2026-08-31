"""Plot link margin and Doppler across a pass.

    python scripts/link_profile.py [--preset uhf-9k6]

Writes ``dev_plots/link_profile.png``.

This is the headline output of the link budget, and the reason it is swept
rather than evaluated at closest approach: the question an operator asks is
not "does this link close" but "when during this pass can I use it". A pass
with 6 dB at TCA and nothing at the edges is a short contact inside a long
pass, and only a curve says so.

The comparison line is the argument for circular polarisation, drawn rather
than asserted. The same link with a linear ground antenna has *higher* peak
margin -- a linear Yagi has about 1.5 dB more gain than the crossed pair that
makes it circular -- and is still worse, because Faraday rotation drives it
through nulls partway through the pass. A budget that charged a flat 3 dB for
polarisation would rank these two the wrong way round.
"""

from __future__ import annotations

import argparse
import math
import sys
import warnings
from datetime import timedelta
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from overpass.ingest.sources import load_local                        # noqa: E402
from overpass.link import PRESETS, doppler_curve, sweep_pass          # noqa: E402
from overpass.link.losses import (                                    # noqa: E402
    faraday_polarisation_loss_statistics,
)
from overpass.observe import Station, find_passes, look_angles        # noqa: E402
from overpass.propagate.sgp4_wrapper import SGP4Propagator            # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ELEMENTS = ROOT / "tests" / "fixtures" / "iss_2026.tle"
OUTPUT = ROOT / "dev_plots" / "link_profile.png"

INK = "#1b1f23"
MUTED = "#8a9199"
GRID = "#dfe3e6"
ACCENT = "#c8501e"
COOL = "#2f6f8f"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--elements", type=Path, default=ELEMENTS)
    parser.add_argument("--preset", default="uhf-9k6")
    parser.add_argument("--compare", default="uhf-9k6-linear")
    parser.add_argument("--samples", type=int, default=241)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()

    warnings.simplefilter("ignore")
    elements = load_local(args.elements)[0]
    propagator = SGP4Propagator(elements, warn_on_stale=False)
    station = Station.from_degrees("Test Site (PLACEHOLDER)",
                                   12.9716, 77.5946, 920.0, horizon=5.0)

    passes = find_passes(propagator, station, elements.epoch,
                         elements.epoch + timedelta(days=1), twilight=None)
    best = max(passes, key=lambda p: p.max_elevation.elevation_deg)

    primary = PRESETS[args.preset]()
    comparison = PRESETS[args.compare]() if args.compare else None

    profile = sweep_pass(primary, propagator, station, best, samples=args.samples)
    other = (sweep_pass(comparison, propagator, station, best,
                        samples=args.samples) if comparison else None)

    span = (best.los.time - best.aos.time).total_seconds()
    times = [best.aos.time + timedelta(seconds=span * i / (args.samples - 1))
             for i in range(args.samples)]
    angles = look_angles(propagator.at_many(times), station)
    doppler = doppler_curve(angles, primary.frequency_hz)
    minutes = np.array([(t - best.aos.time).total_seconds() / 60.0
                        for t in profile.times])

    print()
    print(f"{elements.name}  {best.summary()}")
    print(f"station: {station}")
    print()
    print(f"{args.preset:16} {profile.summary()}")
    if other:
        print(f"{args.compare:16} {other.summary()}")
    print()
    print(doppler.summary())
    print("  " + doppler.channel_verdict(15e3))
    print()
    print("At closest approach:")
    print(primary.evaluate(best.tca.range_km,
                           best.max_elevation.elevation).table())
    stats = faraday_polarisation_loss_statistics(primary.frequency_hz)
    print()
    print(f"If both ends were linear at {primary.frequency_hz / 1e6:.1f} MHz:")
    print(f"  {stats}")
    print(f"  {stats.note}")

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
    fig, axes = plt.subplots(3, 1, figsize=(9.5, 10.5), sharex=True)

    ax = axes[0]
    ax.plot(minutes, profile.margin_db, color=ACCENT, lw=1.8,
            label=f"{args.preset} (circular ground antenna)")
    ax.fill_between(minutes, profile.threshold_db, profile.margin_db,
                    where=profile.margin_db >= profile.threshold_db,
                    color=ACCENT, alpha=0.12, lw=0)
    if other is not None:
        ax.plot(minutes, other.margin_db, color=COOL, lw=1.3, ls="--",
                label=f"{args.compare} (linear, +1.5 dB gain)")
    ax.axhline(profile.threshold_db, color=INK, lw=1.0)
    ax.set_ylabel("link margin [dB]")
    ax.set_title(
        f"{elements.name}: {best.aos.time.strftime('%Y-%m-%d %H:%M')} UTC, "
        f"max el {best.max_elevation.elevation_deg:.0f} deg",
        loc="left", fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=8, loc="lower center")

    ax = axes[1]
    ax.plot(minutes, np.rad2deg(profile.elevation_rad), color=INK, lw=1.4,
            label="elevation")
    ax.set_ylabel("elevation [deg]")
    twin = ax.twinx()
    twin.plot(minutes, profile.range_km, color=MUTED, lw=1.2, ls=":")
    twin.set_ylabel("slant range [km]", color=MUTED)
    twin.tick_params(axis="y", colors=MUTED)
    twin.grid(False)
    ax.legend(frameon=False, fontsize=8, loc="upper left")

    ax = axes[2]
    ax.plot(minutes, doppler.shift_hz / 1e3, color=ACCENT, lw=1.6)
    ax.axhline(0.0, color=MUTED, lw=0.8)
    ax.set_ylabel(f"Doppler [kHz] at\n{primary.frequency_hz / 1e6:.1f} MHz",
                  fontsize=9)
    ax.set_xlabel("minutes from AOS")
    ax.annotate(f"peak slope {doppler.max_rate_hz_s:.0f} Hz/s at closest approach",
                xy=(0.98, 0.08), xycoords="axes fraction", ha="right",
                fontsize=8, color=MUTED)

    fig.text(0.01, 0.005,
             "Placeholder station and radio parameters -- see "
             "overpass/link/presets.py.", fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print()
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

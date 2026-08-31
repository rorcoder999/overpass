"""Plot how far the educational propagators drift from reference SGP4.

    python scripts/divergence.py [--tle PATH] [--hours 24]

Writes ``dev_plots/divergence.png`` and prints the same numbers as a table.

This is the artifact that shows what SGP4 is actually for. Three curves, three
different physical causes:

* **Two-body** diverges fastest, dominated by nodal regression -- the orbit
  plane is fixed in the two-body model and moves about 5 degrees a day in
  reality.
* **J2 secular** removes most of that, and what is left is drag (which changes
  the mean motion, so the error grows roughly quadratically along-track) plus
  every short-period term neither model has.
* **Both** start with a non-zero offset at t=0, because SGP4 mean elements are
  not osculating elements. That vertical intercept is not a bug; it is the
  short-period correction SGP4 applies at epoch and a Keplerian model does not.

The along-track / cross-track / radial decomposition in the second panel makes
the causes separable by eye: cross-track error is the orbit plane being in the
wrong place, along-track error is the satellite being at the wrong place along
a nearly-right orbit.
"""

from __future__ import annotations

import argparse
import sys
from datetime import timedelta
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from overpass.ingest.sources import load_local                      # noqa: E402
from overpass.propagate.frames import subpoint                      # noqa: E402
from overpass.propagate.j2 import J2SecularPropagator               # noqa: E402
from overpass.propagate.kepler import TwoBodyPropagator             # noqa: E402
from overpass.propagate.sgp4_wrapper import SGP4Propagator          # noqa: E402

DEFAULT_TLE = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "iss.tle"
OUTPUT = Path(__file__).resolve().parents[1] / "dev_plots" / "divergence.png"

# Ground-station console palette: one accent, everything else muted.
INK = "#1b1f23"
MUTED = "#8a9199"
GRID = "#dfe3e6"
ACCENT = "#c8501e"
COOL = "#2f6f8f"


def rsw_components(reference_r, reference_v, other_r):
    """Decompose a position error into radial / along-track / cross-track.

    The RSW (or RIC) frame is the natural one for orbit error: R points away
    from the Earth, W along the orbit normal, S completes the triad roughly
    along the velocity.
    """
    error = other_r - reference_r
    radial_hat = reference_r / np.linalg.norm(reference_r, axis=1)[:, None]
    normal = np.cross(reference_r, reference_v)
    cross_hat = normal / np.linalg.norm(normal, axis=1)[:, None]
    along_hat = np.cross(cross_hat, radial_hat)
    return (np.einsum("ij,ij->i", error, radial_hat),
            np.einsum("ij,ij->i", error, along_hat),
            np.einsum("ij,ij->i", error, cross_hat))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tle", type=Path, default=DEFAULT_TLE)
    parser.add_argument("--hours", type=float, default=24.0)
    parser.add_argument("--step-minutes", type=float, default=2.0)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()

    elements = load_local(args.tle)[0]
    epoch = elements.epoch
    n = int(args.hours * 60.0 / args.step_minutes) + 1
    times = [epoch + timedelta(minutes=i * args.step_minutes) for i in range(n)]
    hours = np.array([(t - epoch).total_seconds() / 3600.0 for t in times])

    reference = SGP4Propagator(elements, warn_on_stale=False).at_many(times)
    two_body = TwoBodyPropagator(elements).at_many(times)
    with_j2 = J2SecularPropagator(elements).at_many(times)

    err_2b = np.linalg.norm(reference.position_km - two_body.position_km, axis=1)
    err_j2 = np.linalg.norm(reference.position_km - with_j2.position_km, axis=1)

    r_j2, s_j2, w_j2 = rsw_components(reference.position_km,
                                      reference.velocity_km_s,
                                      with_j2.position_km)
    _, _, w_2b = rsw_components(reference.position_km,
                                reference.velocity_km_s,
                                two_body.position_km)

    ground_ref = subpoint(reference)
    ground_j2 = subpoint(with_j2)
    ground_2b = subpoint(two_body)

    def ground_error_km(a, b):
        """Great-circle distance between two sub-points, spherical is fine here."""
        dlon = b.longitude - a.longitude
        c = np.arccos(np.clip(
            np.sin(a.latitude) * np.sin(b.latitude)
            + np.cos(a.latitude) * np.cos(b.latitude) * np.cos(dlon), -1.0, 1.0))
        return 6371.0 * c

    # --- table ---------------------------------------------------------
    name = elements.name or f"NORAD {elements.norad_id}"
    print(f"\n{name}  epoch {epoch.isoformat()}  "
          f"i={elements.inclination_deg:.4f} deg  e={elements.eccentricity:.7f}")
    print(f"{'hours':>7} {'two-body km':>13} {'J2 km':>11} "
          f"{'J2 along km':>12} {'J2 cross km':>12} {'J2 ground km':>13}")
    print("-" * 74)
    for h in (0.0, 1.0, 3.0, 6.0, 12.0, args.hours):
        i = int(np.argmin(np.abs(hours - h)))
        print(f"{hours[i]:7.2f} {err_2b[i]:13.3f} {err_j2[i]:11.3f} "
              f"{s_j2[i]:12.3f} {w_j2[i]:12.3f} "
              f"{ground_error_km(ground_ref, ground_j2)[i]:13.3f}")

    # --- plot ----------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "monospace",
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "figure.facecolor": "white",
    })

    fig, axes = plt.subplots(3, 1, figsize=(9.5, 10.5), sharex=True)

    ax = axes[0]
    ax.semilogy(hours, np.maximum(err_2b, 1e-3), color=MUTED, lw=1.6,
                label="two-body (mine)")
    ax.semilogy(hours, np.maximum(err_j2, 1e-3), color=ACCENT, lw=1.6,
                label="two-body + J2 secular (mine)")
    ax.axhline(err_2b[0], color=COOL, lw=0.8, ls=":",
               label=f"offset at epoch ({err_2b[0]:.1f} km): mean vs osculating")
    ax.set_ylabel("position error vs SGP4 [km]")
    ax.set_title(f"{name}: divergence from reference SGP4", loc="left",
                 fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=8, loc="lower right")

    # The two-body cross-track term is five times larger than anything the J2
    # model gets wrong, so it needs its own axis or it flattens the panel.
    ax = axes[1]
    ax.plot(hours, s_j2, color=ACCENT, lw=1.4, label="along-track (J2)")
    ax.plot(hours, w_j2, color=COOL, lw=1.4, label="cross-track (J2)")
    ax.plot(hours, r_j2, color=INK, lw=1.0, label="radial (J2)")
    ax.axhline(0.0, color=MUTED, lw=0.8)
    ax.set_ylabel("J2 error component [km]")

    twin = ax.twinx()
    twin.plot(hours, w_2b, color=MUTED, lw=1.1, ls="--")
    twin.set_ylabel("two-body cross-track [km]", color=MUTED)
    twin.tick_params(axis="y", colors=MUTED)
    twin.grid(False)

    handles, labels = ax.get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color=MUTED, lw=1.1, ls="--"))
    labels.append("cross-track (two-body, right axis):\nthe node not regressing")
    ax.legend(handles, labels, frameon=False, fontsize=8, loc="upper left",
              ncol=2)

    ax = axes[2]
    ax.semilogy(hours, np.maximum(ground_error_km(ground_ref, ground_2b), 1e-3),
                color=MUTED, lw=1.6, label="two-body")
    ax.semilogy(hours, np.maximum(ground_error_km(ground_ref, ground_j2), 1e-3),
                color=ACCENT, lw=1.6, label="two-body + J2")
    ax.set_ylabel("sub-point error [km]")
    ax.set_xlabel("hours from element-set epoch")
    ax.legend(frameon=False, fontsize=8, loc="lower right")

    fig.text(0.01, 0.005,
             "Educational propagators only. All reported answers use reference "
             "SGP4 (CLAUDE.md rule 2).",
             fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.02, 1, 1))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

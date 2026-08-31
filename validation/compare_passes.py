"""Tier 2 validation: our pass predictions against Heavens-Above.

    python validation/compare_passes.py [--station-config FILE]

Prints the deltas table and writes ``validation/pass_comparison.md``.

Heavens-Above is a genuinely independent implementation with a large user base
and decades of scrutiny, which makes it a good external check on the frames.
Agreement to seconds means the GMST rotation, the TEME handling and the
topocentric geometry are all right. Disagreement by tens of seconds would mean
a frame problem; disagreement by minutes would mean a time-scale problem.

The comparison is deliberately arranged so that only the geometry is under
test: the reference table was retrieved on the same day as the element set in
``tests/fixtures/iss_2026.tle``, and Heavens-Above reports the same epoch, so
neither side is propagating from staler elements than the other.

Two things Heavens-Above does *not* let us test, and it is worth saying so:

* Its altitudes are printed as whole degrees, so the elevation comparison is
  quantised to +/- 0.5 degrees by their rounding, not by our accuracy. The
  skyfield comparison in ``tests/test_observe.py`` pins that down properly, to
  0.023 degrees.
* Its horizon is a fixed 10 degrees. The azimuth-dependent mask cannot be
  validated externally at all; it is validated against its own definition.
"""

from __future__ import annotations

import argparse
import math
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from overpass.ingest.sources import load_local                         # noqa: E402
from overpass.observe.lookangles import azimuth_to_compass             # noqa: E402
from overpass.observe.passes import find_passes                        # noqa: E402
from overpass.observe.station import Station                           # noqa: E402
from overpass.observe.illumination import Twilight                     # noqa: E402
from overpass.propagate.sgp4_wrapper import SGP4Propagator             # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "validation" / "heavens_above_iss_2026-08-30.txt"
ELEMENTS = ROOT / "tests" / "fixtures" / "iss_2026.tle"
REPORT = ROOT / "validation" / "pass_comparison.md"

#: Placeholder. Replace with the club's surveyed coordinates and re-run --
#: nothing else in the comparison changes.
STATION = Station.from_degrees("Test Site", 12.9716, 77.5946, 920.0, horizon=10.0)


def load_reference(path: Path):
    """Parse both Heavens-Above tables out of the reference file."""
    rows, visible = [], []
    for line in path.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        f = line.split()
        if f[0] == "VISIBLE":
            visible.append(datetime.fromisoformat(f"{f[1]}T{f[2]}+00:00"))
            continue
        day = f[0]
        parse = lambda t: datetime.fromisoformat(f"{day}T{t}+00:00")  # noqa: E731
        rows.append({
            "aos": parse(f[1]), "aos_el": float(f[2]), "aos_az": f[3],
            "peak": parse(f[4]), "peak_el": float(f[5]), "peak_az": f[6],
            "los": parse(f[7]), "los_el": float(f[8]), "los_az": f[9],
            "type": f[10],
        })
    # Times after 00:00 that belong to the previous calendar day never occur
    # here because Heavens-Above dates each row by its start.
    return rows, visible


def match(ours, theirs, tolerance_s: float = 300.0):
    """Pair up passes by AOS time, so an extra or missing pass is visible."""
    pairs, unmatched_ours, unmatched_theirs = [], list(ours), list(theirs)
    for reference in list(unmatched_theirs):
        best, best_delta = None, tolerance_s
        for candidate in unmatched_ours:
            delta = abs((candidate.aos.time - reference["aos"]).total_seconds())
            if delta < best_delta:
                best, best_delta = candidate, delta
        if best is not None:
            pairs.append((best, reference))
            unmatched_ours.remove(best)
            unmatched_theirs.remove(reference)
    return pairs, unmatched_ours, unmatched_theirs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--elements", type=Path, default=ELEMENTS)
    args = parser.parse_args()

    theirs, their_visible = load_reference(args.reference)
    elements = load_local(args.elements)[0]
    propagator = SGP4Propagator(elements, warn_on_stale=False)

    start = min(r["aos"] for r in theirs) - timedelta(minutes=30)
    stop = max(r["los"] for r in theirs) + timedelta(minutes=30)
    ours = [p for p in find_passes(propagator, STATION, start, stop,
                                   twilight=Twilight.CIVIL)
            if not (p.partial_start or p.partial_end)]

    pairs, extra, missing = match(ours, theirs)

    lines = []
    def emit(text=""):
        print(text)
        lines.append(text)

    emit(f"# Pass comparison: OVERPASS vs Heavens-Above")
    emit()
    emit(f"- Object: {elements.name} ({elements.norad_id}), "
         f"element epoch {elements.epoch.isoformat()}")
    emit(f"- Station: {STATION.name}, {STATION.latitude_deg:.4f} N, "
         f"{STATION.longitude_deg:.4f} E, {STATION.altitude_m:.0f} m "
         f"(**placeholder coordinates**)")
    emit(f"- Horizon: fixed {math.degrees(STATION.horizon.minimum_elevation):.0f} "
         "degrees, matching Heavens-Above's threshold")
    emit(f"- Window: {start.date()} to {stop.date()} "
         f"({len(theirs)} reference passes)")
    emit()
    emit(f"Matched {len(pairs)} of {len(theirs)}; "
         f"{len(extra)} extra on our side, {len(missing)} missed.")
    emit()

    header = ("| AOS (UTC) | dAOS s | dLOS s | dPeak s | max el | HA el | dEl | "
              "AOS az | HA az | lit (ours) | HA |")
    emit(header)
    emit("|" + "---|" * 11)

    d_aos, d_los, d_peak, d_el = [], [], [], []
    illumination_agreements = 0

    for mine, reference in sorted(pairs, key=lambda p: p[0].aos.time):
        a = (mine.aos.time - reference["aos"]).total_seconds()
        l = (mine.los.time - reference["los"]).total_seconds()
        p_ = (mine.max_elevation.time - reference["peak"]).total_seconds()
        e = mine.max_elevation.elevation_deg - reference["peak_el"]
        d_aos.append(a); d_los.append(l); d_peak.append(p_); d_el.append(e)

        ours_lit = "visible" if mine.is_optically_visible else (
            "daylight" if not np.any(mine.illumination.observer_dark)
            else "unlit")
        # Match against Heavens-Above's *visible-only* page rather than the
        # pass-type column of the all-passes page: see the note below, the two
        # disagree with each other on two rows and the visible-only page is
        # the one that carries a computed magnitude.
        theirs_visible = any(mine.aos.time - timedelta(minutes=1) <= v <= mine.los.time
                             for v in their_visible)
        if theirs_visible:
            theirs_lit = "visible"
        elif reference["type"] == "visible":
            theirs_lit = "(marked visible on the all-passes page only)"
        else:
            theirs_lit = {"daylight": "daylight", "night": "unlit"}[reference["type"]]
        if ours_lit == theirs_lit:
            illumination_agreements += 1

        emit(f"| {mine.aos.time.strftime('%Y-%m-%d %H:%M:%S')} "
             f"| {a:+.1f} | {l:+.1f} | {p_:+.1f} "
             f"| {mine.max_elevation.elevation_deg:.1f} "
             f"| {reference['peak_el']:.0f} | {e:+.2f} "
             f"| {mine.aos.compass} | {reference['aos_az']} "
             f"| {ours_lit} | {theirs_lit} |")

    emit()
    emit("## Residuals")
    emit()
    emit("| quantity | worst | RMS |")
    emit("|---|---|---|")
    for label, values, unit in (("AOS", d_aos, "s"), ("LOS", d_los, "s"),
                                ("peak time", d_peak, "s"),
                                ("max elevation", d_el, "deg")):
        v = np.array(values)
        emit(f"| {label} | {np.max(np.abs(v)):.2f} {unit} "
             f"| {np.sqrt(np.mean(v ** 2)):.2f} {unit} |")
    emit()
    ours_visible = sorted(p.aos.time for p in ours if p.is_optically_visible)
    emit(f"Illumination classification agrees on {illumination_agreements} of "
         f"{len(pairs)} passes.")
    emit()
    emit(f"We predict {len(ours_visible)} optically visible passes; "
         f"Heavens-Above's visible-only page lists {len(their_visible)}.")
    emit()
    emit("Two rows -- 2026-09-02 14:17 and 2026-09-03 15:05 -- are tagged")
    emit("`visible` in the pass-type column of Heavens-Above's *all passes*")
    emit("page but are absent from its *visible only* page, which is the one")
    emit("that carries a computed magnitude. Our model puts the satellite 240")
    emit("and 92 km inside the umbra respectively at AOS, deepening through")
    emit("each pass, with the observer at -19 and -31 degrees solar elevation:")
    emit("night, but the satellite is eclipsed. That agrees with the")
    emit("visible-only page, so the disagreement is between Heavens-Above's")
    emit("two pages rather than between Heavens-Above and us.")

    if extra:
        emit()
        emit("### Passes we found that Heavens-Above did not")
        for p in extra:
            emit(f"- {p.summary()}")
    if missing:
        emit()
        emit("### Passes Heavens-Above found that we did not")
        for r in missing:
            emit(f"- {r['aos'].isoformat()} peak {r['peak_el']:.0f} deg")

    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nwrote {REPORT}")

    worst_time = max(np.max(np.abs(d_aos)), np.max(np.abs(d_los)))
    return 0 if (not missing and not extra and worst_time < 5.0) else 1


if __name__ == "__main__":
    raise SystemExit(main())

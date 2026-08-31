# OVERPASS

Satellite pass planner and link budget tool for a club ground station.
TLE/OMM ingest, reference SGP4 with correct frame handling, ground tracks,
station look angles against a real horizon mask, pass prediction, and an
elevation-swept link budget that produces an actual margin number.

**Status: phases 1-5 complete.** Ingest, propagation, observation geometry, the
link budget and balloon mode are done; the first three are validated against two
independent implementations. The UI is not yet written.

```
overpass/
├── ingest/        TLE (fixed-column), OMM (JSON/XML), cached catalogue clients   [done]
├── propagate/     reference SGP4, TEME→PEF→ITRF→geodetic, educational Kepler/J2  [done]
├── observe/       look angles, horizon mask, pass finding, illumination          [done]
├── link/          EIRP→margin, elevation-swept, Doppler                          [done]
├── balloon/       non-orbital reuse of the same geometry                         [phase 5]
├── ui/            ground-station console                                         [phase 6]
└── tests/
```

## Getting started

```bash
python -m venv .venv && .venv/Scripts/python -m pip install -e ".[test]"
```

```bash
.venv/Scripts/python -m pytest -q
```

```bash
.venv/Scripts/python scripts/divergence.py
```

```bash
.venv/Scripts/python scripts/link_profile.py
```

```bash
.venv/Scripts/python scripts/balloon_flight.py
```

```bash
.venv/Scripts/python validation/compare_passes.py
```

## The three things this gets right that most pass predictors don't

**1. SGP4 outputs TEME, not J2000.** Propagating and then treating the state
vector as inertial-J2000 gives ground tracks that are visibly offset and look
angles quietly wrong by degrees. Here every state vector carries its frame in
its *type* — `TEMEState`, `PEFState`, `ITRFState` — and the geodetic conversion
refuses anything that is not `ITRFState`. There is no way to construct an
untagged state and no way to relabel one without going through a conversion.

`tests/test_frames.py` cross-checks the whole TEME→ITRF chain against
skyfield, an entirely separate implementation, and pins the residual to
double-precision noise. It also asserts the size of the bug being prevented:
skipping the GMST rotation puts the sub-point more than 30 degrees of longitude
out.

**2. TLE epoch age is a first-class field.** Every propagation result carries
`epoch_age_days` per sample and a `fresh` / `aging` / `stale` band, with
warnings past 3 and 7 days. Nothing propagates silently from a three-week-old
element set.

**3. Catalogue access is considerate by construction.** Every HTTP request goes
through one client that consults a TTL disk cache first and a rate limiter
second. The rate limiter's state lives on disk, so restarting the process — the
usual way accidental hammering happens — does not reset the clock, and the
cache refuses any TTL under five minutes so a polling loop cannot be written by
accident.

**4. The link budget is swept across the pass, and the polarisation term is
honest.** See below — it is the part most amateur trackers don't do at all.

**Bonus, which falls out of the mask being azimuth-dependent:** a surveyed
skyline splits one physical pass into the two observing windows the operator
actually gets, tagged as one pass.

## Validation

| Tier | What | Status |
|---|---|---|
| 1 | Vallado's SGP4 verification cases | **684 state vectors, all within the published 2e-7 km / 2e-7 km/s tolerance** (worst residual 1.6e-7 km) |
| 2 | Frame chain vs skyfield | **GMST to 1e-11 rad; TEME→ITRF to micrometres; sub-point to 11 cm given the same UT1** |
| 3a | Pass events vs skyfield's independent finder | **8/8 passes; worst AOS 0.32 s, worst LOS 0.31 s, worst max elevation 0.023 deg** |
| 3b | Pass events vs Heavens-Above | **27/27 passes matched, none extra, none missed; AOS RMS 0.64 s (worst 1.49 s), max-elevation RMS 0.25 deg against their half-degree rounding** |
| 3c | Optical visibility vs Heavens-Above | **9 visible passes predicted, 9 listed, same nine** |
| 4 | GMAT cross-check | phase 7 |
| 5 | Measured Doppler from a recorded pass | phase 7 |

`SGP4-VER.TLE` also turns out to contain three genuinely corrupt lines — the
synthetic error-code entries 33333/33334/33335 had their catalogue numbers
edited by hand without restamping the checksum. The parser rejects exactly
those three and no others, which is a better checksum test than anything
synthetic.

### Time scales, honestly

GMST is a function of UT1, not UTC. This tool defaults DUT1 to zero and treats
UTC as UT1. DUT1 is bounded by 0.9 s (that is what leap seconds are for), which
is 13.5 arcseconds of Earth rotation — about 400 m of ground track at the
equator and well under a hundredth of a degree of azimuth at any realistic
slant range. Entirely adequate for pass planning; nowhere near adequate for
orbit determination. The `EOP` hook takes real DUT1 and polar motion if you
have them, and `tests/test_frames.py` demonstrates that supplying skyfield's
own DUT1 collapses the difference between the two implementations to 11 cm —
which is how you know the residual is the time scale and not the geometry.

Polar motion (xp, yp of a few tenths of an arcsecond, ~10 m at LEO) is
implemented exactly rather than by small-angle approximation, but defaults to
zero.

### Geodetic conversion

Olson's closed-form method on the WGS84 ellipsoid, round-tripping to under a
millimetre from the ground to geostationary altitude. The naive spherical-Earth
shortcut (`alt = |r| - R`) is wrong by more than 10 km of altitude and 0.19
degrees of latitude at mid-latitude; `test_spherical_earth_shortcut_is_wrong_by_tens_of_kilometres`
asserts that as a standing reminder of why the closed form is worth the
twenty lines.

## The link budget

The headline output is margin vs. time with the usable windows identified, not
a single number at closest approach. `scripts/link_profile.py` draws it.

### Polarisation, done properly

This is the term the spec is right that most tools lie about. The general
elliptical-mismatch expression covers every case with one formula, and it
gives the three answers people quote as limits:

| | loss |
|---|---|
| circular to circular, same sense | **0 dB, independent of rotation** |
| circular to linear | 3.01 dB, always |
| linear to linear | −20 log₁₀\|cos Ω\|: 0 dB aligned, 3 dB at 45°, a null at 90° |

Faraday rotation is `Ω = 2.36e4 · B · TEC / f²`. That f⁻² is why this is a
VHF/UHF problem: at 10 TECU it is 36° at 435 MHz, 318° at 145 MHz, and 1.2° at
2.4 GHz. TEC swings by an order of magnitude between quiet night and
solar-maximum afternoon, so linear-to-linear loss is not a constant you can
budget — over a plausible TEC range at 435 MHz the median is 3.4 dB, the 90th
percentile is 16.5 dB, and it exceeds 10 dB a fifth of the time.

`faraday_polarisation_loss_statistics()` therefore returns a distribution and
refuses to return one number. The practical conclusion is not "use the median",
it is "use circular polarisation at one end", which is what every experienced
operator will tell you — drawn rather than asserted in the plot: the linear
ground antenna has 1.5 dB *more* gain and higher peak margin, and is still the
wrong choice, because the nulls break one contact into three.

### Where each loss applies, and where it doesn't

- **Rain** returns exactly `0.0` below 10 GHz with a note saying why (69 cm
  wavelength against millimetre raindrops). Above 10 GHz it raises rather than
  guessing: the P.838 coefficients aren't in this build, and a confidently
  wrong number is worse than a refusal.
- **Gaseous absorption** is modelled (ITU-R P.676-3 Annex 2) and scales with
  air mass, using a spherical shell rather than `1/sin(el)` so it stays finite
  at the horizon — 46 air masses at 0°, not infinity. At 435 MHz that's
  0.017 dB at zenith and 0.77 dB on the deck: worth having, never worth
  arguing about.
- **The 22 GHz water line and the 60 GHz oxygen complex** raise `NotApplicable`
  rather than extrapolating a model that stops being valid at 20 GHz.

### Required Eb/N0 comes from somewhere

Closed forms are **computed**, not tabulated, so they can be checked against
the formula: BPSK/QPSK 9.59 dB at BER 1e-5, coherent FSK exactly 3 dB worse,
non-coherent FSK 13.35, DBPSK 10.34. FEC figures are quoted from CCSDS 130.1-G-3
with the document named. Anything that couldn't be sourced — AFSK/APRS over FM,
which isn't an Eb/N0 problem at all — raises `UnverifiedModCod` telling you to
use your radio's SINAD figure instead. Tabulated coding curves refuse to
interpolate between decades.

LoRa gets its own type, because Semtech specifies it as demodulator SNR in a
bandwidth and forcing that into an Eb/N0 column would look tidy and mean
nothing.

### Two things a single-number budget hides

**Feed loss counted once.** `G/T` uses the *antenna* gain; the feedline is in
`T_sys`. Subtracting it from both is the classic double count, worth about 2 dB
of imaginary margin. There's a test for it.

**Where the LNA sits.** A masthead preamp sees the coax loss after its own
gain; the same preamp in the shack pays for it twice. On a 435 MHz station with
3 dB of coax that's over 2 dB of G/T, and it's the cheapest improvement
available.

## Balloon mode

A high-altitude balloon is not orbiting and never will be, but every question
the ground station asks about it — where do I point, how far, when do I lose
it, will the link close — is answered by the satellite code. That reuse is
structural, not coincidental: `propagate/source.py` defines a `PositionSource`
protocol, and both `SGP4Propagator` and `BalloonTrajectory` satisfy it. The
look-angle engine, the Brent-refined horizon crossings, the link sweep and the
Doppler curve all take either one unchanged, and there are tests asserting each
of those four actually does.

A balloon's natural frame *is* ITRF — it is carried along by the atmosphere,
which is carried along by the Earth — so unlike SGP4 there is no rotation to
get wrong. The frame tag travels with the state anyway, because the consumer
has no business knowing which kind of object it was handed.

What the module adds on top is the physics that only applies below the
Kármán line:

- **ISA atmosphere** to 32 km, matching its published values (−56.5 °C and
  226.3 hPa at the tropopause, 11.7 hPa at 30 km). It refuses to extrapolate
  above 32 km rather than inventing a stratosphere.
- **Burst altitude** computed rather than assumed: the envelope expands as
  ρ<sup>−1/3</sup>, so a 2 m balloon rated to burst at 8 m goes to 29.6 km,
  which is the observed figure.
- **Descent rate** as `1/√ρ`, which is the single most useful thing for a chase
  team to internalise. The payload leaves 30 km at 41 m/s and lands at 5, so
  the descent takes about 40% of the time the ascent did — not the "about the
  same" people assume.
- **Wind drift** integrated layer by layer, interpolating *components* rather
  than bearings so a profile that crosses due north doesn't produce a wind
  blowing south. Layers are entered in the meteorological convention (direction
  the wind comes *from*) and converted, because getting that backwards puts the
  payload the right distance on the wrong side of the launch site.

### A correction from phase 3

`d = 3.57(√h₁ + √h₂)` is the **geometric** horizon — that constant is √(2R)
with the units folded in. I described it in phase 3 as carrying the standard
4/3-Earth refraction assumption. It does not; the refracted coefficient is
4.12, about 15% more range. Both are available, geometric by default, because a
chase plan built on the optimistic number loses the signal early. There's now a
test pinning both constants to their derivations.

The number that surprises people is unchanged: from 30 km the horizon is 618 km
to sea level and 725 km to a chase car on a 900 m plateau. A balloon payload is
in line of sight of most of a small country, which is why 100 mW of LoRa works
and why the chase team's real problem is never range — it's the last few
hundred metres after landing, with the payload on the ground behind a hill,
where the horizon formula says nothing useful at all.

## The educational propagators

`propagate/kepler.py` and `propagate/j2.py` are hand-written and are **never**
used for a reported answer — `tests/test_project_rules.py` enforces that, and
enforces that skyfield never appears in the main path. They exist so the
orbital mechanics is understood rather than imported, and `scripts/divergence.py`
is the artifact:

```
ISS (ZARYA)  epoch 2008-09-20T12:25:40  i=51.6416 deg  e=0.0006703
  hours   two-body km       J2 km  J2 along km  J2 cross km  J2 ground km
--------------------------------------------------------------------------
   0.00         7.536       7.536       -1.032        2.375         2.429
   1.00        20.178      14.297       13.908       -1.152        13.218
   6.00        39.908      23.612       22.572        2.248        21.406
  12.00       164.115      46.039       45.793        1.695        43.360
  24.00       475.440      88.693       88.680       -0.210        84.229
```

Three separate lessons in one table:

* The **7.5 km offset at t = 0** is not an error in either propagator. SGP4
  mean elements are not osculating elements, and that intercept is the
  short-period correction SGP4 applies at epoch and a Keplerian model does not.
* **Two-body reaches 475 km after a day**, and the decomposition shows why: its
  cross-track error swings ±450 km. That is the orbit plane sitting still while
  the real node regresses about 5 degrees per day.
* **J2 removes essentially all of the cross-track error** (0.2 km at 24 h) and
  what remains — 88.7 km, of which 88.7 km is along-track — is drag. Adding one
  closed-form perturbation buys a factor of five, and the residual is a
  different physical effect entirely.

`j2.py` also gets the three results worth being able to state out loud from the
same expressions: nodal regression (why an ISS pass is ~23 minutes earlier each
day), the sun-synchronous inclination near 98 degrees (retrograde, not by
choice), and the critical inclination at 63.4 degrees where perigee stops
rotating (which is why Molniya orbits sit there).

## Dependencies

Python 3.11+ · `sgp4` · numpy · scipy · requests · matplotlib.
`skyfield` is a **test-only** dependency, deliberately, so the frame
cross-check is independent.

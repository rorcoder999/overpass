# OVERPASS — project context

## What this is
A satellite pass planner and link budget tool: TLE/OMM ingest, SGP4 propagation,
ground tracks, station look angles with a real horizon mask, pass prediction, and
elevation-swept link margin. Intended for actual use by an astronomy club ground
station, with a secondary mode for high-altitude balloon payloads.

## Non-negotiable rules

1. **SGP4 outputs TEME, not J2000/GCRF.** Every state vector carries an explicit
   frame tag. Converting TEME→PEF→ITRF via GMST is mandatory before any geodetic
   or topocentric computation. A function that accepts an untagged state vector
   is a bug. Treating SGP4 output as J2000 is THE classic error in this domain —
   the type system should make it impossible.

2. **Do not reimplement SGP4 for production answers.** Use the reference `sgp4`
   package. Hand-written Kepler and J2 propagators go in separate modules,
   clearly labelled as educational, and are compared against the reference rather
   than used in its place.

3. **TLE epoch age is a first-class field** on every propagation result, with
   warnings past 3 days and 7 days. Never propagate silently from a stale epoch.

4. **Parse TLEs by fixed column position**, never by whitespace splitting.
   Validate checksums and reject bad lines loudly. Handle implied decimals
   (eccentricity, BSTAR exponent notation) explicitly.

5. **Pass boundaries are found by root-finding, not sampling.** Coarse sample to
   bracket, then Brent-refine AOS/LOS to sub-second. Sampling alone misses short
   low passes.

6. **The horizon mask is azimuth-dependent by default**, with a scalar minimum
   elevation as a special case. Not a hardcoded 0 degrees.

7. **All external data sources are cached with a TTL and rate-limited.**
   CelesTrak and Space-Track are free services; the client must be considerate by
   construction, not by discipline.

8. **Link budget is swept across the pass**, elevation-dependent. A single
   number at closest approach is not an acceptable output. State clearly when a
   loss term does not apply at the frequency in use rather than adding a
   negligible fudge.

9. Angles in radians internally, degrees only at the boundary. Times as timezone-
   aware UTC internally, never naive datetimes.

## Stack
Python 3.11+ · sgp4 · numpy · scipy · pytest · requests. `skyfield` is a
TEST-ONLY dependency for cross-validation; it must not appear in the main path.

## Testing
Vallado's SGP4 verification cases are the foundational test suite — write them
early, keep them green. Frame conversions are cross-checked against skyfield in
tests only.

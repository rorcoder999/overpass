# Pass comparison: OVERPASS vs Heavens-Above

- Object: ISS (ZARYA) (25544), element epoch 2026-08-30T11:57:48.556224+00:00
- Station: Test Site, 12.9716 N, 77.5946 E, 920 m (**placeholder coordinates**)
- Horizon: fixed 10 degrees, matching Heavens-Above's threshold
- Window: 2026-08-30 to 2026-09-08 (27 reference passes)

Matched 27 of 27; 0 extra on our side, 0 missed.

| AOS (UTC) | dAOS s | dLOS s | dPeak s | max el | HA el | dEl | AOS az | HA az | lit (ours) | HA |
|---|---|---|---|---|---|---|---|---|---|---|
| 2026-08-30 03:19:39 | +0.5 | +0.4 | +0.2 | 56.4 | 56 | +0.40 | NW | NW | daylight | daylight |
| 2026-08-30 16:38:22 | +1.0 | +1.2 | +0.3 | 41.7 | 42 | -0.28 | SW | SW | unlit | unlit |
| 2026-08-31 02:32:19 | +0.2 | +0.5 | +1.2 | 56.8 | 57 | -0.17 | NNW | NNW | daylight | daylight |
| 2026-08-31 15:50:52 | +0.7 | +1.0 | +0.1 | 78.1 | 78 | +0.07 | SSW | SSW | unlit | unlit |
| 2026-09-01 01:45:24 | +0.4 | -0.0 | +0.1 | 24.8 | 25 | -0.19 | N | N | daylight | daylight |
| 2026-09-01 03:23:43 | +0.8 | +0.3 | +1.0 | 11.1 | 11 | +0.14 | WSW | WSW | daylight | daylight |
| 2026-09-01 15:03:51 | +0.8 | +0.8 | +1.0 | 31.4 | 31 | +0.36 | S | S | unlit | unlit |
| 2026-09-02 00:59:16 | +0.7 | +0.0 | +0.3 | 12.4 | 12 | +0.42 | NNE | NNE | daylight | daylight |
| 2026-09-02 02:34:43 | +0.4 | +0.8 | +0.9 | 23.5 | 24 | -0.47 | WNW | WNW | daylight | daylight |
| 2026-09-02 14:17:34 | +0.8 | +0.7 | +0.4 | 14.8 | 15 | -0.23 | SSE | SSE | unlit | (marked visible on the all-passes page only) |
| 2026-09-02 15:53:40 | +0.3 | +1.0 | +0.7 | 19.2 | 19 | +0.25 | W | W | unlit | unlit |
| 2026-09-03 01:46:51 | +0.4 | -0.2 | +0.4 | 55.0 | 55 | -0.01 | NW | NW | daylight | daylight |
| 2026-09-03 15:05:32 | -0.1 | +0.5 | +0.9 | 40.9 | 41 | -0.10 | SW | SW | unlit | (marked visible on the all-passes page only) |
| 2026-09-04 00:59:27 | +0.7 | -0.1 | +0.7 | 58.1 | 58 | +0.06 | NNW | NNW | daylight | daylight |
| 2026-09-04 14:17:59 | +0.2 | +0.2 | -0.1 | 79.7 | 80 | -0.30 | SSW | SSW | visible | visible |
| 2026-09-05 00:12:29 | +0.7 | +0.4 | +0.0 | 25.2 | 25 | +0.16 | N | N | visible | visible |
| 2026-09-05 01:50:55 | +0.6 | +0.5 | +0.5 | 10.9 | 11 | -0.09 | WSW | WSW | daylight | daylight |
| 2026-09-05 13:30:54 | +0.8 | +0.9 | +0.1 | 31.9 | 32 | -0.07 | S | S | visible | visible |
| 2026-09-05 23:26:17 | +0.7 | +0.4 | +0.6 | 12.6 | 13 | -0.44 | NNE | NNE | visible | visible |
| 2026-09-06 01:01:47 | -0.4 | +0.2 | +0.7 | 23.1 | 23 | +0.13 | WNW | WNW | daylight | daylight |
| 2026-09-06 12:44:33 | +0.8 | +0.3 | +0.7 | 15.0 | 15 | +0.01 | SSE | SSE | daylight | daylight |
| 2026-09-06 14:20:42 | +0.5 | +0.4 | +0.0 | 19.0 | 19 | +0.04 | W | W | visible | visible |
| 2026-09-07 00:13:52 | +0.1 | +0.3 | +0.5 | 54.0 | 54 | -0.00 | NW | NW | visible | visible |
| 2026-09-07 13:32:31 | +1.5 | +1.0 | +0.4 | 40.4 | 40 | +0.37 | SW | SW | visible | visible |
| 2026-09-07 23:26:25 | +0.3 | +0.3 | +1.2 | 58.9 | 59 | -0.08 | NNW | NNW | visible | visible |
| 2026-09-08 12:44:54 | +0.6 | +0.3 | +0.7 | 80.8 | 81 | -0.20 | SSW | SSW | daylight | daylight |
| 2026-09-08 22:39:24 | +0.1 | +0.6 | +0.9 | 25.4 | 25 | +0.38 | N | N | visible | visible |

## Residuals

| quantity | worst | RMS |
|---|---|---|
| AOS | 1.49 s | 0.64 s |
| LOS | 1.22 s | 0.59 s |
| peak time | 1.17 s | 0.64 s |
| max elevation | 0.47 deg | 0.25 deg |

Illumination classification agrees on 25 of 27 passes.

We predict 9 optically visible passes; Heavens-Above's visible-only page lists 9.

Two rows -- 2026-09-02 14:17 and 2026-09-03 15:05 -- are tagged
`visible` in the pass-type column of Heavens-Above's *all passes*
page but are absent from its *visible only* page, which is the one
that carries a computed magnitude. Our model puts the satellite 240
and 92 km inside the umbra respectively at AOS, deepening through
each pass, with the observer at -19 and -31 degrees solar elevation:
night, but the satellite is eclipsed. That agrees with the
visible-only page, so the disagreement is between Heavens-Above's
two pages rather than between Heavens-Above and us.

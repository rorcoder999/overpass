# Test fixtures

| File | What it is | Why it's here |
|---|---|---|
| `SGP4-VER.TLE` | Vallado's SGP4 verification element sets, shipped with the `sgp4` package | Tier 1 validation. Includes blank international designators, e = 0.995, negative BSTARs, and three genuinely bad checksums (33333/33334/33335, whose catalogue numbers were hand-edited without restamping). |
| `tcppver.out` | The published state vectors for the above | Tier 1 expected values, compared to 2e-7 km / 2e-7 km/s. |
| `iss.tle` | The CelesTrak documentation ISS example, epoch 2008-09-20 | Parser reference. Deliberately has a **negative** first derivative and a **negative** BSTAR — the two fields a whitespace-splitting parser mangles. Also a real element set for the frame and pass comparisons. |
| `iss_omm.json`, `iss_omm.xml` | The same element set as CCSDS OMM | Proves TLE and OMM ingest produce identical `MeanElements`, so everything downstream is format-agnostic. |
| `iss_2026.tle` | ISS, fetched from CelesTrak 2026-08-30 | A modern epoch (the 2008 one exercises a different two-digit-year branch) and, unlike the 2008 set, a week that actually contains optically visible passes from a low-latitude station. |
| `alpha5.tle` | `iss.tle` with the catalogue number rewritten as `T2039` | Alpha-5 decoding, checksums restamped. |
| `bad_checksum.tle` | `iss.tle` with line 1's checksum digit incremented | The rejection path. |
| `mismatched_ids.tle` | Line 1 and line 2 from different objects | Catches two lines that were never one element set. |

Fixtures are static on purpose. Nothing in the test suite touches the network.

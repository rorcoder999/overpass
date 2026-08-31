"""OVERPASS -- satellite pass planner and link budget tool.

Layers, in dependency order: :mod:`overpass.ingest` (TLE/OMM element sets),
:mod:`overpass.propagate` (SGP4 and the TEME->ITRF->geodetic frame chain),
:mod:`overpass.observe` (station geometry and pass finding),
:mod:`overpass.link` (link budget), :mod:`overpass.balloon` (the non-orbital
reuse of the same geometry), :mod:`overpass.ui`.

The project's non-negotiable rules live in CLAUDE.md at the repository root;
the first of them is that SGP4 emits TEME and every state vector says so.
"""

__version__ = "0.1.0"

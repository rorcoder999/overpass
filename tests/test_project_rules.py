"""Tests for the project rules in CLAUDE.md that code review alone would miss.

These are cheap and they catch the kind of drift that only shows up months
later, when someone "just needs skyfield for one thing" in the main path and
the cross-validation quietly stops being independent.
"""

import ast
from pathlib import Path

import pytest

PACKAGE = Path(__file__).resolve().parents[1] / "overpass"


def _imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module.split(".")[0])
    return names


def test_skyfield_is_never_imported_by_the_package():
    """CLAUDE.md: skyfield is a TEST-ONLY cross-validation dependency.

    If the frame code ever imports it, the frame tests stop being an
    independent check and start comparing skyfield to skyfield.
    """
    offenders = [p.relative_to(PACKAGE).as_posix()
                 for p in PACKAGE.rglob("*.py")
                 if "skyfield" in _imported_modules(p)]
    assert offenders == [], f"skyfield imported in the main path: {offenders}"


def test_educational_propagators_are_not_imported_by_the_production_path():
    """kepler and j2 must stay off the answer path (CLAUDE.md rule 2)."""
    production = [p for p in PACKAGE.rglob("*.py")
                  if p.name not in ("kepler.py", "j2.py")]
    offenders = []
    for path in production:
        text = path.read_text(encoding="utf-8")
        tree = ast.parse(text, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module in (
                    "kepler", "j2", ".kepler", ".j2",
                    "overpass.propagate.kepler", "overpass.propagate.j2"):
                offenders.append(path.relative_to(PACKAGE).as_posix())
    # j2 legitimately builds on kepler's element-to-state maths; nothing else
    # may reach for either.
    assert offenders == [], offenders


def test_every_module_docstring_exists():
    missing = [p.relative_to(PACKAGE).as_posix() for p in PACKAGE.rglob("*.py")
               if ast.get_docstring(ast.parse(p.read_text(encoding="utf-8"))) is None]
    assert missing == []


def test_no_naive_datetime_constructors_in_the_package():
    """CLAUDE.md rule 9: timezone-aware UTC internally, never naive.

    Catches ``datetime(2024, 1, 1)`` and ``datetime.utcnow()``, both of which
    produce a naive datetime that will silently be treated as local time
    somewhere downstream.
    """
    offenders = []
    for path in PACKAGE.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(
                func, "id", None)
            if name == "utcnow":
                offenders.append(f"{path.name}:{node.lineno} datetime.utcnow()")
            if name == "datetime" and not any(
                    kw.arg == "tzinfo" for kw in node.keywords):
                offenders.append(f"{path.name}:{node.lineno} naive datetime(...)")
    assert offenders == [], offenders

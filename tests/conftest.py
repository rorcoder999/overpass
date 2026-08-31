from pathlib import Path

import pytest

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def fixtures() -> Path:
    return FIXTURES


@pytest.fixture
def iss_tle_lines() -> tuple[str, str, str]:
    name, line1, line2 = (FIXTURES / "iss.tle").read_text().splitlines()[:3]
    return name, line1, line2

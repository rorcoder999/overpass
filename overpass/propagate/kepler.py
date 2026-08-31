"""EDUCATIONAL two-body propagator. Not used for any answer this tool reports.

This module exists so the orbital mechanics is understood rather than imported.
It is measured against reference SGP4 in ``scripts/divergence.py`` and in the
tests; it is never substituted for it. See CLAUDE.md rule 2.

What it deliberately gets wrong, and why that is the point:

* It treats SGP4 *mean* elements as if they were osculating Keplerian elements.
  They are not -- they are Brouwer mean elements as modified by SGP4's own drag
  and short-period corrections -- so there is an offset from the very first
  sample, before any dynamics diverge.
* There is no J2, so the node does not regress and the perigee does not rotate.
  For a 51.6-degree LEO orbit that is about 5 degrees of node per day.
* There is no drag, so the semi-major axis never decays.

Run the divergence plot and all three show up as distinct features.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime
from typing import Sequence

import numpy as np

from ..ingest.elements import MeanElements
from .frames import TEMEState

#: WGS72 gravitational parameter, km^3/s^2 -- the same constant SGP4 uses, so
#: the comparison is of the dynamics rather than of the constants.
MU_WGS72 = 398600.8
#: WGS72 equatorial radius, km.
RE_WGS72 = 6378.135


class KeplerConvergenceError(RuntimeError):
    """Kepler's equation did not converge, which for e < 1 means a bug."""


def solve_kepler(mean_anomaly, eccentricity: float, *,
                 tolerance: float = 1e-13, max_iterations: int = 60):
    """Solve ``M = E - e sin E`` for the eccentric anomaly E, in radians.

    Newton-Raphson, which converges quadratically but needs a decent starting
    value: the naive ``E0 = M`` stalls or oscillates for eccentricities above
    about 0.8 because the derivative ``1 - e cos E`` approaches zero near
    perigee. The starting value used here is the standard one from Prussing &
    Conway::

        E0 = M + 0.85 e sign(sin M)

    which biases the first guess towards perigee on the correct side and keeps
    Newton in its basin of convergence out to e = 0.99. A bisection safeguard
    catches anything that still misbehaves rather than silently returning a
    wrong anomaly.
    """
    if not 0.0 <= eccentricity < 1.0:
        raise ValueError(f"eccentricity {eccentricity} is not elliptical")

    m_in = np.atleast_1d(np.asarray(mean_anomaly, dtype=float))
    # Solve on the principal branch for conditioning, then put the revolutions
    # back so the returned E stays consistent with the M it was given -- a
    # propagator hands in a mean anomaly that grows without bound.
    revolutions = np.floor((m_in + math.pi) / (2.0 * math.pi))
    m = m_in - revolutions * 2.0 * math.pi

    if eccentricity < 0.8:
        e_anom = m.copy()
    else:
        sign = np.where(np.sin(m) >= 0.0, 1.0, -1.0)
        e_anom = m + 0.85 * eccentricity * sign

    # Bracket for the safeguard: E is always within e of M.
    low = m - eccentricity - 1e-12
    high = m + eccentricity + 1e-12

    for _ in range(max_iterations):
        f = e_anom - eccentricity * np.sin(e_anom) - m
        low = np.where(f < 0.0, e_anom, low)
        high = np.where(f > 0.0, e_anom, high)
        fp = 1.0 - eccentricity * np.cos(e_anom)
        step = np.where(np.abs(fp) > 1e-14, f / fp, f)
        candidate = e_anom - step
        # If Newton leaves the bracket, take a bisection step instead.
        outside = (candidate < low) | (candidate > high)
        e_anom = np.where(outside, 0.5 * (low + high), candidate)
        if np.max(np.abs(f)) < tolerance:
            break
    else:
        raise KeplerConvergenceError(
            f"Kepler's equation did not converge for e={eccentricity} in "
            f"{max_iterations} iterations (worst residual "
            f"{float(np.max(np.abs(f))):.3e})")
    return e_anom + revolutions * 2.0 * math.pi


def true_anomaly_from_eccentric(eccentric_anomaly, eccentricity: float):
    """Half-angle form; numerically better behaved than the arccos version."""
    e = eccentricity
    return 2.0 * np.arctan2(
        math.sqrt(1.0 + e) * np.sin(eccentric_anomaly / 2.0),
        math.sqrt(1.0 - e) * np.cos(eccentric_anomaly / 2.0))


def semi_major_axis(mean_motion_rad_per_min: float, mu: float = MU_WGS72) -> float:
    """Kepler's third law: ``a = (mu / n^2)^(1/3)``, with n in rad/s."""
    n = mean_motion_rad_per_min / 60.0
    return (mu / (n * n)) ** (1.0 / 3.0)


def perifocal_to_inertial(inclination: float, raan: float, arg_perigee,
                          r_pqw: np.ndarray, v_pqw: np.ndarray):
    """Rotate perifocal (P, Q, W) vectors into the element set's frame.

    The rotation is ``ROT3(-raan) ROT1(-i) ROT3(-argp)``. ``arg_perigee`` may be
    an array so that J2 apsidal rotation can vary it sample by sample.
    """
    argp = np.atleast_1d(np.asarray(arg_perigee, dtype=float))
    cos_o, sin_o = math.cos(raan), math.sin(raan)
    cos_i, sin_i = math.cos(inclination), math.sin(inclination)
    cos_w, sin_w = np.cos(argp), np.sin(argp)

    # Columns of the composed rotation matrix, broadcast over samples.
    r11 = cos_o * cos_w - sin_o * sin_w * cos_i
    r12 = -cos_o * sin_w - sin_o * cos_w * cos_i
    r21 = sin_o * cos_w + cos_o * sin_w * cos_i
    r22 = -sin_o * sin_w + cos_o * cos_w * cos_i
    r31 = sin_w * sin_i
    r32 = cos_w * sin_i

    def rotate(vec):
        p, q = vec[:, 0], vec[:, 1]
        return np.stack([r11 * p + r12 * q,
                         r21 * p + r22 * q,
                         r31 * p + r32 * q], axis=1)

    return rotate(r_pqw), rotate(v_pqw)


def state_from_elements(a_km: float, eccentricity: float, inclination: float,
                        raan: float, arg_perigee, mean_anomaly,
                        mu: float = MU_WGS72):
    """Classical elements to Cartesian position/velocity, km and km/s."""
    e_anom = solve_kepler(mean_anomaly, eccentricity)
    nu = true_anomaly_from_eccentric(e_anom, eccentricity)

    p = a_km * (1.0 - eccentricity ** 2)
    r = p / (1.0 + eccentricity * np.cos(nu))
    sqrt_mu_p = math.sqrt(mu / p)

    r_pqw = np.stack([r * np.cos(nu), r * np.sin(nu),
                      np.zeros_like(r)], axis=1)
    v_pqw = np.stack([-sqrt_mu_p * np.sin(nu),
                      sqrt_mu_p * (eccentricity + np.cos(nu)),
                      np.zeros_like(r)], axis=1)
    return perifocal_to_inertial(inclination, raan, arg_perigee, r_pqw, v_pqw)


class TwoBodyPropagator:
    """Unperturbed Keplerian motion from a TLE/OMM element set.

    Educational. The output is tagged TEME because that is the frame the
    element set's angles are referred to, but it is a *two-body* orbit in that
    frame and agrees with reality only near the epoch.
    """

    def __init__(self, elements: MeanElements, *, mu: float = MU_WGS72):
        self.elements = elements
        self.mu = mu
        self.a_km = semi_major_axis(elements.mean_motion, mu)
        #: rad/s
        self.mean_motion = elements.mean_motion / 60.0

    def at_many(self, times: Sequence[datetime]) -> TEMEState:
        times = list(times)
        dt = np.array([(t - self.elements.epoch).total_seconds() for t in times])
        m = self.elements.mean_anomaly + self.mean_motion * dt
        r, v = state_from_elements(
            self.a_km, self.elements.eccentricity, self.elements.inclination,
            self.elements.raan,
            np.full(dt.shape, self.elements.arg_perigee), m, self.mu)
        return TEMEState(times=tuple(times), position_km=r, velocity_km_s=v,
                         epoch_age_days=dt / 86400.0)

    def at(self, when: datetime) -> TEMEState:
        return self.at_many([when])

    def __repr__(self) -> str:
        return (f"TwoBodyPropagator({self.elements.name or self.elements.norad_id!r}, "
                f"a={self.a_km:.1f} km, e={self.elements.eccentricity:.6f}) "
                "[educational]")

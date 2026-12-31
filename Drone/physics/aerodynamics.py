"""Axisymmetric fuselage, body +Z nose. All coefficients use frontal area."""
from typing import NamedTuple
import numpy as np
from Drone import config_Rafa as cfg


class Coefficients(NamedTuple):
    alpha_rad: float
    reynolds: float
    ca: float
    cn: float
    cd: float
    cl: float


def coefficients(alpha_rad, reynolds):
    """Incidence from +Z in [0, pi]. Positive lift points toward projected +Z.

    CA is signed along the negative body axis. CN opposes transverse motion.
    The extra sin(alpha)*cos(alpha)^2 term provides a finite small-angle
    slope at either end without changing broadside drag.
    """
    s, c = np.sin(alpha_rad), np.cos(alpha_rad)
    area_ratio = 2 * cfg.body_length_m / (np.pi * cfg.body_radius_m)
    scale = np.interp(reynolds, cfg.cross_re, cfg.cross_scale)
    ca = (cfg.cd_axial if c >= 0 else cfg.cd_base) * c * abs(c)
    cn = cfg.cd_cross * scale * area_ratio * s**2 + cfg.cn_slope * s * c**2
    # Wind-axis projections of the same force, never added a second time.
    cd = ca*c + cn*s
    cl = cn*c - ca*s
    return Coefficients(alpha_rad, reynolds, ca, cn, cd, cl)


def fuselage_force(air):
    """Return body force and coefficients for body-relative velocity at CP."""
    transverse = np.hypot(air[0], air[1])
    speed = np.hypot(transverse, air[2])
    if speed == 0:
        # Incidence is undefined in still air. Use zero for diagnostics.
        return np.zeros(3), Coefficients(0., 0., 0., 0., 0., 0.)
    alpha = np.arctan2(transverse, air[2])
    diameter = 2 * cfg.body_radius_m
    re = cfg.density * speed * diameter / cfg.dynamic_viscosity_pa_s
    coeff = coefficients(alpha, re)
    q_area = .5 * cfg.density * speed**2 * np.pi * cfg.body_radius_m**2
    force = np.array([0., 0., -q_area * coeff.ca])
    if transverse > 0:
        force[:2] = -q_area * coeff.cn * air[:2] / transverse
    return force, coeff


def loads(rotation, velocity, rates, log=None):
    """Body force and moment about the centre of mass."""
    cp = np.array([0., 0., cfg.cp_z_m])
    air = rotation.T @ (velocity - cfg.wind_m_s) + np.cross(rates, cp)
    force, coeff = fuselage_force(air)
    if log is not None:
        log.update(coeff=np.array(coeff), airspeed=np.linalg.norm(air))
    damping = (cfg.density / 1.225) * cfg.rate_damping * rates
    return force, np.cross(cp, force) - damping

"""Independent target kinematics in world coordinates, SI units."""
from functools import lru_cache
import numpy as np
from Drone import config_Rafa as cfg


@lru_cache(maxsize=4)
def _trajectory(path, modified):
    from scipy.interpolate import CubicSpline
    rows = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    if rows.shape[1] != 4 or len(rows)<2 or rows[0,0]!=0:
        raise ValueError("CSV needs t,x,y,z header and increasing samples from t=0")
    return CubicSpline(rows[:,0], rows[:,1:], bc_type="clamped")


def state(t):
    """Return position, velocity and acceleration at mission time t."""
    zero = np.zeros(3)
    p = cfg.target_m
    mode = cfg.target_mode
    s = t - cfg.target_start_s
    if mode == "trajectory":
        path = cfg.target_csv
        curve = _trajectory(path, path.stat().st_mtime_ns)
        if s < 0 or s >= curve.x[-1]:
            return curve(np.clip(s,0,curve.x[-1])), zero, zero
        return curve(s), curve(s,1), curve(s,2)
    if mode == "stationary" or s < 0:
        return p, zero, zero
    if mode in ("constant_velocity", "constant_acceleration"):
        v = cfg.target_velocity_m_s
        a = cfg.target_acceleration_m_s2 if mode == "constant_acceleration" else zero
        return p + s*v + .5*s*s*a, v+s*a, a
    if mode in ("circular", "sinusoidal"):
        if cfg.target_period_s <= 0:
            raise ValueError("target_period_s must be positive")
        w = 2*np.pi/cfg.target_period_s
        c, h = np.cos(w*s), np.sin(w*s)
        if mode == "sinusoidal":
            amp = cfg.target_amplitude_m
            return p+amp*h, amp*w*c, -amp*w*w*h
        r = cfg.target_radius_m
        radial = r*np.array([c,h,0.])
        return p+radial-[r,0,0], r*w*np.array([-h,c,0.]), -w*w*radial
    raise ValueError(f"Unknown target_mode: {mode}")


def history(times):
    return np.array([state(t) for t in times]).transpose(1,0,2)

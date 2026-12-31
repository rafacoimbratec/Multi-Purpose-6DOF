"""Static rotor curves and body-frame thrust allocation."""
import numpy as np
from Drone import config_Rafa as cfg


def allocation():
    x, y, _ = cfg.hubs_m.T
    return np.vstack((np.ones(4), y, -x, cfg.yaw_sign * cfg.k_torque / cfg.k_thrust))


def loads(speed):
    thrust = cfg.k_thrust * np.clip(speed, 0., cfg.max_speed)**2
    total, *moment = allocation() @ thrust
    return np.array([0., 0., total]), np.array(moment)

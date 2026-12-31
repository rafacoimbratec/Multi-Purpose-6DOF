"""Position and attitude control with motor allocation."""
import numpy as np
from Drone import config_Rafa as cfg
from Drone.physics.propulsion import allocation


from Drone.targets import state as target_state


def reference(t):
    """Climb, smoothly join the time-varying target, then follow it."""
    v = a = np.zeros(3)
    start = cfg.spool_s if cfg.ground_start else 0.
    climb = cfg.climb_s if cfg.ground_start else 0.
    waypoint = cfg.initial_position_m.copy()
    if climb:
        waypoint[2] += cfg.clearance_m
    if t < start + climb:
        origin, delta, duration = cfg.initial_position_m, waypoint-cfg.initial_position_m, climb
        yaw = 0.
    else:
        duration = cfg.transfer_s
        position, v, a = target_state(t)
        origin, delta = waypoint, position-waypoint
        start += climb
        yaw = cfg.target_yaw_rad
    # Quintic transition with zero endpoint velocity and acceleration.
    u = np.clip((t-start)/duration, 0., 1.)
    blend = u**3*(10-15*u+6*u**2)
    rate = 30*u**2*(1-u)**2/duration
    acceleration = 60*u*(1-u)*(1-2*u)/duration**2
    # Product rule for blend(t) * (target(t) - waypoint).
    return (origin + blend*delta, blend*yaw, rate*delta + blend*v,
            acceleration*delta + 2*rate*v + blend*a)


def command(t, state, rotation, inertia, log=None):
    if not cfg.auto_control:
        return np.clip(cfg.manual_speed, 0., cfg.max_speed)

    goal, yaw, velocity, feedforward = reference(t)
    accel = feedforward + 4*(goal-state[:3]) + 3.4*(velocity-state[3:6]) - cfg.gravity_m_s2
    accel[2] = max(accel[2], 1.)
    z = accel / np.linalg.norm(accel)
    y = np.cross(z, [np.cos(yaw), np.sin(yaw), 0.])
    y /= np.linalg.norm(y)
    desired = np.column_stack((np.cross(y, z), y, z))
    relative = rotation.T @ desired
    skew = .5*(relative-relative.T)
    error = np.array([skew[2,1], skew[0,2], skew[1,0]])
    moment = inertia @ (100*error - 15*state[10:13])
    collective = cfg.mass_kg * (accel @ rotation[:,2])
    if cfg.ground_start and t < cfg.spool_s:
        collective *= (t/cfg.spool_s)**2
    if log is not None:
        log.update(goal=goal, velocity=velocity, feedforward=feedforward, desired=desired, requested=np.r_[collective, moment])
    thrust = np.linalg.solve(allocation(), [collective, *moment])
    if log is not None:
        log["motor_thrust_request"] = thrust
    return np.sqrt(np.clip(thrust/cfg.k_thrust, 0., cfg.max_speed**2))

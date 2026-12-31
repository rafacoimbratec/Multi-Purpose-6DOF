"""
Powered 6-DOF cylindrical rigid-body simulation.

State convention:

    state[13:17] = Rotor speeds [rad/s]
    state[0:3]   = World position [m]
    state[3:6]   = World velocity [m/s]
    state[6:10]  = Body -> World quaternion
    state[10:13] = Angular velocity in Body [rad/s]
"""

import numpy as np

from Drone import config_Rafa as cfg
from Drone.GNC import controller
from Drone.physics import aerodynamics, propulsion
from Drone.physics.rigid_body import body_to_world_matrix

from Drone.RK4 import rk4_step

from Drone.physics.rigid_body import (
    get_cylinder_inertia,
    normalized_quaternion,
    quaternion_product
)




# ============================================================
# CONSTANT INERTIA TENSOR
# ============================================================

I = get_cylinder_inertia(
    cfg.mass_kg,
    cfg.body_length_m,
    cfg.body_radius_m
)


# ============================================================
# INITIAL STATE
# ============================================================

def initial_state():

    return np.concatenate((
        cfg.initial_position_m,
        cfg.initial_velocity_m_s,
        normalized_quaternion(cfg.initial_quaternion),
        cfg.initial_body_rates,
        np.zeros(4) if cfg.auto_control and cfg.ground_start else
        np.full(4, np.sqrt(cfg.mass_kg * np.linalg.norm(cfg.gravity_m_s2)
                           / (4 * cfg.k_thrust))).clip(0, cfg.max_speed)
        if cfg.auto_control else np.clip(cfg.manual_speed, 0., cfg.max_speed)
    ))


# ============================================================
# EQUATIONS OF MOTION
# ============================================================

def dynamics(t, state, log=None):

    velocity = state[3:6]

    quaternion = state[6:10]

    omega_b = state[10:13]


    # Translational kinematics

    position_dot = velocity


    rotation = body_to_world_matrix(quaternion)
    drag, aero_moment = aerodynamics.loads(rotation, velocity, omega_b, log)
    thrust, motor_moment = propulsion.loads(state[13:17])
    command = controller.command(t, state, rotation, I, log)
    speed_dot = (command - state[13:17]) / cfg.motor_tau_s
    velocity_dot = cfg.gravity_m_s2 + rotation @ (drag + thrust) / cfg.mass_kg

    # Rotational kinematics

    omega_quaternion = np.concatenate((
        [0.0], omega_b
    ))

    quaternion_dot = 0.5 * quaternion_product(
        quaternion,
        omega_quaternion
    )


    # Euler rigid-body dynamics

    angular_momentum_b = I @ omega_b

    omega_dot = np.linalg.solve(
        I,
        motor_moment + aero_moment - np.cross(omega_b, angular_momentum_b)
    )


    # Static support and friction until vertical force unloads the landing feet.
    supported = (cfg.ground_start and state[2] <= cfg.gear_height
                 and velocity[2] <= 0 and velocity_dot[2] <= 0)
    if log is not None:
        log.update(command=command, actual=np.r_[thrust[2], motor_moment],
                   aero=drag, aero_moment=aero_moment,
                   support=-cfg.mass_kg*velocity_dot[2] if supported else 0.)
    if supported:
        return np.r_[np.zeros(13), speed_dot]

    # Complete state derivative

    return np.concatenate((
        position_dot,
        velocity_dot,
        quaternion_dot,
        omega_dot, speed_dot
    ))


# ============================================================
# SIMULATION LOOP
# ============================================================

def run_simulation():

    if cfg.dt_s <= 0 or cfg.duration_s <= 0:
        raise ValueError("Invalid simulation time settings.")

    if cfg.dt_s > cfg.motor_tau_s:
        raise ValueError("Use a positive motor time constant >= dt.")
    n_steps = round(cfg.duration_s / cfg.dt_s)

    if n_steps < 1 or not np.isclose(
        n_steps * cfg.dt_s,
        cfg.duration_s
    ):
        raise ValueError(
            "Duration must be a positive multiple of dt."
        )

    time = np.linspace(
        0.0,
        cfg.duration_s,
        n_steps + 1
    )

    if cfg.auto_control and (cfg.transfer_s is None or not np.isfinite(cfg.transfer_s) or cfg.transfer_s <= 0):
        raise ValueError("transfer_s must be a positive duration.")
    states = np.zeros((n_steps + 1, 17))

    states[0] = initial_state()

    for i in range(n_steps):

        states[i+1] = advance(dynamics, time[i], states[i])

    return time, states


def advance(rhs, t, state):
    """One RK4 step with ground and quaternion constraints."""
    result = rk4_step(rhs, t, state, cfg.dt_s)
    if cfg.ground_start and result[2] < cfg.gear_height:
        result[2] = cfg.gear_height
        result[3:6] = 0.
    result[6:10] = normalized_quaternion(result[6:10])
    if not np.all(np.isfinite(result)):
        raise FloatingPointError(f"Invalid state at {t + cfg.dt_s} s.")
    return result


def check_results(time, states):

    quaternion_norm = np.linalg.norm(
        states[:, 6:10], axis=1
    )

    print("Inertia tensor [kg m²]:")
    print(I)

    print("\nIntegrated states:", len(time))

    print(
        "Maximum quaternion norm error:",
        np.max(np.abs(quaternion_norm - 1.0))
    )

    print("Peak rotor speed [rad/s]:", states[:, 13:].max())

    print("Final position [m]:", states[-1, 0:3])

    print("Final velocity [m/s]:", states[-1, 3:6])

"""Rafa-Sim orbital satellite dynamics: passive 6-DOF verification.

State convention (14 elements, SI units):
    y[0:3]    position in ECI [m]
    y[3:6]    inertial velocity in ECI [m/s]
    y[6:10]   scalar-first quaternion Body -> ECI
    y[10:13]  angular velocity of Body relative to ECI, in Body [rad/s]
    y[13]     spacecraft mass [kg] (constant in this passive model)

Uses the orbital config_Rafa.py and Earth_gravity.py discussed in Rafa-Sim.
Atmospheric density is imported only if include_atmospheric_drag is True.
No controller, reaction wheels, propulsion, or sensor model is implemented.
"""
import numpy as np

import config_Rafa as cfg
from RK4 import rk4_step
from Earth_gravity import get_gravity

from orbital_frames import (
    normalized_quaternion, quaternion_product, body_to_eci_matrix,
    lvlh_to_eci_matrix, body_to_lvlh_matrix, nadir_error_deg,
)


def get_inertia():
    """Constant, symmetric positive-definite body inertia about the CoM."""
    I = np.asarray(cfg.inertia_kg_m2, dtype=float)
    if I.shape != (3, 3) or not np.all(np.isfinite(I)):
        raise ValueError("inertia_kg_m2 must be a finite 3x3 matrix.")
    if not np.allclose(I, I.T, rtol=1e-10, atol=1e-12):
        raise ValueError("Inertia tensor must be symmetric.")
    if np.min(np.linalg.eigvalsh(I)) <= 0:
        raise ValueError("Inertia tensor must be positive definite.")
    return I


def initial_state():
    """Initialize directly in orbit rather than from an Earth launch site."""
    r_i = np.asarray(cfg.initial_position_eci, dtype=float)
    v_i = np.asarray(cfg.initial_velocity_eci, dtype=float)
    omega_b_i_b = np.asarray(cfg.initial_body_rates, dtype=float)
    m = float(cfg.mass_kg)
    if any(v.shape != (3,) for v in (r_i, v_i, omega_b_i_b)):
        raise ValueError("Initial position, velocity and body rates need 3 elements.")
    if not np.all(np.isfinite(np.r_[r_i, v_i, omega_b_i_b, m])):
        raise ValueError("Initial conditions must be finite.")
    if m <= 0 or np.linalg.norm(r_i) <= cfg.R_E:
        raise ValueError("Expected positive mass and a position outside the reference sphere.")
    get_inertia()
    q_b_i = normalized_quaternion(cfg.initial_quaternion_b_to_i)
    return np.concatenate((r_i, v_i, q_b_i, omega_b_i_b, [m]))


def get_drag_force(t, r_i, v_i):
    """Optional simplified passive drag force expressed in ECI [N].

    Requires get_orbital_density(t, r_i) from Earth_atmosphere.py.
    The gas is taken to corotate rigidly with Earth; the projected area
    and CD are constant. The force is applied through the CoM.
    """
    if not getattr(cfg, "include_atmospheric_drag", False):
        return np.zeros(3)

    # A missing density provider must not silently imply zero drag.
    try:
        from Earth_atmosphere import get_orbital_density
    except ImportError as exc:
        raise ImportError(
            "Drag is enabled but Earth_atmosphere.py needs "
            "get_orbital_density(t, r_i) returning mass density [kg/m^3]."
        ) from exc

    rho = float(get_orbital_density(t, r_i))
    cd = float(cfg.CD)
    area = float(cfg.reference_area_m2)
    if not np.all(np.isfinite([rho, cd, area])) or min(rho, cd, area) < 0:
        raise ValueError("Density, drag coefficient and area must be finite and nonnegative.")

    omega_earth_i = np.array([0.0, 0.0, cfg.OMEGA_E])
    v_atmosphere_i = np.cross(omega_earth_i, r_i)
    v_rel_i = v_i - v_atmosphere_i
    speed = np.linalg.norm(v_rel_i)
    return -0.5 * rho * cd * area * speed * v_rel_i


def dynamics(t, state):
    """State derivative evaluated at each RK4 intermediate state."""
    r_i = state[0:3]
    v_i = state[3:6]
    q_b_i = state[6:10]
    omega_b_i_b = state[10:13]
    m = state[13]
    if not np.isfinite(m) or m <= 0:
        raise ValueError("Vehicle mass must remain positive.")

    I = get_inertia()
    R_b_i = body_to_eci_matrix(q_b_i)

    # Orbital acceleration. ECI is inertial: no centrifugal or Coriolis term.
    gravity_i = get_gravity(r_i, include_j2=cfg.include_j2)
    F_drag_i = get_drag_force(t, r_i, v_i)

    r_dot = v_i
    v_dot = gravity_i + F_drag_i / m

    # Passive environmental torque, evaluated in Body.
    M_gg_b = np.zeros(3)
    if getattr(cfg, "include_gravity_gradient", False):
        from Earth_gravity import get_gravity_gradient_torque
        M_gg_b = get_gravity_gradient_torque(r_i, R_b_i, I)

    # Quaternion kinematics: Body-relative-to-inertial angular velocity.
    q_dot = 0.5 * quaternion_product(q_b_i, np.r_[0.0, omega_b_i_b])

    # Euler rigid-body equation: inertia is constant in body axes.
    omega_dot = np.linalg.solve(
        I, M_gg_b - np.cross(omega_b_i_b, I @ omega_b_i_b)
    )

    m_dot = 0.0
    return np.concatenate((r_dot, v_dot, q_dot, omega_dot, [m_dot]))


def run_simulation():
    """Fixed-step RK4 propagation, preserving the existing integrator API."""
    dt = float(cfg.dt_s)
    duration = float(cfg.duration_s)
    if not np.all(np.isfinite([dt, duration])) or dt <= 0 or duration <= 0:
        raise ValueError("Integration time and time step must be positive.")
    n_steps = round(duration/dt)
    if n_steps < 1 or not np.isclose(n_steps*dt, duration, rtol=1e-10, atol=1e-10):
        raise ValueError("duration_s must be an integer multiple of dt_s.")

    t = np.linspace(0.0, duration, n_steps+1)
    states = np.empty((n_steps+1, 14), dtype=float)
    states[0] = initial_state()

    for k in range(n_steps):
        next_state = np.asarray(
            rk4_step(dynamics, t[k], states[k], dt), dtype=float
        )
        if next_state.shape != (14,) or not np.all(np.isfinite(next_state)):
            raise FloatingPointError(f"Invalid state at step {k+1}.")

        # Retain the scalar-first unit quaternion convention.
        next_state[6:10] = normalized_quaternion(next_state[6:10])

        # Simple reference-sphere safety check for a LEO verification model;
        # this is not a re-entry model or an ellipsoidal surface event.
        if np.linalg.norm(next_state[:3]) <= cfg.R_E:
            print(f"Stopped at reference-sphere crossing near t = {t[k+1]:.3f} s.")
            return t[:k+1], states[:k+1]
        states[k+1] = next_state

    return t, states


def print_results(t, states):
    """Print independent diagnostics; no attitude/orbit controller."""
    r = states[:, :3]
    v = states[:, 3:6]
    rho = np.linalg.norm(r, axis=1)
    speed = np.linalg.norm(v, axis=1)
    h = np.cross(r, v)
    energy = 0.5*speed**2 - cfg.MU/rho
    I = get_inertia()
    omega = states[:, 10:13]
    rot_energy = 0.5*np.einsum("ni,ij,nj->n", omega, I, omega)
    err = np.array([nadir_error_deg(q, p)
                    for q, p in zip(states[:, 6:10], r)])

    print("\nRafa-Sim | passive orbital propagation")
    print(f"Samples: {len(t)}; elapsed time: {t[-1]:.2f} s")
    print(f"Reference-sphere height range: {(rho.min()-cfg.R_E)/1000:.6f}"
          f" to {(rho.max()-cfg.R_E)/1000:.6f} km")
    print(f"ECI speed range: {speed.min()/1000:.6f} to {speed.max()/1000:.6f} km/s")
    print(f"Mass: {states[0,13]:.3f} -> {states[-1,13]:.3f} kg")
    print("Inertia tensor in Body [kg m^2]:")
    print(np.array2string(I, precision=6))
    print(f"Maximum quaternion norm error: "
          f"{np.max(np.abs(np.linalg.norm(states[:,6:10], axis=1)-1)):.3e}")
    print(f"Nadir error range: {err.min():.3f} to {err.max():.3f} deg")

    if not cfg.include_j2 and not getattr(cfg, "include_atmospheric_drag", False):
        print(f"Two-body specific energy max absolute drift [J/kg]: "
              f"{np.max(np.abs(energy-energy[0])):.4e}")
        dh = np.linalg.norm(h-h[0], axis=1)
        print(f"Orbital angular momentum max vector drift [m^2/s]: {dh.max():.4e}")
    else:
        print("Two-body energy is not a conservation diagnostic when J2 or drag is enabled.")
    if not getattr(cfg, "include_gravity_gradient", False):
        print(f"Torque-free rotational energy max absolute drift [J]: "
              f"{np.max(np.abs(rot_energy-rot_energy[0])):.4e}")


if __name__ == "__main__":
    from visualization import visualize_trajectory

    time, solution = run_simulation()
    print_results(time, solution)
    visualize_trajectory(
        time, solution,
        earth_radius_m=cfg.R_E,
        mu=cfg.MU,
        inertia_kg_m2=get_inertia(),
        show=getattr(cfg, "show_plots", True),
        save_path=getattr(cfg, "plot_filename", None),
        initial_index=0,
    )

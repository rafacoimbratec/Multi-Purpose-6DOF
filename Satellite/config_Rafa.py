"""Orbital spacecraft 6-DOF configuration.

All quantities are expressed in SI units.
Initial orbit and spacecraft properties are synthetic.
"""

import numpy as np

# ==================================================
# EARTH CONSTANTS
# ==================================================

MU = 3.986004418e14       # m^3/s^2
R_E = 6378137.0           # Equatorial radius [m]
J2 = 1.0826298213e-3
OMEGA_E = 7.292115e-5     # rad/s

# ==================================================
# INITIAL ORBIT (CLASSICAL ORBITAL ELEMENTS)
# ==================================================

# Semi-major axis [m] (e.g., R_E + 500e3 for ~500 km circular)
initial_semi_major_axis_m = R_E + 500e3

# Eccentricity [dimensionless], 0 <= e < 1 for closed orbits
initial_eccentricity = 0.02

# Inclination [deg]
initial_inclination_deg = 51.6

# Right Ascension of the Ascending Node (RAAN, Omega) [deg]
initial_raan_deg = 20.0

# Argument of perigee (omega) [deg]
initial_arg_perigee_deg = 35.0

# True anomaly (nu) [deg]
initial_true_anomaly_deg = 0.0


def keplerian_to_eci(
    mu: float,
    semi_major_axis_m: float,
    eccentricity: float,
    inclination_deg: float,
    raan_deg: float,
    arg_perigee_deg: float,
    true_anomaly_deg: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert classical Keplerian elements to ECI position and velocity."""
    if not (0.0 <= eccentricity < 1.0):
        raise ValueError("Eccentricity must satisfy 0 <= e < 1 for closed orbits.")

    inc = np.deg2rad(inclination_deg)
    raan = np.deg2rad(raan_deg)
    argp = np.deg2rad(arg_perigee_deg)
    nu = np.deg2rad(true_anomaly_deg)

    p = semi_major_axis_m * (1.0 - eccentricity**2)
    r_mag = p / (1.0 + eccentricity * np.cos(nu))

    r_pqw = r_mag * np.array([np.cos(nu), np.sin(nu), 0.0])
    v_pqw = np.sqrt(mu / p) * np.array([
        -np.sin(nu),
        eccentricity + np.cos(nu),
        0.0,
    ])

    cO, sO = np.cos(raan), np.sin(raan)
    ci, si = np.cos(inc), np.sin(inc)
    cw, sw = np.cos(argp), np.sin(argp)

    # PQW -> ECI: R_z(raan) @ R_x(inc) @ R_z(argp)
    rot_pqw_to_eci = np.array([
        [cO * cw - sO * sw * ci, -cO * sw - sO * cw * ci,  sO * si],
        [sO * cw + cO * sw * ci, -sO * sw + cO * cw * ci, -cO * si],
        [sw * si,                 cw * si,                 ci],
    ])

    r_eci = rot_pqw_to_eci @ r_pqw
    v_eci = rot_pqw_to_eci @ v_pqw
    return r_eci, v_eci


initial_position_eci, initial_velocity_eci = keplerian_to_eci(
    mu=MU,
    semi_major_axis_m=initial_semi_major_axis_m,
    eccentricity=initial_eccentricity,
    inclination_deg=initial_inclination_deg,
    raan_deg=initial_raan_deg,
    arg_perigee_deg=initial_arg_perigee_deg,
    true_anomaly_deg=initial_true_anomaly_deg,
)

# Backward-compatible summary values
initial_orbital_radius_m = float(np.linalg.norm(initial_position_eci))
initial_orbital_speed_m_s = float(np.linalg.norm(initial_velocity_eci))

# ==================================================
# SPACECRAFT INITIAL ATTITUDE
# ==================================================

# Scalar-first quaternion: Body -> ECI
initial_quaternion_b_to_i = np.array([
    1.0, 0.0, 0.0, 0.0
])

# Body angular velocity relative to ECI,
# expressed in Body axes
initial_body_rates = np.zeros(3)

# ==================================================
# SPACECRAFT MASS PROPERTIES
# ==================================================

mass_kg = 50.0

inertia_kg_m2 = np.diag([
    4.0,
    5.0,
    7.0
])

# ==================================================
# ENVIRONMENTAL PERTURBATIONS
# ==================================================

include_j2 = False
include_gravity_gradient = False
include_atmospheric_drag = False

# Illustrative drag parameters
CD = 2.2
reference_area_m2 = 0.5

# Synthetic density for drag verification only
density_test_kg_m3 = 1e-12

# ==================================================
# INTEGRATION
# ==================================================

dt_s = 2.0
duration_s = 12000.0

# ==================================================
# OUTPUT
# ==================================================

show_plots = True
plot_filename = "orbital_simulation.png"
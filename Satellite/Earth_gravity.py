import numpy as np
from config_Rafa import MU, R_E, J2


def get_gravity(r_i, include_j2=True):
    """
    Calculate Earth's gravitational acceleration in ECI.

    Parameters
    ----------
    r_i : numpy.ndarray
        ECI position vector [x, y, z] [m].

    include_j2 : bool
        True: central gravity + J2 perturbation.
        False: central gravity only.

    Returns
    -------
    numpy.ndarray
        Gravitational acceleration in ECI [m/s^2].

    Notes
    -----
    Assumes the ECI Z-axis is aligned with Earth's
    fixed rotation axis for this simplified model.
    """

    r_i = np.asarray(r_i, dtype=float)

    x, y, z = r_i

    r = np.linalg.norm(r_i)

    if r == 0:
        raise ValueError("Position cannot be at Earth's centre.")

    # Central gravitational acceleration
    g_central = -MU / r**3 * r_i

    if not include_j2:
        return g_central

    # J2 perturbation
    factor = 1.5 * J2 * MU * R_E**2 / r**5

    q = 5.0 * z**2 / r**2

    g_j2 = factor * np.array([
        x * (q - 1.0),
        y * (q - 1.0),
        z * (q - 3.0)
    ])

    return g_central + g_j2


def get_gravity_gradient_torque(r_i, R_b_i, I):
    """
    Calculate gravity-gradient disturbance torque.

    Parameters
    ----------
    r_i : numpy.ndarray
        Spacecraft position in ECI [m].

    R_b_i : numpy.ndarray
        Body-to-ECI rotation matrix (3x3).

    I : numpy.ndarray
        Spacecraft inertia tensor in Body [kg m^2].

    Returns
    -------
    numpy.ndarray
        Gravity-gradient torque in Body [N m].
    """

    r = np.linalg.norm(r_i)

    if r == 0:
        raise ValueError("Position cannot be at Earth's centre.")

    # Radial unit vector in ECI
    r_hat_i = r_i / r

    # Transform radial direction into Body
    r_hat_b = R_b_i.T @ r_hat_i

    # Gravity-gradient torque
    M_gg_b = (
        3.0 * MU / r**3
        * np.cross(r_hat_b, I @ r_hat_b)
    )

    return M_gg_b
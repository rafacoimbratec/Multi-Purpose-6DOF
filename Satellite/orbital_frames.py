"""Frame and attitude utilities shared by the uncontrolled orbital simulator.

Convention:
  q_b_i is scalar-first [w,x,y,z] and rotates Body vectors into ECI.
  R_b_i has columns equal to the Body basis vectors expressed in ECI.
  R_l_i has columns equal to LVLH basis vectors expressed in ECI.
  LVLH: +X transverse/prograde, +Y opposite orbit normal, +Z nadir.
"""
import numpy as np


def normalized_quaternion(q):
    q = np.asarray(q, dtype=float)
    if q.shape != (4,):
        raise ValueError("A quaternion must have four scalar-first elements.")
    n = np.linalg.norm(q)
    if not np.isfinite(n) or n == 0:
        raise ValueError("Invalid quaternion norm.")
    return q / n


def quaternion_product(q1, q2):
    """Hamilton product of two scalar-first quaternions."""
    w1, v1 = q1[0], q1[1:]
    w2, v2 = q2[0], q2[1:]
    return np.concatenate((
        [w1*w2 - np.dot(v1, v2)],
        w1*v2 + w2*v1 + np.cross(v1, v2)
    ))


def body_to_eci_matrix(q):
    """Body -> ECI direction cosine matrix."""
    w, x, y, z = normalized_quaternion(q)
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-w*z),   2*(x*z+w*y)],
        [2*(x*y+w*z),   1-2*(x*x+z*z), 2*(y*z-w*x)],
        [2*(x*z-w*y),   2*(y*z+w*x),   1-2*(x*x+y*y)]
    ])


def lvlh_to_eci_matrix(r_i, v_i):
    """LVLH -> ECI rotation for a nondegenerate orbital state."""
    r_i = np.asarray(r_i, dtype=float)
    v_i = np.asarray(v_i, dtype=float)
    if r_i.shape != (3,) or v_i.shape != (3,):
        raise ValueError("Position and velocity must be 3-vectors.")
    rn = np.linalg.norm(r_i)
    h_i = np.cross(r_i, v_i)
    hn = np.linalg.norm(h_i)
    if not np.isfinite(rn+hn) or rn <= 0 or hn <= 0:
        raise ValueError("LVLH is undefined for zero radius or angular momentum.")
    z_l_i = -r_i / rn
    y_l_i = -h_i / hn
    x_l_i = np.cross(y_l_i, z_l_i)
    x_l_i /= np.linalg.norm(x_l_i)
    # Re-orthogonalize to limit floating-point error.
    y_l_i = np.cross(z_l_i, x_l_i)
    return np.column_stack((x_l_i, y_l_i, z_l_i))


def body_to_lvlh_matrix(q_b_i, r_i, v_i):
    """Body -> LVLH, using the propagated position and velocity."""
    return lvlh_to_eci_matrix(r_i, v_i).T @ body_to_eci_matrix(q_b_i)


def nadir_error_deg(q_b_i, r_i):
    """Angle between the Body +Z boresight and inward radial direction."""
    r_i = np.asarray(r_i, dtype=float)
    rn = np.linalg.norm(r_i)
    if not np.isfinite(rn) or rn <= 0:
        raise ValueError("Nadir is undefined at zero radius.")
    z_b_i = body_to_eci_matrix(q_b_i)[:, 2]
    return float(np.degrees(np.arccos(np.clip(
        np.dot(z_b_i, -r_i/rn), -1.0, 1.0
    ))))

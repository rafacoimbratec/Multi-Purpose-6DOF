import numpy as np


def get_cylinder_inertia(mass, length, radius):
    """
    Inertia tensor of a homogeneous solid cylinder.

    Cylinder longitudinal axis: Body +Z.
    Inertia calculated about the centre of mass.
    """

    if min(mass, length, radius) <= 0:
        raise ValueError("Mass and dimensions must be positive.")

    Izz = 0.5 * mass * radius**2

    Iyy = mass / 12.0 * (
        3.0 * radius**2 + length**2
    )

    Ixx = Iyy

    return np.diag([Ixx, Iyy, Izz])


def normalized_quaternion(q):
    """Return a unit quaternion."""

    q = np.asarray(q, dtype=float)

    norm = np.linalg.norm(q)

    if not np.isfinite(norm) or norm == 0:
        raise ValueError("Invalid quaternion norm.")

    return q / norm


def quaternion_product(q1, q2):
    """Hamilton product of scalar-first quaternions."""

    w1, v1 = q1[0], q1[1:]
    w2, v2 = q2[0], q2[1:]

    return np.concatenate((
        [w1 * w2 - np.dot(v1, v2)],
        w1 * v2 + w2 * v1 + np.cross(v1, v2)
    ))


def body_to_world_matrix(q):
    """
    Direction cosine matrix transforming a vector
    from Body coordinates to World coordinates.
    """

    w, x, y, z = normalized_quaternion(q)

    return np.array([
        [
            1 - 2*(y*y + z*z),
            2*(x*y - w*z),
            2*(x*z + w*y)
        ],
        [
            2*(x*y + w*z),
            1 - 2*(x*x + z*z),
            2*(y*z - w*x)
        ],
        [
            2*(x*z - w*y),
            2*(y*z + w*x),
            1 - 2*(x*x + y*y)
        ]
    ])


def quaternion_to_euler(q):
    """Return 3-2-1 Euler angles [roll, pitch, yaw], in radians."""

    w, x, y, z = normalized_quaternion(q)

    roll = np.arctan2(
        2*(w*x + y*z),
        1 - 2*(x*x + y*y)
    )

    pitch = np.arcsin(
        np.clip(2*(w*y - z*x), -1.0, 1.0)
    )

    yaw = np.arctan2(
        2*(w*z + x*y),
        1 - 2*(y*y + z*z)
    )

    return np.array([roll, pitch, yaw])

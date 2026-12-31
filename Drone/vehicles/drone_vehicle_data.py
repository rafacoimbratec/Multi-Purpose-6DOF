import numpy as np

# Airframe, with the origin at the estimated centre of mass
mass_kg = 1.0
body_length_m = 0.40
body_radius_m = 0.055
arm_reach_m = 0.165  # centreline to motor
arm_height_m = -0.085
rotor_radius_m = 0.085
directions = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]) / np.sqrt(2)
hubs_m = np.column_stack((arm_reach_m * directions, np.full(4, arm_height_m)))

# Motors in hub order, thrust along +Z
yaw_sign = np.array([1., -1., 1., -1.])
k_thrust = 1.e-5  # N / (rad/s)^2
k_torque = 1.6e-7  # N m / (rad/s)^2
max_speed = 800.  # rad/s
motor_tau_s = .04

# Equivalent cylinder drag
cd_axial = 0.82
cd_cross = 1.15
cp_z_m = -0.02
rate_damping = np.array([.004, .004, .001])  # N m s at sea level

# Illustrative fuselage coefficients, not measured data.
cd_base = 0.82  # base-first axial flow, independently adjustable
cn_slope = 1.0  # normal force slope per radian near axial flow, frontal area
# Diameter Reynolds number and crossflow multipliers. Clamp outside this range.
cross_re = np.array([1.e3, 1.e4, 1.e5, 3.e5])
cross_scale = np.array([1.05, 1., 1., .90])

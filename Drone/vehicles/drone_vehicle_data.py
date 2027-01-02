import numpy as np

# Airframe, with the origin at the estimated centre of mass
# (Illustrative interceptor-style proxy parameters, not measured N3XT data)
mass_kg = 3.5
body_length_m = 1.10
body_radius_m = 0.055
arm_reach_m = 0.115  # centreline to motor (tucked cluster)
arm_height_m = -0.105
rotor_radius_m = 0.070
directions = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]) / np.sqrt(2)
hubs_m = np.column_stack((arm_reach_m * directions, np.full(4, arm_height_m)))

# Motors in hub order, thrust along +Z
# Retuned proxy values (verify against chosen motor/prop dyno & tip-Mach limits)
yaw_sign = np.array([1., -1., 1., -1.])
k_thrust = 1.8e-5  # N / (rad/s)^2
k_torque = 2.5e-7  # N m / (rad/s)^2
max_speed = 1800.  # rad/s
motor_tau_s = 0.022

# Streamlined interceptor-like fuselage drag (illustrative proxy)
cd_axial = 0.24
cd_cross = 0.90
cp_z_m = -0.14  # aft of CG for passive high-speed stability
rate_damping = np.array([0.012, 0.012, 0.004])  # N m s at sea level

# Reverse-flow / base-drag & slender-body normal slope proxies
cd_base = 0.65  # base-first axial flow, independently adjustable
cn_slope = 2.2  # normal force slope per radian near axial flow, frontal area

# Diameter Reynolds number and crossflow multipliers. Clamp outside this range.
cross_re = np.array([1.e4, 1.e5, 3.e5, 1.e6])
cross_scale = np.array([1.05, 1.00, 0.92, 0.85])



#import numpy as np

# Airframe, with the origin at the estimated centre of mass
#mass_kg = 3.5
#body_length_m = 0.8
#body_radius_m = 0.055
#arm_reach_m = 0.165  # centreline to motor
#arm_height_m = -0.085
#rotor_radius_m = 0.085
#directions = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]) / np.sqrt(2)
#hubs_m = np.column_stack((arm_reach_m * directions, np.full(4, arm_height_m)))

# Motors in hub order, thrust along +Z
#yaw_sign = np.array([1., -1., 1., -1.])
#k_thrust = 1.e-5  # N / (rad/s)^2
#k_torque = 1.6e-7  # N m / (rad/s)^2
#max_speed = 800.  # rad/s
#motor_tau_s = .04

# Equivalent cylinder drag
#cd_axial = 0.82
#cd_cross = 1.15
#cp_z_m = -0.02
#rate_damping = np.array([.004, .004, .001])  # N m s at sea level

# Illustrative fuselage coefficients, not measured data.
#cd_base = 0.82  # base-first axial flow, independently adjustable
#cn_slope = 1.0  # normal force slope per radian near axial flow, frontal area
# Diameter Reynolds number and crossflow multipliers. Clamp outside this range.
#cross_re = np.array([1.e3, 1.e4, 1.e5, 3.e5])
#cross_scale = np.array([1.05, 1., 1., .90])

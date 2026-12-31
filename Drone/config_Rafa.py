"""Active simulation settings. Each group is defined in its own module."""
from pathlib import Path

from Drone.environment.local import dynamic_viscosity_pa_s, density, gravity_m_s2, wind_m_s
from Drone.missions.default import (
    target_mode, target_start_s, target_velocity_m_s, target_acceleration_m_s2,
    target_radius_m, target_period_s, target_amplitude_m, target_csv,
    ground_start, gear_height, spool_s, climb_s, transfer_s, clearance_m,
    auto_control, initial_body_rates, initial_position_m, initial_quaternion,
    initial_velocity_m_s, manual_speed, target_m, target_yaw_rad,
)
from Drone.vehicles.drone_vehicle_data import (
    arm_height_m, arm_reach_m, body_length_m, body_radius_m, cd_axial,
    cd_base, cn_slope, cross_re, cross_scale, cd_cross, cp_z_m, hubs_m, k_thrust, k_torque, mass_kg, max_speed,
    motor_tau_s, rate_damping, rotor_radius_m, yaw_sign,
)

# Integration and output
dt_s = .005
duration_s = 15.
show_plots = True
plot_filename = Path(__file__).resolve().parent / "results" / "drone_6dof_results.png"


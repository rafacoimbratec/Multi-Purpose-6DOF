from pathlib import Path
import numpy as np

# Initial state in a local Z-up frame
from Drone.vehicles.drone_vehicle_data import body_length_m

# Ground is Z=0. Position is the centre of mass, above the foot pads.
ground_start = True
gear_height = .555 * body_length_m + .004
initial_position_m = np.array([0., 0., gear_height])
spool_s = 0.5
climb_s = 1.0
transfer_s = 3.0  # Seconds to blend from the climb waypoint onto target motion.
clearance_m = 1  # Vertical rise from initial CG. Use 6.0 to descend toward the 4 m target.
initial_velocity_m_s = np.zeros(3)
initial_quaternion = np.array([1., 0., 0., 0.])  # body to world, scalar first
initial_body_rates = np.zeros(3)

# Flight command
auto_control = True
manual_speed = np.zeros(4)  # rad/s when auto_control is False
# World-frame target. Modes: stationary, constant_velocity, constant_acceleration,
# circular, sinusoidal, trajectory. Motion starts at target_m except for CSV.
target_mode = "constant_acceleration"
target_start_s = 0.
target_velocity_m_s = np.array([5, 0., 0.])
target_acceleration_m_s2 = np.array([1, 0., 0.])
target_radius_m = 1.  # XY circle starts on the +X side of its centre
target_period_s = 8.
target_amplitude_m = np.array([0., 1., 0.])
target_csv = Path(__file__).with_name("target.csv")  # t,x,y,z in seconds and metres
target_m = np.array([10., 4, 10.])
target_yaw_rad = 0.3804818

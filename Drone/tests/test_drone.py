import unittest
from unittest.mock import patch
import numpy as np
from Drone import config_Rafa as cfg
from Drone.physics import aerodynamics, propulsion, dynamics_loop as sim


class FlightTests(unittest.TestCase):
    @patch.object(cfg, "ground_start", False)
    @patch.object(cfg, "wind_m_s", np.zeros(3))
    @patch.object(cfg, "initial_body_rates", np.zeros(3))
    def test_hover(self):
        np.testing.assert_allclose(sim.dynamics(0, sim.initial_state()), 0, atol=1e-10)

    @patch.object(cfg, "ground_start", False)
    @patch.object(cfg, "density", 0.)
    @patch.object(cfg, "auto_control", False)
    @patch.object(cfg, "manual_speed", np.zeros(4))
    @patch.object(cfg, "duration_s", .2)
    def test_ballistic(self):
        t, y = sim.run_simulation()
        expected = cfg.initial_position_m + .5*cfg.gravity_m_s2*t[-1]**2
        np.testing.assert_allclose(y[-1,:3], expected, atol=1e-10)

    def test_rotor_moments(self):
        for i, hub in enumerate(cfg.hubs_m):
            force, moment = propulsion.loads(500*np.eye(4)[i])
            np.testing.assert_allclose(moment[:2], np.cross(hub, force)[:2])
            self.assertEqual(np.sign(moment[2]), cfg.yaw_sign[i])

    def test_drag(self):
        v = np.array([3., 2., -1.])
        force, moment = aerodynamics.loads(np.eye(3), cfg.wind_m_s+v, np.zeros(3))
        self.assertLess(force @ v, 0)
        np.testing.assert_allclose(moment, np.cross([0,0,cfg.cp_z_m], force))

    @patch.object(cfg, "clearance_m", 6.0)
    @patch.object(cfg, "target_m", np.array([10., 0., 4.]))
    @patch.object(cfg, "transfer_s", 3.)
    @patch.object(cfg, "target_mode", "stationary")
    @patch.object(cfg, "target_yaw_rad", 0.)
    @patch.object(cfg, "duration_s", 12.)
    @patch.object(cfg, "climb_s", 3.)
    def test_descending_transfer(self):
        t, y = sim.run_simulation()
        start = cfg.spool_s + cfg.climb_s
        top = sim.controller.reference(start)[0]
        self.assertAlmostEqual(top[2], cfg.initial_position_m[2] + 6.)
        mid, _, velocity, _ = sim.controller.reference(start + cfg.transfer_s/2)
        np.testing.assert_allclose(mid, (top + cfg.target_m)/2)
        self.assertLess(velocity[2], 0.)
        self.assertGreater(y[np.searchsorted(t, start), 2], cfg.target_m[2])
        np.testing.assert_allclose(y[-1,:3], cfg.target_m, atol=.02)

    @patch.object(cfg, "target_mode", "constant_velocity")
    @patch.object(cfg, "target_yaw_rad", 0.)
    @patch.object(cfg, "duration_s", 12.)
    def test_follow(self):
        time, states = sim.run_simulation()
        p,v,_ = sim.controller.target_state(time[-1])
        np.testing.assert_allclose(states[-1,:3],p,atol=.03)
        np.testing.assert_allclose(states[-1,3:6],v,atol=.02)

    def test_motion_derivatives(self):
        for mode in ("constant_velocity","constant_acceleration","sinusoidal","circular","trajectory"):
            with self.subTest(mode=mode), patch.object(cfg,"target_mode",mode):
                t = cfg.spool_s + cfg.climb_s + .4*cfg.transfer_s
                h = 1e-5
                ref = sim.controller.reference
                _,_,v,a = ref(t)
                left,right = ref(t-h),ref(t+h)
                np.testing.assert_allclose((right[0]-left[0])/(2*h),v,atol=1e-7)
                np.testing.assert_allclose((right[2]-left[2])/(2*h),a,atol=1e-7)

    @patch.object(cfg, "target_m", np.array([10.,0.,10.]))
    @patch.object(cfg, "clearance_m", 1.)
    @patch.object(cfg, "climb_s", 1.)
    @patch.object(cfg, "transfer_s", 3.2)
    @patch.object(cfg, "target_mode", "stationary")
    @patch.object(cfg, "target_yaw_rad", 0.)
    @patch.object(cfg, "duration_s", 12.)
    def test_flight(self):
        t, y = sim.run_simulation()
        self.assertTrue(np.all(y[:,2] >= cfg.gear_height))
        np.testing.assert_allclose(y[0,13:], 0.)
        np.testing.assert_allclose(y[t < cfg.spool_s,2], cfg.gear_height)
        reference = np.array([sim.controller.reference(ti)[0] for ti in t])
        self.assertLess(np.linalg.norm(reference-y[:,:3],axis=1).max(), .3)
        midpoint = cfg.spool_s + cfg.climb_s / 2
        self.assertAlmostEqual(y[np.searchsorted(t, midpoint), 2],
                               cfg.initial_position_m[2] + cfg.clearance_m / 2,
                               delta=.1)
        self.assertLess(np.linalg.norm(y[-1,3:6]), .01)
        np.testing.assert_allclose(np.linalg.norm(y[:,6:10], axis=1), 1, atol=1e-12)
        self.assertLess(np.linalg.norm(y[-1,:3]-cfg.target_m), .02)
        self.assertTrue(np.all((y[:,13:] >= 0) & (y[:,13:] <= cfg.max_speed)))

    def test_upright_geometry(self):
        self.assertAlmostEqual(sim.I[2,2], .5*cfg.mass_kg*cfg.body_radius_m**2)
        self.assertAlmostEqual(sim.I[0,0], sim.I[1,1])
        self.assertTrue(np.all(cfg.hubs_m[:,2] < 0))
        v = cfg.wind_m_s + [0., 0., 1.]
        force, moment = aerodynamics.loads(np.eye(3), v, np.zeros(3))
        drag = .5*cfg.density*cfg.cd_axial*np.pi*cfg.body_radius_m**2
        np.testing.assert_allclose(force, [0., 0., -drag])
        np.testing.assert_allclose(moment, 0.)

    def test_force_projections(self):
        np.testing.assert_array_equal(aerodynamics.fuselage_force(np.zeros(3))[0], 0.)
        for a in np.linspace(0, np.pi, 37):
            direction = np.array([np.sin(a), 0., np.cos(a)])
            force, c = aerodynamics.fuselage_force(5*direction)
            scale = .5*cfg.density*25*np.pi*cfg.body_radius_m**2
            lift = np.array([-np.cos(a), 0., np.sin(a)])
            self.assertAlmostEqual(-force @ direction, scale*c.cd)
            self.assertAlmostEqual(force @ lift, scale*c.cl)
            self.assertGreaterEqual(c.cd, 0.)
            self.assertAlmostEqual(c.alpha_rad, a)

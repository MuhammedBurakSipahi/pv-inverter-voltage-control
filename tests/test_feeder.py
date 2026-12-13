"""Exercise the feeder and AC power flow with no optimization solver."""
import json
from pathlib import Path
import unittest

import numpy as np
from pandapower.networks import case33bw

from sebeke.model import balance_errors, build_network, power_flow, reactive_limits


ROOT = Path(__file__).resolve().parents[1]


class FeederTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads(
            (ROOT / "03_model_ve_kod/ayarlar/ilk_durum.json").read_text(encoding="utf-8")
        )
        self.scenario = self.config["scenario"]

    def test_build_scales_a_copy_and_maps_inverter_buses(self):
        template = case33bw()
        loads = template.load[["p_mw", "q_mvar"]].copy()
        resistance = template.line.r_ohm_per_km.copy()
        reactance = template.line.x_ohm_per_km.copy()
        net = build_network(self.config, 0.8, 0.3, 1.1, 0.9, sablon=template)

        self.assertEqual(len(net.bus), 33)
        self.assertEqual(net.sgen.bus.tolist(), [5, 17, 32])
        np.testing.assert_allclose(net.sgen.p_mw, [0.3, 0.3, 0.3])
        np.testing.assert_allclose(net.load[["p_mw", "q_mvar"]], loads * 0.8)
        np.testing.assert_allclose(net.line.r_ohm_per_km, resistance * 1.1)
        np.testing.assert_allclose(net.line.x_ohm_per_km, reactance * 0.9)
        np.testing.assert_allclose(template.load[["p_mw", "q_mvar"]], loads)
        np.testing.assert_allclose(template.line.r_ohm_per_km, resistance)
        np.testing.assert_allclose(template.line.x_ohm_per_km, reactance)
        self.assertTrue(template.sgen.empty)

    def test_invalid_operating_points_are_rejected(self):
        for load, pv in [(-0.1, 0.3), (1.0, -0.1), (1.0, 1.1)]:
            with self.subTest(load=load, pv=pv), self.assertRaisesRegex(
                ValueError, "Invalid load scale or PV fraction"
            ):
                build_network(self.config, load, pv)
        self.config["inverters"][0]["s_mva"] = 0.2
        with self.assertRaisesRegex(ValueError, "exceeds inverter"):
            build_network(self.config, 1.0, 0.3)

    def test_reactive_limits_follow_the_apparent_power_rating(self):
        limits = []
        for fraction in (0.0, 0.3, 1.0):
            with self.subTest(pv_fraction=fraction):
                net = build_network(self.config, 1.0, fraction)
                q = reactive_limits(net)
                self.assertTrue(np.all(q >= 0))
                np.testing.assert_allclose(net.sgen.p_mw**2 + q**2, net.sgen.sn_mva**2)
                limits.append(q)
        self.assertTrue(np.all(limits[0] > limits[-1]))

    def test_ac_power_flow_converges_and_balances_power(self):
        net = build_network(self.config, **self.scenario)
        voltages = power_flow(net, [0.0, 0.0, 0.0])
        self.assertTrue(net.converged)
        self.assertEqual(voltages.shape, (33,))
        self.assertTrue(np.isfinite(voltages).all())
        self.assertAlmostEqual(voltages[0], self.config["slack_voltage_pu"], places=9)
        for quantity, error in balance_errors(net).items():
            with self.subTest(quantity=quantity):
                self.assertLess(abs(error), 1e-7)

    def test_reactive_injection_raises_voltage_at_inverter_bus(self):
        net = build_network(self.config, **self.scenario)
        bus = int(net.sgen.bus.iloc[-1])
        absorbed = power_flow(net, [0.0, 0.0, -0.1])[bus]
        injected = power_flow(net, [0.0, 0.0, 0.1])[bus]
        self.assertGreater(injected, absorbed)

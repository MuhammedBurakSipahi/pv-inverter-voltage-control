"""Balanced Baran-Wu 33-bus model. Public bus labels are 1-based."""
from copy import deepcopy

import numpy as np
import pandapower as pp
import pandapower.networks as pn


def build_network(config, load_scale, pv_fraction, r_scale=1.0, x_scale=1.0, *, sablon=None):
    if load_scale < 0 or not 0 <= pv_fraction <= 1:
        raise ValueError("Invalid load scale or PV fraction")
    # Şablon ham Baran–Wu ağıdır; yük ölçekleri ve PV elemanları kopyaya eklenir.
    net = pn.case33bw() if sablon is None else deepcopy(sablon)
    net.load.loc[:, ["p_mw", "q_mvar"]] *= load_scale
    net.line.loc[:, "r_ohm_per_km"] *= r_scale
    net.line.loc[:, "x_ohm_per_km"] *= x_scale
    net.ext_grid.loc[:, "vm_pu"] = config["slack_voltage_pu"]
    for inv in config["inverters"]:
        p = inv["p_rated_mw"] * pv_fraction
        if p > inv["s_mva"]:
            raise ValueError("Active power exceeds inverter apparent power rating")
        pp.create_sgen(net, bus=inv["bus"]-1, p_mw=p, q_mvar=0.0,
                       sn_mva=inv["s_mva"], name=f"PV_bus_{inv['bus']}")
    return net


def reactive_limits(net):
    return np.sqrt(np.maximum(net.sgen.sn_mva.to_numpy()**2 - net.sgen.p_mw.to_numpy()**2, 0))


def power_flow(net, q_mvar, algorithm="nr"):
    # Positive q is injection into the grid, negative q is absorption.
    net.sgen.loc[:, "q_mvar"] = np.asarray(q_mvar, dtype=float)
    pp.runpp(net, algorithm=algorithm, init="flat", calculate_voltage_angles=True,
             numba=False, tolerance_mva=1e-10, max_iteration=100,
             voltage_depend_loads=False)
    if not net.converged:
        raise RuntimeError("Power flow did not converge")
    return net.res_bus.vm_pu.to_numpy().copy()


def balance_errors(net):
    # slack + PV - demand - line losses = 0 (MW / MVAr)
    p = net.res_ext_grid.p_mw.sum() + net.res_sgen.p_mw.sum() - net.res_load.p_mw.sum() - net.res_line.pl_mw.sum()
    q = net.res_ext_grid.q_mvar.sum() + net.res_sgen.q_mvar.sum() - net.res_load.q_mvar.sum() - net.res_line.ql_mvar.sum()
    return {"p_balance_mw": float(p), "q_balance_mvar": float(q)}

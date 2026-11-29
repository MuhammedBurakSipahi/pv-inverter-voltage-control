"""D005: Kayıplı DistFlow ile 33 baralı inverter optimizasyonu."""
import json
import math
import os
from time import perf_counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
import gurobipy as gp
from gurobipy import GRB
import networkx as nx
from pandapower.powerflow import LoadflowNotConverged
from sebeke.model import build_network, power_flow, reactive_limits

def coz(config, senaryo, pv_mw=None, *, ac_kontrol=True, sure_siniri=45,
        sifir_kisayolu=False, baslangic_hazirla=None, olcum=None, env=None, net_sablon=None):
    net = build_network(config, **senaryo, sablon=net_sablon)
    # İstenirse tek bir PV'nin üretimini değiştir. Q sınırları aşağıda yeniden hesaplanır.
    for bara, mw in (pv_mw or {}).items():
        inverter = net.sgen.index[net.sgen.bus == bara - 1].item()
        rating = next(item["p_rated_mw"] for item in config["inverters"] if item["bus"] == bara)
        if not 0 <= mw <= min(rating, net.sgen.at[inverter, "sn_mva"]):
            raise ValueError(f"Bara {bara} PV üretimi kapasite dışında.")
        net.sgen.at[inverter, "p_mw"] = mw
    baralar = list(net.bus.index)
    kaynak = int(net.ext_grid.bus.iloc[0])
    hatlar = net.line.loc[net.line.in_service]
    ag = nx.Graph()
    ag.add_nodes_from(baralar)
    ag.add_edges_from(zip(hatlar.from_bus, hatlar.to_bus))
    if len(hatlar) != ag.number_of_edges() or not nx.is_tree(ag):
        raise ValueError("Model tek kaynaklı radyal şebeke gerektiriyor.")
    # Dalları ana şebekeden yükler yönüne numaralandır. Negatif akışa izin verilir.
    dallar = list(nx.bfs_edges(ag, kaynak))
    cocuklar = {j: list(ag_neighbor for ag_neighbor in ag[j] if (j, ag_neighbor) in dallar)
                for j in baralar}
    hat_verisi = {frozenset((h.from_bus, h.to_bus)): h for h in hatlar.itertuples()}

    # 1 MVA bazında güçlerin sayısal MW/MVAr değerleri p.u. değerlerine eşittir.
    z_baz = float(net.bus.at[kaynak, "vn_kv"])**2
    p_yuk = net.load.groupby("bus").p_mw.sum()
    q_yuk = net.load.groupby("bus").q_mvar.sum()
    p_pv = net.sgen.groupby("bus").p_mw.sum()
    q_sinir = dict(zip(net.sgen.index, reactive_limits(net)))

    # Q=0 uygunsa amaç fonksiyonu sıfırdır ve bundan daha düşük olamaz.
    v_sifir = None
    sifir_kontrol_sure = 0.0
    if sifir_kisayolu:
        baslangic = perf_counter()
        try:
            v_sifir = power_flow(net, [0.0] * len(net.sgen))
        except (LoadflowNotConverged, RuntimeError):
            # Yakınsamama, senaryonun olanaksız olduğu anlamına gelmez.
            pass
        sifir_kontrol_sure = perf_counter() - baslangic
        if (v_sifir is not None
                and all(math.isfinite(v) for v in v_sifir)
                and min(v_sifir) >= config["voltage_min_pu"] + 1e-7
                and max(v_sifir) <= config["voltage_max_pu"] - 1e-7):
            return {
                "yontem": "sifir_ac",
                "q_inverter_mvar": {str(b+1): 0.0 for b in net.sgen.bus},
                "gurobi_sure_s": 0.0,
                "sifir_kontrol_sure_s": sifir_kontrol_sure,
                "ac_sure_s": 0.0,
                "gurobi_ac_maks_fark_pu": None,
                "min_pu": float(min(v_sifir)),
                "max_pu": float(max(v_sifir)),
            }, net

    with gp.Model("baran_wu_kayipli_distflow", env=env) as model:
        model.Params.NonConvex = 2
        model.Params.OutputFlag = 0
        model.Params.TimeLimit = sure_siniri
        model.Params.FeasibilityTol = 1e-8

        # 2. Her baranın gerilim karesi, her hattın giriş akışı ve akım karesi.
        u = model.addVars(baralar, lb=config["voltage_min_pu"]**2,
                          ub=config["voltage_max_pu"]**2, name="u")
        p = model.addVars(dallar, lb=-GRB.INFINITY, name="P_hat")
        q = model.addVars(dallar, lb=-GRB.INFINITY, name="Q_hat")
        ell = model.addVars(dallar, lb=0, name="akim_kare")
        q_inv = model.addVars(list(net.sgen.index),
                              lb={k: -limit for k, limit in q_sinir.items()},
                              ub=q_sinir, name="Q_inverter")
        model.addConstr(u[kaynak] == config["slack_voltage_pu"]**2, name="kaynak_gerilimi")

        # 3. Her hat kendi kaybını, ulaştığı barayı ve sonraki hatları besler.
        for i, j in dallar:
            hat = hat_verisi[frozenset((i, j))]
            r = hat.r_ohm_per_km * hat.length_km / z_baz
            x = hat.x_ohm_per_km * hat.length_km / z_baz
            inv_destegi = gp.quicksum(q_inv[k] for k in net.sgen.index if net.sgen.at[k, "bus"] == j)
            model.addConstr(p[i,j] == p_yuk.get(j, 0)-p_pv.get(j, 0)
                            + gp.quicksum(p[j,k] for k in cocuklar[j]) + r*ell[i,j])
            model.addConstr(q[i,j] == q_yuk.get(j, 0)-inv_destegi
                            + gp.quicksum(q[j,k] for k in cocuklar[j]) + x*ell[i,j])
            model.addConstr(u[j] == u[i]-2*(r*p[i,j]+x*q[i,j])+(r*r+x*x)*ell[i,j])
            model.addQConstr(u[i]*ell[i,j] == p[i,j]*p[i,j]+q[i,j]*q[i,j])

        # 4. Gerilim sınırlarına uyan en küçük normalize reaktif destek.
        model.setObjective(gp.quicksum(q_inv[k]*q_inv[k]/net.sgen.at[k,"sn_mva"]**2
                                      for k in net.sgen.index), GRB.MINIMIZE)
        if olcum is not None:
            # Aynı tek iş parçacığı ve günlük ayarlarıyla adil deney.
            model.Params.Threads = 1
            model.Params.OutputFlag = 1
            model.Params.LogToConsole = 0
        if baslangic_hazirla is not None:
            t = perf_counter()
            aday = baslangic_hazirla(net)
            if aday is not None:
                # Adayın AC hesabından Q, V², hat P/Q ve I² değerlerini al.
                # Start yalnızca aday verir; değişkenleri sabitlemez.
                model.update()
                for k, deger in zip(net.sgen.index, aday):
                    q_inv[k].Start = float(deger)
                u0 = {k: float(net.res_bus.at[k, "vm_pu"])**2 for k in baralar}
                for k in baralar:
                    u[k].Start = u0[k]
                for i, j in dallar:
                    h = hat_verisi[frozenset((i, j))]
                    uc = "from" if h.from_bus == i else "to"
                    p0 = float(net.res_line.at[h.Index, f"p_{uc}_mw"])
                    q0 = float(net.res_line.at[h.Index, f"q_{uc}_mvar"])
                    p[i,j].Start, q[i,j].Start = p0, q0
                    ell[i,j].Start = (p0*p0 + q0*q0) / u0[i]
            if olcum is not None:
                olcum.update(baslangic_verildi=aday is not None,
                             baslangic_sure_s=perf_counter()-t)

        baslangic_gunlugu = []
        def logla(model, where):
            if where == GRB.Callback.MESSAGE:
                mesaj = model.cbGet(GRB.Callback.MSG_STRING)
                if "MIP start" in mesaj:
                    baslangic_gunlugu.append(mesaj.strip())

        model.optimize(logla if olcum is not None else None)
        if olcum is not None:
            olcum.update(durum=model.Status, cozum_s=model.Runtime, work=model.Work,
                         dugum=model.NodeCount, simplex_iter=model.IterCount,
                         barrier_iter=model.BarIterCount, aday_sayisi=model.SolCount,
                         amac=model.ObjVal if model.SolCount else None,
                         amac_alt_sinir=model.ObjBound,
                         baslangic_yuklendi=any("Loaded user MIP start" in m for m in baslangic_gunlugu),
                         baslangic_gunlugu=baslangic_gunlugu)
        if model.Status != GRB.OPTIMAL:
            raise RuntimeError(f"Optimal çözüm doğrulanmadı. Gurobi durum kodu {model.Status}")
        q_karar = [q_inv[k].X for k in net.sgen.index]
        v_gurobi = [math.sqrt(u[k].X) for k in baralar]
        sure = model.Runtime
        # Gurobi'nin doğrusal ve karesel kısıtları ile değişken sınırlarını kontrol et.
        kisit_hatasi = max(model.ConstrVio, model.BoundVio)
        if not math.isfinite(kisit_hatasi) or kisit_hatasi > 1e-7:
            raise RuntimeError(f"Gurobi kısıt ihlali: {kisit_hatasi:.3g}")

    # 5. Bağımsız AC hesabı yalnızca seçilmiş senaryolarda çalışır.
    v_desteksiz = v_ac = fark = None
    ac_sure = 0.0
    if ac_kontrol:
        baslangic = perf_counter()
        v_desteksiz = v_sifir if v_sifir is not None else power_flow(net, [0.0] * len(net.sgen))
        v_ac = power_flow(net, q_karar)
        ac_sure = perf_counter() - baslangic
        fark = max(abs(a-b) for a,b in zip(v_ac, v_gurobi))
        if fark > 1e-6 or min(v_ac) < config["voltage_min_pu"]-1e-6 or max(v_ac) > config["voltage_max_pu"]+1e-6:
            raise RuntimeError(f"AC doğrulaması başarısız. En büyük gerilim farkı {fark:.3g} p.u.")
    if any(abs(q) > q_sinir[k]+1e-8 for k, q in zip(net.sgen.index, q_karar)):
        raise RuntimeError("İnverter kapasitesi aşıldı.")

    sonuc = {
        "senaryo": senaryo,
        "yontem": "gurobi",
        "sifir_kontrol_sure_s": sifir_kontrol_sure,
        "min_pu": min(v_gurobi),
        "max_pu": max(v_gurobi),
        "q_inverter_mvar": dict(zip([str(b+1) for b in net.sgen.bus], q_karar)),
        "desteksiz_min_pu": float(min(v_desteksiz)) if ac_kontrol else None,
        "kontrollu_min_ac_pu": float(min(v_ac)) if ac_kontrol else None,
        "kontrollu_max_ac_pu": float(max(v_ac)) if ac_kontrol else None,
        "en_dusuk_gerilim_barasi": baralar[v_gurobi.index(min(v_gurobi))]+1,
        "gurobi_ac_maks_fark_pu": float(fark) if ac_kontrol else None,
        "gurobi_maks_kisit_hatasi": kisit_hatasi,
        "gurobi_min_pu": min(v_gurobi),
        "gurobi_max_pu": max(v_gurobi),
        "ac_sure_s": ac_sure,
        "gurobi_sure_s": sure,
        "bara_gerilimleri": [
            {"bara": int(b)+1, "desteksiz_pu": float(v0), "gurobi_pu": vg, "ac_pu": float(va)}
            for b, v0, vg, va in zip(baralar, v_desteksiz, v_gurobi, v_ac)
        ] if ac_kontrol else [],
    }
    return sonuc, net


if __name__ == "__main__":
    config = json.loads((ROOT / "03_model_ve_kod/ayarlar/ilk_durum.json").read_text())
    sonuc, _ = coz(config, config["scenario"])
    hedef = ROOT / "05_deneyler/D005_33_bara_kayipli"
    hedef.mkdir(parents=True, exist_ok=True)
    (hedef / "sonuc.json").write_text(json.dumps(sonuc, indent=2)+"\n")
    print(json.dumps({k: v for k, v in sonuc.items() if k != "bara_gerilimleri"}, indent=2))

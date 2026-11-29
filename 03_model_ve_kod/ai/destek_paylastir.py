"""D011: İnverter kapasitesi içinde, gerilim duyarlılığıyla Q desteğini paylaştır."""
import json
from time import perf_counter

import gurobipy as gp
from gurobipy import GRB
import numpy as np
import pandas as pd
from pandapower.powerflow import LoadflowNotConverged

from egit import ROOT, PV, Q, BARALAR, TOL, ozetle
from sebeke.model import build_network, power_flow, reactive_limits


def ihlal(v, alt, ust):
    return max(alt - v.min(), v.max() - ust, 0.0)


def duzelt(net, q, limit, alt, ust, env):
    """Her adımda yerel gerilim tahminini güncelle ve sonucu AC ile sınat."""
    v = power_flow(net, q)
    adim = 0
    if ihlal(v, alt, ust) <= TOL:
        return q, v, adim, "zaten_uygun"
    for _ in range(3):
        # Bir inverterin Q'sunu az değiştirip tüm baralardaki etkiyi ölç.
        # Kapasitenin üst ucunda ölçüm için küçük bir azalış kullanılır.
        duyar = np.zeros((len(v), len(q)))
        for j in range(len(q)):
            fark = min(1e-3, limit[j] - q[j])
            if fark < 1e-6:
                fark = -min(1e-3, limit[j] + q[j])
            if fark:
                deneme = q.copy()
                deneme[j] += fark
                duyar[:, j] = (power_flow(net, deneme) - v) / fark

        with gp.Model(env=env) as model:
            # Delta Q, her inverterin fiziksel sınırından geriye kalan aralığa uyar.
            dq = model.addVars(len(q), lb=dict(enumerate(-limit-q)),
                               ub=dict(enumerate(limit-q)))
            for i, v0 in enumerate(v):
                v_tahmin = v0 + gp.quicksum(duyar[i,j]*dq[j] for j in range(len(q)))
                model.addConstr(v_tahmin >= alt + 1e-5)
                model.addConstr(v_tahmin <= ust - 1e-5)
            model.setObjective(gp.quicksum(dq[j]*dq[j] for j in range(len(q))), GRB.MINIMIZE)
            model.optimize()
            adim += 1
            if model.Status != GRB.OPTIMAL:
                return q, v, adim, f"qp_durum_{model.Status}"
            aday = np.clip(q + np.array([dq[j].X for j in range(len(q))]), -limit, limit)
        v_aday = power_flow(net, aday)
        if ihlal(v_aday, alt, ust) >= ihlal(v, alt, ust):
            return q, v, adim, "iyilesme_yok"
        q, v = aday, v_aday
        if ihlal(v, alt, ust) <= TOL:
            return q, v, adim, "duzeltildi"
    return q, v, adim, "adim_siniri"


def main():
    hedef = ROOT/"05_deneyler/D011_destek_paylasimi"
    eski = pd.read_csv(ROOT/"05_deneyler/D010_kapasite_kontrolu/kararlar.csv")
    veri = pd.read_csv(ROOT/"04_veri/dogrulama/D009/veri.csv")
    baslangic = eski[eski.model.eq("sinirli")].set_index("senaryo_id").loc[veri.senaryo_id]
    config = json.loads((ROOT/"03_model_ve_kod/ayarlar/ilk_durum.json").read_text())
    alt, ust = config["voltage_min_pu"], config["voltage_max_pu"]
    net = build_network(config, load_scale=1, pv_fraction=0)
    assert list(net.sgen.bus+1) == list(BARALAR)
    p_yuk = [f"p_yuk_{b+1}_mw" for b in net.load.bus]
    q_yuk = [f"q_yuk_{b+1}_mvar" for b in net.load.bus]
    kayit = []
    with gp.Env(empty=True) as env:
        env.setParam("OutputFlag", 0)
        env.start()
        for i, r in enumerate(veri.to_dict("records")):
            net.load.loc[:, "p_mw"] = [r[k] for k in p_yuk]
            net.load.loc[:, "q_mvar"] = [r[k] for k in q_yuk]
            net.sgen.loc[:, "p_mw"] = [r[k] for k in PV]
            limit = reactive_limits(net)
            q0 = np.clip(baslangic.iloc[i][Q].to_numpy(dtype=float), -limit, limit)
            t = perf_counter()
            try:
                q, v, adim, durum = duzelt(net, q0, limit, alt, ust, env)
                ac_ok = bool(np.isfinite(v).all())
                vmin, vmax, hata = float(min(v)), float(max(v)), float(ihlal(v, alt, ust))
            except (LoadflowNotConverged, RuntimeError):
                q, adim, durum = q0, 0, "ac_yakinsamadi"
                vmin = vmax = hata = np.nan
                ac_ok = False
            q_asim = bool(np.any(np.abs(q) > limit + TOL))
            kayit.append({"senaryo_id":r["senaryo_id"], "model":"paylastirilmis",
                          "durum":durum, "qp_adim":adim, "sure_ms":(perf_counter()-t)*1000,
                          "ac_yakinsadi":ac_ok, "kapasite_ihlali":q_asim,
                          "v_min_pu":vmin, "v_max_pu":vmax, "v_ihlali_pu":hata,
                          "uygun":ac_ok and not q_asim and hata<=TOL,
                          "q_mae_mvar":float(np.mean(np.abs(q-[r[k] for k in Q]))),
                          **dict(zip(Q,q))})

    yeni = pd.DataFrame(kayit)
    assert len(yeni)==300 and not yeni.kapasite_ihlali.any()
    assert yeni.loc[baslangic.uygun.to_numpy(), "uygun"].all()
    rapor = {"metrikler":ozetle(pd.concat([eski,yeni],ignore_index=True)),
             "durumlar":yeni.durum.value_counts().to_dict(),
             "qp_adim_toplami":int(yeni.qp_adim.sum()),
             "duzeltme_tetiklenen_ortalama_ms":float(yeni.loc[yeni.qp_adim>0,"sure_ms"].mean()),
             "ortalama_toplam_abs_q_mvar": {
                 "sinirli":float(baslangic[Q].abs().sum(axis=1).mean()),
                 "paylastirilmis":float(yeni[Q].abs().sum(axis=1).mean()),
             }}
    hedef.mkdir(parents=True, exist_ok=True)
    pd.concat([eski,yeni],ignore_index=True).to_csv(hedef/"kararlar.csv",index=False)
    (hedef/"sonuc.json").write_text(json.dumps(rapor,indent=2,ensure_ascii=False)+"\n")
    print(json.dumps(rapor,indent=2,ensure_ascii=False))


if __name__ == "__main__":
    main()

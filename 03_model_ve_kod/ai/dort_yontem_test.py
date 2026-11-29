"""D017: D009 modeliyle dört yöntemin eşleştirilmiş tekrar testi."""
import json
from time import perf_counter

import gurobipy as gp
import joblib
import numpy as np
import pandas as pd
from egit import ROOT, BARALAR, PV, Q, TOL, X, fiziksel_kontrol, ozetle
import pandapower.networks as pn
from pandapower.powerflow import LoadflowNotConverged

from deney_33_bara import coz
from destek_paylastir import duzelt
from sebeke.model import build_network, reactive_limits

YONTEMLER = ("ham_ai", "kontrollu_ai", "gurobi", "ai_baslangicli_gurobi")


def main():
    config = json.loads((ROOT/"03_model_ve_kod/ayarlar/ilk_durum.json").read_text())
    veri = pd.read_csv(ROOT/"04_veri/test/D009/veri.csv")
    kaynak = ROOT/"05_deneyler/D009_ilk_ai"
    paket = joblib.load(kaynak/"mlp.joblib")
    assert len(veri)==300 and veri.senaryo_id.is_unique
    assert paket["girdiler"]==X and paket["hedefler"]==Q
    ozet = pd.read_csv(ROOT/"04_veri/senaryolar/D008_toplu/senaryo_ozeti.csv").set_index("senaryo_id")
    assert ozet.index.is_unique
    alt, ust = config["voltage_min_pu"], config["voltage_max_pu"]
    assert tuple(i["bus"] for i in config["inverters"]) == BARALAR
    kapasite = np.array([i["s_mva"] for i in config["inverters"]])
    girdi = veri[X].to_numpy()
    model = paket["model"]
    model.predict(girdi[:1])

    # Bir defalık şebeke yüklemesi ortak, senaryo kopyaları ilgili yöntemin süresinde.
    t = perf_counter()
    sablon = pn.case33bw()
    sablon_ms = (perf_counter()-t)*1000
    kayit = []
    tahminler = {ad:[] for ad in YONTEMLER}
    with gp.Env(empty=True) as env:
        env.setParam("OutputFlag", 0)
        env.setParam("Threads", 1)
        env.start()
        for i, r in enumerate(veri.to_dict("records")):
            meta = ozet.loc[r["senaryo_id"]]
            senaryo = {"load_scale":float(meta.yuk_carpani), "pv_fraction":float(meta.ortak_pv_orani)}
            pv = np.array([r[k] for k in PV])
            pv_mw = dict(zip(BARALAR,pv))
            assert np.allclose(pv, meta[PV].to_numpy(dtype=float), atol=1e-12)
            # Dört başlangıç sırasını dengeli biçimde dolaş.
            sira = i%len(YONTEMLER)
            for ad in YONTEMLER[sira:]+YONTEMLER[:sira]:
                olcum = {"senaryo_id":r["senaryo_id"], "model":ad,
                         "qp_adim":0, "baslangic_verildi":False, "baslangic_yuklendi":False}

                def tahmin():
                    return model.predict(girdi[i:i+1])[0]

                def kontrollu(net):
                    limit = reactive_limits(net)
                    q0 = np.clip(tahmin(), -limit, limit)
                    q, v, adim, durum = duzelt(net, q0, limit, alt, ust, env)
                    olcum.update(qp_adim=adim, duzeltme_durumu=durum)
                    return q, v

                def baslangic(net):
                    try:
                        q, v = kontrollu(net)
                        if np.isfinite(v).all() and v.min() >= alt-1e-9 and v.max() <= ust+1e-9:
                            return q
                    except (LoadflowNotConverged, RuntimeError):
                        olcum["duzeltme_durumu"] = "baslangic_ac_basarisiz"
                    return None

                t = perf_counter()
                try:
                    if ad == "ham_ai":
                        q = tahmin()
                    elif ad == "kontrollu_ai":
                        net = build_network(config, **senaryo, sablon=sablon)
                        net.sgen.loc[:,"p_mw"] = pv
                        q, _ = kontrollu(net)
                    else:
                        sonuc, _ = coz(config, senaryo, pv_mw, ac_kontrol=False,
                                        sure_siniri=10, sifir_kisayolu=True, env=env,
                                        olcum=olcum, net_sablon=sablon,
                                        baslangic_hazirla=baslangic if ad=="ai_baslangicli_gurobi" else None)
                        q = np.array([sonuc["q_inverter_mvar"][str(b)] for b in BARALAR])
                        olcum["dogrudan_yol"] = sonuc["yontem"]
                except (LoadflowNotConverged, RuntimeError) as hata:
                    q = np.full(3,np.nan)
                    olcum["hata"] = str(hata)
                olcum["sure_ms"] = (perf_counter()-t)*1000
                tahminler[ad].append(q)
                kayit.append(olcum)
            if (i+1)%50==0:
                print(f"{i+1}/300 eşleştirilmiş senaryo",flush=True)

    # Son AC puanlaması karar üretim süresinin dışında, aynı ağ ve toleransla yapılır.
    sureler = pd.DataFrame(kayit)
    assert len(sureler)==1200 and not sureler.duplicated(["senaryo_id","model"]).any()
    kararlar = []
    for ad, liste in tahminler.items():
        q = np.array(liste)
        maske = np.isfinite(q).all(axis=1)
        kararlar.append(fiziksel_kontrol(config,veri.loc[maske],{ad:q[maske]}))
    tablo = pd.concat(kararlar,ignore_index=True)
    metrik = ozetle(tablo)
    for ad in YONTEMLER:
        karar = tablo[tablo.model.eq(ad)]
        q = karar[Q].to_numpy()
        zaman = sureler[sureler.model.eq(ad)]
        ort = float(zaman.sure_ms.mean())
        metrik[ad].update(
            karar_yok=300-len(karar), ortalama_ms=ort,
            medyan_ms=float(zaman.sure_ms.median()),
            p95_ms=float(zaman.sure_ms.quantile(.95)),
            sablon_payli_ortalama_ms=ort+(sablon_ms/300 if ad!="ham_ai" else 0),
            ort_toplam_mutlak_q_mvar=float(np.abs(q).sum(axis=1).mean()),
            ort_amac=float(np.sum((q/kapasite)**2,axis=1).mean()),
            qp_adim=int(zaman.qp_adim.sum()),
            baslangic_verildi=int(zaman.baslangic_verildi.sum()),
            baslangic_yuklendi=int(zaman.baslangic_yuklendi.sum()),
        )
        if ad in ("gurobi","ai_baslangicli_gurobi"):
            metrik[ad]["cozum_yollari"] = zaman.dogrudan_yol.fillna("karar_yok").value_counts().to_dict()

    rapor = {"senaryo":300, "sablon_yukleme_ms":sablon_ms, "is_parcacigi":1,
             "gerilim_kapasite_toleransi":TOL, "gurobi_sure_siniri_s":10, "metrikler":metrik}
    hedef = ROOT/"05_deneyler/D017_dort_yontem"
    hedef.mkdir(parents=True,exist_ok=True)
    sureler.to_csv(hedef/"sureler.csv",index=False)
    tablo.to_csv(hedef/"kararlar.csv",index=False)
    (hedef/"sonuc.json").write_text(json.dumps(rapor,indent=2,ensure_ascii=False)+"\n")
    print(json.dumps(rapor,indent=2,ensure_ascii=False))


if __name__ == "__main__":
    main()

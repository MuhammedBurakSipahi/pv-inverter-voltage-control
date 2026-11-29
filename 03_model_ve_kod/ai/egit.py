"""D009: D008 verisini denetle, gruplara ayır ve ilk MLP'yi değerlendir."""
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
sys.path.insert(0, str(ROOT / "03_model_ve_kod"))

import joblib
import numpy as np
import pandas as pd
from pandapower.powerflow import LoadflowNotConverged
import sklearn
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sebeke.model import build_network, power_flow

TOHUM = 20261107
TOL = 1e-6
BARALAR = (6, 18, 33)
PV = [f"p_pv_{b}_mw" for b in BARALAR]
Q = [f"q_inv_{b}_mvar" for b in BARALAR]
X = [f"{guc}_yuk_{b}_{birim}" for b in range(2, 34)
     for guc, birim in (("p", "mw"), ("q", "mvar"))] + PV


def denetle_ve_ayir(config, kaynak, sonuc_klasoru):
    # Kimlik, sütun ve birim kontrolü. Girdi olarak yalnızca P/Q yük ve PV kullanılır.
    veri = pd.read_csv(kaynak / "egitim_verisi.csv")
    ozet = pd.read_csv(kaynak / "senaryo_ozeti.csv")
    assert list(veri) == ["senaryo_id", *X, *Q]
    assert len(veri) == 2000 and veri.senaryo_id.is_unique and ozet.senaryo_id.is_unique
    assert set(veri.senaryo_id) == set(ozet.loc[ozet.durum == "kabul", "senaryo_id"])
    assert np.isfinite(veri[X+Q].to_numpy()).all() and not veri.duplicated(X).any()
    veri = veri.merge(ozet, on=["senaryo_id", *PV], how="inner", validate="one_to_one")
    assert len(veri) == 2000
    assert set(veri.yontem) == {"sifir_ac", "gurobi"}
    assert (veri[X] >= 0).all().all()
    assert (veri.loc[veri.yontem == "sifir_ac", Q] == 0).all().all()
    assert (veri.v_min_pu >= config["voltage_min_pu"]-TOL).all()
    assert (veri.v_max_pu <= config["voltage_max_pu"]+TOL).all()
    s = np.array([i["s_mva"] for i in config["inverters"]])
    p_nom = np.array([i["p_rated_mw"] for i in config["inverters"]])
    assert tuple(i["bus"] for i in config["inverters"]) == BARALAR
    assert (veri[PV].to_numpy() <= p_nom).all()
    q_sinir = np.sqrt(s**2-veri[PV].to_numpy()**2)
    assert (np.abs(veri[Q].to_numpy()) <= q_sinir + TOL).all()

    # 40 yük–PV grubunun tamamını bölmeden ata. Etiketler seçimde kullanılmaz.
    veri["grup"] = veri.yuk_grubu * 5 + veri.pv_grubu
    assert len(veri.groupby("grup")) == 40 and (veri.groupby("grup").size() == 50).all()
    gruplar = np.random.default_rng(TOHUM).permutation(sorted(veri.grup.unique()))
    bolumler = {}
    for ad, grup in zip(("egitim", "dogrulama", "test"), np.split(gruplar, [28, 34])):
        bolum = veri[veri.grup.isin(grup)].copy()
        hedef = ROOT / "04_veri" / ad / "D009"
        hedef.mkdir(parents=True, exist_ok=True)
        bolum[["senaryo_id", *X, *Q]].to_csv(hedef/"veri.csv", index=False)
        bolumler[ad] = bolum
    harita = pd.concat([b[["senaryo_id", "grup"]].assign(bolum=ad)
                       for ad, b in bolumler.items()])
    harita.to_csv(sonuc_klasoru / "bolum_kaydi.csv", index=False)
    denetim = {
        "deneme": len(ozet), "gecerli": len(veri),
        "yontem_sayilari": veri.yontem.value_counts().to_dict(),
        "kayitli_senaryo_sureleri_toplami_s": float(ozet.toplam_sure_s.sum()),
        "gurobi_cozum_sureleri_s": float(ozet.gurobi_sure_s.sum()),
        "sifir_kontrol_sureleri_s": float(ozet.sifir_kontrol_sure_s.sum()),
        "ek_ac_saglama_sureleri_s": float(ozet.ac_sure_s.sum()),
        "ek_ac_saglama_sayisi": int(ozet.ac_farki_pu.notna().sum()),
        "maks_ek_ac_farki_pu": float(ozet.ac_farki_pu.max()),
        "bolumler": {ad: {"satir": len(b), "sifir_ac": int(b.yontem.eq("sifir_ac").sum()),
                         "gruplar": sorted(b.grup.unique().astype(int).tolist())}
                    for ad,b in bolumler.items()},
        "csv_sha256": hashlib.sha256((kaynak/"egitim_verisi.csv").read_bytes()).hexdigest(),
    }
    return bolumler, denetim


def fiziksel_kontrol(config, veri, tahminler):
    # Bir şebeke kur, her satırın gerçek P/Q tüketimi ve PV üretimiyle güncelle.
    net = build_network(config, load_scale=1.0, pv_fraction=0.0)
    assert list(net.sgen.bus + 1) == list(BARALAR)
    p_sutun = [f"p_yuk_{b+1}_mw" for b in net.load.bus]
    q_sutun = [f"q_yuk_{b+1}_mvar" for b in net.load.bus]
    s = net.sgen.sn_mva.to_numpy()
    kayitlar = []
    for i, row in enumerate(veri.to_dict("records")):
        net.load.loc[:, "p_mw"] = [row[k] for k in p_sutun]
        net.load.loc[:, "q_mvar"] = [row[k] for k in q_sutun]
        p_pv = np.array([row[k] for k in PV])
        net.sgen.loc[:, "p_mw"] = p_pv
        q_max = np.sqrt(s**2-p_pv**2)
        for ad, q_degerleri in tahminler.items():
            q = q_degerleri[i]
            kapasite_ihlali = bool(np.any(np.abs(q) > q_max + TOL))
            try:
                v = power_flow(net, q)
                en_az, en_cok = float(v.min()), float(v.max())
                ihlal = max(config["voltage_min_pu"]-en_az, en_cok-config["voltage_max_pu"], 0)
                ac_ok = bool(np.isfinite(v).all())
            except (LoadflowNotConverged, RuntimeError):
                en_az = en_cok = ihlal = np.nan
                ac_ok = False
            kayitlar.append({
                "senaryo_id": row["senaryo_id"], "model": ad, "ac_yakinsadi": ac_ok,
                "kapasite_ihlali": kapasite_ihlali, "v_min_pu": en_az, "v_max_pu": en_cok,
                "v_ihlali_pu": ihlal, "uygun": ac_ok and not kapasite_ihlali and ihlal <= TOL,
                "q_mae_mvar": float(np.mean(np.abs(q - np.array([row[k] for k in Q])))),
                **dict(zip(Q, q)),
            })
    return pd.DataFrame(kayitlar)


def ozetle(kayitlar):
    return {
        ad: {"senaryo": len(g), "uygun": int(g.uygun.sum()),
             "ac_yakinsamadi": int((~g.ac_yakinsadi).sum()),
             "gerilim_ihlali": int((g.v_ihlali_pu > TOL).sum()),
             "kapasite_ihlali": int(g.kapasite_ihlali.sum()),
             "en_buyuk_gerilim_ihlali_pu": float(g.v_ihlali_pu.max()),
             "q_mae_mvar": float(g.q_mae_mvar.mean())}
        for ad, g in kayitlar.groupby("model")
    }


def main():
    kaynak = ROOT / "04_veri/senaryolar/D008_toplu"
    hedef = ROOT / "05_deneyler/D009_ilk_ai"
    hedef.mkdir(parents=True, exist_ok=True)
    config = json.loads((ROOT / "03_model_ve_kod/ayarlar/ilk_durum.json").read_text())
    bolumler, denetim = denetle_ve_ayir(config, kaynak, hedef)
    (hedef/"veri_denetimi.json").write_text(json.dumps(denetim, indent=2, ensure_ascii=False)+"\n")
    print("Veri denetimi tamamlandı: 1400 eğitim, 300 doğrulama, 300 test.", flush=True)

    egitim, dogrulama, test = (bolumler[b] for b in ("egitim", "dogrulama", "test"))
    adaylar = {
        "MLP_32_16": make_pipeline(StandardScaler(), MLPRegressor(
            hidden_layer_sizes=(32,16), max_iter=600, n_iter_no_change=35,
            tol=1e-6, random_state=TOHUM)),
        "MLP_64_32": make_pipeline(StandardScaler(), MLPRegressor(
            hidden_layer_sizes=(64,32), max_iter=600, n_iter_no_change=35,
            tol=1e-6, random_state=TOHUM)),
    }
    sureler = {}
    for ad, model in adaylar.items():
        t = perf_counter()
        model.fit(egitim[X].to_numpy(), egitim[Q].to_numpy())
        sureler[ad] = perf_counter()-t
    dog_kayit = fiziksel_kontrol(config, dogrulama,
                                {ad: m.predict(dogrulama[X].to_numpy()) for ad,m in adaylar.items()})
    dog_ozet = ozetle(dog_kayit)
    secilen = min(adaylar, key=lambda ad: (-dog_ozet[ad]["uygun"], dog_ozet[ad]["q_mae_mvar"]))
    dog_kayit.to_csv(hedef/"dogrulama_kararlari.csv", index=False)
    print(f"Doğrulamada seçilen ağ: {secilen}. Test hesabı başladı.", flush=True)

    ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    ridge.fit(egitim[X].to_numpy(), egitim[Q].to_numpy())
    modeller = {secilen: adaylar[secilen], "Ridge": ridge}
    x_test = test[X].to_numpy()
    tahminler = {"Gurobi_veya_sifir":test[Q].to_numpy(), "Sabit_sifir":np.zeros((len(test),3))}
    tahmin_ms = {}
    for ad, m in modeller.items():
        m.predict(x_test[:1])  # İlk çağrıyı zaman ölçümünden ayrı tut.
        tahminler[ad] = m.predict(x_test)
        t = perf_counter()
        for x in x_test:
            m.predict(x.reshape(1,-1))
        tahmin_ms[ad] = (perf_counter()-t)*1000/len(x_test)

    test_kayit = fiziksel_kontrol(config, test, tahminler)
    test_kayit.to_csv(hedef/"test_kararlari.csv", index=False)
    rapor = {"secilen_mlp":secilen, "egitim_sureleri_s":sureler,
             "dogrulama":dog_ozet, "test":ozetle(test_kayit),
             "tek_ornek_ortalama_tahmin_ms":tahmin_ms, "gerilim_toleransi_pu":TOL,
             "kapasite_toleransi_mvar":TOL, "sklearn_surumu":sklearn.__version__,
             "tohum":TOHUM, "tahmin_duzeltmesi":"yok"}
    (hedef/"metrikler.json").write_text(json.dumps(rapor, indent=2, ensure_ascii=False)+"\n")
    joblib.dump({"model":modeller[secilen], "girdiler":X, "hedefler":Q},
                hedef/"mlp.joblib")
    print(json.dumps(rapor, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()

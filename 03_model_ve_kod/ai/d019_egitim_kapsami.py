"""D026: D019'u yeni çalışma noktalarıyla eğit ve önceden ayrılan testte ölç."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from egit import BARALAR, PV, Q, ROOT, X, fiziksel_kontrol, ozetle

import gurobipy as gp
import joblib
import numpy as np
import pandas as pd
from pandapower.networks import case33bw
from sklearn.base import clone
from threadpoolctl import threadpool_limits

from deney_33_bara import coz
from gerilim_payli_egitim import PAYLI_ALT_SINIR, bolumu_oku

DENEY = ROOT / "05_deneyler/D026_d019_egitim_kapsami"
ORIGINAL = ROOT / "05_deneyler/D019_d009_gerilim_payi/D009_67_payli.joblib"
ADAY = DENEY / "D026_modeli.joblib"
ZOR_GRUPLAR = ((6, 0), (7, 0))
TOHUMLAR = {"egitim": 260113, "test": 260114}
MODELLER = {"D019": ORIGINAL, "D026": ADAY}


def sha256(dosya):
    return hashlib.sha256(dosya.read_bytes()).hexdigest()


def senaryo_plani(config, bolum):
    """D008 ile aynı yük/PV aralıklarından yeni ve bağımsız girdiler çek."""
    rng = np.random.default_rng(TOHUMLAR[bolum])
    if bolum == "egitim":
        gruplar = list(ZOR_GRUPLAR) * 100
    else:
        diger = [(y, p) for y in range(8) for p in range(5) if (y, p) not in ZOR_GRUPLAR]
        gruplar = list(ZOR_GRUPLAR) * 50 + diger * 5 + [diger[i] for i in rng.permutation(len(diger))[:10]]
    rng.shuffle(gruplar)
    kayitlar = []
    for i, (yuk, pv) in enumerate(gruplar, 1):
        yuk_carpani = rng.uniform(.65 + yuk * .075, .65 + (yuk + 1) * .075)
        ortak_pv = rng.uniform(pv / 5, (pv + 1) / 5)
        uretim = np.clip(ortak_pv + rng.uniform(-.12, .12, len(PV)), 0, 1)
        kayitlar.append({
            "senaryo_id": f"D026_{bolum}_{i:03}",
            "yuk_grubu": yuk, "pv_grubu": pv,
            "yuk_carpani": yuk_carpani, "ortak_pv_orani": ortak_pv,
            **{sutun: float(oran * inv["p_rated_mw"])
               for sutun, oran, inv in zip(PV, uretim, config["inverters"])},
        })
    return pd.DataFrame(kayitlar)


def etiketle(plan, config, bolum):
    """Optimum Q'yu kaydet ve her etiketi bağımsız AC hesabıyla doğrula."""
    sablon = case33bw()
    kayitlar = []
    t = perf_counter()
    with gp.Env(empty=True) as env:
        env.setParam("OutputFlag", 0)
        env.setParam("Threads", 1)
        env.start()
        for i, satir in enumerate(plan.to_dict("records"), 1):
            senaryo = {"load_scale": satir["yuk_carpani"], "pv_fraction": satir["ortak_pv_orani"]}
            pv_mw = {bara: satir[sutun] for bara, sutun in zip(BARALAR, PV)}
            try:
                sonuc, net = coz(config, senaryo, pv_mw, ac_kontrol=True, sure_siniri=20,
                                 sifir_kisayolu=True, env=env, net_sablon=sablon)
            except RuntimeError as hata:
                if "durum kodu 9" not in str(hata):
                    raise RuntimeError(f"{satir['senaryo_id']}: {hata}") from hata
                sonuc, net = coz(config, senaryo, pv_mw, ac_kontrol=True, sure_siniri=90,
                                 sifir_kisayolu=True, env=env, net_sablon=sablon)
            # Gurobi ile aynı şebekeden modelin 67 girdisini çıkar.
            kayit = dict(satir)
            for bara, yuk in net.load.groupby("bus")[["p_mw", "q_mvar"]].sum().iterrows():
                kayit[f"p_yuk_{bara + 1}_mw"] = float(yuk["p_mw"])
                kayit[f"q_yuk_{bara + 1}_mvar"] = float(yuk["q_mvar"])
            kayit.update({sutun: sonuc["q_inverter_mvar"][str(bara)] for sutun, bara in zip(Q, BARALAR)})
            kayit.update(yontem=sonuc["yontem"], v_min_pu=sonuc["min_pu"], v_max_pu=sonuc["max_pu"],
                         ac_farki_pu=sonuc["gurobi_ac_maks_fark_pu"])
            kayitlar.append(kayit)
            if i % 50 == 0:
                print(f"{bolum} | {i}/{len(plan)} etiket hazır | {perf_counter()-t:.1f} s", flush=True)
    veri = pd.DataFrame(kayitlar)
    assert np.isfinite(veri[X + Q].to_numpy()).all()
    return veri, perf_counter() - t


def tahmin_oturumu(ad):
    paket = joblib.load(MODELLER[ad])
    assert paket["girdiler"] == X and paket["hedefler"] == Q
    model = paket["model"]
    cikti = []
    with threadpool_limits(limits=1):
        for bolum in ("dogrulama", "test"):
            dosya = ROOT / "04_veri/dogrulama/D009/veri.csv" if bolum == "dogrulama" else DENEY / "yeni_test_verisi.csv"
            veri = pd.read_csv(dosya)
            girdi = veri[X].to_numpy()
            model.predict(girdi[:1])
            for i, kimlik in enumerate(veri["senaryo_id"]):
                satir = girdi[i:i+1]
                t = perf_counter()
                q = model.predict(satir)[0]
                sure_ms = (perf_counter() - t) * 1000
                cikti.append({"bolum": bolum, "senaryo_id": kimlik, "tahmin_ms": sure_ms, **dict(zip(Q, q))})
    pd.DataFrame(cikti).to_csv(DENEY / f"{ad}_tahminleri.csv", index=False)


def degerlendir(config, veri, bolum):
    tahminler, sureler = {}, {}
    for ad in MODELLER:
        tablo = pd.read_csv(DENEY / f"{ad}_tahminleri.csv")
        tablo = tablo[tablo["bolum"].eq(bolum)].set_index("senaryo_id")
        assert tablo.index.is_unique and set(tablo.index) == set(veri["senaryo_id"])
        tablo = tablo.loc[veri["senaryo_id"]]
        tahminler[ad] = tablo[Q].to_numpy()
        sureler[ad] = tablo["tahmin_ms"].to_numpy()

    kararlar = fiziksel_kontrol(config, veri, tahminler)
    assert len(kararlar) == len(veri) * len(MODELLER)
    kararlar["toplam_mutlak_q_mvar"] = kararlar[Q].abs().sum(axis=1)
    meta = veri.set_index("senaryo_id")[["yuk_grubu", "pv_grubu"]]
    kararlar = kararlar.join(meta, on="senaryo_id", validate="many_to_one")
    kararlar["yuksek_yuk_dusuk_pv"] = kararlar["yuk_grubu"].isin([6, 7]) & kararlar["pv_grubu"].eq(0)
    metrikler = ozetle(kararlar)
    for ad, grup in kararlar.groupby("model"):
        assert grup["senaryo_id"].tolist() == veri["senaryo_id"].tolist()
        kararlar.loc[grup.index, "tahmin_ms"] = sureler[ad]
        metrikler[ad].update(
            ortalama_ms=float(np.mean(sureler[ad])),
            p95_ms=float(np.quantile(sureler[ad], .95)),
            ort_toplam_mutlak_q_mvar=float(grup["toplam_mutlak_q_mvar"].mean()),
            toplam_gerilim_acigi_pu=float(grup["v_ihlali_pu"].sum()),
            yuksek_yuk_dusuk_pv=ozetle(grup[grup["yuksek_yuk_dusuk_pv"]])[ad],
            diger_senaryolar=ozetle(grup[~grup["yuksek_yuk_dusuk_pv"]])[ad],
        )
    pivot = kararlar.pivot(index="senaryo_id", columns="model", values="uygun")
    kararlar.to_csv(DENEY / f"{bolum}_kararlari.csv", index=False)
    return {
        "metrikler": metrikler,
        "kazanilan": int((~pivot["D019"] & pivot["D026"]).sum()),
        "kaybedilen": int((pivot["D019"] & ~pivot["D026"]).sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tahmin", choices=MODELLER, help="Yalnızca seçilen modelin tahmin oturumunu çalıştır")
    args = parser.parse_args()
    if args.tahmin:
        tahmin_oturumu(args.tahmin)
        return

    config = json.loads((ROOT / "03_model_ve_kod/ayarlar/ilk_durum.json").read_text())
    assert tuple(inv["bus"] for inv in config["inverters"]) == BARALAR
    eski_model_sha = sha256(ORIGINAL)
    eski_ozet = pd.read_csv(ROOT / "04_veri/senaryolar/D008_toplu/senaryo_ozeti.csv").set_index("senaryo_id")
    egitim = bolumu_oku("egitim", eski_ozet)
    dog = bolumu_oku("dogrulama", eski_ozet)
    assert len(egitim) == 1400 and len(dog) == 300
    assert set(egitim["senaryo_id"]).isdisjoint(dog["senaryo_id"])
    dog = dog.join(eski_ozet[["yuk_grubu", "pv_grubu"]], on="senaryo_id")
    eski_etiket_dosyasi = DENEY.parent / "D018_gerilim_payli_egitim/payli_egitim_etiketleri.csv"
    eski_etiket = pd.read_csv(eski_etiket_dosyasi).set_index("senaryo_id")
    assert eski_etiket.index.is_unique and set(eski_etiket.index) == set(egitim["senaryo_id"])
    y_eski = eski_etiket.loc[egitim["senaryo_id"], Q].to_numpy()
    assert np.isfinite(y_eski).all()

    egitim_plani = senaryo_plani(config, "egitim")
    test_plani = senaryo_plani(config, "test")
    fiziksel_girdiler = ["yuk_carpani", *PV]
    tum_girdiler = pd.concat([eski_ozet[fiziksel_girdiler], egitim_plani[fiziksel_girdiler],
                             test_plani[fiziksel_girdiler]], ignore_index=True).round(12)
    assert not tum_girdiler.duplicated().any()
    DENEY.mkdir(parents=True, exist_ok=True)
    # Aday eğitilmeden önce test senaryolarının kimlik ve girdilerini sabitle.
    test_plan_dosyasi = DENEY / "kilitli_test_plani.csv"
    test_plani.to_csv(test_plan_dosyasi, index=False)
    test_sha = sha256(test_plan_dosyasi)

    yeni_egitim, etiket_s = etiketle(egitim_plani, dict(config, voltage_min_pu=PAYLI_ALT_SINIR), "egitim")
    yeni_egitim.to_csv(DENEY / "ek_egitim_verisi.csv", index=False)
    referans = joblib.load(ORIGINAL)
    assert referans["girdiler"] == X and referans["hedefler"] == Q
    model = clone(referans["model"])
    x = np.vstack((egitim[X].to_numpy(), yeni_egitim[X].to_numpy()))
    y = np.vstack((y_eski, yeni_egitim[Q].to_numpy()))
    with threadpool_limits(limits=1):
        t = perf_counter()
        model.fit(x, y)
        egitim_s = perf_counter() - t
    joblib.dump({"model": model, "girdiler": X, "hedefler": Q}, ADAY)
    aday_sha = sha256(ADAY)
    print("Tek ağ eğitildi ve kaydedildi. Kilitli test etiketleri üretiliyor.", flush=True)

    assert sha256(test_plan_dosyasi) == test_sha
    test, test_s = etiketle(test_plani, config, "test")
    test.to_csv(DENEY / "yeni_test_verisi.csv", index=False)
    for ad in MODELLER:
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "--tahmin", ad], check=True)
    rapor = {
        "egitim_sayisi": len(x), "ek_egitim_sayisi": len(yeni_egitim),
        "tohumlar": TOHUMLAR, "kilitli_test_sha256": test_sha,
        "d019_sha256": eski_model_sha, "d026_sha256": aday_sha,
        "egitim_alt_siniri_pu": PAYLI_ALT_SINIR, "egitim_s": egitim_s,
        "ek_egitim_etiket_s": etiket_s, "test_etiket_s": test_s,
        "egitim_yineleme": int(model.steps[-1][1].n_iter_),
        "dogrulama": degerlendir(config, dog, "dogrulama"),
        "yeni_test": degerlendir(config, test, "test"),
    }
    assert sha256(ORIGINAL) == eski_model_sha and sha256(ADAY) == aday_sha
    (DENEY / "sonuc.json").write_text(json.dumps(rapor, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(rapor, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

"""D018: Küçük MLP için girdi sadeleştirmesi ve gerilim payı deneyi."""
import json
from time import perf_counter

import gurobipy as gp
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from threadpoolctl import threadpool_limits

from egit import BARALAR, PV, Q, ROOT, X, fiziksel_kontrol, ozetle
import pandapower.networks as pn

from deney_33_bara import coz


PAYLI_ALT_SINIR = 0.9505
GIRDILER = ["yuk_carpani", *PV]


def bolumu_oku(ad, ozet):
    veri = pd.read_csv(ROOT / "04_veri" / ad / "D009/veri.csv")
    meta = ozet.loc[veri["senaryo_id"]].reset_index(drop=True)
    np.testing.assert_allclose(veri[PV], meta[PV], rtol=0, atol=1e-12)
    sifir = veri[Q].eq(0).all(axis=1)
    assert veri["senaryo_id"].is_unique and sifir.equals(meta["yontem"].eq("sifir_ac"))
    return veri.join(meta[["yuk_carpani", "ortak_pv_orani", "yontem", "v_min_pu"]])


def payli_etiketleri_uret(egitim, config):
    # Orijinal Q=0 etiketleri korunur. Yalnızca destek gereken eğitim satırları çözülür.
    hedefler = egitim[["senaryo_id", "yontem", "v_min_pu", *Q]].copy()
    destek = egitim[egitim["yontem"].eq("gurobi")]
    print(f"Eğitim etiketi: {len(egitim) - len(destek)} sıfır, {len(destek)} Gurobi", flush=True)
    t = perf_counter()
    sablon = pn.case33bw()
    with gp.Env(empty=True) as env:
        env.setParam("OutputFlag", 0)
        env.setParam("Threads", 1)
        env.start()
        for sayac, (indeks, satir) in enumerate(destek.iterrows(), 1):
            senaryo = {"load_scale": satir["yuk_carpani"], "pv_fraction": satir["ortak_pv_orani"]}
            pv_mw = dict(zip(BARALAR, satir[PV]))
            try:
                sonuc, _ = coz(config, senaryo, pv_mw, ac_kontrol=False,
                                sure_siniri=15, env=env, net_sablon=sablon)
            except RuntimeError as hata:
                raise RuntimeError(f'{satir["senaryo_id"]}: {hata}') from hata
            hedefler.loc[indeks, Q] = [sonuc["q_inverter_mvar"][str(bara)] for bara in BARALAR]
            hedefler.loc[indeks, "v_min_pu"] = sonuc["min_pu"]
            if sayac % 50 == 0 or sayac == len(destek):
                print(f"{sayac}/{len(destek)} paylı çözüm | {perf_counter() - t:.1f} s", flush=True)
    assert hedefler.loc[destek.index, "v_min_pu"].ge(PAYLI_ALT_SINIR - 1e-7).all()
    return hedefler, perf_counter() - t


def tahminleri_olc(modeller, dogrulama):
    girdiler = {ad: dogrulama[sutunlar].to_numpy() for ad, (_, sutunlar) in modeller.items()}
    tahminler = {ad: np.empty((len(dogrulama), len(Q))) for ad in modeller}
    sureler = {ad: np.empty(len(dogrulama)) for ad in modeller}
    adlar = list(modeller)
    for ad, (model, _) in modeller.items():
        model.predict(girdiler[ad][:1])  # İlk çağrı ölçümden ayrı.
    for i in range(len(dogrulama)):
        sira = i % len(adlar)
        for ad in adlar[sira:] + adlar[:sira]:
            model, _ = modeller[ad]
            satir = girdiler[ad][i:i+1]
            t = perf_counter()
            tahmin = model.predict(satir)[0]
            sureler[ad][i] = (perf_counter() - t) * 1000
            tahminler[ad][i] = tahmin
    return tahminler, sureler


def main():
    config = json.loads((ROOT / "03_model_ve_kod/ayarlar/ilk_durum.json").read_text())
    ozet = pd.read_csv(ROOT / "04_veri/senaryolar/D008_toplu/senaryo_ozeti.csv").set_index("senaryo_id")
    assert ozet.index.is_unique
    egitim = bolumu_oku("egitim", ozet)
    dogrulama = bolumu_oku("dogrulama", ozet)
    assert len(egitim) == 1400 and len(dogrulama) == 300
    assert set(egitim["senaryo_id"]).isdisjoint(dogrulama["senaryo_id"])

    paket = joblib.load(ROOT / "05_deneyler/D009_ilk_ai/mlp.joblib")
    assert paket["girdiler"] == X and paket["hedefler"] == Q
    referans = paket["model"]
    payli_config = dict(config, voltage_min_pu=PAYLI_ALT_SINIR)
    etiketler, etiket_suresi = payli_etiketleri_uret(egitim, payli_config)
    hedef = ROOT / "05_deneyler/D018_gerilim_payli_egitim"
    hedef.mkdir(parents=True, exist_ok=True)
    etiketler.to_csv(hedef / "payli_egitim_etiketleri.csv", index=False)

    modeller = {"D009": (referans, X)}
    egitim_sureleri = {}
    x_egitim = egitim[GIRDILER].to_numpy()
    with threadpool_limits(limits=1):
        for ad, y in (("MLP_4", egitim[Q]), ("MLP_4_payli", etiketler[Q])):
            model = clone(referans)
            t = perf_counter()
            model.fit(x_egitim, y.to_numpy())
            egitim_sureleri[ad] = perf_counter() - t
            modeller[ad] = (model, GIRDILER)
        tahminler, sureler = tahminleri_olc(modeller, dogrulama)

    # Tüm tahminler aynı özgün Q etiketi ve 0,95–1,05 p.u. sınırlarıyla puanlanır.
    kararlar = fiziksel_kontrol(config, dogrulama, tahminler)
    meta = dogrulama[["senaryo_id", "yontem"]].rename(columns={"yontem": "referans_yontem"})
    kararlar = kararlar.merge(meta, on="senaryo_id", validate="many_to_one")
    sure = pd.DataFrame(sureler).assign(senaryo_id=dogrulama["senaryo_id"])
    sure = sure.melt(id_vars="senaryo_id", var_name="model", value_name="tahmin_ms")
    kararlar = kararlar.merge(sure, on=["senaryo_id", "model"], validate="one_to_one")
    assert len(kararlar) == len(sure) == 900 and np.isfinite(kararlar[Q]).all().all()
    kararlar["toplam_mutlak_q_mvar"] = kararlar[Q].abs().sum(axis=1)
    kapasite = np.array([inv["s_mva"] for inv in config["inverters"]])
    kararlar["normalize_amac"] = np.square(kararlar[Q].to_numpy() / kapasite).sum(axis=1)
    metrikler = ozetle(kararlar)
    for ad, grup in kararlar.groupby("model"):
        metrikler[ad].update(
            ortalama_ms=float(grup["tahmin_ms"].mean()),
            p95_ms=float(grup["tahmin_ms"].quantile(.95)),
            ort_toplam_mutlak_q_mvar=float(grup["toplam_mutlak_q_mvar"].mean()),
            ort_normalize_amac=float(grup["normalize_amac"].mean()),
            alt_gruplar={
                yol: dict(ozetle(alt)[ad],
                          ort_toplam_mutlak_q_mvar=float(alt["toplam_mutlak_q_mvar"].mean()))
                for yol, alt in grup.groupby("referans_yontem")
            },
        )
    rapor = {
        "egitim_satiri": len(egitim), "dogrulama_satiri": len(dogrulama),
        "payli_cozum": int(etiketler["yontem"].eq("gurobi").sum()),
        "korunan_sifir_etiketi": int(etiketler["yontem"].eq("sifir_ac").sum()),
        "payli_egitim_alt_siniri_pu": PAYLI_ALT_SINIR,
        "dogrulama_gerilim_sinirlari_pu": [config["voltage_min_pu"], config["voltage_max_pu"]],
        "referans_ort_toplam_mutlak_q_mvar": float(dogrulama[Q].abs().sum(axis=1).mean()),
        "referans_ort_normalize_amac": float(np.square(dogrulama[Q].to_numpy() / kapasite).sum(axis=1).mean()),
        "etiket_uretimi_s": etiket_suresi, "egitim_sureleri_s": egitim_sureleri,
        "metrikler": metrikler,
    }
    kararlar.to_csv(hedef / "dogrulama_kararlari.csv", index=False)
    for ad in egitim_sureleri:
        model, girdiler = modeller[ad]
        joblib.dump({"model": model, "girdiler": girdiler, "hedefler": Q}, hedef / f"{ad}.joblib")
    (hedef / "sonuc.json").write_text(json.dumps(rapor, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(rapor, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

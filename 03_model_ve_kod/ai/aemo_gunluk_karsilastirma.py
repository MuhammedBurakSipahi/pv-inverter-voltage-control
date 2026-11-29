"""D021: AEMO verileriyle beş dakikalık bir günü dört yöntemle simüle et."""
import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path
from time import perf_counter

from egit import BARALAR, PV, Q, ROOT, TOL, X

import gurobipy as gp
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pandapower.networks import case33bw
from pandapower.powerflow import LoadflowNotConverged
from threadpoolctl import threadpool_limits

from deney_33_bara import coz
from destek_paylastir import duzelt
from dort_yontem_test import YONTEMLER
from sebeke.model import build_network, power_flow, reactive_limits

GUN = "2025-02-03"
REGION = "QLD1"
SANTRALLER = {"CLERMSF1": (6, 75), "DAYDSF1": (18, 150), "LILYSF1": (33, 100)}
ADIM_SAAT = 5 / 60
HAM = ROOT / "04_veri/ham/D021_aemo"
DENEY = ROOT / "05_deneyler/D021_aemo_5dk"
GRAFIK = ROOT / "06_sonuclar/grafikler/D021_aemo_5dk"
ARSIV_URL = (
    "https://nemweb.com.au/Data_Archive/Wholesale_Electricity/MMSDM/2025/"
    "MMSDM_2025_02/MMSDM_Historical_Data_SQLLoader/DATA/"
)
ETIKETLER = dict(zip(YONTEMLER, ("Ham AI", "Kontrollü AI", "Gurobi", "AI başlangıçlı Gurobi")))
RENKLER = dict(zip(YONTEMLER, ("#bc4b51", "#047b72", "#24355d", "#a26712")))
CIZGILER = dict(zip(YONTEMLER, ("-", "--", "-", ":")))


def aemo_oku(dosya, kimlik, secim, alan, tarihler):
    """Yalnızca seçilen seri ve aralıkları aylık AEMO CSV arşivinden oku."""
    import csv

    kayitlar = []
    zamanlar = set(tarihler.strftime("%Y/%m/%d %H:%M:%S"))
    with zipfile.ZipFile(dosya) as zip_dosyasi:
        csv_adi, = zip_dosyasi.namelist()
        with zip_dosyasi.open(csv_adi) as veri:
            for satir in csv.reader(io.TextIOWrapper(veri, encoding="utf-8-sig")):
                if satir[0] == "I":
                    kolon = {ad: i for i, ad in enumerate(satir)}
                if satir[0] != "D":
                    continue
                zaman = satir[kolon["SETTLEMENTDATE"]]
                seri = satir[kolon[kimlik]]
                if zaman not in zamanlar or seri not in secim:
                    continue
                if "INTERVENTION" in kolon and satir[kolon["INTERVENTION"]] != "0":
                    continue
                if "PRICE_STATUS" in kolon and satir[kolon["PRICE_STATUS"]] != "FIRM":
                    raise ValueError(f"Kesinleşmemiş fiyat kaydı: {zaman}")
                kayitlar.append((zaman, seri, float(satir[kolon[alan]])))
    tablo = pd.DataFrame(kayitlar, columns=["zaman", "seri", "deger"])
    tablo["zaman"] = pd.to_datetime(tablo["zaman"], format="%Y/%m/%d %H:%M:%S").dt.tz_localize("Australia/Brisbane")
    tablo = tablo.pivot(index="zaman", columns="seri", values="deger").reindex(tarihler)
    if set(tablo.columns) != set(secim) or not np.isfinite(tablo.to_numpy()).all():
        raise ValueError(f"AEMO kaydı eksik: {dosya.name}")
    return tablo


def gunluk_veriyi_hazirla(arsiv, *, gun=GUN, hedef=HAM):
    baslangic = pd.Timestamp(gun, tz="Australia/Brisbane")
    baslar = pd.date_range(baslangic, periods=288, freq="5min", name="baslangic_aest")
    bitisler = baslar + pd.Timedelta(minutes=5)
    alanlar = [
        ("DISPATCHREGIONSUM", "REGIONID", {REGION}, "INITIALSUPPLY"),
        ("DISPATCH_UNIT_SCADA", "DUID", set(SANTRALLER), "SCADAVALUE"),
        ("TRADINGPRICE", "REGIONID", {REGION}, "RRP"),
    ]
    kaynaklar = {}
    talep, pv, fiyat = [
        aemo_oku(arsiv / f"{tablo}.zip", kimlik, secim, alan, bitisler)
        for tablo, kimlik, secim, alan in alanlar
    ]
    for tablo, _, _, alan in alanlar:
        dosya = arsiv / f"{tablo}.zip"
        kaynaklar[tablo] = {
            "alan": alan,
            "url": f"{ARSIV_URL}PUBLIC_ARCHIVE%23{tablo}%23FILE01%23202502010000.zip",
            "sha256": hashlib.sha256(dosya.read_bytes()).hexdigest(),
        }
    ham = pd.DataFrame({
        "baslangic_aest": baslar,
        "bitis_aest": bitisler,
        "qld_talep_mw": talep[REGION].to_numpy(),
        **{santral: pv[santral].to_numpy() for santral in SANTRALLER},
        "spot_aud_mwh": fiyat[REGION].to_numpy(),
    })
    hedef.mkdir(parents=True, exist_ok=True)
    ham.to_csv(hedef / f"aemo_{gun}_5dk.csv", index=False)
    (hedef / "kaynaklar.json").write_text(json.dumps(kaynaklar, indent=2) + "\n")


def simulasyon(ham, config, model, *, yontemler=YONTEMLER, gurobi_olc=False):
    sablon = case33bw()
    baz = build_network(config, load_scale=1.0, pv_fraction=0.0, sablon=sablon)
    p_baz = baz.load.groupby("bus").p_mw.sum()
    q_baz = baz.load.groupby("bus").q_mvar.sum()
    alt, ust = config["voltage_min_pu"], config["voltage_max_pu"]
    p_nom = np.array([inv["p_rated_mw"] for inv in config["inverters"]])
    profil = ham.copy()
    # Bölgesel günlük tepeyi test şebekesinin nominal yüküne eşle.
    profil["yuk_carpani"] = profil["qld_talep_mw"] / profil["qld_talep_mw"].max()
    profil["yuk_mw"] = profil["yuk_carpani"] * p_baz.sum()
    for j, (santral, (bara, kapasite)) in enumerate(SANTRALLER.items()):
        profil[f"p_pv_{bara}_mw"] = (profil[santral] / kapasite).clip(0, 1) * p_nom[j]
    profil["pv_toplam_mw"] = profil[PV].sum(axis=1)

    girdiler = {}
    for bara in range(2, 34):
        girdiler[f"p_yuk_{bara}_mw"] = profil["yuk_carpani"] * p_baz.get(bara - 1, 0.0)
        girdiler[f"q_yuk_{bara}_mvar"] = profil["yuk_carpani"] * q_baz.get(bara - 1, 0.0)
    girdi = pd.DataFrame(girdiler).join(profil[PV])[X].to_numpy()
    if model is not None:
        model.predict(girdi[:1])
    power_flow(baz, np.zeros(len(BARALAR)))  # İlk AC çağrısı süre ölçümünden önce.
    kayitlar = []
    with gp.Env(empty=True) as env:
        env.setParam("OutputFlag", 0)
        env.setParam("Threads", 1)
        env.start()
        for i, satir in enumerate(profil.to_dict("records")):
            senaryo = {"load_scale": satir["yuk_carpani"], "pv_fraction": 0.0}
            pv = np.array([satir[k] for k in PV])
            pv_mw = dict(zip(BARALAR, pv))
            net_ac = build_network(config, **senaryo, sablon=sablon)
            net_ac.sgen.loc[:, "p_mw"] = pv
            limit_ac = reactive_limits(net_ac)
            v0 = power_flow(net_ac, np.zeros(len(BARALAR)))
            profil.at[i, "desteksiz_vmin_pu"] = v0.min()

            def kontrollu(net):
                limit = reactive_limits(net)
                q0 = np.clip(model.predict(girdi[i:i+1])[0], -limit, limit)
                return duzelt(net, q0, limit, alt, ust, env)

            def baslangic(net):
                try:
                    q, v, _, _ = kontrollu(net)
                    if np.isfinite(v).all() and v.min() >= alt - 1e-9 and v.max() <= ust + 1e-9:
                        return q
                except (LoadflowNotConverged, RuntimeError):
                    pass
                return None

            # Yöntemlerin saat adımlarındaki çalışma sırasını dönüşümlü değiştir.
            sira = i % len(yontemler)
            for ad in yontemler[sira:] + yontemler[:sira]:
                sonuc = {"baslangic_aest": satir["baslangic_aest"], "yontem": ad}
                t = perf_counter()
                try:
                    if ad == "ham_ai":
                        q = model.predict(girdi[i:i+1])[0]
                    elif ad == "kontrollu_ai":
                        net = build_network(config, **senaryo, sablon=sablon)
                        net.sgen.loc[:, "p_mw"] = pv
                        q, _, adim, durum = kontrollu(net)
                        sonuc.update(qp_adim=adim, duzeltme_durumu=durum)
                    else:
                        olcum = {} if gurobi_olc else None
                        cozum, _ = coz(
                            config, senaryo, pv_mw, ac_kontrol=False, sure_siniri=10,
                            sifir_kisayolu=True, env=env, net_sablon=sablon,
                            baslangic_hazirla=baslangic if ad == "ai_baslangicli_gurobi" else None,
                            olcum=olcum,
                        )
                        if olcum is not None:
                            sonuc.update(
                                baslangic_sure_s=olcum.get("baslangic_sure_s", 0.0),
                                cozum_s=olcum.get("cozum_s", 0.0),
                                sifir_kontrol_sure_s=cozum["sifir_kontrol_sure_s"],
                                baslangic_verildi=olcum.get("baslangic_verildi", False),
                                baslangic_yuklendi=olcum.get("baslangic_yuklendi", False),
                                work=olcum.get("work", 0.0),
                                amac=olcum.get("amac", 0.0),
                            )
                        q = np.array([cozum["q_inverter_mvar"][str(bara)] for bara in BARALAR])
                        sonuc["cozum_yolu"] = cozum["yontem"]
                    sonuc["sure_ms"] = (perf_counter() - t) * 1000
                    sonuc.update(dict(zip(Q, q)))
                    sonuc["kapasite_ihlali"] = bool(np.any(np.abs(q) > limit_ac + TOL))
                    v = power_flow(net_ac, q)
                    p_sebeke = float(net_ac.res_ext_grid.p_mw.sum())
                    kayip = float(net_ac.res_line.pl_mw.sum())
                    assert np.isclose(p_sebeke, satir["yuk_mw"] - pv.sum() + kayip, atol=1e-7, rtol=0)
                    gerilim_ihlali = max(alt - v.min(), v.max() - ust, 0)
                    sonuc.update(
                        v_min_pu=v.min(), v_max_pu=v.max(), kritik_bara=int(v.argmin()) + 1,
                        gerilim_ihlali_pu=gerilim_ihlali,
                        uygun=gerilim_ihlali <= TOL and not sonuc["kapasite_ihlali"],
                        sebeke_mwh=p_sebeke * ADIM_SAAT, kayip_mwh=kayip * ADIM_SAAT,
                        maliyet_aud=p_sebeke * ADIM_SAAT * satir["spot_aud_mwh"],
                        kayip_maliyeti_aud=kayip * ADIM_SAAT * satir["spot_aud_mwh"],
                    )
                except (LoadflowNotConverged, RuntimeError) as hata:
                    sonuc.setdefault("sure_ms", (perf_counter() - t) * 1000)
                    sonuc.update(uygun=False, hata=str(hata))
                kayitlar.append(sonuc)
            if (i + 1) % 48 == 0:
                print(f"{i + 1}/288 aralık tamamlandı", flush=True)
    return profil, pd.DataFrame(kayitlar)


def grafikler(ham, profil, kararlar):
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    saat = np.arange(288) * ADIM_SAAT
    baslik = "Queensland (AEMO) · 3 Şubat 2025"
    kaynak_renkleri = ["#267365", "#d18e26", "#765b9e"]

    def kaydet(fig, ad, eksenler):
        for eksen in eksenler:
            eksen.set_xlim(0, 24)
            eksen.set_xticks(range(0, 25, 3))
            eksen.grid(alpha=.18)
        eksenler[-1].set_xlabel("Yerel piyasa saati (AEST, UTC+10)")
        for uzanti in ("png", "svg"):
            fig.savefig(GRAFIK / f"{ad}.{uzanti}", dpi=200)
        plt.close(fig)

    fig, ax = plt.subplots(3, 1, sharex=True, figsize=(9, 7), layout="constrained")
    fig.suptitle(baslik, fontsize=14)
    ax[0].plot(saat, ham["qld_talep_mw"] / 1000, color="#24355d")
    ax[0].set_ylabel("Bölgesel talep (GW)")
    for santral, ad, renk in zip(SANTRALLER, ("Clermont", "Daydream", "Lilyvale"), kaynak_renkleri):
        ax[1].plot(saat, ham[santral], label=ad, color=renk)
    ax[1].set_ylabel("Ölçülen PV (MW)")
    ax[1].legend(loc="upper right", ncols=3, frameon=False)
    ax[2].stairs(ham["spot_aud_mwh"], np.arange(289) * ADIM_SAAT, baseline=None, color="#24355d")
    ax[2].set_ylabel("Spot fiyat (AUD/MWh)")
    kaydet(fig, "aemo_talep_pv_fiyat", ax)

    fig, ax = plt.subplots(2, 1, sharex=True, figsize=(9, 5.5), layout="constrained")
    fig.suptitle("33 baralı şebeke · Günlük profil ve gerilim", fontsize=14)
    ax[0].plot(saat, profil["yuk_mw"], label="Toplam aktif yük", color="#24355d")
    ax[0].plot(saat, profil["pv_toplam_mw"], label="Toplam PV üretimi", color="#d18e26")
    ax[0].legend(loc="center right", ncols=2, frameon=False)
    ax[0].set_ylabel("Güç (MW)")
    ax[1].axhline(.95, color="#333333", alpha=.6, linewidth=.8, linestyle="--", label="Alt sınır")
    ax[1].plot(saat, profil["desteksiz_vmin_pu"], color="#757575", label="Reaktif desteksiz")
    for ad in YONTEMLER:
        grup = kararlar[kararlar["yontem"].eq(ad)].sort_values("baslangic_aest")
        ax[1].plot(saat, grup["v_min_pu"], label=ETIKETLER[ad], color=RENKLER[ad], linestyle=CIZGILER[ad])
    ax[1].legend(ncols=3, loc="best", frameon=False)
    ax[1].set_ylabel("En düşük bara gerilimi (p.u.)")
    kaydet(fig, "sebeke_profili_ve_gerilim", ax)

    fig, ax = plt.subplots(3, 1, sharex=True, figsize=(9, 6.6), layout="constrained")
    fig.suptitle("33 baralı şebeke · İnverterlerin reaktif güç kararları", fontsize=14)
    for eksen, bara, kolon in zip(ax, BARALAR, Q):
        eksen.axhline(0, linewidth=.6, color="#999999")
        for ad in YONTEMLER:
            grup = kararlar[kararlar["yontem"].eq(ad)].sort_values("baslangic_aest")
            eksen.plot(saat, grup[kolon], label=ETIKETLER[ad], color=RENKLER[ad], linestyle=CIZGILER[ad])
        eksen.set_ylabel(f"Bara {bara} (MVAr)")
    ax[0].legend(ncols=4, loc="best", frameon=False)
    kaydet(fig, "inverter_reaktif_guc", ax)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arsiv", type=Path, help="Üç aylık AEMO ZIP dosyasının bulunduğu klasör")
    args = parser.parse_args()
    if args.arsiv:
        gunluk_veriyi_hazirla(args.arsiv)
    ham = pd.read_csv(HAM / "aemo_2025-02-03_5dk.csv")
    baslar = pd.date_range(f"{GUN} 00:00:00+10:00", periods=288, freq="5min")
    assert pd.DatetimeIndex(pd.to_datetime(ham["baslangic_aest"])).equals(baslar)
    assert pd.DatetimeIndex(pd.to_datetime(ham["bitis_aest"])).equals(baslar + pd.Timedelta(minutes=5))
    config = json.loads((ROOT / "03_model_ve_kod/ayarlar/ilk_durum.json").read_text())
    paket = joblib.load(ROOT / "05_deneyler/D009_ilk_ai/mlp.joblib")
    assert paket["girdiler"] == X and paket["hedefler"] == Q and tuple(v[0] for v in SANTRALLER.values()) == BARALAR
    with threadpool_limits(limits=1):
        profil, kararlar = simulasyon(ham, config, paket["model"])
    assert len(kararlar) == 288 * len(YONTEMLER)
    assert not kararlar.duplicated(["baslangic_aest", "yontem"]).any()
    metrikler = {}
    for ad, grup in kararlar.groupby("yontem"):
        tam = bool(grup["maliyet_aud"].notna().all())
        metrikler[ad] = {
            "uygun": int(grup["uygun"].sum()),
            "gerilim_ihlali": int((grup["gerilim_ihlali_pu"] > TOL).sum()),
            "kapasite_ihlali": int(grup["kapasite_ihlali"].eq(True).sum()),
            "ac_sonucu_yok": int(grup["v_min_pu"].isna().sum()),
            "v_min_pu": float(grup["v_min_pu"].min()),
            "ort_toplam_mutlak_q_mvar": float(grup[Q].abs().sum(axis=1, min_count=len(Q)).mean()),
            "ort_ms": float(grup["sure_ms"].mean()),
            "p95_ms": float(grup["sure_ms"].quantile(.95)),
            "sebeke_mwh": float(grup["sebeke_mwh"].sum()) if tam else None,
            "kayip_mwh": float(grup["kayip_mwh"].sum()) if tam else None,
            "maliyet_aud": float(grup["maliyet_aud"].sum()) if tam else None,
            "kayip_maliyeti_aud": float(grup["kayip_maliyeti_aud"].sum()) if tam else None,
        }
    rapor = {
        "tarih_aest": GUN, "bolge": REGION, "aralik_dakika": 5, "aralik": len(profil),
        "yuk_mwh": float(profil["yuk_mw"].sum() * ADIM_SAAT),
        "pv_mwh": float(profil["pv_toplam_mw"].sum() * ADIM_SAAT),
        "desteksiz_alt_gerilim_ihlali": int((profil["desteksiz_vmin_pu"] < config["voltage_min_pu"] - TOL).sum()),
        "kayipsiz_net_maliyet_aud": float(((profil["yuk_mw"] - profil["pv_toplam_mw"]) * profil["spot_aud_mwh"]).sum() * ADIM_SAAT),
        "metrikler": metrikler,
    }
    DENEY.mkdir(parents=True, exist_ok=True)
    GRAFIK.mkdir(parents=True, exist_ok=True)
    profil.to_csv(DENEY / "sebeke_profili.csv", index=False)
    kararlar.to_csv(DENEY / "kararlar_ve_maliyet.csv", index=False)
    (DENEY / "sonuc.json").write_text(json.dumps(rapor, indent=2, ensure_ascii=False) + "\n")
    grafikler(ham, profil, kararlar)
    print(json.dumps(rapor, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

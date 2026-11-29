"""D029: Dört sabit yöntemi daha önce kullanılmamış üç AEMO gününde ölç."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
HEDEF = ROOT / "05_deneyler/D029_aemo_uc_gun"
HAM = ROOT / "04_veri/ham/D029_aemo"

# Model kararlarını görmeden ayın başından, ortasından ve sonundan birer gün seç.
GUNLER = ("2025-02-07", "2025-02-16", "2025-02-25")
D009 = ROOT / "models/baseline-mlp.joblib"
D026 = ROOT / "models/augmented-mlp.joblib"
YONTEMLER = {
    "ham_d026": ("ham_ai", D026),
    "kontrollu_d026": ("kontrollu_ai", D026),
    "gurobi": ("gurobi", None),
    "gurobi_d009": ("ai_baslangicli_gurobi", D009),
}


def gunluk_dosyasi(gun):
    return HAM / f"aemo_{gun}_5dk.csv"


def dosya_ozeti(dosya):
    return hashlib.sha256(dosya.read_bytes()).hexdigest()


def ozetle(kararlar):
    from egit import Q, TOL

    sure = kararlar["sure_ms"]
    return {
        "aralik": len(kararlar),
        "uygun": int(kararlar["uygun"].sum()),
        "gerilim_ihlali": int(kararlar["gerilim_ihlali_pu"].gt(TOL).sum()),
        "kapasite_ihlali": int(kararlar["kapasite_ihlali"].sum()),
        "en_buyuk_gerilim_sapmasi_pu": float(kararlar["gerilim_ihlali_pu"].max()),
        "karar_toplam_s": float(sure.sum() / 1000),
        "karar_ort_ms": float(sure.mean()),
        "karar_p95_ms": float(sure.quantile(.95)),
        "ort_toplam_mutlak_q_mvar": float(kararlar[Q].abs().sum(axis=1).mean()),
        "enerji_maliyeti_aud": float(kararlar["maliyet_aud"].sum()),
        "kayip_mwh": float(kararlar["kayip_mwh"].sum()),
        "qp_aralik": int(kararlar["qp_adim"].gt(0).sum()) if "qp_adim" in kararlar else None,
        "gurobi_aralik": int(kararlar["cozum_yolu"].eq("gurobi").sum()) if "cozum_yolu" in kararlar else None,
        "yuklenen_baslangic": int(kararlar["baslangic_yuklendi"].sum()) if "baslangic_yuklendi" in kararlar else None,
    }


def yontemi_calistir(ad):
    import joblib
    import numpy as np
    import pandas as pd
    from threadpoolctl import threadpool_limits

    from aemo_gunluk_karsilastirma import simulasyon
    from egit import Q, X

    config = json.loads((ROOT / "03_model_ve_kod/ayarlar/ilk_durum.json").read_text())
    yol, model_dosyasi = YONTEMLER[ad]
    model = None
    if model_dosyasi:
        paket = joblib.load(model_dosyasi)
        assert paket["girdiler"] == X and paket["hedefler"] == Q
        model = paket["model"]

    gunler, kayitlar, profiller = {}, [], []
    gerekli = ["sure_ms", "v_min_pu", "v_max_pu", "sebeke_mwh", "maliyet_aud", "kayip_mwh", *Q]
    with threadpool_limits(limits=1):
        for gun in GUNLER:
            dosya = gunluk_dosyasi(gun)
            ham = pd.read_csv(dosya, float_precision="round_trip")
            zaman = pd.date_range(f"{gun} 00:00:00+10:00", periods=288, freq="5min")
            assert pd.DatetimeIndex(pd.to_datetime(ham["baslangic_aest"])).equals(zaman)
            assert pd.DatetimeIndex(pd.to_datetime(ham["bitis_aest"])).equals(zaman + pd.Timedelta(minutes=5))
            print(f"{ad} | {gun} başlıyor", flush=True)
            profil, kararlar = simulasyon(
                ham, config, model, yontemler=(yol,),
                gurobi_olc=yol in ("gurobi", "ai_baslangicli_gurobi"),
            )
            assert kararlar["baslangic_aest"].equals(ham["baslangic_aest"])
            if not set(gerekli).issubset(kararlar) or not np.isfinite(kararlar[gerekli].to_numpy()).all():
                raise RuntimeError(f"{ad}, {gun}: karar, AC hesabı veya maliyet eksik.")
            np.testing.assert_allclose(kararlar["maliyet_aud"], kararlar["sebeke_mwh"] * ham["spot_aud_mwh"],
                                       atol=1e-8, rtol=0)
            kararlar["yontem"] = ad
            kararlar["gun_aest"] = gun
            kayitlar.append(kararlar)
            profiller.append(profil.assign(gun_aest=gun))
            gunler[gun] = ozetle(kararlar)
            print(f"{ad} | {gun} bitti | {gunler[gun]['uygun']}/288 uygun", flush=True)

    tablo = pd.concat(kayitlar, ignore_index=True)
    assert len(tablo) == 288 * len(GUNLER) and tablo["baslangic_aest"].is_unique
    tablo.to_csv(HEDEF / f"{ad}_kararlar.csv", index=False)
    if ad == "gurobi":
        pd.concat(profiller, ignore_index=True).to_csv(HEDEF / "sebeke_profilleri.csv", index=False)
    rapor = {
        "surec_kimligi": os.getpid(),
        "model_sha256": dosya_ozeti(model_dosyasi) if model_dosyasi else None,
        "girdi_sha256": {gun: dosya_ozeti(gunluk_dosyasi(gun)) for gun in GUNLER},
        "gunler": gunler,
        "toplam": ozetle(tablo),
    }
    (HEDEF / f"{ad}_ozet.json").write_text(json.dumps(rapor, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arsiv", type=Path, help="Şubat 2025 AEMO ZIP dosyalarının klasörü")
    parser.add_argument("--yontem", choices=YONTEMLER, help="Yalnızca belirtilen ölçüm sürecini çalıştır")
    args = parser.parse_args()
    HEDEF.mkdir(parents=True, exist_ok=True)
    if args.yontem:
        yontemi_calistir(args.yontem)
        return

    if args.arsiv:
        from aemo_gunluk_karsilastirma import gunluk_veriyi_hazirla

        for gun in GUNLER:
            gunluk_veriyi_hazirla(args.arsiv, gun=gun, hedef=HAM)
    kaynak_ozetleri = {gun: dosya_ozeti(gunluk_dosyasi(gun)) for gun in GUNLER}
    metrikler = {}
    for ad in YONTEMLER:
        # Sıradaki süreç, önceki yöntem üç günün tamamını bitirince başlar.
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "--yontem", ad], check=True)
        metrikler[ad] = json.loads((HEDEF / f"{ad}_ozet.json").read_text())
        assert metrikler[ad]["girdi_sha256"] == kaynak_ozetleri
    assert len({m["surec_kimligi"] for m in metrikler.values()}) == len(YONTEMLER)
    for gun in GUNLER:
        assert metrikler["gurobi"]["gunler"][gun]["gurobi_aralik"] == metrikler["gurobi_d009"]["gunler"][gun]["gurobi_aralik"]
    rapor = {"gunler_aest": GUNLER, "adim_dakika": 5, "seri_ayri_surecler": True,
             "is_parcacigi": 1, "metrikler": metrikler}
    (HEDEF / "sonuc.json").write_text(json.dumps(rapor, indent=2) + "\n")
    print("D029 karşılaştırması tamamlandı.", flush=True)


if __name__ == "__main__":
    main()

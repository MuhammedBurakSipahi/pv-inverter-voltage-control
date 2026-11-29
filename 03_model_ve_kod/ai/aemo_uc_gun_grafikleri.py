"""D029 sonuçlarından makale için günlük karşılaştırma ve gerilim grafikleri üret."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, StrMethodFormatter
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DENEY = ROOT / "05_deneyler/D029_aemo_uc_gun"
HEDEF = ROOT / "06_sonuclar/grafikler/D029_aemo_uc_gun"
YONTEMLER = {
    "ham_d026": ("Ham AI", "#b6574f", "-"),
    "kontrollu_d026": ("Kontrollü AI", "#007f73", "--"),
    "gurobi": ("Doğrudan Gurobi", "#253a64", "-"),
    "gurobi_d009": ("AI başlangıçlı Gurobi", "#a76b19", ":"),
}


def kaydet(fig, ad):
    for uzanti in ("svg", "png"):
        fig.savefig(HEDEF / f"{ad}.{uzanti}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def gunluk_karsilastirma(rapor, gunler, etiketler):
    konumlar = np.arange(len(gunler))
    genislik = .19
    fig, eksenler = plt.subplots(2, 3, figsize=(11, 6.0), layout="constrained")
    fig.suptitle("Queensland · Üç günlük yöntem karşılaştırması", fontsize=15, fontweight="bold")
    for i, (ad, (etiket, renk, _)) in enumerate(YONTEMLER.items()):
        gunluk = rapor["metrikler"][ad]["gunler"]
        x = konumlar + (i - 1.5) * genislik
        sure = [gunluk[g]["karar_toplam_s"] for g in gunler]
        ihlal = [gunluk[g]["gerilim_ihlali"] for g in gunler]
        q = [gunluk[g]["ort_toplam_mutlak_q_mvar"] for g in gunler]
        kayip = [gunluk[g]["kayip_mwh"] for g in gunler]
        asim = [gunluk[g]["en_buyuk_gerilim_sapmasi_pu"] for g in gunler]
        asim = [deger if deger > 1e-6 else 0.0 for deger in asim]
        eksenler[0, 0].bar(x, sure, width=genislik * .9, color=renk, label=etiket)
        eksenler[0, 1].bar(x, ihlal, width=genislik * .9, color=renk)
        eksenler[1, 0].bar(x, q, width=genislik * .9, color=renk)
        eksenler[1, 1].bar(x, kayip, width=genislik * .9, color=renk)
        eksenler[0, 2].bar(x, asim, width=genislik * .9, color=renk)
    eksenler[0, 0].set(yscale="log", ylim=(.024, 100), ylabel="Toplam karar süresi (s)")
    isaretler, adlar = eksenler[0, 0].get_legend_handles_labels()
    fig.legend(isaretler, adlar, loc="outside lower center", ncols=4, frameon=False, fontsize=8)
    eksenler[0, 1].set(ylabel="Gerilim ihlali olan aralık sayısı", ylim=(0, 90))
    eksenler[0, 1].text(.98, .96, "Diğer üç yöntemde 0 ihlal", ha="right", va="top",
                       transform=eksenler[0, 1].transAxes, fontsize=8, color="#374151")
    eksenler[1, 0].set(ylabel=r"Ortalama toplam $|Q|$ (MVAr)", ylim=(0, .72))
    eksenler[1, 1].set(ylabel="Aktif hat enerjisi kaybı (MWh)", ylim=(0, 2.5))
    eksenler[0, 2].set(ylabel="En büyük sınır aşımı (p.u.)")
    eksenler[1, 2].set_visible(False)
    for eksen in eksenler.flat:
        eksen.set_xticks(konumlar, etiketler)
        eksen.grid(axis="y", alpha=.22)
        eksen.set_axisbelow(True)
    kaydet(fig, "gunluk_yontem_karsilastirmasi")



def toplam_karsilastirma(rapor):
    """Üç günlük sonuç tablosundaki ölçütleri dört yöntem için çiz."""
    toplamlar = [rapor["metrikler"][ad]["toplam"] for ad in YONTEMLER]
    adlar = [bilgi[0] for bilgi in YONTEMLER.values()]
    renkler = [bilgi[1] for bilgi in YONTEMLER.values()]
    konumlar = np.arange(len(adlar))
    aralik = toplamlar[0]["aralik"]
    assert all(sonuc["aralik"] == aralik for sonuc in toplamlar)

    fig = plt.figure(figsize=(10, 7.5), layout="constrained")
    eksenler = fig.subplots(3, 2).flat
    fig.suptitle("Queensland · Üç günlük toplam karşılaştırma", fontsize=16, fontweight="bold")
    paneller = [
        ("Gerilim ihlali", "gerilim_ihlali", "İhlalli aralık sayısı", 0, "cubuk"),
        ("Ortalama karar süresi", "karar_ort_ms", "Milisaniye · logaritmik ölçek", 3, "log"),
        ("Toplam karar süresi", "karar_toplam_s", "Saniye · logaritmik ölçek", 3, "log"),
        ("Ortalama toplam reaktif güç", "ort_toplam_mutlak_q_mvar", "MVAr", 4, "cubuk"),
        ("Aktif hat enerjisi kaybı", "kayip_mwh", "MWh · üç günlük toplam", 4, "cubuk"),
        ("En büyük gerilim sınırı aşımı", "en_buyuk_gerilim_sapmasi_pu", "p.u.", 6, "cubuk"),
    ]

    def sayi(deger, basamak):
        return f"{deger:,.{basamak}f}".translate(str.maketrans(",.", ".,"))

    for eksen, (baslik, alan, birim, basamak, tur) in zip(eksenler, paneller):
        degerler = [sonuc[alan] for sonuc in toplamlar]
        if alan == "en_buyuk_gerilim_sapmasi_pu":
            degerler = [deger if deger > 1e-6 else 0.0 for deger in degerler]
        eksen.set_title(baslik, loc="left", fontsize=11, fontweight="bold", pad=8)
        eksen.set_yticks(konumlar, adlar)
        eksen.set_ylim(3.65, -.65)
        eksen.tick_params(axis="y", length=0, pad=7)
        eksen.set_xlabel(birim, color="#475569", fontsize=8.5)
        eksen.spines["left"].set_visible(False)
        eksen.spines["bottom"].set_color("#cbd5e1")
        eksen.grid(axis="x", alpha=.2)
        eksen.set_axisbelow(True)
        if tur == "cubuk":
            eksen.barh(konumlar, degerler, color=renkler, height=.5)
            eksen.set_xlim(0, max(degerler) * 1.24)
        else:
            eksen.scatter(degerler, konumlar, c=renkler, s=48, zorder=3)
            eksen.set_xscale("log")
            eksen.set_xlim(.075, 520)
            eksen.set_xticks([.1, 1, 10, 100], ["0,1", "1", "10", "100"])
        if alan == "ort_toplam_mutlak_q_mvar":
            eksen.set_xticks([0, .1, .2, .3, .4, .5], ["0", "0,1", "0,2", "0,3", "0,4", "0,5"])
        for konum, deger in zip(konumlar, degerler):
            etiket = sayi(deger, basamak) if deger else "0"
            eksen.annotate(etiket, (deger, konum), xytext=(6, 0), textcoords="offset points",
                           ha="left", va="center", fontsize=8.5, color="#172033")

    kaydet(fig, "uc_gun_toplam_karsilastirma")


def gerilim_profilleri(gunler, etiketler):
    fig, eksenler = plt.subplots(3, 1, sharex=True, sharey=True, figsize=(9.2, 6.1), layout="constrained")
    fig.suptitle("Queensland · Gün içindeki en düşük bara gerilimi", fontsize=15, fontweight="normal")
    kararlar = {ad: pd.read_csv(DENEY / f"{ad}_kararlar.csv") for ad in YONTEMLER}
    for eksen, gun, etiket in zip(eksenler, gunler, etiketler):
        eksen.axhline(.95, color="#737980", linewidth=.9, linestyle=(0, (3, 3)), label="0,95 p.u. alt sınırı")
        for ad, (ad_etiketi, renk, cizgi) in YONTEMLER.items():
            secim = kararlar[ad].loc[kararlar[ad]["gun_aest"].eq(gun)].sort_values("baslangic_aest")
            assert len(secim) == 288 and secim["baslangic_aest"].is_unique
            saat = np.arange(len(secim)) / 12
            eksen.plot(saat, secim["v_min_pu"], color=renk, linestyle=cizgi, linewidth=1.25, label=ad_etiketi)
        eksen.set_title(etiket, loc="left", fontsize=10, fontweight="normal")
        eksen.set_xlim(0, 24)
        eksen.xaxis.set_major_locator(MultipleLocator(3))
        eksen.xaxis.set_major_formatter(StrMethodFormatter("{x:02.0f}:00"))
        eksen.grid(alpha=.18)
        eksen.set_axisbelow(True)
    eksenler[0].legend(loc="upper center", bbox_to_anchor=(.52, 1.28), ncols=5, frameon=False, fontsize=8)
    fig.supylabel("En düşük bara gerilimi (p.u.)")
    eksenler[-1].set_xlabel("Queensland yerel saati (AEST, UTC+10)")
    kaydet(fig, "gunluk_gerilim_profilleri")


def main():
    rapor = json.loads((DENEY / "sonuc.json").read_text())
    gunler = rapor["gunler_aest"]
    assert len(gunler) == 3 and set(rapor["metrikler"]) == set(YONTEMLER)
    etiketler = [f"{int(gun[-2:])} Şubat" for gun in gunler]
    HEDEF.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False})
    toplam_karsilastirma(rapor)
    gunluk_karsilastirma(rapor, gunler, etiketler)
    gerilim_profilleri(gunler, etiketler)


if __name__ == "__main__":
    main()

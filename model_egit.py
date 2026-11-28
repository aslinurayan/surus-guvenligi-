# -*- coding: utf-8 -*-
"""
Dikkat sınıflandırıcısının eğitimi ve değerlendirilmesi
======================================================
veri/*.csv dosyalarını okur, 2 sn'lik pencerelere böler, her pencereden özellik
çıkarır ve bir Random Forest eğitir. Değerlendirme:

  * 2+ kişi varsa  -> "bir kişiyi dışarıda bırak" (leave-one-person-out):
                      model test edildiği kişiyi eğitimde hiç görmez.
  * tek kişi varsa -> kayıt bloklarına göre 5 katlı çapraz doğrulama (uyarı verir).

Model, bugünkü kural tabanlı sistemle aynı pencerelerde karşılaştırılır.

Kullanım:
    python model_egit.py                 # veri/ klasöründeki tüm CSV'ler
    python model_egit.py --veri baska/klasor

Çıktılar (sonuclar/ klasörü):
    dikkat_modeli.joblib    eğitilmiş model (tüm veriyle)
    rapor.txt               doğruluk, F1, karışıklık matrisi, özellik önemleri
    karisiklik_matrisi.png  (matplotlib kuruluysa)
"""
import argparse
import csv
import glob
import os
import sys

import numpy as np

from ozellikler import (ADIM_SN, OZELLIK_ADLARI, PENCERE_SN, SINIF_ADLARI, SINIFLAR,
                        kural_tahmini, pencere_ozellikleri)

try:
    import joblib
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
except ImportError:
    print("scikit-learn gerekli:  python3 -m pip install scikit-learn")
    sys.exit(1)


def bloklari_oku(klasor):
    """Her CSV'yi kesintisiz etiket bloklarına ayırır: (kisi, etiket, kareler, dt)."""
    bloklar = []
    for yol in sorted(glob.glob(os.path.join(klasor, "*.csv"))):
        with open(yol, encoding="utf-8") as f:
            satirlar = list(csv.DictReader(f))
        if not satirlar or "etiket" not in satirlar[0]:
            continue
        mevcut, onceki = [], None
        for s in satirlar + [None]:
            if s is None or s["etiket"] != onceki or (
                    mevcut and abs(float(s["zaman_s"]) - float(mevcut[-1]["zaman_s"])) > 1.0):
                if mevcut:
                    bloklar.append(_blok(mevcut))
                mevcut = []
            if s is not None:
                mevcut.append(s)
                onceki = s["etiket"]
    return bloklar


def _blok(satirlar):
    zaman = [float(s["zaman_s"]) for s in satirlar]
    dt = (zaman[-1] - zaman[0]) / max(1, len(zaman) - 1) if len(zaman) > 1 else 1 / 30
    kareler = [{"yuz_var": int(s["yuz_var"]), "ear": float(s["ear"]), "ear_ref": float(s["ear_ref"]),
                "mar": float(s["mar"]), "yaw": float(s["yaw"]), "pitch": float(s["pitch"])}
               for s in satirlar]
    return satirlar[0]["kisi"], satirlar[0]["etiket"], kareler, max(1e-3, dt)


def pencerelere_bol(bloklar):
    X, y, kisi, blok_no, aralik = [], [], [], [], []
    for b, (k, etiket, kareler, dt) in enumerate(bloklar):
        n_pen, n_adim = max(1, round(PENCERE_SN / dt)), max(1, round(ADIM_SN / dt))
        for bas in range(0, len(kareler) - n_pen + 1, n_adim):
            X.append(pencere_ozellikleri(kareler[bas:bas + n_pen], dt))
            y.append(etiket)
            kisi.append(k)
            blok_no.append(b)
            aralik.append((bas / len(kareler), (bas + n_pen) / len(kareler)))   # bloğun hangi kesimi
    return np.array(X), np.array(y), np.array(kisi), np.array(blok_no), np.array(aralik)


def katlari_olustur(kisi, blok_no, aralik):
    """Çapraz doğrulama katlarını döndürür: (yöntem açıklaması, [(egitim_maske, test_maske), ...])."""
    kisiler = sorted(set(kisi))
    if len(kisiler) >= 2:
        yontem = "Bir kişiyi dışarıda bırak (leave-one-person-out)"
        return yontem, [(kisi != k, kisi == k) for k in kisiler]
    # Her kayıt bloğu zamanca 5 dilime bölünür; k. katta her bloğun k. dilimi test edilir.
    # Böylece her durum eğitimde de bulunur. Test pencereleriyle üst üste binen eğitim
    # pencereleri atılır (pencereler 0.5 sn kaydığı için komşular örtüşür).
    yontem = "Her kaydın zaman dilimlerine göre 5 katlı doğrulama (TEK KİŞİ: sonuç iyimser olabilir)"
    bas, bit = aralik[:, 0], aralik[:, 1]
    katlar = []
    for d in range(5):
        test = (bas >= d / 5) & (bas < (d + 1) / 5)
        egitim = ~test
        for b in np.unique(blok_no[test]):
            tb = test & (blok_no == b)
            egitim &= ~((blok_no == b) & (bit > bas[tb].min()) & (bas < bit[tb].max()))
        katlar.append((egitim, test))
    return yontem, katlar


def yeni_model():
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced",
                                  random_state=42, n_jobs=-1)


def main():
    p = argparse.ArgumentParser(description="Dikkat sınıflandırıcısını eğit ve değerlendir")
    p.add_argument("--veri", default="veri")
    p.add_argument("--cikti", default="sonuclar")
    args = p.parse_args()

    bloklar = bloklari_oku(args.veri)
    if not bloklar:
        print(f"'{args.veri}' klasöründe veri yok. Önce:  python veri_topla.py --kisi <ad>")
        sys.exit(1)
    X, y, kisi, blok_no, aralik = pencerelere_bol(bloklar)
    kisiler = sorted(set(kisi))
    print(f"{len(bloklar)} kayıt bloğu, {len(X)} pencere, kişiler: {', '.join(kisiler)}")
    for s in SINIFLAR:
        print(f"  {SINIF_ADLARI[s]:16s}: {int((y == s).sum())} pencere")
    if len(set(y)) < 2:
        print("En az iki farklı durum gerekli.")
        sys.exit(1)

    # --- Çapraz doğrulama ---
    tahmin = np.empty(len(y), dtype=object)
    yontem, katlar = katlari_olustur(kisi, blok_no, aralik)
    for egitim, test in katlar:
        if len(set(y[egitim])) < 2 or test.sum() == 0:
            tahmin[test] = [kural_tahmini(x) for x in X[test]]
            continue
        m = yeni_model().fit(X[egitim], y[egitim])
        tahmin[test] = m.predict(X[test])
    kural = np.array([kural_tahmini(x) for x in X])

    siniflar = [s for s in SINIFLAR if s in set(y)]
    adlar = [SINIF_ADLARI[s] for s in siniflar]

    def ozet(ad, t):
        return (f"{ad:22s} doğruluk = {accuracy_score(y, t):.3f}   "
                f"makro F1 = {f1_score(y, t, labels=siniflar, average='macro', zero_division=0):.3f}")

    satirlar = [
        "DİKKAT SINIFLANDIRICISI - DEĞERLENDİRME RAPORU",
        f"Veri: {len(X)} pencere ({PENCERE_SN} sn, {ADIM_SN} sn adım), kişiler: {', '.join(kisiler)}",
        f"Yöntem: {yontem}",
        "",
        ozet("Kural tabanlı sistem", kural),
        ozet("Random Forest", tahmin),
        "",
        "Random Forest - sınıf bazında:",
        classification_report(y, tahmin, labels=siniflar, target_names=adlar, zero_division=0),
        "Karışıklık matrisi (satır = gerçek, sütun = tahmin):",
        "                  " + "".join(f"{a[:14]:>16s}" for a in adlar),
    ]
    km = confusion_matrix(y, tahmin, labels=siniflar)
    for a, satir in zip(adlar, km):
        satirlar.append(f"{a[:16]:>16s}  " + "".join(f"{v:16d}" for v in satir))

    # --- Son model: tüm veriyle ---
    model = yeni_model().fit(X, y)
    onem = sorted(zip(OZELLIK_ADLARI, model.feature_importances_), key=lambda t: -t[1])
    satirlar += ["", "En önemli 8 özellik:"] + [f"  {a:22s} {v:.3f}" for a, v in onem[:8]]

    os.makedirs(args.cikti, exist_ok=True)
    joblib.dump({"model": model, "ozellikler": OZELLIK_ADLARI, "siniflar": list(model.classes_),
                 "pencere_sn": PENCERE_SN}, os.path.join(args.cikti, "dikkat_modeli.joblib"))
    rapor = "\n".join(satirlar)
    with open(os.path.join(args.cikti, "rapor.txt"), "w", encoding="utf-8") as f:
        f.write(rapor + "\n")
    print("\n" + rapor)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        oran = km / np.maximum(1, km.sum(axis=1, keepdims=True))
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        ax.imshow(oran, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(adlar)), adlar, rotation=20)
        ax.set_yticks(range(len(adlar)), adlar)
        ax.set_xlabel("Tahmin")
        ax.set_ylabel("Gerçek")
        for r in range(len(adlar)):
            for c in range(len(adlar)):
                ax.text(c, r, f"{oran[r, c]:.0%}\n({km[r, c]})", ha="center", va="center",
                        color="white" if oran[r, c] > 0.5 else "black", fontsize=9)
        ax.set_title("Random Forest - karışıklık matrisi")
        fig.tight_layout()
        fig.savefig(os.path.join(args.cikti, "karisiklik_matrisi.png"), dpi=160)
    except Exception as e:  # noqa: BLE001
        print("(Grafik çizilemedi:", e, ")")

    print(f"\nModel ve rapor '{args.cikti}/' klasörüne kaydedildi.")


if __name__ == "__main__":
    main()

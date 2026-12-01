# -*- coding: utf-8 -*-
"""
Altı sınıflandırıcının kural tabanlı sistemle karşılaştırılması
==============================================================
model_egit.py ile aynı veri okuma, aynı 2 sn'lik pencereler, aynı 20 özellik ve
aynı çapraz doğrulama katları kullanılır. Bütün modeller birebir aynı katlarda
değerlendirilir.

  * 2+ kişi varsa  -> bir kişiyi dışarıda bırak (leave-one-person-out)
  * tek kişi varsa -> her kaydın zaman dilimlerine göre 5 katlı doğrulama
                      (test dilimiyle örtüşen eğitim pencereleri atılır)

Kullanım:
    python model_karsilastir.py                          # veri/
    python model_karsilastir.py --veri veri_dis          # örn. UTA-RLDD CSV'leri
    python model_karsilastir.py --veri veri veri_dis     # ikisi birlikte
    python model_karsilastir.py --veri veri_dis --pencere 60   # gerçek uykululuk: uzun pencere

Çıktılar (varsayılan sonuclar/karsilastirma/):
    metrikler.csv               Accuracy, Precision, Recall, F1, ROC-AUC (makro)
    tanimlayici_istatistik.csv  sınıf bazında ortalama, medyan, mod, std (kare düzeyi)
    sinif_dagilimi.csv          kare ve pencere sayıları
    rapor.txt                   özet + en iyi modelin sınıf bazında raporu
    roc.png                     ROC eğrileri (makro, bire-karşı-hepsi)
    metrikler.png               model başına metrik çubukları
    karisiklik_<model>.png      en iyi model ve kural tabanlı sistem
    ozellik_onemi.png           Random Forest Gini önemleri
    dagilimlar.png              EAR / yaw / pitch / MAR dağılımları
"""
import argparse
import csv
import os
import sys
import warnings

import numpy as np

import model_egit
from model_egit import bloklari_oku, pencerelere_bol
from ozellikler import OZELLIK_ADLARI, SINIF_ADLARI, SINIFLAR, kural_tahmini

try:
    from sklearn.base import clone
    from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                                 precision_recall_fscore_support, roc_auc_score, roc_curve)
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    from sklearn.tree import DecisionTreeClassifier
except ImportError:
    print("scikit-learn gerekli:  python3 -m pip install scikit-learn")
    sys.exit(1)

KURAL = "Kural tabanlı"
warnings.filterwarnings("ignore", category=FutureWarning)  # yeni sklearn: SVC(probability=True) uyarısı


def modeller():
    """Sunumdaki hiperparametreler (slayt: Algorithms & hyperparameters)."""
    return {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)),
        "k-NN (k=5)": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
        "SVM (RBF)": make_pipeline(StandardScaler(), SVC(C=1.0, gamma="scale", probability=True,
                                                         random_state=42)),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                                class_weight="balanced", random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=150, learning_rate=0.1,
                                                        max_depth=3, random_state=42),
    }


def katlari_olustur(y, kisi, blok_no, aralik):
    """model_egit.py ile aynı katlar."""
    kisiler = sorted(set(kisi))
    if len(kisiler) >= 2:
        return "Bir kişiyi dışarıda bırak (leave-one-person-out)", \
            [(kisi != k, kisi == k) for k in kisiler]
    bas, bit = aralik[:, 0], aralik[:, 1]
    katlar = []
    for d in range(5):
        test = (bas >= d / 5) & (bas < (d + 1) / 5)
        egitim = ~test
        for b in np.unique(blok_no[test]):
            tb = test & (blok_no == b)
            egitim &= ~((blok_no == b) & (bit > bas[tb].min()) & (bas < bit[tb].max()))
        katlar.append((egitim, test))
    return "Her kaydın zaman dilimlerine göre 5 katlı doğrulama (TEK KİŞİ: sonuç iyimser olabilir)", katlar


def capraz_tahmin(model_kur, X, y, katlar, siniflar):
    """Her pencere için test edildiği kattaki tahmin ve sınıf olasılıkları."""
    tahmin = np.empty(len(y), dtype=object)
    olasilik = np.zeros((len(y), len(siniflar)))
    for egitim, test in katlar:
        if test.sum() == 0:
            continue
        if len(set(y[egitim])) < 2:
            # eğitimde tek sınıf kaldıysa o sınıfı tahmin et
            tek = y[egitim][0]
            tahmin[test] = tek
            olasilik[np.ix_(test, [siniflar.index(tek)])] = 1.0
            continue
        m = model_kur().fit(X[egitim], y[egitim])
        tahmin[test] = m.predict(X[test])
        p = m.predict_proba(X[test])
        for j, s in enumerate(m.classes_):
            olasilik[test, siniflar.index(s)] = p[:, j]
    return tahmin, olasilik


def makro_auc(y, olasilik, siniflar):
    if len(siniflar) == 2:
        return roc_auc_score((y == siniflar[1]).astype(int), olasilik[:, 1])
    # bire-karşı-hepsi, makro: her sınıfın ikili AUC'sinin ortalaması
    return float(np.mean([roc_auc_score((y == s).astype(int), olasilik[:, i])
                          for i, s in enumerate(siniflar)]))


def makro_roc(y, olasilik, siniflar):
    """Makro ortalama ROC eğrisi (bire-karşı-hepsi, ortak FPR ızgarasında)."""
    hedefler = siniflar[1:] if len(siniflar) == 2 else siniflar
    fpr_izgara = np.linspace(0, 1, 201)
    tpr_ort = np.zeros_like(fpr_izgara)
    for s in hedefler:
        i = siniflar.index(s)
        fpr, tpr, _ = roc_curve((y == s).astype(int), olasilik[:, i])
        tpr_ort += np.interp(fpr_izgara, fpr, tpr)
    tpr_ort /= len(hedefler)
    tpr_ort[0] = 0.0
    return fpr_izgara, tpr_ort


def kare_tablosu(klasorler):
    """Ham kare düzeyindeki ölçümler (tanımlayıcı istatistik için)."""
    import glob
    satirlar = []
    for klasor in klasorler:
        for yol in sorted(glob.glob(os.path.join(klasor, "*.csv"))):
            with open(yol, encoding="utf-8") as f:
                for s in csv.DictReader(f):
                    if "etiket" in s:
                        satirlar.append(s)
    return satirlar


def tanimlayici(kareler, siniflar):
    tablo = []
    for sinyal, yuvarla in (("ear", 2), ("mar", 2), ("yaw", 0), ("pitch", 0)):
        for s in siniflar:
            v = np.array([float(k[sinyal]) for k in kareler
                          if k["etiket"] == s and k["yuz_var"] == "1"])
            if len(v) == 0:
                continue
            r = np.round(v, yuvarla)
            degerler, sayilar = np.unique(r, return_counts=True)
            tablo.append({"sinyal": sinyal, "sinif": SINIF_ADLARI[s], "n_kare": len(v),
                          "ortalama": round(float(v.mean()), 4),
                          "medyan": round(float(np.median(v)), 4),
                          "mod": float(degerler[sayilar.argmax()]),
                          "std": round(float(v.std(ddof=1)) if len(v) > 1 else 0.0, 4),
                          "min": round(float(v.min()), 4), "max": round(float(v.max()), 4)})
    return tablo


def csv_yaz(yol, satirlar):
    with open(yol, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(satirlar[0].keys()))
        w.writeheader()
        w.writerows(satirlar)


def main():
    p = argparse.ArgumentParser(description="Altı sınıflandırıcıyı kural tabanlı sistemle karşılaştır")
    p.add_argument("--veri", nargs="+", default=["veri"], help="CSV klasör(ler)i")
    p.add_argument("--cikti", default=os.path.join("sonuclar", "karsilastirma"))
    p.add_argument("--pencere", type=float, default=model_egit.PENCERE_SN,
                   help="pencere uzunluğu, sn (varsayılan 2). Gerçek uykululuk için 30-60 önerilir.")
    p.add_argument("--adim", type=float, default=None, help="pencere kayması, sn (varsayılan pencere/4)")
    args = p.parse_args()
    model_egit.PENCERE_SN = args.pencere
    model_egit.ADIM_SN = args.adim if args.adim else (model_egit.ADIM_SN if args.pencere == 2.0
                                                      else args.pencere / 6)

    bloklar = []
    for klasor in args.veri:
        bloklar += bloklari_oku(klasor)
    if not bloklar:
        print(f"{args.veri} içinde veri yok.")
        sys.exit(1)
    X, y, kisi, blok_no, aralik = pencerelere_bol(bloklar)
    siniflar = [s for s in SINIFLAR if s in set(y)]
    if len(siniflar) < 2:
        print("En az iki farklı durum gerekli.")
        sys.exit(1)
    adlar = [SINIF_ADLARI[s] for s in siniflar]
    kisiler = sorted(set(kisi))
    yontem, katlar = katlari_olustur(y, kisi, blok_no, aralik)
    print(f"{len(X)} pencere, {len(kisiler)} kişi, sınıflar: {', '.join(adlar)}")
    print(f"Yöntem: {yontem}\n")

    sonuc, tahminler, olasiliklar = [], {}, {}

    # Kural tabanlı: kesin etiket verir, AUC için 0/1 skor kullanılır
    t = np.array([kural_tahmini(x) for x in X], dtype=object)
    t = np.array([s if s in siniflar else siniflar[0] for s in t], dtype=object)
    tahminler[KURAL] = t
    olasiliklar[KURAL] = np.array([[1.0 if s == c else 0.0 for c in siniflar] for s in t])

    for ad, kur in modeller().items():
        print(f"  {ad} ...")
        tahminler[ad], olasiliklar[ad] = capraz_tahmin(lambda k=kur: clone(k),
                                                       X, y, katlar, siniflar)

    for ad in [KURAL] + list(modeller()):
        t = tahminler[ad]
        pr, rc, f1, _ = precision_recall_fscore_support(y, t, labels=siniflar, average="macro",
                                                        zero_division=0)
        sonuc.append({"model": ad, "accuracy": round(accuracy_score(y, t), 4),
                      "precision": round(pr, 4), "recall": round(rc, 4), "f1": round(f1, 4),
                      "roc_auc": round(makro_auc(y, olasiliklar[ad], siniflar), 4)})

    os.makedirs(args.cikti, exist_ok=True)
    csv_yaz(os.path.join(args.cikti, "metrikler.csv"), sonuc)

    # Sınıf dağılımı ve tanımlayıcı istatistik
    kareler = kare_tablosu(args.veri)
    dagilim = [{"sinif": SINIF_ADLARI[s],
                "kare": sum(1 for k in kareler if k["etiket"] == s),
                "pencere": int((y == s).sum())} for s in siniflar]
    csv_yaz(os.path.join(args.cikti, "sinif_dagilimi.csv"), dagilim)
    tanim = tanimlayici(kareler, siniflar)
    csv_yaz(os.path.join(args.cikti, "tanimlayici_istatistik.csv"), tanim)

    ogrenen = [r for r in sonuc if r["model"] != KURAL]
    en_iyi = max(ogrenen, key=lambda r: (r["f1"], r["accuracy"]))["model"]

    # Rapor
    satirlar = [
        "MODEL KARŞILAŞTIRMASI",
        f"Veri: {', '.join(args.veri)}  |  {len(X)} pencere ({model_egit.PENCERE_SN:g} sn, "
        f"{model_egit.ADIM_SN:g} sn adım)  |  {len(kisiler)} kişi: {', '.join(kisiler)}",
        f"Yöntem: {yontem}",
        "Metrikler sınıflar üzerinden makro ortalamadır. ROC-AUC: bire-karşı-hepsi, makro.",
        "Kural tabanlı sistem kesin etiket verdiği için AUC'si 0/1 skorlarla hesaplanır.",
        "",
        f"{'Model':22s}{'Accuracy':>10s}{'Precision':>11s}{'Recall':>9s}{'F1':>8s}{'ROC-AUC':>10s}",
    ]
    for r in sonuc:
        isaret = "  <- en iyi F1" if r["model"] == en_iyi else ""
        satirlar.append(f"{r['model']:22s}{r['accuracy']:>10.3f}{r['precision']:>11.3f}"
                        f"{r['recall']:>9.3f}{r['f1']:>8.3f}{r['roc_auc']:>10.3f}{isaret}")
    satirlar += ["", "Sınıf dağılımı:"] + [f"  {d['sinif']:16s} {d['kare']:7d} kare  {d['pencere']:5d} pencere"
                                           for d in dagilim]
    satirlar += ["", f"{en_iyi} - sınıf bazında:",
                 classification_report(y, tahminler[en_iyi], labels=siniflar, target_names=adlar,
                                       zero_division=0)]
    if len(kisiler) >= 2:
        satirlar.append("Kişi bazında doğruluk (en iyi model):")
        for k in kisiler:
            m = kisi == k
            satirlar.append(f"  {k:24s} {accuracy_score(y[m], tahminler[en_iyi][m]):.3f}  ({m.sum()} pencere)")
    rapor = "\n".join(satirlar)
    with open(os.path.join(args.cikti, "rapor.txt"), "w", encoding="utf-8") as f:
        f.write(rapor + "\n")
    print("\n" + rapor)

    grafikler(args.cikti, sonuc, y, tahminler, olasiliklar, siniflar, adlar, en_iyi, X, kareler)
    print(f"Çıktılar '{args.cikti}/' klasörüne yazıldı.")


def grafikler(cikti, sonuc, y, tahminler, olasiliklar, siniflar, adlar, en_iyi, X, kareler):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("(matplotlib yok, grafikler atlandı)")
        return

    # ROC
    fig, ax = plt.subplots(figsize=(6, 5.2))
    for r in sonuc:
        if r["model"] == KURAL:
            continue
        fpr, tpr = makro_roc(y, olasiliklar[r["model"]], siniflar)
        ax.plot(fpr, tpr, lw=2 if r["model"] == en_iyi else 1.3,
                label=f"{r['model']} (AUC {r['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="gray", lw=1)
    ax.set_xlabel("Yanlış pozitif oranı")
    ax.set_ylabel("Doğru pozitif oranı")
    ax.set_title("ROC eğrileri (makro, bire-karşı-hepsi)")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(cikti, "roc.png"), dpi=160)
    plt.close(fig)

    # Metrik çubukları
    metrik = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    gen = 0.8 / len(metrik)
    for j, m in enumerate(metrik):
        ax.bar(np.arange(len(sonuc)) + (j - 2) * gen, [r[m] for r in sonuc], gen, label=m)
    ax.set_xticks(range(len(sonuc)), [r["model"] for r in sonuc], rotation=20, ha="right")
    ax.set_ylim(min(0.5, min(r[m] for r in sonuc for m in metrik) - 0.05), 1.0)
    ax.legend(ncol=5, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(cikti, "metrikler.png"), dpi=160)
    plt.close(fig)

    # Karışıklık matrisleri
    for ad in (en_iyi, KURAL):
        km = confusion_matrix(y, tahminler[ad], labels=siniflar)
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
        ax.set_title(f"{ad} - karışıklık matrisi")
        fig.tight_layout()
        dosya = "".join(c for c in ad.lower().replace(" ", "_") if c.isalnum() or c == "_")
        fig.savefig(os.path.join(cikti, f"karisiklik_{dosya}.png"), dpi=160)
        plt.close(fig)

    # Random Forest özellik önemi (tüm veriyle)
    rf = modeller()["Random Forest"].fit(X, y)
    sira = np.argsort(rf.feature_importances_)[::-1][:10][::-1]
    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.barh([OZELLIK_ADLARI[i] for i in sira], rf.feature_importances_[sira])
    ax.set_xlabel("Gini önemi")
    ax.set_title("Random Forest - en önemli 10 özellik")
    fig.tight_layout()
    fig.savefig(os.path.join(cikti, "ozellik_onemi.png"), dpi=160)
    plt.close(fig)

    # Dağılımlar
    fig, eks = plt.subplots(1, 4, figsize=(13, 3.4))
    for ax, sinyal in zip(eks, ("ear", "yaw", "pitch", "mar")):
        veri = [[float(k[sinyal]) for k in kareler if k["etiket"] == s and k["yuz_var"] == "1"]
                for s in siniflar]
        ax.boxplot(veri, showfliers=False)
        ax.set_xticks(range(1, len(adlar) + 1), adlar, rotation=15, fontsize=8)
        ax.set_title(sinyal.upper())
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(cikti, "dagilimlar.png"), dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""
Deney 3: veri setleri arası genelleme (dikkatli / uykulu)
=========================================================
Bir kaynağın (ör. kendi rol yapılmış kayıtlarımız) tamamıyla eğitip diğer kaynağın
(ör. UTA-RLDD, gerçek uykululuk) tamamında test eder; sonra tersini yapar.
Yalnızca iki kaynakta da bulunan sınıflar (dikkatli, uykulu) kullanılır.

Kullanım:
    python veri_setleri_arasi.py                    # veri/ klasörü
Çıktı: sonuclar/deney3_veri_setleri_arasi/ (sonuclar.csv, ozet.txt, grafik.png)
"""
import argparse
import csv
import os

import numpy as np
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from model_egit import bloklari_oku, pencerelere_bol
from model_karsilastir import MODELLER
from ozellikler import kural_tahmini

SINIFLAR = ["dikkatli", "uykulu"]


def kaynagi(k):
    return k.split("_")[0] if "_" in k else "kendi"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--veri", default="veri")
    p.add_argument("--cikti", default=os.path.join("sonuclar", "deney3_veri_setleri_arasi"))
    args = p.parse_args()
    os.makedirs(args.cikti, exist_ok=True)

    X, y, kisi, _, _ = pencerelere_bol(bloklari_oku(args.veri))
    kaynak = np.array([kaynagi(k) for k in kisi])
    secili = np.isin(y, SINIFLAR)
    X, y, kaynak = X[secili], y[secili], kaynak[secili]
    yb = (y == "uykulu").astype(int)

    yonler = [("kendi", "rldd"), ("rldd", "kendi")]
    modeller = ["Rule-based (baseline)", "Logistic Regression", "Random Forest", "Gradient Boosting"]
    satirlar = []
    for egitim_k, test_k in yonler:
        egitim, test = kaynak == egitim_k, kaynak == test_k
        for ad in modeller:
            if ad.startswith("Rule"):
                tahmin = np.array([1 if kural_tahmini(x) == "uykulu" else 0 for x in X[test]])
                skor = tahmin.astype(float)
            else:
                m = clone(MODELLER[ad]).fit(X[egitim], yb[egitim])
                skor = m.predict_proba(X[test])[:, 1]
                tahmin = (skor >= 0.5).astype(int)
            satirlar.append([egitim_k, test_k, ad, int(egitim.sum()), int(test.sum()),
                             accuracy_score(yb[test], tahmin),
                             f1_score(yb[test], tahmin, average="macro", zero_division=0),
                             roc_auc_score(yb[test], skor)])

    with open(os.path.join(args.cikti, "sonuclar.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["egitim", "test", "model", "n_egitim", "n_test", "accuracy", "f1_macro", "roc_auc"])
        for r in satirlar:
            w.writerow(r[:5] + [f"{v:.3f}" for v in r[5:]])
    ozet = ["Deney 3: veri setleri arası test (dikkatli / uykulu)", ""]
    ozet += [f"{r[0]:>6s} -> {r[1]:<6s} {r[2]:24s} acc={r[5]:.3f}  F1={r[6]:.3f}  AUC={r[7]:.3f}  (n_test={r[4]})"
             for r in satirlar]
    open(os.path.join(args.cikti, "ozet.txt"), "w", encoding="utf-8").write("\n".join(ozet) + "\n")
    print("\n".join(ozet))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.facecolor": "#FBFAF7", "axes.facecolor": "#FBFAF7", "savefig.facecolor": "#FBFAF7"})
    fig, ax = plt.subplots(figsize=(10, 4.6))
    renk = ["#9AA3B2", "#8FB3DE", "#E08A2E", "#1F4F86"]
    w = 0.2
    for i, ad in enumerate(modeller):
        v = [r[5] for r in satirlar if r[2] == ad]
        ax.bar(np.arange(2) + (i - 1.5) * w, v, w, label=ad, color=renk[i])
    ax.axhline(0.5, ls="--", color="#9AA3B2")
    ax.set_xticks(range(2), ["train: own (acted)\ntest: UTA-RLDD (real)", "train: UTA-RLDD (real)\ntest: own (acted)"])
    ax.set_ylabel("Accuracy"); ax.set_ylim(0, 1)
    ax.legend(ncol=4, frameon=False, fontsize=11, loc="upper center", bbox_to_anchor=(0.5, 1.14))
    fig.tight_layout(); fig.savefig(os.path.join(args.cikti, "grafik.png"), dpi=200)


if __name__ == "__main__":
    main()

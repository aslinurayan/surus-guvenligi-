# -*- coding: utf-8 -*-
"""
Model karşılaştırması ve tanımlayıcı istatistikler (sunum ve rapor için)
=======================================================================
model_egit.py ile AYNI pencereleri ve AYNI çapraz doğrulama katlarını kullanır,
birkaç sınıflandırıcıyı ve kural tabanlı sistemi yan yana değerlendirir.

Metrikler: Accuracy, makro Precision, makro Recall, makro F1, ROC-AUC (one-vs-rest, makro).

Kullanım:
    python model_karsilastir.py
Çıktılar (sonuclar/karsilastirma/):
    metrikler.csv, tanimlayici_istatistik.csv, ozet.txt
    sinif_dagilimi.png, ham_dagilimlar.png, model_karsilastirma.png,
    roc_egrileri.png, karisiklik_matrisi_rf.png, ozellik_onemi.png
"""
import argparse
import csv
import glob
import os

import numpy as np

from model_egit import bloklari_oku, katlari_olustur, pencerelere_bol
from ozellikler import OZELLIK_ADLARI, SINIF_ADLARI, SINIFLAR, kural_tahmini

from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

MODELLER = {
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--veri", default="veri")
    p.add_argument("--cikti", default=os.path.join("sonuclar", "karsilastirma"))
    p.add_argument("--kaynak", default="hepsi",
                   help="kullanılacak kaynak: hepsi | kendi | rldd (kişi adının '_' öncesi; önek yoksa 'kendi')")
    args = p.parse_args()
    os.makedirs(args.cikti, exist_ok=True)

    def kaynagi(k):
        return k.split("_")[0] if "_" in k else "kendi"
    bloklar = [b for b in bloklari_oku(args.veri) if args.kaynak == "hepsi" or kaynagi(b[0]) == args.kaynak]
    X, y, kisi, blok_no, aralik = pencerelere_bol(bloklar)
    siniflar = [s for s in SINIFLAR if s in set(y)]
    adlar = [SINIF_ADLARI[s] for s in siniflar]
    yontem, katlar = katlari_olustur(kisi, blok_no, aralik)
    Y = (y[:, None] == np.array(siniflar)[None, :]).astype(int)   # tek-sıcak (2 sınıfta da 2 sütun)

    # ---------- Modeller ----------
    sonuc, olasiliklar, tahminler = {}, {}, {}
    for ad, sablon in MODELLER.items():
        tahmin = np.empty(len(y), dtype=object)
        olas = np.zeros((len(y), len(siniflar)))
        for egitim, test in katlar:
            m = clone(sablon).fit(X[egitim], y[egitim])
            tahmin[test] = m.predict(X[test])
            pr = m.predict_proba(X[test])
            sira = list(m.classes_)
            for j, s in enumerate(siniflar):          # eğitimde olmayan sınıfın olasılığı 0
                if s in sira:
                    olas[test, j] = pr[:, sira.index(s)]
        tahminler[ad], olasiliklar[ad] = tahmin, olas
    kural = np.array([kural_tahmini(x) for x in X])
    tahminler = {"Rule-based (baseline)": kural, **tahminler}
    olasiliklar["Rule-based (baseline)"] = (kural[:, None] == np.array(siniflar)[None, :]).astype(float)

    for ad, t in tahminler.items():
        sonuc[ad] = {
            "accuracy": accuracy_score(y, t),
            "precision": precision_score(y, t, labels=siniflar, average="macro", zero_division=0),
            "recall": recall_score(y, t, labels=siniflar, average="macro", zero_division=0),
            "f1": f1_score(y, t, labels=siniflar, average="macro", zero_division=0),
            "roc_auc": (roc_auc_score(Y[:, 1], olasiliklar[ad][:, 1]) if len(siniflar) == 2
                        else roc_auc_score(Y, olasiliklar[ad], average="macro", multi_class="ovr")),
        }

    with open(os.path.join(args.cikti, "metrikler.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "accuracy", "precision_macro", "recall_macro", "f1_macro", "roc_auc_ovr"])
        for ad, r in sonuc.items():
            w.writerow([ad] + [f"{r[k]:.3f}" for k in ("accuracy", "precision", "recall", "f1", "roc_auc")])

    # ---------- Tanımlayıcı istatistik (kare düzeyi, ham sinyaller) ----------
    kareler = []
    for yol in sorted(glob.glob(os.path.join(args.veri, "*.csv"))):
        with open(yol, encoding="utf-8") as f:
            kareler += [r for r in csv.DictReader(f) if r.get("yuz_var") == "1"
                        and (args.kaynak == "hepsi" or kaynagi(r["kisi"]) == args.kaynak)]
    sinyaller = ["ear", "mar", "yaw", "pitch"]
    ist_satir = []
    for s in siniflar:
        alt = [r for r in kareler if r["etiket"] == s]
        for sg in sinyaller:
            v = np.array([float(r[sg]) for r in alt])
            if sg in ("yaw", "pitch"):
                v = np.clip(v, -90, 90)   # özelliklerle tutarlı (eski kayıtlarda taşma vardı)
            yuv = np.round(v, 2 if sg in ("ear", "mar") else 0)
            degerler, sayi = np.unique(yuv, return_counts=True)
            ist_satir.append([SINIF_ADLARI[s], sg, len(v), v.mean(), np.median(v), degerler[sayi.argmax()],
                              v.std(), v.min(), v.max()])
    with open(os.path.join(args.cikti, "tanimlayici_istatistik.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sinif", "sinyal", "n_kare", "ortalama", "medyan", "mod_yuvarlanmis", "std", "min", "max"])
        for r in ist_satir:
            w.writerow(r[:3] + [f"{x:.3f}" for x in r[3:]])

    tum_kare = {s: sum(1 for r in kareler if r["etiket"] == s) for s in siniflar}

    # ---------- Veri setleri arası test (bir kaynağı dışarıda bırak) ----------
    kaynak = np.array([k.split("_")[0] if "_" in k else "kendi" for k in kisi])
    kaynaklar = sorted(set(kaynak))
    kaynak_satir = []
    if len(kaynaklar) >= 2:
        kaynak_satir += ["", "Veri setleri arası test (eğitim: diğer kaynaklar, test: bu kaynak):",
                         f"{'Test kaynağı':14s}{'n':>6s}  " + "".join(f"{a[:20]:>22s}" for a in
                                                               ("Rule-based", "Logistic Regression", "SVM (RBF)", "Random Forest"))]
        with open(os.path.join(args.cikti, "kaynaklar_arasi.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["test_kaynagi", "n_pencere", "model", "accuracy", "f1_macro"])
            for kk in kaynaklar:
                test, egitim = kaynak == kk, kaynak != kk
                hucre = []
                for ad in ("Rule-based (baseline)", "Logistic Regression", "SVM (RBF)", "Random Forest"):
                    if ad.startswith("Rule"):
                        t = kural[test]
                    else:
                        t = clone(MODELLER[ad]).fit(X[egitim], y[egitim]).predict(X[test])
                    etk = [s for s in siniflar if s in set(y[test])]
                    acc = accuracy_score(y[test], t)
                    f1 = f1_score(y[test], t, labels=etk, average="macro", zero_division=0)
                    w.writerow([kk, int(test.sum()), ad, f"{acc:.3f}", f"{f1:.3f}"])
                    hucre.append(f"{acc:.3f} / {f1:.3f}")
                kaynak_satir.append(f"{kk:14s}{int(test.sum()):6d}  " + "".join(f"{h:>22s}" for h in hucre))
        kaynak_satir.append("(hücre: doğruluk / makro F1)")

    # ---------- Özet ----------
    rf = RandomForestClassifier(**MODELLER["Random Forest"].get_params()).fit(X, y)
    onem = sorted(zip(OZELLIK_ADLARI, rf.feature_importances_), key=lambda t: -t[1])
    satir = [f"Yöntem: {yontem}", f"Pencere: {len(X)}  |  kare (yüz görünen): {len(kareler)}",
             "Sınıf dağılımı (pencere): " + ", ".join(f"{SINIF_ADLARI[s]}={int((y == s).sum())}" for s in siniflar),
             "Sınıf dağılımı (kare): " + ", ".join(f"{SINIF_ADLARI[s]}={tum_kare[s]}" for s in siniflar),
             "Kaynak x sınıf (pencere): " + "; ".join(
                 f"{kk}: " + ", ".join(f"{SINIF_ADLARI[s]}={int(((kaynak == kk) & (y == s)).sum())}" for s in siniflar)
                 + f" ({len(set(kisi[kaynak == kk]))} kişi)" for kk in kaynaklar), "",
             f"{'Model':24s}{'Acc':>7s}{'Prec':>7s}{'Rec':>7s}{'F1':>7s}{'AUC':>7s}"]
    for ad, r in sonuc.items():
        satir.append(f"{ad:24s}" + "".join(f"{r[k]:7.3f}" for k in ("accuracy", "precision", "recall", "f1", "roc_auc")))
    satir += kaynak_satir
    satir += ["", "Random Forest özellik önemi (ilk 10):"] + [f"  {a:22s}{v:.3f}" for a, v in onem[:10]]
    open(os.path.join(args.cikti, "ozet.txt"), "w", encoding="utf-8").write("\n".join(satir) + "\n")
    print("\n".join(satir))

    # ---------- Grafikler ----------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.facecolor": "#FBFAF7", "axes.facecolor": "#FBFAF7", "savefig.facecolor": "#FBFAF7",
                         "axes.edgecolor": "#5B6270", "text.color": "#1B2230", "axes.labelcolor": "#1B2230",
                         "xtick.color": "#3A4150", "ytick.color": "#3A4150"})
    renk = {"dikkatli": "#2F6DB5", "daginik": "#E08A2E", "uykulu": "#7A4FA8"}
    en = {"dikkatli": "Attentive", "daginik": "Distracted", "uykulu": "Drowsy"}

    fig, ax = plt.subplots(figsize=(7, 4.2))
    xs = np.arange(len(siniflar))
    ax.bar(xs - 0.2, [tum_kare[s] for s in siniflar], 0.4, color=[renk[s] for s in siniflar], label="frames")
    ax2 = ax.twinx()
    ax2.bar(xs + 0.2, [(y == s).sum() for s in siniflar], 0.4, color=[renk[s] for s in siniflar], alpha=0.45,
            hatch="//", label="windows")
    ax.set_xticks(xs, [en[s] for s in siniflar]); ax.set_ylabel("frames (solid)"); ax2.set_ylabel("2-s windows (hatched)")
    ax2.spines["top"].set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(args.cikti, "sinif_dagilimi.png"), dpi=200); plt.close(fig)

    fig, axs = plt.subplots(1, 4, figsize=(15, 4.2))
    birim = {"ear": "EAR", "mar": "MAR", "yaw": "yaw (deg)", "pitch": "pitch (deg)"}
    for ax, sg in zip(axs, sinyaller):
        sinir = 90 if sg in ("yaw", "pitch") else None
        veri = [[min(sinir, max(-sinir, float(r[sg]))) if sinir else float(r[sg]) for r in kareler if r["etiket"] == s] for s in siniflar]
        bp = ax.boxplot(veri, patch_artist=True, widths=0.6, showfliers=False)
        for b, s in zip(bp["boxes"], siniflar):
            b.set_facecolor(renk[s]); b.set_alpha(0.75)
        for med in bp["medians"]:
            med.set_color("#1B2230")
        ax.set_xticks(range(1, len(siniflar) + 1), [en[s] for s in siniflar], rotation=15)
        ax.set_title(birim[sg])
    fig.tight_layout(); fig.savefig(os.path.join(args.cikti, "ham_dagilimlar.png"), dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 4.8))
    metr = [("accuracy", "Accuracy"), ("precision", "Precision"), ("recall", "Recall"), ("f1", "F1"), ("roc_auc", "ROC-AUC")]
    mod_adlari = list(sonuc)
    paleti = ["#9AA3B2", "#8FB3DE", "#5E93CF", "#2F6DB5", "#E08A2E", "#1F4F86", "#7A4FA8"]
    w = 0.8 / len(mod_adlari)
    for i, ad in enumerate(mod_adlari):
        ax.bar(np.arange(len(metr)) + i * w - 0.4 + w / 2, [sonuc[ad][k] for k, _ in metr], w, label=ad, color=paleti[i])
    ax.set_xticks(range(len(metr)), [m for _, m in metr]); ax.set_ylim(0.5, 1.0)
    ax.legend(ncol=4, fontsize=11, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.18))
    fig.tight_layout(); fig.savefig(os.path.join(args.cikti, "model_karsilastirma.png"), dpi=200); plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(12, 5))
    for ad, c in [("Logistic Regression", "#8FB3DE"), ("SVM (RBF)", "#2F6DB5"), ("Random Forest", "#E08A2E"),
                  ("Gradient Boosting", "#1F4F86")]:
        fpr, tpr, _ = roc_curve(Y.ravel(), olasiliklar[ad].ravel())
        axs[0].plot(fpr, tpr, color=c, lw=2.2, label=f"{ad} (AUC {sonuc[ad]['roc_auc']:.3f})")
    axs[0].plot([0, 1], [0, 1], "--", color="#9AA3B2"); axs[0].set_xlabel("False positive rate")
    axs[0].set_ylabel("True positive rate"); axs[0].set_title("Micro-averaged ROC, all models"); axs[0].legend(frameon=False, fontsize=11)
    for k, s in enumerate(siniflar):
        fpr, tpr, _ = roc_curve(Y[:, k], olasiliklar["Random Forest"][:, k])
        auc = roc_auc_score(Y[:, k], olasiliklar["Random Forest"][:, k])
        axs[1].plot(fpr, tpr, color=renk[s], lw=2.2, label=f"{en[s]} (AUC {auc:.3f})")
    axs[1].plot([0, 1], [0, 1], "--", color="#9AA3B2"); axs[1].set_xlabel("False positive rate")
    axs[1].set_title("Random Forest, one-vs-rest per class"); axs[1].legend(frameon=False, fontsize=11)
    fig.tight_layout(); fig.savefig(os.path.join(args.cikti, "roc_egrileri.png"), dpi=200); plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(12, 5))
    for ax, ad in zip(axs, ["Rule-based (baseline)", "Random Forest"]):
        km = confusion_matrix(y, tahminler[ad], labels=siniflar)
        oran = km / km.sum(axis=1, keepdims=True)
        ax.imshow(oran, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(siniflar)), [en[s] for s in siniflar]); ax.set_yticks(range(len(siniflar)), [en[s] for s in siniflar])
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(ad)
        for r in range(len(siniflar)):
            for c in range(len(siniflar)):
                ax.text(c, r, f"{km[r, c]}\n{oran[r, c]:.0%}", ha="center", va="center",
                        color="white" if oran[r, c] > 0.5 else "#1B2230", fontsize=13)
    fig.tight_layout(); fig.savefig(os.path.join(args.cikti, "karisiklik_matrisi_rf.png"), dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    ilk = onem[:10][::-1]
    ax.barh([a for a, _ in ilk], [v for _, v in ilk], color="#2F6DB5")
    ax.set_xlabel("Gini importance"); fig.tight_layout()
    fig.savefig(os.path.join(args.cikti, "ozellik_onemi.png"), dpi=200); plt.close(fig)
    print(f"\nÇıktılar: {args.cikti}/")


if __name__ == "__main__":
    main()

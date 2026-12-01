# -*- coding: utf-8 -*-
"""
Hiperparametre ayarı (iç içe, kişiye göre doğrulama)
===================================================
Dış döngü: bir kişiyi dışarıda bırak (test kişisi hiçbir aşamada görülmez).
İç döngü:  kalan kişilerle RandomizedSearchCV (GroupKFold, kişiye göre 3 kat,
           makro F1). Seçilen ayarla eğitilen model dış test kişisinde ölçülür.
Aynı katlarda varsayılan (sunumdaki) hiperparametrelerle karşılaştırılır.

Kullanım:
    python model_ayarla.py --veri veri_dis --pencere 60
Çıktı: sonuclar/ayar/ayar_sonuclari.csv, secilen_parametreler.csv, rapor.txt
"""
import argparse
import csv
import os
import warnings
from collections import Counter

import numpy as np
from scipy.stats import loguniform, randint, uniform
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold, RandomizedSearchCV

import model_egit
from model_egit import bloklari_oku, pencerelere_bol
from model_karsilastir import modeller

warnings.filterwarnings("ignore")

ARAMA = {   # pipeline adımları: StandardScaler + model -> önek gerekir
    "Logistic Regression": {"logisticregression__C": loguniform(1e-3, 1e2)},
    "k-NN (k=5)": {"kneighborsclassifier__n_neighbors": randint(3, 40),
                   "kneighborsclassifier__weights": ["uniform", "distance"]},
    "SVM (RBF)": {"svc__C": loguniform(1e-2, 1e2), "svc__gamma": loguniform(1e-4, 1e0)},
    "Decision Tree": {"max_depth": randint(2, 12), "min_samples_leaf": randint(1, 20)},
    "Random Forest": {"n_estimators": randint(100, 600), "max_depth": [None, 5, 10, 20],
                      "min_samples_leaf": randint(1, 10), "max_features": ["sqrt", 0.3, 0.5]},
    "Gradient Boosting": {"n_estimators": randint(50, 400), "learning_rate": loguniform(0.01, 0.3),
                          "max_depth": randint(2, 6), "subsample": uniform(0.6, 0.4)},
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--veri", nargs="+", default=["veri_dis"])
    p.add_argument("--pencere", type=float, default=60)
    p.add_argument("--n_iter", type=int, default=15)
    p.add_argument("--cikti", default=os.path.join("sonuclar", "ayar"))
    a = p.parse_args()
    model_egit.PENCERE_SN, model_egit.ADIM_SN = a.pencere, (0.5 if a.pencere == 2 else a.pencere / 6)

    bloklar = [b for k in a.veri for b in bloklari_oku(k)]
    X, y, kisi, _, _ = pencerelere_bol(bloklar)
    siniflar = sorted(set(y))
    poz = siniflar[-1]
    print(f"{len(X)} pencere, {len(set(kisi))} kişi, sınıflar {siniflar}")

    satirlar, secimler = [], {}
    for ad, temel in modeller().items():
        t_var, t_ayar = np.empty(len(y), dtype=object), np.empty(len(y), dtype=object)
        p_var, p_ayar = np.zeros(len(y)), np.zeros(len(y))
        secimler[ad] = []
        for k in sorted(set(kisi)):
            eg, te = kisi != k, kisi == k
            m = clone(temel).fit(X[eg], y[eg])
            t_var[te] = m.predict(X[te])
            p_var[te] = m.predict_proba(X[te])[:, list(m.classes_).index(poz)]
            ara = RandomizedSearchCV(clone(temel), ARAMA[ad], n_iter=a.n_iter, scoring="f1_macro",
                                     cv=GroupKFold(n_splits=3), random_state=42, n_jobs=-1)
            ara.fit(X[eg], y[eg], groups=kisi[eg])
            t_ayar[te] = ara.predict(X[te])
            p_ayar[te] = ara.predict_proba(X[te])[:, list(ara.classes_).index(poz)]
            secimler[ad].append(ara.best_params_)
        for tur, t, pr in (("varsayılan", t_var, p_var), ("ayarlı", t_ayar, p_ayar)):
            satirlar.append({"model": ad, "ayar": tur, "accuracy": round(accuracy_score(y, t), 4),
                             "f1": round(f1_score(y, t, average="macro"), 4),
                             "roc_auc": round(roc_auc_score(y == poz, pr), 4)})
        print(f"  {ad:20s} varsayılan F1 {satirlar[-2]['f1']:.3f}  ->  ayarlı F1 {satirlar[-1]['f1']:.3f}"
              f"   AUC {satirlar[-2]['roc_auc']:.3f} -> {satirlar[-1]['roc_auc']:.3f}")

    os.makedirs(a.cikti, exist_ok=True)
    with open(os.path.join(a.cikti, "ayar_sonuclari.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(satirlar[0]))
        w.writeheader()
        w.writerows(satirlar)
    with open(os.path.join(a.cikti, "secilen_parametreler.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "parametre", "en sık seçilen (12 dış kattan)", "kaç katta"])
        for ad, ls in secimler.items():
            for anahtar in ls[0]:
                degerler = [str(round(d[anahtar], 3) if isinstance(d[anahtar], float) else d[anahtar]) for d in ls]
                en, say = Counter(degerler).most_common(1)[0]
                med = (f" (medyan {np.median([d[anahtar] for d in ls]):.3g})"
                       if isinstance(ls[0][anahtar], (int, float)) and not isinstance(ls[0][anahtar], bool) else "")
                w.writerow([ad, anahtar.split("__")[-1], en + med, say])
    print(f"Çıktılar '{a.cikti}/' klasöründe.")


if __name__ == "__main__":
    main()

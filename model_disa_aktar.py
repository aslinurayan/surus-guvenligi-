# -*- coding: utf-8 -*-
"""
Web uygulaması için dikkat modelini eğit ve dışa aktar
======================================================
Deney 1'de en iyi sonucu veren lojistik regresyonu (standartlaştırma + multinomial
lojistik regresyon) kendi veri setimizin TAMAMIYLA eğitir ve parametrelerini
web/uygulama.html içine gömer. Tarayıcıdaki tahmin:

    z = (x - ortalama) / ölçek
    olasılık = softmax(z · katsayılar^T + sabit)

Kullanım:
    python model_disa_aktar.py            # veri/ (yalnızca kendi kayıtlarımız)
Çıktılar: web/dikkat_modeli.json ve web/uygulama.html içindeki gömülü model.
"""
import argparse
import json
import os
import re

import numpy as np
from sklearn.base import clone

from model_egit import bloklari_oku, pencerelere_bol
from model_karsilastir import MODELLER
from ozellikler import ADIM_SN, KAPALI_ORAN, OZELLIK_ADLARI, PENCERE_SN, SINIFLAR


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--veri", default="veri")
    p.add_argument("--html", default=os.path.join("web", "uygulama.html"))
    args = p.parse_args()

    bloklar = [b for b in bloklari_oku(args.veri) if "_" not in b[0]]     # yalnızca kendi kayıtlarımız
    X, y, kisi, _, _ = pencerelere_bol(bloklar)
    model = clone(MODELLER["Logistic Regression"]).fit(X, y)
    olcek, lr = model.named_steps["standardscaler"], model.named_steps["logisticregression"]
    sira = list(lr.classes_)
    idx = [sira.index(s) for s in SINIFLAR]

    disa = {
        "aciklama": "Lojistik regresyon, kendi veri setimiz (Deney 1) ile eğitildi",
        "kisi_sayisi": len(set(kisi)), "pencere_sayisi": int(len(X)),
        "pencere_sn": PENCERE_SN, "adim_sn": ADIM_SN, "kapali_oran": KAPALI_ORAN,
        "siniflar": SINIFLAR, "ozellikler": OZELLIK_ADLARI,
        "ortalama": [round(float(v), 6) for v in olcek.mean_],
        "olcek": [round(float(v), 6) for v in olcek.scale_],
        "katsayi": [[round(float(v), 6) for v in lr.coef_[i]] for i in idx],
        "sabit": [round(float(lr.intercept_[i]), 6) for i in idx],
    }
    os.makedirs(os.path.dirname(args.html), exist_ok=True)
    with open(os.path.join(os.path.dirname(args.html), "dikkat_modeli.json"), "w", encoding="utf-8") as f:
        json.dump(disa, f, ensure_ascii=False, indent=1)

    html = open(args.html, encoding="utf-8").read()
    yeni = "const DIKKAT_MODELI = " + json.dumps(disa, ensure_ascii=False) + ";"
    html, n = re.subn(r"const DIKKAT_MODELI = .*?;(?=\n)", lambda _: yeni, html, count=1, flags=re.S)
    if n != 1:
        raise SystemExit("uygulama.html içinde 'const DIKKAT_MODELI = ...;' satırı bulunamadı")
    open(args.html, "w", encoding="utf-8").write(html)

    egitim_dogrulugu = float((model.predict(X) == y).mean())
    print(f"{disa['kisi_sayisi']} kişi, {len(X)} pencere ile eğitildi; eğitim doğruluğu {egitim_dogrulugu:.3f}")
    print("(Kişiler arası doğruluk için Deney 1 sonucuna bakın: %72,2)")
    print(f"Model {args.html} içine gömüldü.")


if __name__ == "__main__":
    main()

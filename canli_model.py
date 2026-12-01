# -*- coding: utf-8 -*-
"""
Canlı model: eğitilmiş Random Forest'ı demoda çalıştırır
=========================================================
Demo her karede yüz ölçümlerini (yuz_var, ear, ear_ref, mar, yaw, pitch) buraya verir.
Son PENCERE_SN saniyenin kareleri tutulur; her ADIM_SN saniyede bir, eğitimdeki
20 özellik (ozellikler.pencere_ozellikleri) aynı kodla hesaplanır ve model
Dikkatli / Dikkati dağınık / Uykulu olasılıklarını verir.

Model sadece GÖSTERİLİR; uyarıları yine kural tabanlı dikkat skoru yönetir.

Model dosyası: sonuclar/demo_modeli.joblib
  * yoksa ya da başka bir scikit-learn sürümüyle kaydedildiyse veri/ klasöründeki
    CSV'lerden birkaç saniyede yeniden eğitilir ve kaydedilir.

Elle eğitmek için:
    python canli_model.py            # veri/ ile eğit, sonuclar/demo_modeli.joblib'e kaydet
    python canli_model.py --test     # her kişiyi dışarıda bırakıp canlı akışı CSV'den oynatır
"""
import os
import sys
import time
import warnings
from collections import deque

import numpy as np

from ozellikler import OZELLIK_ADLARI, SINIF_ADLARI, pencere_ozellikleri

PENCERE_SN = 5.0              # en iyi sonuç: 5 sn pencere (6 kişi LOPO, RF %76,9)
ADIM_SN = 0.5                 # canlıda yarım saniyede bir tahmin
KLASOR = os.path.dirname(os.path.abspath(__file__))
MODEL_YOL = os.path.join(KLASOR, "sonuclar", "demo_modeli.joblib")
VERI_KLASOR = os.path.join(KLASOR, "veri")


def _sklearn_surumu():
    import sklearn
    return sklearn.__version__


def _yeni_model():
    from sklearn.ensemble import RandomForestClassifier
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced",
                                  random_state=42, n_jobs=-1)


def egitim_verisi(klasor=VERI_KLASOR, haric_kisi=None):
    """veri/ CSV'lerini 5 sn'lik pencerelere böler (model_egit.py ile aynı okuma)."""
    import model_egit
    model_egit.PENCERE_SN = PENCERE_SN
    model_egit.ADIM_SN = PENCERE_SN / 6
    bloklar = model_egit.bloklari_oku(klasor)
    if haric_kisi is not None:
        bloklar = [b for b in bloklar if b[0] != haric_kisi]
    X, y, kisi, _, _ = model_egit.pencerelere_bol(bloklar)
    return X, y, kisi


def egit_ve_kaydet(klasor=VERI_KLASOR, yol=MODEL_YOL):
    import joblib
    X, y, kisi = egitim_verisi(klasor)
    if len(X) == 0:
        raise RuntimeError(f"'{klasor}' klasöründe eğitim verisi yok")
    model = _yeni_model().fit(X, y)
    paket = {"model": model, "ozellikler": OZELLIK_ADLARI, "siniflar": list(model.classes_),
             "pencere_sn": PENCERE_SN, "sklearn": _sklearn_surumu(),
             "kisiler": sorted(set(kisi)), "pencere_sayisi": int(len(X))}
    os.makedirs(os.path.dirname(yol), exist_ok=True)
    joblib.dump(paket, yol)
    return paket


def model_yukle(yol=MODEL_YOL):
    """Kayıtlı modeli yükler; yoksa / uyumsuzsa yeniden eğitir."""
    import joblib
    if os.path.exists(yol):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                paket = joblib.load(yol)
            if (paket.get("sklearn") == _sklearn_surumu()
                    and paket.get("ozellikler") == OZELLIK_ADLARI
                    and paket.get("pencere_sn") == PENCERE_SN):
                return paket
        except Exception:  # noqa: BLE001  (bozuk / farklı sürüm -> yeniden eğit)
            pass
    print("Model bu bilgisayar için veri/ klasöründen eğitiliyor (birkaç saniye)...")
    return egit_ve_kaydet(yol=yol)


class CanliModel:
    """Demodan kare kare beslenir, son 5 sn için sınıf olasılıklarını tutar."""

    def __init__(self, paket=None):
        self.paket = paket or model_yukle()
        self.model = self.paket["model"]
        self.model.n_jobs = 1           # tek pencere tahmini: iş parçacığı açmaya gerek yok
        self.siniflar = list(self.paket["siniflar"])
        self.kareler = deque()          # (zaman, kare sözlüğü)
        self.son_tahmin_t = -1e9
        self.olasilik = None            # {sinif: olasilik}
        self.tahmin = None              # en olası sınıf
        self.hazirlik = 0.0             # pencerenin dolma oranı (0..1)

    def sifirla(self):
        self.kareler.clear()
        self.olasilik = None
        self.tahmin = None
        self.hazirlik = 0.0

    def ekle(self, yuz_var, ear, ear_ref, mar, yaw, pitch, t=None):
        t = time.time() if t is None else t
        self.kareler.append((t, {"yuz_var": int(bool(yuz_var)), "ear": float(ear),
                                 "ear_ref": float(ear_ref), "mar": float(mar),
                                 "yaw": float(yaw), "pitch": float(pitch)}))
        while self.kareler and t - self.kareler[0][0] > PENCERE_SN:
            self.kareler.popleft()
        sure = t - self.kareler[0][0] if len(self.kareler) > 1 else 0.0
        self.hazirlik = min(1.0, sure / (0.9 * PENCERE_SN))
        if self.hazirlik >= 1.0 and t - self.son_tahmin_t >= ADIM_SN:
            self.son_tahmin_t = t
            self._tahmin_et(sure)

    def _tahmin_et(self, sure):
        kareler = [k for _, k in self.kareler]
        dt = max(1e-3, sure / max(1, len(kareler) - 1))
        x = np.array([pencere_ozellikleri(kareler, dt)])
        p = self.model.predict_proba(x)[0]
        self.olasilik = {s: float(p[i]) for i, s in enumerate(self.siniflar)}
        self.tahmin = max(self.olasilik, key=self.olasilik.get)


def _canli_test(klasor=VERI_KLASOR):
    """Her kişi için: o kişi hariç eğit, kişinin CSV'sini kare kare canlıdaymış gibi oynat."""
    import csv
    import glob
    dosyalar = sorted(glob.glob(os.path.join(klasor, "*.csv")))
    kisiler = sorted({os.path.basename(d).split("_")[0] for d in dosyalar})
    toplam_dogru = toplam = 0
    for kisi in kisiler:
        X, y, _ = egitim_verisi(klasor, haric_kisi=kisi)
        m = _yeni_model().fit(X, y)
        cm = CanliModel({"model": m, "siniflar": list(m.classes_)})
        dogru = n = 0
        for d in [d for d in dosyalar if os.path.basename(d).startswith(kisi + "_")]:
            cm.sifirla()
            onceki_etiket = None
            with open(d, encoding="utf-8") as f:
                for s in csv.DictReader(f):
                    if s["etiket"] != onceki_etiket:      # durum değişti: pencereyi boşalt
                        cm.sifirla()
                        onceki_etiket = s["etiket"]
                    onceki = cm.son_tahmin_t
                    cm.ekle(int(s["yuz_var"]), s["ear"], s["ear_ref"], s["mar"], s["yaw"], s["pitch"],
                            t=float(s["zaman_s"]))
                    if cm.son_tahmin_t != onceki:
                        n += 1
                        dogru += cm.tahmin == s["etiket"]
        toplam_dogru += dogru
        toplam += n
        print(f"  {kisi:12s} {n:5d} canlı tahmin, doğruluk = {dogru / max(1, n):.3f}")
    print(f"  {'TOPLAM':12s} {toplam:5d} canlı tahmin, doğruluk = {toplam_dogru / max(1, toplam):.3f}")


if __name__ == "__main__":
    if "--test" in sys.argv:
        print("Canlı akış testi (her kişi dışarıda bırakılarak, 5 sn pencere):")
        _canli_test()
    else:
        paket = egit_ve_kaydet()
        print(f"Model kaydedildi: {MODEL_YOL}")
        print(f"  kişiler: {', '.join(paket['kisiler'])}  pencere: {paket['pencere_sayisi']}  "
              f"sınıflar: {', '.join(SINIF_ADLARI[s] for s in paket['siniflar'] if s in SINIF_ADLARI)}")

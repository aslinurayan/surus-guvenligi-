# -*- coding: utf-8 -*-
"""
Pencere tabanlı özellik çıkarımı (veri toplama, eğitim ve demo ortak kullanır).

Bir "pencere" = son ~2 saniyelik kare dizisi. Her karede şu ham değerler var:
    yuz_var (0/1), ear, ear_ref (kişinin açık göz EAR'ı), mar, yaw, pitch
Pencereden sınıflandırıcıya giden sabit uzunlukta bir özellik vektörü üretilir.
"""
import math

import numpy as np

PENCERE_SN = 2.0      # pencere uzunluğu
ADIM_SN = 0.5         # pencereler arası kayma
KAPALI_ORAN = 0.72    # ear < 0.72 * ear_ref -> göz kapalı say
BAKMIYOR_YAW = 25.0
BAKMIYOR_PITCH = 20.0
ESNEME_MAR = 0.6

SINIFLAR = ["dikkatli", "daginik", "uykulu"]
SINIF_ADLARI = {"dikkatli": "Dikkatli", "daginik": "Dikkati dağınık", "uykulu": "Uykulu"}

OZELLIK_ADLARI = [
    "yuz_yok_orani",
    "ear_ort", "ear_min", "ear_std",
    "goz_kapali_orani", "en_uzun_kapali_sn", "goz_kirpma_sayisi", "ort_kirpma_sn",
    "mar_ort", "mar_max", "esneme_orani",
    "yaw_abs_ort", "yaw_abs_max", "yaw_std",
    "pitch_ort", "pitch_min", "pitch_max", "pitch_std",
    "bakmama_orani", "en_uzun_bakmama_sn",
]


def _en_uzun_seri(maske, dt):
    en, simdi = 0, 0
    for m in maske:
        simdi = simdi + 1 if m else 0
        en = max(en, simdi)
    return en * dt


def pencere_ozellikleri(kareler, dt):
    """kareler: dict listesi (yuz_var, ear, ear_ref, mar, yaw, pitch). dt: kare süresi (sn)."""
    n = len(kareler)
    yuz = np.array([k["yuz_var"] for k in kareler], dtype=float)
    yuz_yok_orani = 1.0 - yuz.mean() if n else 1.0
    gor = [k for k in kareler if k["yuz_var"]]
    if len(gor) < 3:
        # yüz neredeyse hiç görünmüyor: baş tamamen çevrilmiş / kamera dışı
        v = dict.fromkeys(OZELLIK_ADLARI, 0.0)
        v["yuz_yok_orani"] = yuz_yok_orani
        v["bakmama_orani"] = 1.0
        v["en_uzun_bakmama_sn"] = n * dt
        return [v[a] for a in OZELLIK_ADLARI]

    ref = np.array([max(1e-3, k["ear_ref"]) for k in gor])
    ear = np.array([k["ear"] for k in gor]) / ref          # kişiye göre normalize
    mar = np.array([k["mar"] for k in gor])
    # Eski kayıtlarda baş açısı ±180°'yi aşabiliyordu; yeni kayıtlarla tutarlı olsun diye sınırla
    yaw = np.clip(np.array([k["yaw"] for k in gor]), -90.0, 90.0)
    pitch = np.clip(np.array([k["pitch"] for k in gor]), -90.0, 90.0)

    kapali = ear < KAPALI_ORAN
    kirpmalar, seri = [], 0
    for c in kapali:
        if c:
            seri += 1
        elif seri:
            kirpmalar.append(seri * dt)
            seri = 0
    if seri:
        kirpmalar.append(seri * dt)

    bakmiyor_tum = []
    for k in kareler:   # yüz kaybı da "bakmıyor" sayılır
        if not k["yuz_var"]:
            bakmiyor_tum.append(True)
        else:
            bakmiyor_tum.append(abs(k["yaw"]) > BAKMIYOR_YAW or abs(k["pitch"]) > BAKMIYOR_PITCH)

    v = {
        "yuz_yok_orani": yuz_yok_orani,
        "ear_ort": float(ear.mean()), "ear_min": float(ear.min()), "ear_std": float(ear.std()),
        "goz_kapali_orani": float(kapali.mean()),
        "en_uzun_kapali_sn": _en_uzun_seri(kapali, dt),
        "goz_kirpma_sayisi": float(len(kirpmalar)),
        "ort_kirpma_sn": float(np.mean(kirpmalar)) if kirpmalar else 0.0,
        "mar_ort": float(mar.mean()), "mar_max": float(mar.max()),
        "esneme_orani": float((mar > ESNEME_MAR).mean()),
        "yaw_abs_ort": float(np.abs(yaw).mean()), "yaw_abs_max": float(np.abs(yaw).max()),
        "yaw_std": float(yaw.std()),
        "pitch_ort": float(pitch.mean()), "pitch_min": float(pitch.min()),
        "pitch_max": float(pitch.max()), "pitch_std": float(pitch.std()),
        "bakmama_orani": float(np.mean(bakmiyor_tum)),
        "en_uzun_bakmama_sn": _en_uzun_seri(bakmiyor_tum, dt),
    }
    return [v[a] if math.isfinite(v[a]) else 0.0 for a in OZELLIK_ADLARI]


def kural_tahmini(ozellik):
    """Bugünkü kural tabanlı sistemin pencere düzeyindeki karşılığı (karşılaştırma için)."""
    v = dict(zip(OZELLIK_ADLARI, ozellik))
    if v["en_uzun_kapali_sn"] >= 0.4 or v["goz_kapali_orani"] > 0.3 or v["esneme_orani"] > 0.3:
        return "uykulu"
    if v["en_uzun_bakmama_sn"] >= 0.5:
        return "daginik"
    return "dikkatli"

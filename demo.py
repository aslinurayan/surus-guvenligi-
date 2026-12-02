# -*- coding: utf-8 -*-
"""
Sürüş Güvenliği ve Kaza Erken Uyarı Motoru  (Demo / Prototip)
==============================================================

Bileşenler
----------
1) Sürücü İzleme (gerçek)   : Bilgisayar kamerası + MediaPipe Face Landmarker
                               -> EAR (göz açıklığı), MAR (esneme), baş yönü, PERCLOS
                               -> 0..1 arası "Dikkat Skoru"
2) Yol Simülasyonu (sanal)  : Pygame ile otoyol, önde giden araç (rastgele fren yapar)
                               -> mesafe, hız farkı, TTC (çarpışmaya kalan süre)
3) Füzyon Karar Motoru       : Dikkat skoru + TTC birlikte değerlendirilir.
                               Uyarı eşiği sürücünün dikkatine göre UYARLANIR:
                               dikkatsiz sürücüye daha erken, dikkatli sürücüye gereksiz
                               alarm verilmez.

Kurulum
-------
    pip install pygame opencv-python mediapipe numpy

Çalıştırma
----------
    python demo.py               # kamera + simülasyon
    python demo.py --kamerasiz   # kamera olmadan (klavye ile sürücü)
    python demo.py --otomatik    # hazır senaryo (sunum yedeği)
    python demo.py --kamera 1    # farklı kamera indeksi
    python demo.py --modelsiz    # eğitilmiş model panelini kapat

Model paneli
------------
Kamera görüntüsünün sağ üstünde, eğitilmiş Random Forest'ın (7 kişi, 5 sn pencere)
son 5 saniyeye bakarak verdiği Dikkatli / Dağınık / Uykulu olasılıkları gösterilir.
Uyarıları yine kural tabanlı dikkat skoru ve füzyon motoru verir (bkz. live_model.py).

Tuşlar
------
    YUKARI / AŞAĞI : gaz / fren          B : öndeki araç ani fren yapsın
    SOL / SAĞ      : şerit değiştir
    D (basılı)     : sürücü yola bakmıyor (simülasyon)
    S (basılı)     : sürücü gözleri kapalı (simülasyon)
    C              : kamerayı yeniden kalibre et
    R              : sıfırla           ESC / Q : çıkış

İlk çalıştırmada yüz modeli (face_landmarker.task, ~3.6 MB) otomatik indirilir.
Her oturum 'session_<tarih>.csv' dosyasına kaydedilir (rapor için veri).
"""

import argparse
import csv
import math
import os
import random
import sys
import time
import urllib.request
from collections import deque
from datetime import datetime

import numpy as np
import pygame

try:
    import cv2
except ImportError:
    cv2 = None

try:
    import mediapipe as mp
except ImportError:
    mp = None

try:   # eğitilmiş Random Forest (canlı gösterim); yoksa demo modelsiz çalışır
    from live_model import CanliModel
except Exception:  # noqa: BLE001
    CanliModel = None


# ----------------------------------------------------------------------------
# Ayarlar
# ----------------------------------------------------------------------------
GENISLIK, YUKSEKLIK = 1280, 720
YOL_GENISLIK = 720            # sol taraf: yol simülasyonu
FPS = 30

PIKSEL_PER_METRE = 6.0        # simülasyon ölçeği
ARAC_BOY_M = 4.5
SERIT_SAYISI = 3
EGO_SERIT = 1                 # ortadaki şerit

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/1/face_landmarker.task")
MODEL_DOSYA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "face_landmarker.task")

# MediaPipe yüz noktası indeksleri (468 noktalı yüz ağı)
SOL_GOZ = [33, 160, 158, 133, 153, 144]     # p1..p6
SAG_GOZ = [362, 385, 387, 263, 373, 380]
AGIZ = [61, 291, 13, 14]                    # sol köşe, sağ köşe, üst dudak, alt dudak
BURUN, SOL_YANAK, SAG_YANAK, ALIN, CENE = 1, 234, 454, 10, 152

# Renkler
SIYAH = (12, 14, 18)
BEYAZ = (235, 238, 242)
GRI = (120, 126, 136)
KOYU = (28, 31, 38)
PANEL = (20, 23, 29)
ASFALT = (48, 51, 58)
CIM = (34, 74, 46)
YESIL = (64, 192, 112)
SARI = (240, 196, 64)
TURUNCU = (245, 140, 50)
KIRMIZI = (230, 60, 60)
MAVI = (70, 140, 240)

SEVIYE_ADLARI = ["NORMAL", "BİLGİ", "UYARI", "ACİL"]
SEVIYE_RENK = [YESIL, SARI, TURUNCU, KIRMIZI]
SEVIYE_MESAJ = [
    "Risk yok",
    "Dikkatiniz dağıldı - yola bakın",
    "Öndeki araca yaklaşıyorsunuz",
    "FREN YAPIN!  ÇARPIŞMA RİSKİ",
]


# ----------------------------------------------------------------------------
# 1) SÜRÜCÜ İZLEME MODÜLÜ
# ----------------------------------------------------------------------------
def _uzaklik(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def goz_acikligi_orani(p):
    """EAR (Soukupová & Čech, 2016): (|p2-p6| + |p3-p5|) / (2|p1-p4|)"""
    return (_uzaklik(p[1], p[5]) + _uzaklik(p[2], p[4])) / (2.0 * _uzaklik(p[0], p[3]) + 1e-6)


def agiz_acikligi_orani(p):
    """MAR: dikey dudak aralığı / ağız genişliği"""
    return _uzaklik(p[2], p[3]) / (_uzaklik(p[0], p[1]) + 1e-6)


def bas_yonu(nokta):
    """Yüz noktalarından basit yaw / pitch tahmini (yaklaşık derece).
    yaw: burnun iki yanak arasındaki konumu; pitch: burnun alın-çene arasındaki konumu."""
    burun, sol, sag = nokta[BURUN], nokta[SOL_YANAK], nokta[SAG_YANAK]
    alin, cene = nokta[ALIN], nokta[CENE]
    yatay = (burun[0] - sol[0]) / (sag[0] - sol[0] + 1e-6)      # 0.5 = karşıya bakıyor
    dikey = (burun[1] - alin[1]) / (cene[1] - alin[1] + 1e-6)   # ~0.55 = düz
    # Baş çok dönünce burun yanak noktasının dışına çıkar; oranı sınırlayıp açıyı ~±90°'de tut
    yatay = min(1.0, max(0.0, yatay))
    dikey = min(1.0, max(0.0, dikey))
    yaw = (yatay - 0.5) * 180.0
    pitch = (dikey - 0.55) * 180.0
    return yaw, pitch


class SurucuIzleyici:
    """Kameradan sürücünün dikkat durumunu çıkarır. Kamera / model yoksa klavye moduna düşer."""

    def __init__(self, kamera_indeks=0, kamerasiz=False):
        self.mod = "klavye"
        self.durum_mesaji = ""
        self.cap = None
        self.landmarker = None
        self.eski_api = None
        self.son_kare = None
        self.t0 = time.time()

        # Ölçümler
        self.ear = 0.0
        self.mar = 0.0
        self.yaw = 0.0
        self.pitch = 0.0
        self.yuz_var = False

        # Kalibrasyon
        self.kalibre_ornek = []
        self.kalibre_bitti = False
        self.ear_esik = 0.21
        self.yaw0 = 0.0
        self.pitch0 = 0.0

        # Zamansal durum
        self.goz_kapali_sure = 0.0
        self.bakmama_sure = 0.0
        self.yuz_yok_sure = 0.0
        self.esneme_sure = 0.0
        self.perclos_pencere = deque(maxlen=FPS * 30)   # son ~30 sn
        self.dikkat = 1.0
        self._zorla_goz = 0.0
        self._zorla_bakis = 0.0
        self._son_ts = -1

        if kamerasiz:
            self.durum_mesaji = "Kamerasız mod: D / S tuşları ile sürücüyü simüle edin"
            return
        if cv2 is None or mp is None:
            self.durum_mesaji = "opencv/mediapipe yok -> klavye modu"
            return
        try:
            self._model_hazirla()
            self._kamera_ac(kamera_indeks)
            self.mod = "kamera"
            self.durum_mesaji = "Kalibrasyon: 2 sn düz bakın, gözler açık"
        except Exception as e:  # noqa: BLE001
            self.durum_mesaji = f"Kamera kullanılamadı ({e}) -> klavye modu"
            self.mod = "klavye"
            if self.cap is not None:
                self.cap.release()
                self.cap = None

    # --- kurulum -----------------------------------------------------------
    def _model_hazirla(self):
        # Eski mediapipe sürümleri (<=0.10.20) 'solutions' API'sini hâlâ içerir
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh"):
            self.eski_api = mp.solutions.face_mesh.FaceMesh(
                max_num_faces=1, refine_landmarks=False,
                min_detection_confidence=0.5, min_tracking_confidence=0.5)
            return
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
        if not os.path.exists(MODEL_DOSYA):
            print("Yüz modeli indiriliyor:", MODEL_URL)
            urllib.request.urlretrieve(MODEL_URL, MODEL_DOSYA)
        secenek = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=MODEL_DOSYA),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_tracking_confidence=0.5)
        self.landmarker = vision.FaceLandmarker.create_from_options(secenek)

    def _kamera_ac(self, indeks):
        if sys.platform.startswith("win"):
            self.cap = cv2.VideoCapture(indeks, cv2.CAP_DSHOW)
        else:
            self.cap = cv2.VideoCapture(indeks)
        if not self.cap or not self.cap.isOpened():
            raise RuntimeError("kamera açılamadı")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        ok, _ = self.cap.read()
        if not ok:
            raise RuntimeError("kameradan görüntü alınamadı")

    def kalibrasyonu_sifirla(self):
        self.kalibre_ornek = []
        self.kalibre_bitti = False
        if self.mod == "kamera":
            self.durum_mesaji = "Kalibrasyon: 2 sn düz bakın, gözler açık"

    # --- her karede ------------------------------------------------------------
    def guncelle(self, dt, tuslar):
        if self.mod == "kamera":
            self._kamera_guncelle(dt)
        else:
            self._klavye_guncelle(dt, tuslar)

        # Klavye her iki modda da "zorla" kullanılabilir (sunumda yedek)
        self._zorla_goz = self._zorla_goz + dt if tuslar.get("goz_kapali") else 0.0
        self._zorla_bakis = self._zorla_bakis + dt if tuslar.get("bakmiyor") else 0.0
        self.goz_kapali_sure = max(self.goz_kapali_sure, self._zorla_goz)
        self.bakmama_sure = max(self.bakmama_sure, self._zorla_bakis)

        goz_kapali_an = self.goz_kapali_sure > 0
        self.perclos_pencere.append(1 if goz_kapali_an else 0)
        self.dikkat = self._dikkat_skoru()

    def _klavye_guncelle(self, dt, tuslar):
        self.yuz_var = True
        self.ear = 0.08 if tuslar.get("goz_kapali") else 0.30
        self.mar = 0.05
        self.yaw = 45.0 if tuslar.get("bakmiyor") else 0.0
        self.pitch = 0.0
        self.goz_kapali_sure = 0.0      # süreler klavye zamanlayıcılarından gelir
        self.bakmama_sure = 0.0

    def _kamera_guncelle(self, dt):
        ok, kare = self.cap.read()
        if not ok:
            return
        kare = cv2.flip(kare, 1)                      # ayna görüntüsü
        rgb = cv2.cvtColor(kare, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]

        noktalar = None
        if self.eski_api is not None:
            sonuc = self.eski_api.process(rgb)
            if sonuc.multi_face_landmarks:
                noktalar = [(p.x * w, p.y * h) for p in sonuc.multi_face_landmarks[0].landmark]
        else:
            mp_kare = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts = max(self._son_ts + 1, int((time.time() - self.t0) * 1000))
            self._son_ts = ts
            sonuc = self.landmarker.detect_for_video(mp_kare, ts)
            if sonuc.face_landmarks:
                noktalar = [(p.x * w, p.y * h) for p in sonuc.face_landmarks[0]]

        self.yuz_var = noktalar is not None
        if self.yuz_var:
            self.yuz_yok_sure = 0.0
            sol = [noktalar[i] for i in SOL_GOZ]
            sag = [noktalar[i] for i in SAG_GOZ]
            self.ear = (goz_acikligi_orani(sol) + goz_acikligi_orani(sag)) / 2.0
            self.mar = agiz_acikligi_orani([noktalar[i] for i in AGIZ])
            yaw, pitch = bas_yonu(noktalar)

            if not self.kalibre_bitti:
                self.kalibre_ornek.append((self.ear, yaw, pitch))
                if len(self.kalibre_ornek) >= FPS * 2:
                    e = np.median([k[0] for k in self.kalibre_ornek])
                    self.ear_esik = max(0.12, 0.72 * e)
                    self.yaw0 = float(np.median([k[1] for k in self.kalibre_ornek]))
                    self.pitch0 = float(np.median([k[2] for k in self.kalibre_ornek]))
                    self.kalibre_bitti = True
                    self.durum_mesaji = f"Kalibre edildi (EAR eşik = {self.ear_esik:.2f})"
            self.yaw, self.pitch = yaw - self.yaw0, pitch - self.pitch0

            # Zamanlayıcılar
            self.goz_kapali_sure = self.goz_kapali_sure + dt if self.ear < self.ear_esik else 0.0
            bakmiyor = abs(self.yaw) > 25 or self.pitch > 20 or self.pitch < -20
            self.bakmama_sure = self.bakmama_sure + dt if bakmiyor else 0.0
            self.esneme_sure = self.esneme_sure + dt if self.mar > 0.6 else 0.0

            # Çizim
            for grup in (sol, sag):
                pts = np.array(grup, dtype=np.int32)
                cv2.polylines(kare, [pts], True, (80, 220, 120), 1)
            bx, by = noktalar[BURUN]
            cv2.circle(kare, (int(bx), int(by)), 4, (240, 140, 70), -1)
        else:
            self.yuz_yok_sure += dt
            self.goz_kapali_sure = 0.0
            # Yüz kayboldu (baş tamamen çevrildi / öne düştü) -> yola bakmıyor say
            self.bakmama_sure = self.yuz_yok_sure

        self.son_kare = kare

    def _dikkat_skoru(self):
        """0 = tamamen dikkatsiz, 1 = tamamen dikkatli.
        Göz kapanma süresi, bakmama süresi, PERCLOS ve esneme birleştirilir."""
        ceza_goz = min(1.0, max(0.0, (self.goz_kapali_sure - 0.4) / 1.2))   # 0.4 sn'den sonra artar
        ceza_bakis = min(1.0, max(0.0, (self.bakmama_sure - 0.5) / 1.5))     # 0.5 sn'den sonra artar
        perclos = sum(self.perclos_pencere) / max(1, len(self.perclos_pencere))
        ceza_perclos = min(1.0, max(0.0, (perclos - 0.15) / 0.25))          # %15 üstü yorgunluk
        ceza_esneme = 0.3 if self.esneme_sure > 1.0 else 0.0
        ceza = max(ceza_goz, ceza_bakis, 0.6 * ceza_perclos + ceza_esneme)
        return max(0.0, 1.0 - ceza)

    def kapat(self):
        if self.cap is not None:
            self.cap.release()
        if self.landmarker is not None:
            self.landmarker.close()


# ----------------------------------------------------------------------------
# 2) YOL SİMÜLASYONU
# ----------------------------------------------------------------------------
class YolSimulasyonu:
    """3 şeritli otoyol. Ortadaki şeritte 'lider araç' (rastgele ani fren yapar),
    yan şeritlerde diğer trafik. Sürücü sol/sağ oklarla şerit değiştirir; risk her zaman
    KENDİ şeridindeki en yakın öndeki araca göre hesaplanır."""

    def __init__(self, otomatik=False):
        self.otomatik = otomatik
        self.sifirla()

    def sifirla(self):
        self.ego_x = 0.0
        self.ego_v = 90 / 3.6           # m/s
        self.hedef_v = self.ego_v       # sürücünün tuttuğu hız (cruise)
        self.ego_serit_hedef = EGO_SERIT
        self.ego_yan = float(EGO_SERIT) # şerit konumu (yumuşak geçiş için ondalıklı)
        self.on_x = 45.0                # lider aracın konumu (m), orta şerit
        self.on_v = 90 / 3.6
        self.on_hedef_v = self.on_v
        self.on_fren = 0.0              # kalan ani fren süresi
        self.sonraki_olay = random.uniform(8, 14)
        self.zaman = 0.0
        self.carpisma = False
        # diğer araçlar: [şerit, ego'ya göre konum (m), hız, hedef hız, kalan fren süresi]
        self.diger = []
        for _ in range(5):
            v = random.uniform(22, 30)
            self.diger.append([random.choice([0, 2]), random.uniform(-60, 120), v, v, 0.0])
        self.serit_kayma = 0.0

    # --- şerit -----------------------------------------------------------------
    @property
    def ego_serit(self):
        return int(round(self.ego_yan))

    def serit_degistir(self, yon):
        self.ego_serit_hedef = max(0, min(SERIT_SAYISI - 1, self.ego_serit_hedef + yon))

    @property
    def lider_konum(self):
        """Lider aracın ego'ya göre konumu (m); geçildiyse negatif."""
        return self.on_x - self.ego_x

    def _arkadan_geliyor(self, serit, konum, v):
        """Ego'nun şeridinde, hemen arkasında ve ondan hızlı mı?"""
        return serit == self.ego_serit and -25 < konum <= -ARAC_BOY_M and v > self.ego_v

    def on_arac(self):
        """Ego şeridindeki en yakın öndeki araç: (göreli konum m, hız m/s, kimlik) veya None.
        Tamamen geçilmiş (arkada kalan) araçlar sayılmaz."""
        serit = self.ego_serit
        adaylar = []
        if serit == EGO_SERIT and self.lider_konum > -ARAC_BOY_M:
            adaylar.append((self.lider_konum, self.on_v, "lider"))
        for i, a in enumerate(self.diger):
            if a[0] == serit and a[1] > -ARAC_BOY_M:
                adaylar.append((a[1], a[2], i))
        return min(adaylar, key=lambda t: t[0]) if adaylar else None

    def ani_fren(self, hedef_kmh=None, sure=None):
        """Öndeki aracı (hangi şeritte olursa olsun) ani frene zorlar."""
        sure = sure if sure is not None else random.uniform(2.0, 3.0)
        hedef = (hedef_kmh if hedef_kmh is not None else random.uniform(25, 45)) / 3.6
        on = self.on_arac()
        if on is not None and on[2] != "lider":
            a = self.diger[on[2]]
            a[3], a[4] = hedef, sure
            return
        self.on_fren = sure
        self.on_hedef_v = hedef

    @staticmethod
    def _hiz_yaklas(v, hedef, fren, dt):
        if fren and v > hedef:
            return max(0.0, v - 7.0 * dt)                       # sert fren
        if abs(v - hedef) < 0.3:
            return v
        return v + (1.5 if v < hedef else -1.0) * dt

    def guncelle(self, dt, tuslar):
        if self.carpisma:
            return
        self.zaman += dt

        # --- Lider araç (orta şerit) ---
        if not self.otomatik:
            self.sonraki_olay -= dt
            if self.sonraki_olay <= 0:
                self.on_fren = random.uniform(2.0, 3.0)
                self.on_hedef_v = random.uniform(25, 45) / 3.6
                self.sonraki_olay = random.uniform(12, 20)
        fren = self.on_fren > 0
        if fren:
            self.on_fren -= dt
            if self.on_fren <= 0:
                self.on_hedef_v = (90 if self.otomatik else random.uniform(80, 100)) / 3.6
        self.on_v = self._hiz_yaklas(self.on_v, self.on_hedef_v, fren, dt)

        # --- Ego araç (sürücü) ---
        if tuslar.get("gaz"):
            self.hedef_v = min(140 / 3.6, self.hedef_v + 8 * dt)
        if tuslar.get("fren"):
            self.ego_v = max(0.0, self.ego_v - 8.0 * dt)      # sert fren
            self.hedef_v = self.ego_v
        else:
            fark = self.hedef_v - self.ego_v
            self.ego_v += max(-2.0, min(2.0, fark)) * dt
        self.ego_x += self.ego_v * dt
        # şerit değişimi: saniyede ~2.5 şerit hızla yana kay
        fark = self.ego_serit_hedef - self.ego_yan
        self.ego_yan += max(-2.5 * dt, min(2.5 * dt, fark))

        # --- Liderin konumu (ego'nun yeni hızı ve şeridi belli olduktan sonra) ---
        if self._arkadan_geliyor(EGO_SERIT, self.lider_konum, self.on_v):
            self.on_v = self.ego_v          # geçilen lider ego'ya arkadan çarpmasın
        self.on_x += self.on_v * dt
        if self.lider_konum < -80:          # iyice geride kaldı: orta şeritte ileriden yeniden gelsin
            self.on_x = self.ego_x + 150
            self.on_v = self.on_hedef_v = random.uniform(80, 100) / 3.6
            self.on_fren = 0.0

        # --- Diğer trafik ---
        for a in self.diger:
            fren = a[4] > 0
            if fren:
                a[4] -= dt
                if a[4] <= 0:
                    a[3] = random.uniform(80, 100) / 3.6
            a[2] = self._hiz_yaklas(a[2], a[3], fren, dt)
            # Ego'nun şeridinde arkadan gelen araç ego'ya çarpmasın, yavaşlasın
            if self._arkadan_geliyor(a[0], a[1], a[2]):
                a[2] = a[3] = self.ego_v
            a[1] += (a[2] - self.ego_v) * dt
            if not -80 < a[1] < 160:
                v = random.uniform(22, 32)
                a[:] = [random.choice([0, 2]), random.choice([-70, 150]), v, v, 0.0]
        self.serit_kayma = (self.serit_kayma + self.ego_v * dt) % 12.0

        if self.mesafe <= 0:
            self.carpisma = True

    # --- türetilmiş büyüklükler (ego şeridindeki öndeki araca göre) ---
    @property
    def mesafe(self):
        on = self.on_arac()
        return float("inf") if on is None else on[0] - ARAC_BOY_M

    @property
    def on_hiz(self):
        on = self.on_arac()
        return None if on is None else on[1]

    @property
    def yaklasma_hizi(self):
        on = self.on_arac()
        return 0.0 if on is None else self.ego_v - on[1]

    @property
    def ttc(self):
        """Time-To-Collision = mesafe / yaklaşma hızı (yaklaşmıyorsa sonsuz)"""
        if self.yaklasma_hizi <= 0.05 or not math.isfinite(self.mesafe):
            return float("inf")
        return max(0.0, self.mesafe) / self.yaklasma_hizi

    @property
    def takip_suresi(self):
        """Time headway = mesafe / ego hız (2 saniye kuralı)"""
        if self.ego_v < 0.5 or not math.isfinite(self.mesafe):
            return float("inf")
        return max(0.0, self.mesafe) / self.ego_v


# ----------------------------------------------------------------------------
# 3) FÜZYON KARAR MOTORU
# ----------------------------------------------------------------------------
class FuzyonMotoru:
    """
    Uyarlanabilir eşik:
        TTC_uyari(A) = 2.5 + 1.5 * (1 - A)   ->  dikkatli: 2.5 sn, dikkatsiz: 4.0 sn
        TTC_kritik   = 1.5 sn (her durumda acil)
    Karar tablosu:
        dikkatli  + yol güvenli -> NORMAL (0)
        dikkatsiz + yol güvenli -> BİLGİ  (1)  hafif, sessiz uyarı
        dikkatli  + yol riskli  -> UYARI  (2)
        dikkatsiz + yol riskli  -> ACİL   (3)
    Sürücüye özgü kritik durumlar (yol ne olursa olsun):
        gözler >= 1.5 sn kapalı (mikro uyku)  -> ACİL  (3)
        yola >= 3 sn bakmama                   -> UYARI (2)
    """
    DIKKAT_ESIGI = 0.5
    UYKU_SN = 1.5
    UZUN_BAKMAMA_SN = 3.0

    def __init__(self):
        self.seviye = 0
        self.mesaj = SEVIYE_MESAJ[0]
        self.ttc_esik = 2.5
        # Karşılaştırma: kaç kez rahatsız edici (sesli) alarm üretildi?
        self.sayac = {"fuzyon": 0, "sadece_yol": 0, "sadece_surucu": 0}
        self._onceki = {"fuzyon": False, "sadece_yol": False, "sadece_surucu": False}

    def karar(self, dikkat, sim: YolSimulasyonu, surucu=None):
        ttc = sim.ttc
        self.ttc_esik = 2.5 + 1.5 * (1.0 - dikkat)
        dikkatsiz = dikkat < self.DIKKAT_ESIGI
        yol_riskli = ttc < self.ttc_esik or sim.takip_suresi < 0.6
        uyku = surucu is not None and surucu.goz_kapali_sure >= self.UYKU_SN
        uzun_bakmama = surucu is not None and surucu.bakmama_sure >= self.UZUN_BAKMAMA_SN

        mesaj = None
        if ttc < 1.5:
            seviye = 3
        elif yol_riskli and dikkatsiz:
            seviye = 3
        elif uyku:
            seviye, mesaj = 3, "UYANIN!  Gözleriniz kapalı"
        elif yol_riskli:
            seviye = 2
        elif uzun_bakmama:
            seviye, mesaj = 2, "Yola bakın! (3 sn'dir bakmıyorsunuz)"
        elif dikkatsiz:
            seviye = 1
        else:
            seviye = 0
        self.seviye = seviye
        self.mesaj = mesaj or SEVIYE_MESAJ[seviye]

        # Tek kaynaklı sistemlerle karşılaştırma (yükselen kenar sayımı)
        durumlar = {
            "fuzyon": seviye >= 2,                 # füzyonda sesli alarmlar
            "sadece_yol": ttc < 4.0,               # klasik FCW: sabit eşik (dikkati bilmez)
            "sadece_surucu": dikkatsiz,            # klasik DMS: yol boş olsa da öter
        }
        for k, v in durumlar.items():
            if v and not self._onceki[k]:
                self.sayac[k] += 1
            self._onceki[k] = v
        return seviye


# ----------------------------------------------------------------------------
# 4) ARAYÜZ
# ----------------------------------------------------------------------------
class Uygulama:
    def __init__(self, args):
        pygame.init()
        pygame.display.set_caption("Sürüş Güvenliği ve Kaza Erken Uyarı Motoru")
        self.ekran = pygame.display.set_mode((GENISLIK, YUKSEKLIK))
        self.saat = pygame.time.Clock()
        self.f_kucuk = pygame.font.Font(None, 22)
        self.f_orta = pygame.font.Font(None, 28)
        self.f_buyuk = pygame.font.Font(None, 40)
        self.f_dev = pygame.font.Font(None, 64)

        self.args = args
        self.surucu = SurucuIzleyici(args.kamera, kamerasiz=args.kamerasiz or args.otomatik)
        self.sim = YolSimulasyonu(otomatik=args.otomatik)
        self.motor = FuzyonMotoru()
        self.canli = None
        self.canli_mesaj = ""
        if not args.modelsiz and not args.otomatik:
            if CanliModel is None:
                self.canli_mesaj = "model yok (scikit-learn kurulu mu?)"
            else:
                try:
                    self.canli = CanliModel()
                except Exception as e:  # noqa: BLE001
                    self.canli_mesaj = f"model yüklenemedi: {e}"[:40]
                    print("Model paneli kapalı:", e)
        self.ding = None
        self._onceki_seviye = 0
        self.bip = self._bip_olustur()
        self.son_bip = 0.0
        self.calisiyor = True
        self.gecen = 0.0
        self._carpisma_suresi = 0.0

        self.kayit_dosya = None
        self.kayit = None
        if not args.kayitsiz:
            ad = f"session_{datetime.now():%Y%m%d_%H%M%S}.csv"
            self.kayit_dosya = open(ad, "w", newline="", encoding="utf-8")
            self.kayit = csv.writer(self.kayit_dosya)
            self.kayit.writerow(["zaman_s", "ego_kmh", "on_kmh", "mesafe_m", "ttc_s",
                                 "ear", "yaw", "dikkat", "ttc_esik", "seviye"])
            self._son_kayit = -1.0

    # --- ses ---------------------------------------------------------------
    def _bip_olustur(self):
        try:
            pygame.mixer.init(frequency=44100, size=-16, channels=1)
            t = np.linspace(0, 0.15, int(44100 * 0.15), False)
            dalga = (np.sin(2 * np.pi * 1200 * t) * 0.4 * 32767).astype(np.int16)
            kanal = pygame.mixer.get_init()[2]
            if kanal == 2:
                dalga = np.column_stack([dalga, dalga])
            yumusak = (np.sin(2 * np.pi * 660 * t) * np.exp(-t * 18) * 0.25 * 32767).astype(np.int16)
            if kanal == 2:
                yumusak = np.column_stack([yumusak, yumusak])
            self.ding = pygame.sndarray.make_sound(yumusak)
            return pygame.sndarray.make_sound(dalga)
        except Exception:  # noqa: BLE001  (ses kartı yoksa sessiz devam)
            return None

    # --- otomatik senaryo (sunum yedeği) ------------------------------------
    SENARYOLAR = [
        (0.0, "Senaryo 1/3: Sürücü dikkatsiz, yol güvenli  ->  sadece hafif BİLGİ"),
        (9.0, "Senaryo 2/3: Sürücü dikkatli, öndeki araç fren yapıyor  ->  UYARI"),
        (18.0, "Senaryo 3/3: Sürücü dikkatsiz + ani fren  ->  ERKEN ACİL alarm"),
    ]
    OTOMATIK_DONGU = 30.0

    def _otomatik_senaryo(self, t, tuslar):
        """30 sn'lik döngü, karar tablosunun durumlarını sırayla gösterir."""
        d = t % self.OTOMATIK_DONGU
        adim = 1.0 / FPS
        # Sahne başlarında simülasyonu sıfırla
        for bas, _ in self.SENARYOLAR:
            if bas <= d < bas + adim and t > adim:
                self.sim.sifirla()
                self.surucu.perclos_pencere.clear()
        # Senaryo 1
        if 3 <= d < 5.8:                  # 2.8 sn: 3 sn kuralının altında kalır
            tuslar["bakmiyor"] = True
        # Senaryo 2
        if 10 <= d < 10 + adim:
            self.sim.ani_fren(35, 2.5)
        if 12.0 <= d < 13.4:
            tuslar["fren"] = True
        # Senaryo 3
        if 19 <= d < 23:
            tuslar["bakmiyor"] = True
        if 20 <= d < 20 + adim:
            self.sim.ani_fren(35, 2.5)
        if 21.6 <= d < 23.0:
            tuslar["fren"] = True

    def _senaryo_yazisi(self):
        d = self.gecen % self.OTOMATIK_DONGU
        metin = [m for bas, m in self.SENARYOLAR if d >= bas][-1]
        return metin

    # --- ana döngü -----------------------------------------------------------
    def calistir(self, sure=None, ekran_goruntusu=None):
        while self.calisiyor:
            dt = min(0.1, self.saat.tick(FPS) / 1000.0)
            if sure is not None:            # test modu: sabit adım
                dt = 1.0 / FPS
            self.gecen += dt
            tuslar = self._olaylar()
            if self.args.otomatik:
                self._otomatik_senaryo(self.gecen, tuslar)

            # Çarpışmadan 3 sn sonra otomatik yeniden başla
            if self.sim.carpisma:
                self._carpisma_suresi += dt
                if self._carpisma_suresi > 3.0:
                    self._sifirla()
            else:
                self._carpisma_suresi = 0.0

            self.surucu.guncelle(dt, tuslar)
            self._model_besle()
            self.sim.guncelle(dt, tuslar)
            seviye = self.motor.karar(self.surucu.dikkat, self.sim, self.surucu)
            self._ses(seviye)
            self._kaydet(seviye)
            self._ciz(seviye)
            pygame.display.flip()

            if ekran_goruntusu:
                for an, yol in ekran_goruntusu:
                    if abs(self.gecen - an) < dt / 2 + 1e-9:
                        pygame.image.save(self.ekran, yol)
            if sure is not None and self.gecen >= sure:
                break
        self.kapat()

    @staticmethod
    def _harf(e, harf):
        """Klavye düzeninden (Türkçe Q/F, Mac/Windows) bağımsız harf kontrolü:
        tuş kodu, yazılan karakter veya fiziksel tuş konumu eşleşirse True."""
        if e.key == getattr(pygame, f"K_{harf}", None):
            return True
        if (getattr(e, "unicode", "") or "").lower() == harf:
            return True
        return getattr(e, "scancode", None) == getattr(pygame, f"KSCAN_{harf.upper()}", -1)

    def _model_besle(self):
        """Kalibrasyondan sonraki her kareyi canlı modele verir (eğitimdeki CSV ile aynı değerler)."""
        d = self.surucu
        if self.canli is None or (d.mod == "kamera" and not d.kalibre_bitti):
            return
        try:
            self.canli.ekle(d.yuz_var, d.ear, d.ear_esik / 0.72, d.mar, d.yaw, d.pitch, t=self.gecen)
        except Exception as e:  # noqa: BLE001  (model hatası demoyu durdurmasın)
            print("Model paneli kapatıldı:", e)
            self.canli = None
            self.canli_mesaj = "model hatası, panel kapatıldı"

    def _sifirla(self):
        self.sim.sifirla()
        self.motor = FuzyonMotoru()
        self.surucu.perclos_pencere.clear()

    def _olaylar(self):
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                self.calisiyor = False
            elif e.type == pygame.MOUSEBUTTONDOWN and self.sim.carpisma:
                self._sifirla()                     # çarpışma ekranında tıklayınca
            elif e.type == pygame.KEYDOWN:
                if e.key == pygame.K_ESCAPE or self._harf(e, "q"):
                    self.calisiyor = False
                elif self._harf(e, "r") or (self.sim.carpisma and e.key in (pygame.K_RETURN, pygame.K_SPACE)):
                    self._sifirla()
                elif e.key == pygame.K_LEFT or self._harf(e, "a"):
                    self.sim.serit_degistir(-1)
                elif e.key == pygame.K_RIGHT:
                    self.sim.serit_degistir(+1)
                elif self._harf(e, "b"):
                    self.sim.ani_fren()
                elif self._harf(e, "c"):
                    self.surucu.kalibrasyonu_sifirla()
                    if self.canli is not None:
                        self.canli.sifirla()
        k = pygame.key.get_pressed()
        return {
            "gaz": k[pygame.K_UP],
            "fren": k[pygame.K_DOWN] or k[pygame.K_SPACE],
            "bakmiyor": k[pygame.K_d],
            "goz_kapali": k[pygame.K_s],
        }

    def _ses(self, seviye):
        onceki, self._onceki_seviye = self._onceki_seviye, seviye
        if self.bip is None:
            return
        if seviye == 1 and onceki == 0 and self.ding is not None:
            self.ding.play()                       # BİLGİ: tek, yumuşak ton
        simdi = time.time()
        aralik = {3: 0.25, 2: 0.7}.get(seviye)
        if aralik and simdi - self.son_bip > aralik:
            self.bip.play()
            self.son_bip = simdi

    def _kaydet(self, seviye):
        if self.kayit is None or self.gecen - self._son_kayit < 0.1:
            return
        self._son_kayit = self.gecen
        s, d = self.sim, self.surucu
        ttc = s.ttc if math.isfinite(s.ttc) else -1
        self.kayit.writerow([f"{self.gecen:.2f}", f"{s.ego_v*3.6:.1f}", f"{(s.on_hiz or 0)*3.6:.1f}",
                             f"{min(s.mesafe, 999):.2f}", f"{ttc:.2f}", f"{d.ear:.3f}", f"{d.yaw:.1f}",
                             f"{d.dikkat:.2f}", f"{self.motor.ttc_esik:.2f}", seviye])

    # --- çizim ---------------------------------------------------------------
    def _yazi(self, metin, font, renk, x, y, merkez=False):
        yuzey = font.render(metin, True, renk)
        r = yuzey.get_rect()
        if merkez:
            r.center = (x, y)
        else:
            r.topleft = (x, y)
        self.ekran.blit(yuzey, r)
        return r

    def _arac(self, x_merkez, y_ust, renk, ego=False, fren=False):
        g, b = int(1.9 * PIKSEL_PER_METRE * 1.6), int(ARAC_BOY_M * PIKSEL_PER_METRE * 1.6)
        govde = pygame.Rect(0, 0, g, b)
        govde.midtop = (x_merkez, y_ust)
        pygame.draw.rect(self.ekran, renk, govde, border_radius=7)
        cam = govde.inflate(-8, -int(b * 0.55))
        cam.top = govde.top + (int(b * 0.22) if ego else int(b * 0.12))
        pygame.draw.rect(self.ekran, (30, 34, 44), cam, border_radius=4)
        if fren:                                 # fren lambaları
            for dx in (-g // 2 + 4, g // 2 - 10):
                pygame.draw.rect(self.ekran, KIRMIZI, (x_merkez + dx, govde.bottom - 5, 7, 5))

    def _ciz(self, seviye):
        self.ekran.fill(SIYAH)
        self._ciz_yol()
        self._ciz_panel(seviye)
        self._ciz_uyari(seviye)

    def _ciz_yol(self):
        s = self.sim
        alan = pygame.Rect(0, 0, YOL_GENISLIK, YUKSEKLIK)
        pygame.draw.rect(self.ekran, CIM, alan)
        serit_g = 110
        yol_sol = YOL_GENISLIK // 2 - serit_g * SERIT_SAYISI // 2
        pygame.draw.rect(self.ekran, ASFALT, (yol_sol, 0, serit_g * SERIT_SAYISI, YUKSEKLIK))
        pygame.draw.rect(self.ekran, BEYAZ, (yol_sol - 4, 0, 4, YUKSEKLIK))
        pygame.draw.rect(self.ekran, BEYAZ, (yol_sol + serit_g * SERIT_SAYISI, 0, 4, YUKSEKLIK))
        kayma = s.serit_kayma * PIKSEL_PER_METRE
        for i in range(1, SERIT_SAYISI):
            x = yol_sol + i * serit_g - 2
            y = -72 + kayma % 72
            while y < YUKSEKLIK:
                pygame.draw.rect(self.ekran, (200, 200, 200), (x, int(y), 4, 36))
                y += 72

        def serit_x(serit):
            return int(yol_sol + serit * serit_g + serit_g // 2)

        ego_y = YUKSEKLIK - 170
        olcek = PIKSEL_PER_METRE * 1.6

        # Diğer araçlar
        for serit, x, _, _, fren in s.diger:
            y = ego_y - x * olcek
            if -80 < y < YUKSEKLIK:
                self._arac(serit_x(serit), int(y), (150, 156, 168), fren=fren > 0)

        # Lider araç (orta şerit)
        lider_y = ego_y - s.lider_konum * olcek
        if lider_y > -80:
            self._arac(serit_x(EGO_SERIT), int(lider_y), (210, 210, 220), fren=s.on_fren > 0)

        # Ego şeridindeki öndeki araca mesafe çizgisi
        ex = serit_x(s.ego_yan)
        on = s.on_arac()
        if on is not None:
            on_y = ego_y - on[0] * olcek
            renk = SEVIYE_RENK[max(0, self.motor.seviye)]
            if on_y > -60:
                alt = int(on_y + ARAC_BOY_M * olcek)
                pygame.draw.line(self.ekran, renk, (ex + 42, alt), (ex + 42, ego_y), 2)
                self._yazi(f"{max(0, s.mesafe):.1f} m", self.f_orta, renk, ex - 34, (alt + ego_y) // 2 - 10)
            else:
                self._yazi(f"Öndeki araç: {s.mesafe:.0f} m ileride", self.f_kucuk, BEYAZ, ex - 70, 160)
        else:
            self._yazi("Şeritte önünüz boş", self.f_kucuk, BEYAZ, ex - 60, 160)

        self._arac(ex, ego_y, MAVI, ego=True)

        # Gösterge kutusu
        kutu = pygame.Rect(16, 16, 200, 132)
        pygame.draw.rect(self.ekran, (0, 0, 0), kutu, border_radius=10)
        self._yazi("YOL VERİSİ (simülasyon)", self.f_kucuk, GRI, 28, 26)
        self._yazi(f"Hızınız   : {s.ego_v*3.6:5.0f} km/s", self.f_kucuk, BEYAZ, 28, 50)
        onh = "-" if s.on_hiz is None else f"{s.on_hiz*3.6:5.0f} km/s"
        self._yazi(f"Öndeki    : {onh}", self.f_kucuk, BEYAZ, 28, 72)
        ttc = "yaklaşmıyor" if not math.isfinite(s.ttc) else f"{s.ttc:4.1f} sn"
        self._yazi(f"TTC        : {ttc}", self.f_kucuk, BEYAZ, 28, 94)
        thw = "-" if not math.isfinite(s.takip_suresi) else f"{s.takip_suresi:4.1f} sn"
        self._yazi(f"Takip süresi: {thw}", self.f_kucuk, BEYAZ, 28, 116)

        if self.args.otomatik:
            bant = pygame.Rect(232, 16, YOL_GENISLIK - 248, 34)
            pygame.draw.rect(self.ekran, (0, 0, 0), bant, border_radius=8)
            self._yazi(self._senaryo_yazisi(), self.f_kucuk, BEYAZ, bant.x + 12, bant.y + 10)

        if s.carpisma:
            kaplama = pygame.Surface((YOL_GENISLIK, YUKSEKLIK), pygame.SRCALPHA)
            kaplama.fill((200, 0, 0, 120))
            self.ekran.blit(kaplama, (0, 0))
            self._yazi("ÇARPIŞMA!", self.f_dev, BEYAZ, YOL_GENISLIK // 2, YUKSEKLIK // 2 - 20, True)
            self._yazi("3 sn içinde yeniden başlar (R / Enter / tıklama)", self.f_orta, BEYAZ, YOL_GENISLIK // 2, YUKSEKLIK // 2 + 30, True)

    def _ciz_panel(self, seviye):
        x0 = YOL_GENISLIK
        pygame.draw.rect(self.ekran, PANEL, (x0, 0, GENISLIK - x0, YUKSEKLIK))
        x = x0 + 24
        self._yazi("SÜRÜCÜ İZLEME", self.f_orta, BEYAZ, x, 18)
        mod = "kamera" if self.surucu.mod == "kamera" else "klavye (simüle)"
        self._yazi(f"Kaynak: {mod}", self.f_kucuk, GRI, x + 200, 22)

        # Kamera görüntüsü
        kamera_alan = pygame.Rect(x, 48, 512, 288)
        pygame.draw.rect(self.ekran, KOYU, kamera_alan, border_radius=8)
        d = self.surucu
        if d.son_kare is not None and cv2 is not None:
            kare = cv2.resize(d.son_kare, (512, 288))
            kare = cv2.cvtColor(kare, cv2.COLOR_BGR2RGB)
            yuzey = pygame.image.frombuffer(kare.tobytes(), (512, 288), "RGB")
            self.ekran.blit(yuzey, kamera_alan)
        else:
            self._sematik_yuz(kamera_alan)
        if d.durum_mesaji:
            self._yazi(d.durum_mesaji[:62], self.f_kucuk, SARI, x + 8, kamera_alan.bottom - 24)
        self._ciz_model_kutusu(kamera_alan)

        # Ölçümler
        y = 350
        satirlar = [
            ("EAR (göz açıklığı)", f"{d.ear:.2f}", f"eşik {d.ear_esik:.2f}"),
            ("Göz kapalı süresi", f"{d.goz_kapali_sure:.1f} sn", ""),
            ("Baş yönü (yaw)", f"{d.yaw:+.0f}°", "yola bakmıyor" if abs(d.yaw) > 25 else ""),
            ("Yola bakmama süresi", f"{d.bakmama_sure:.1f} sn", ""),
            ("PERCLOS (30 sn)", f"%{100*sum(d.perclos_pencere)/max(1,len(d.perclos_pencere)):.0f}", ""),
        ]
        for ad, deger, not_ in satirlar:
            self._yazi(ad, self.f_kucuk, GRI, x, y)
            self._yazi(deger, self.f_kucuk, BEYAZ, x + 200, y)
            if not_:
                self._yazi(not_, self.f_kucuk, SARI if "bakmıyor" in not_ else GRI, x + 300, y)
            y += 22

        # Dikkat çubuğu
        y += 6
        self._yazi("Dikkat skoru", self.f_orta, BEYAZ, x, y)
        cubuk = pygame.Rect(x + 150, y + 2, 280, 18)
        pygame.draw.rect(self.ekran, KOYU, cubuk, border_radius=9)
        dolu = cubuk.copy()
        dolu.width = int(cubuk.width * d.dikkat)
        renk = YESIL if d.dikkat >= 0.75 else (SARI if d.dikkat >= 0.5 else KIRMIZI)
        if dolu.width > 0:
            pygame.draw.rect(self.ekran, renk, dolu, border_radius=9)
        self._yazi(f"{d.dikkat:.2f}", self.f_orta, renk, cubuk.right + 10, y)

        # Füzyon
        y += 40
        pygame.draw.line(self.ekran, KOYU, (x, y), (GENISLIK - 24, y), 2)
        y += 10
        self._yazi("FÜZYON KARAR MOTORU", self.f_orta, BEYAZ, x, y)
        y += 30
        self._yazi(f"Uyarlanmış TTC eşiği: {self.motor.ttc_esik:.1f} sn  (dikkatli: 2.5, dikkatsiz: 4.0)",
                   self.f_kucuk, GRI, x, y)
        y += 26
        etiket = pygame.Rect(x, y, 140, 34)
        pygame.draw.rect(self.ekran, SEVIYE_RENK[seviye], etiket, border_radius=8)
        self._yazi(SEVIYE_ADLARI[seviye], self.f_orta, SIYAH, etiket.centerx, etiket.centery, True)
        self._yazi(self.motor.mesaj, self.f_kucuk, BEYAZ, x + 152, y + 9)

        # Karşılaştırma sayaçları
        y += 50
        c = self.motor.sayac
        self._yazi("Sesli alarm sayısı (bu oturum)", self.f_kucuk, GRI, x, y)
        y += 22
        self._yazi(f"Füzyon: {c['fuzyon']}", self.f_orta, YESIL, x, y)
        self._yazi(f"Sadece yol: {c['sadece_yol']}", self.f_orta, BEYAZ, x + 130, y)
        self._yazi(f"Sadece sürücü: {c['sadece_surucu']}", self.f_orta, BEYAZ, x + 300, y)

        self._yazi("Oklar: gaz/fren/şerit  B: fren  D: bakma  S: göz  C: kalibre  R: sıfırla",
                   self.f_kucuk, GRI, x, YUKSEKLIK - 26)

    def _ciz_model_kutusu(self, alan):
        """Kamera görüntüsünün sağ üstünde eğitilmiş modelin canlı tahmini."""
        if self.args.otomatik or self.args.modelsiz:
            return
        kutu = pygame.Rect(alan.right - 206, alan.y + 8, 198, 96)
        zemin = pygame.Surface(kutu.size, pygame.SRCALPHA)
        zemin.fill((12, 14, 18, 200))
        self.ekran.blit(zemin, kutu)
        pygame.draw.rect(self.ekran, MAVI, kutu, 1, border_radius=6)
        self._yazi("MODEL (Random Forest, 5 sn)", self.f_kucuk, BEYAZ, kutu.x + 8, kutu.y + 6)
        m = self.canli
        if m is None:
            self._yazi(self.canli_mesaj or "model kapalı", self.f_kucuk, GRI, kutu.x + 8, kutu.y + 34)
            return
        if m.olasilik is None:
            if self.surucu.mod == "kamera" and not self.surucu.kalibre_bitti:
                metin = "kalibrasyon bekleniyor"
            else:
                metin = f"5 sn izleniyor... %{100 * m.hazirlik:.0f}"
            self._yazi(metin, self.f_kucuk, GRI, kutu.x + 8, kutu.y + 34)
            return
        adlar = {"dikkatli": "Dikkatli", "daginik": "Dağınık", "uykulu": "Uykulu"}
        renkler = {"dikkatli": YESIL, "daginik": TURUNCU, "uykulu": KIRMIZI}
        y = kutu.y + 28
        for s in ("dikkatli", "daginik", "uykulu"):
            p = m.olasilik.get(s, 0.0)
            secili = s == m.tahmin
            self._yazi(adlar[s], self.f_kucuk, BEYAZ if secili else GRI, kutu.x + 8, y)
            cubuk = pygame.Rect(kutu.x + 78, y + 3, 76, 12)
            pygame.draw.rect(self.ekran, KOYU, cubuk, border_radius=6)
            if p > 0.01:
                dolu = cubuk.copy()
                dolu.width = max(4, int(cubuk.width * p))
                pygame.draw.rect(self.ekran, renkler[s] if secili else GRI, dolu, border_radius=6)
            self._yazi(f"%{100 * p:.0f}", self.f_kucuk, BEYAZ if secili else GRI, kutu.x + 160, y)
            y += 21

    def _sematik_yuz(self, alan):
        """Kamera yokken sürücü durumunu temsil eden basit yüz çizimi."""
        d = self.surucu
        cx, cy = alan.centerx + int(d.yaw * 1.6), alan.centery
        pygame.draw.circle(self.ekran, (70, 76, 88), (cx, cy), 80)
        goz_kapali = d.ear < d.ear_esik
        for dx in (-30, 30):
            if goz_kapali:
                pygame.draw.line(self.ekran, BEYAZ, (cx + dx - 12, cy - 15), (cx + dx + 12, cy - 15), 3)
            else:
                pygame.draw.ellipse(self.ekran, BEYAZ, (cx + dx - 12, cy - 23, 24, 16))
        pygame.draw.arc(self.ekran, BEYAZ, (cx - 25, cy + 10, 50, 30), math.pi * 1.1, math.pi * 1.9, 3)
        self._yazi("(kamera kapalı - simüle sürücü)", self.f_kucuk, GRI, alan.x + 10, alan.y + 8)

    def _ciz_uyari(self, seviye):
        if seviye == 0:
            return
        renk = SEVIYE_RENK[seviye]
        if seviye == 3:
            # Yanıp sönen kırmızı çerçeve
            if int(time.time() * 6) % 2 == 0 or self.args.otomatik:
                pygame.draw.rect(self.ekran, renk, (0, 0, YOL_GENISLIK, YUKSEKLIK), 12)
        bant = pygame.Rect(YOL_GENISLIK // 2 - 300, YUKSEKLIK - 76, 600, 56)
        pygame.draw.rect(self.ekran, renk, bant, border_radius=12)
        self._yazi(self.motor.mesaj, self.f_buyuk, SIYAH, bant.centerx, bant.centery, True)

    def kapat(self):
        self.surucu.kapat()
        if self.kayit_dosya:
            self.kayit_dosya.close()
        c = self.motor.sayac
        print(f"Oturum özeti -> sesli alarm sayısı: füzyon={c['fuzyon']}, "
              f"sadece yol={c['sadece_yol']}, sadece sürücü={c['sadece_surucu']}")
        pygame.quit()


def main():
    p = argparse.ArgumentParser(description="Sürüş Güvenliği ve Kaza Erken Uyarı Motoru - demo")
    p.add_argument("--kamera", type=int, default=0, help="kamera indeksi (varsayılan 0)")
    p.add_argument("--kamerasiz", action="store_true", help="kamerasız çalış (klavye ile sürücü)")
    p.add_argument("--otomatik", action="store_true", help="hazır senaryoyu oynat (sunum yedeği)")
    p.add_argument("--kayitsiz", action="store_true", help="CSV kaydı tutma")
    p.add_argument("--modelsiz", action="store_true",
                   help="eğitilmiş model panelini kapat (yalnızca kural tabanlı dikkat skoru)")
    p.add_argument("--test-sure", type=float, default=None, help=argparse.SUPPRESS)
    p.add_argument("--test-goruntu", nargs="*", default=None, help=argparse.SUPPRESS)
    args = p.parse_args()

    goruntuler = None
    if args.test_goruntu:
        goruntuler = [(float(g.split(":")[0]), g.split(":")[1]) for g in args.test_goruntu]
    Uygulama(args).calistir(sure=args.test_sure, ekran_goruntusu=goruntuler)


if __name__ == "__main__":
    main()

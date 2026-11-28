# -*- coding: utf-8 -*-
"""
Hazır veri setlerinin videolarını projenin CSV formatına çevirir
================================================================
Videolar MediaPipe'tan geçirilir, her kare için veri_topla.py ile AYNI ölçümler
(EAR, MAR, yaw, pitch) hesaplanır ve veri/ klasörüne yazılır. Böylece
model_egit.py ve model_karsilastir.py hiç değişmeden bu verilerle çalışır.

Desteklenen veri setleri ve etiket eşlemesi:

  UTA-RLDD (Ghoddoosian ve ark., 2019)
      <klasör>/<kişi_no>/0.mp4   -> dikkatli   (alert)
      <klasör>/<kişi_no>/10.mp4  -> uykulu     (drowsy)
      <klasör>/<kişi_no>/5.mp4   -> ATLANIR    (low vigilant, üç sınıfa oturmuyor)
      (uzantı .mp4 / .mov / .m4v / .avi olabilir)

  DMD (Ortega ve ark., 2020), "distraction" oturumları
      Yüz kamerası videoları (*face*.mp4 / .avi) ve yanındaki OpenLABEL .json etiket dosyası.
      safe_drive                                  -> dikkatli
      texting / phonecall / radio / drinking /
      reach / hair_and_makeup / talking_to_passenger -> daginik

Kalibrasyon: her kişinin "dikkatli" görüntülerinden açık göz EAR'ı (ear_ref) ve düz bakış
yaw/pitch değerleri (medyan) hesaplanır; demodaki 2 sn'lik kalibrasyonun karşılığıdır.

Kullanım:
    python videodan_veri.py --kaynak rldd --klasor D:/RLDD/Fold1_part1
    python videodan_veri.py --kaynak dmd  --klasor D:/DMD/dmd/gA
    python videodan_veri.py --kaynak ddd  --klasor /content/ddd
Hız ayarı (varsayılan: her videodan en fazla 3 dk, saniyede 15 kare):
    python videodan_veri.py --kaynak rldd --klasor ... --dakika 5 --fps 10
"""
import argparse
import csv
import glob
import json
import os
import re
import sys
import time

import numpy as np

try:
    import cv2
    import mediapipe as mp
except ImportError:
    print("Gerekli:  python -m pip install opencv-python mediapipe")
    sys.exit(1)

from surus_guvenligi_demo import (AGIZ, MODEL_DOSYA, MODEL_URL, SAG_GOZ, SOL_GOZ,
                                  agiz_acikligi_orani, bas_yonu, goz_acikligi_orani)

VIDEO_UZANTI = (".mp4", ".mov", ".m4v", ".avi", ".mkv")
RLDD_ETIKET = {"0": "dikkatli", "10": "uykulu"}
DMD_DAGINIK = ("texting", "phonecall", "phone_call", "radio", "drinking", "reach",
               "hair_and_makeup", "talking_to_passenger")


# ---------------------------------------------------------------------------
# Yüz ölçümü
# ---------------------------------------------------------------------------
class YuzOlcer:
    def __init__(self):
        self.eski = None
        self.yeni = None
        self._son_ts = -1
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh"):
            self.eski = mp.solutions.face_mesh.FaceMesh(
                max_num_faces=1, refine_landmarks=False,
                min_detection_confidence=0.5, min_tracking_confidence=0.5)
            return
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
        if not os.path.exists(MODEL_DOSYA):
            import urllib.request
            print("Yüz modeli indiriliyor:", MODEL_URL)
            urllib.request.urlretrieve(MODEL_URL, MODEL_DOSYA)
        self._vision, self._mp_python = vision, mp_python
        self._yeni_olustur()

    def _yeni_olustur(self):
        if self.yeni is not None:
            self.yeni.close()
        secenek = self._vision.FaceLandmarkerOptions(
            base_options=self._mp_python.BaseOptions(model_asset_path=MODEL_DOSYA),
            running_mode=self._vision.RunningMode.VIDEO, num_faces=1,
            min_face_detection_confidence=0.5, min_tracking_confidence=0.5)
        self.yeni = self._vision.FaceLandmarker.create_from_options(secenek)
        self._son_ts = -1

    def yeni_video(self):
        """Her video (veya atlamalı bölüm) başında izleme durumunu sıfırlar."""
        if self.yeni is not None:
            self._yeni_olustur()

    def olc(self, kare_bgr, zaman_s):
        """(yuz_var, ear, mar, yaw, pitch) döndürür; yaw/pitch kalibre edilmemiş ham değerdir."""
        kare = cv2.flip(kare_bgr, 1)                 # demo ile aynı: ayna görüntüsü
        rgb = cv2.cvtColor(kare, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        noktalar = None
        if self.eski is not None:
            s = self.eski.process(rgb)
            if s.multi_face_landmarks:
                noktalar = [(p.x * w, p.y * h) for p in s.multi_face_landmarks[0].landmark]
        else:
            ts = max(self._son_ts + 1, int(zaman_s * 1000))
            self._son_ts = ts
            s = self.yeni.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
            if s.face_landmarks:
                noktalar = [(p.x * w, p.y * h) for p in s.face_landmarks[0]]
        if noktalar is None:
            return 0, 0.0, 0.0, 0.0, 0.0
        ear = (goz_acikligi_orani([noktalar[i] for i in SOL_GOZ]) +
               goz_acikligi_orani([noktalar[i] for i in SAG_GOZ])) / 2.0
        mar = agiz_acikligi_orani([noktalar[i] for i in AGIZ])
        yaw, pitch = bas_yonu(noktalar)
        return 1, ear, mar, yaw, pitch


def video_oku(olcer, yol, bas_kare=0, bit_kare=None, hedef_fps=15.0, en_fazla_sn=None):
    """Videonun [bas_kare, bit_kare] aralığını hedef_fps'e seyrelterek ölçer.
    Dönüş: [(zaman_s, yuz_var, ear, mar, yaw, pitch), ...] (zaman, video başından itibaren)."""
    cap = cv2.VideoCapture(yol)
    if not cap.isOpened():
        print("   ! açılamadı:", yol)
        return []
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if fps <= 1 or fps > 240:
        fps = 30.0
    adim = max(1, round(fps / hedef_fps))
    toplam = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if bit_kare is None:
        bit_kare = toplam - 1 if toplam > 0 else 10 ** 9
    if en_fazla_sn is not None:
        bit_kare = min(bit_kare, bas_kare + int(en_fazla_sn * fps))
    if bas_kare > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, bas_kare)
    olcer.yeni_video()
    sonuc, k = [], bas_kare
    while k <= bit_kare:
        ok = cap.grab()
        if not ok:
            break
        if (k - bas_kare) % adim == 0:
            ok, kare = cap.retrieve()
            if not ok:
                break
            t = k / fps
            sonuc.append((t,) + olcer.olc(kare, t))
        k += 1
    cap.release()
    return sonuc


# ---------------------------------------------------------------------------
# Kalibrasyon ve yazma
# ---------------------------------------------------------------------------
def kalibrasyon(dikkatli_olcumler):
    gor = [o for o in dikkatli_olcumler if o[1] == 1]
    if len(gor) < 10:
        return None
    ear = np.array([o[2] for o in gor])
    ear_ref = float(np.median(ear[ear >= np.median(ear)]))     # açık göz: üst yarının medyanı
    return ear_ref, float(np.median([o[4] for o in gor])), float(np.median([o[5] for o in gor]))


def yaz(yol, kaynak, kisi, etiket, olcumler, kal):
    ear_ref, yaw0, pitch0 = kal
    with open(yol, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["kisi", "etiket", "zaman_s", "yuz_var", "ear", "ear_ref", "mar", "yaw", "pitch", "kaynak"])
        for t, yuz, ear, mar, yaw, pitch in olcumler:
            w.writerow([kisi, etiket, f"{t:.3f}", yuz, f"{ear:.4f}", f"{ear_ref:.4f}", f"{mar:.4f}",
                        f"{(yaw - yaw0) if yuz else 0.0:.2f}", f"{(pitch - pitch0) if yuz else 0.0:.2f}", kaynak])
    yuz_orani = np.mean([o[1] for o in olcumler]) if olcumler else 0
    print(f"   -> {os.path.basename(yol)}: {len(olcumler)} kare, yüz bulunma %{100 * yuz_orani:.0f}")


def guvenli(ad):
    return re.sub(r"[^A-Za-z0-9]+", "", ad) or "x"


# ---------------------------------------------------------------------------
# UTA-RLDD
# ---------------------------------------------------------------------------
def rldd(args, olcer):
    kisiler = {}
    for yol in glob.glob(os.path.join(args.klasor, "**", "*"), recursive=True):
        ad, uz = os.path.splitext(os.path.basename(yol))
        if uz.lower() in VIDEO_UZANTI and ad in RLDD_ETIKET:
            kisiler.setdefault(os.path.basename(os.path.dirname(yol)), {})[RLDD_ETIKET[ad]] = yol
    if not kisiler:
        print("Video bulunamadı. Beklenen yapı: <klasör>/<kişi_no>/0.mp4 ve 10.mp4")
        return
    print(f"RLDD: {len(kisiler)} kişi bulundu")
    for no, videolar in sorted(kisiler.items()):
        kisi = f"rldd_{guvenli(no)}"
        if "dikkatli" not in videolar:
            print(f"  {kisi}: 0 (alert) videosu yok, kalibrasyon yapılamaz -> atlandı")
            continue
        print(f"  {kisi}")
        olcum = {e: video_oku(olcer, y, hedef_fps=args.fps, en_fazla_sn=args.dakika * 60)
                 for e, y in videolar.items()}
        kal = kalibrasyon(olcum["dikkatli"])
        if kal is None:
            print("   ! dikkatli videoda yüz bulunamadı -> atlandı")
            continue
        for etiket, o in olcum.items():
            yaz(os.path.join(args.cikti, f"{kisi}_{etiket}.csv"), "rldd", kisi, etiket, o, kal)


# ---------------------------------------------------------------------------
# DMD
# ---------------------------------------------------------------------------
def dmd_eylemler(json_yol):
    """OpenLABEL dosyasından [(eylem_adı, bas_kare, bit_kare), ...] çıkarır."""
    veri = json.load(open(json_yol, encoding="utf-8"))
    sonuc = []

    def gez(d):
        if isinstance(d, dict):
            if "actions" in d and isinstance(d["actions"], dict):
                for a in d["actions"].values():
                    if isinstance(a, dict):
                        ad = str(a.get("type") or a.get("name") or "")
                        for fi in a.get("frame_intervals", []):
                            sonuc.append((ad, int(fi["frame_start"]), int(fi["frame_end"])))
            for v in d.values():
                gez(v)
        elif isinstance(d, list):
            for v in d:
                gez(v)
    gez(veri)
    return sonuc


def dmd_etiket(ad):
    ad = ad.lower()
    if "safe_drive" in ad:
        return "dikkatli"
    if ad.startswith("driver_actions") or "/" not in ad:
        if any(k in ad for k in DMD_DAGINIK):
            return "daginik"
    return None


def dmd(args, olcer):
    videolar = [y for y in glob.glob(os.path.join(args.klasor, "**", "*"), recursive=True)
                if os.path.splitext(y)[1].lower() in VIDEO_UZANTI and "face" in os.path.basename(y).lower()]
    if not videolar:
        print("Yüz kamerası videosu (*face*.mp4) bulunamadı.")
        return
    kisi_bolumleri = {}
    for v in sorted(videolar):
        klasor = os.path.dirname(v)
        jsonlar = [j for j in glob.glob(os.path.join(klasor, "*.json"))]
        # aynı oturum adını taşıyan etiket dosyasını seç
        kok = os.path.basename(v).split("_rgb")[0].split("_face")[0]
        uygun = [j for j in jsonlar if os.path.basename(j).startswith(kok)] or jsonlar
        if not uygun:
            print("  ! etiket dosyası yok:", os.path.basename(v))
            continue
        eylemler = []
        for j in uygun:
            try:
                eylemler += dmd_eylemler(j)
            except (ValueError, KeyError) as e:
                print("  ! okunamadı:", os.path.basename(j), e)
        # kişi kimliği: dosya adındaki grup + kişi no (örn. gA_1_s1_... -> gA1)
        m = re.match(r"(g[A-Za-z])_(\d+)", os.path.basename(v))
        kisi = f"dmd_{m.group(1)}{m.group(2)}" if m else f"dmd_{guvenli(kok)[:12]}"
        for ad, bas, bit in eylemler:
            etiket = dmd_etiket(ad)
            if etiket and (bit - bas) >= 60:            # en az ~2 sn
                kisi_bolumleri.setdefault(kisi, []).append((etiket, v, bas, bit))
    if not kisi_bolumleri:
        print("Eşlenebilen etiket bulunamadı. Etiket adlarını görmek için: --etiketleri-listele")
        return
    print(f"DMD: {len(kisi_bolumleri)} kişi bulundu")
    sinir = args.dakika * 60
    for kisi, bolumler in sorted(kisi_bolumleri.items()):
        print(f"  {kisi}: {len(bolumler)} etiketli bölüm")
        olcum = {"dikkatli": [], "daginik": []}
        sure = {"dikkatli": 0.0, "daginik": 0.0}
        video_no = {v: i for i, v in enumerate(sorted({b[1] for b in bolumler}))}
        for etiket, v, bas, bit in bolumler:
            if sure[etiket] >= sinir:
                continue
            o = video_oku(olcer, v, bas, bit, hedef_fps=args.fps, en_fazla_sn=sinir - sure[etiket])
            # farklı videolar zamanda çakışmasın diye her videoya 100000 sn kaydırma
            o = [(r[0] + 100000.0 * video_no[v],) + tuple(r[1:]) for r in o]
            if o:
                sure[etiket] += o[-1][0] - o[0][0]
                olcum[etiket] += o                     # bölümler arası boşluk >1 sn: ayrı blok sayılır
        kal = kalibrasyon(olcum["dikkatli"])
        if kal is None:
            print("   ! safe_drive bölümü yok veya yüz bulunamadı -> atlandı")
            continue
        for etiket, o in olcum.items():
            if o:
                o.sort(key=lambda r: r[0])
                yaz(os.path.join(args.cikti, f"{kisi}_{etiket}.csv"), "dmd", kisi, etiket, o, kal)


# ---------------------------------------------------------------------------
# DDD (Kaggle: Driver Drowsiness Dataset, RLDD videolarından kesilmiş yüz kareleri)
# ---------------------------------------------------------------------------
def ddd(args, olcer):
    """<klasör>/**/Drowsy/A0001.png ve <klasör>/**/Non Drowsy/a0001.png gibi sıralı kareler.
    Harf(ler) = kişi, sayı = kare sırası. Kareler --kare-fps hızında bir video gibi işlenir."""
    gruplar = {}
    for yol in glob.glob(os.path.join(args.klasor, "**", "*"), recursive=True):
        if os.path.splitext(yol)[1].lower() not in (".png", ".jpg", ".jpeg"):
            continue
        sinif_klasoru = os.path.basename(os.path.dirname(yol)).lower().replace("_", " ")
        if sinif_klasoru.startswith("non") or "not" in sinif_klasoru or "alert" in sinif_klasoru:
            etiket = "dikkatli"
        elif "drows" in sinif_klasoru:
            etiket = "uykulu"
        else:
            continue
        m = re.match(r"([A-Za-z]+)[ _-]?(\d+)", os.path.basename(yol))
        if not m:
            continue
        kisi = f"ddd_{m.group(1).lower()}"
        gruplar.setdefault(kisi, {}).setdefault(etiket, []).append((int(m.group(2)), yol))
    if not gruplar:
        print("Kare bulunamadı. Beklenen: .../Drowsy/A0001.png ve .../Non Drowsy/a0001.png")
        return
    print(f"DDD: {len(gruplar)} kişi bulundu (kare hızı varsayımı: {args.kare_fps} fps)")
    sinir = int(args.dakika * 60 * args.kare_fps)
    olcumler = {}
    for kisi, siniflar in sorted(gruplar.items()):
        olcumler[kisi] = {}
        for etiket, kareler in siniflar.items():
            kareler.sort()
            kareler = kareler[:sinir]
            olcer.yeni_video()
            o = []
            for no, yol in kareler:
                img = cv2.imread(yol)
                if img is None:
                    continue
                # sıkı kırpılmış yüzlerde algılama için kenar boşluğu ekle
                p = img.shape[0] // 2
                img = cv2.copyMakeBorder(img, p, p, p, p, cv2.BORDER_CONSTANT, value=(0, 0, 0))
                t = no / args.kare_fps
                o.append((t,) + olcer.olc(img, t))
            olcumler[kisi][etiket] = o
    # Kalibrasyon: kişinin dikkatli kareleri; yoksa tüm kişilerin ortalaması
    kal = {k: kalibrasyon(v["dikkatli"]) for k, v in olcumler.items() if "dikkatli" in v}
    kal = {k: v for k, v in kal.items() if v}
    if not kal:
        print("! Hiçbir kişide yüz bulunamadı.")
        return
    ortalama = tuple(float(np.mean([v[i] for v in kal.values()])) for i in range(3))
    for kisi, siniflar in sorted(olcumler.items()):
        print(f"  {kisi}" + ("" if kisi in kal else "  (kendi dikkatli karesi yok: ortalama kalibrasyon)"))
        for etiket, o in siniflar.items():
            if o:
                yaz(os.path.join(args.cikti, f"{kisi}_{etiket}.csv"), "ddd", kisi, etiket, o,
                    kal.get(kisi, ortalama))


def main():
    p = argparse.ArgumentParser(description="Hazır veri seti videolarını CSV'ye çevir")
    p.add_argument("--kaynak", choices=["rldd", "dmd", "ddd"], required=True)
    p.add_argument("--klasor", required=True, help="veri setinin indirildiği klasör")
    p.add_argument("--cikti", default="veri")
    p.add_argument("--dakika", type=float, default=3.0, help="her video/sınıf için en fazla dakika")
    p.add_argument("--fps", type=float, default=15.0, help="saniyede işlenecek kare")
    p.add_argument("--kare-fps", type=float, default=10.0,
                   help="DDD: kareler arası süre varsayımı (saniyedeki kare)")
    p.add_argument("--etiketleri-listele", action="store_true", help="DMD etiket adlarını yazdır ve çık")
    args = p.parse_args()
    os.makedirs(args.cikti, exist_ok=True)

    if args.etiketleri_listele:
        adlar = {}
        for j in glob.glob(os.path.join(args.klasor, "**", "*.json"), recursive=True):
            for ad, _, _ in dmd_eylemler(j):
                adlar[ad] = adlar.get(ad, 0) + 1
        for ad, n in sorted(adlar.items()):
            print(f"{n:6d}  {ad}  ->  {dmd_etiket(ad) or '-'}")
        return

    t0 = time.time()
    olcer = YuzOlcer()
    {"rldd": rldd, "dmd": dmd, "ddd": ddd}[args.kaynak](args, olcer)
    print(f"\nBitti ({(time.time() - t0) / 60:.1f} dk). Sonra:  python model_egit.py  ve  python model_karsilastir.py")


if __name__ == "__main__":
    main()

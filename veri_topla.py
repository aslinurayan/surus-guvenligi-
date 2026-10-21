# -*- coding: utf-8 -*-
"""
Etiketli veri toplama aracı
===========================
Kamera karşısında üç durumu sırayla canlandırırsınız; program her karede yüz
ölçümlerini (EAR, MAR, baş yönü) etiketiyle birlikte CSV'ye yazar.
Video kaydetmez (istenirse --video ile ayrıca kaydeder).

Kullanım:
    python veri_topla.py --kisi asli
    python veri_topla.py --kisi mehmet --sure 120 --tekrar 2
    python veri_topla.py --kisi ayse --kamera 1 --video

Tuşlar:  BOŞLUK kalibrasyonu başlat, sonra duraklat/devam   N sonraki aşama
        ESC bitir (o ana kadarki kayıt saklanır)

Çıktı:  veri/<kisi>_<tarih>.csv
"""
import argparse
import csv
import os
import sys
import time
from datetime import datetime

import pygame

from ozellikler import SINIF_ADLARI
from surus_guvenligi_demo import SurucuIzleyici, cv2

GEN, YUK = 960, 720
KAMERA_W, KAMERA_H = 800, 450

TALIMAT = {
    "dikkatli": [
        "Normal bir sürücü gibi ekrana (yola) bakın.",
        "Doğal göz kırpın, başınızı çok oynatmayın.",
    ],
    "daginik": [
        "Sürenin çoğunda ekrandan uzağa bakın:",
        "telefona, yana, aşağıya, cama... Ara ara kısa süre ekrana dönün.",
    ],
    "uykulu": [
        "Uykulu taklidi yapın: gözleri yavaş kırpın, 1-3 sn kapalı tutun,",
        "esneyin, başınızı hafifçe öne düşürün.",
    ],
}
RENK = {"dikkatli": (64, 192, 112), "daginik": (240, 196, 64), "uykulu": (230, 60, 60)}
BEYAZ, GRI, KOYU, ARKA = (235, 238, 242), (130, 136, 146), (28, 31, 38), (16, 18, 24)


def main():
    p = argparse.ArgumentParser(description="Etiketli sürücü verisi toplama")
    p.add_argument("--kisi", required=True, help="kişi adı (dosya adı ve değerlendirme için)")
    p.add_argument("--sure", type=int, default=180, help="her durumun kayıt süresi, sn (varsayılan 180)")
    p.add_argument("--tekrar", type=int, default=1, help="üç durumun kaç tur tekrarlanacağı")
    p.add_argument("--kamera", type=int, default=0)
    p.add_argument("--video", action="store_true", help="ayrıca mp4 video kaydet")
    args = p.parse_args()

    kisi = "".join(c for c in args.kisi.lower() if c.isalnum() or c in "-_") or "kisi"
    os.makedirs("veri", exist_ok=True)
    zaman_eki = f"{datetime.now():%Y%m%d_%H%M%S}"
    csv_yol = os.path.join("veri", f"{kisi}_{zaman_eki}.csv")

    pygame.init()
    pygame.display.set_caption("Veri toplama - Sürüş Güvenliği")
    ekran = pygame.display.set_mode((GEN, YUK))
    saat = pygame.time.Clock()
    f_k, f_o, f_b = pygame.font.Font(None, 26), pygame.font.Font(None, 34), pygame.font.Font(None, 56)

    surucu = SurucuIzleyici(args.kamera)
    if surucu.mod != "kamera":
        print("HATA:", surucu.durum_mesaji)
        print("Kamera izni ve --kamera numarasını kontrol edin.")
        pygame.quit()
        sys.exit(1)

    # Aşama listesi: (tür, etiket, süre)
    asamalar = [("kalibrasyon", None, 4)]
    for _ in range(args.tekrar):
        for etiket in ("dikkatli", "daginik", "uykulu"):
            asamalar += [("hazirlik", etiket, 6), ("kayit", etiket, args.sure)]
    asamalar.append(("bitti", None, 0))

    dosya = open(csv_yol, "w", newline="", encoding="utf-8")
    yazici = csv.writer(dosya)
    yazici.writerow(["kisi", "etiket", "zaman_s", "yuz_var", "ear", "ear_ref", "mar", "yaw", "pitch"])
    video = None
    satir_say = {"dikkatli": 0, "daginik": 0, "uykulu": 0}

    i, kalan, duraklat, t0 = 0, asamalar[0][2], False, time.time()
    kalibre_basladi = False     # kalibrasyon kullanıcı BOŞLUK'a basınca başlar
    calisiyor = True
    while calisiyor:
        dt = min(0.1, saat.tick(30) / 1000.0)
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                calisiyor = False
            elif e.type == pygame.KEYDOWN and e.key == pygame.K_SPACE:
                if asamalar[i][0] == "kalibrasyon":
                    surucu.kalibrasyonu_sifirla()
                    kalibre_basladi = True
                else:
                    duraklat = not duraklat
            elif e.type == pygame.KEYDOWN and (e.key == pygame.K_n or getattr(e, "unicode", "") in ("n", "N")):
                kalan = 0

        surucu.guncelle(dt, {})
        tur, etiket, _ = asamalar[i]

        if tur == "kalibrasyon":
            if kalibre_basladi and surucu.kalibre_bitti:
                kalan -= dt
        elif not duraklat and tur != "bitti":
            kalan -= dt

        if tur == "kayit" and not duraklat:
            ear_ref = surucu.ear_esik / 0.72
            yazici.writerow([kisi, etiket, f"{time.time() - t0:.3f}", int(surucu.yuz_var),
                             f"{surucu.ear:.4f}", f"{ear_ref:.4f}", f"{surucu.mar:.4f}",
                             f"{surucu.yaw:.2f}", f"{surucu.pitch:.2f}"])
            satir_say[etiket] += 1
            if args.video and surucu.son_kare is not None:
                if video is None:
                    h, w = surucu.son_kare.shape[:2]
                    video = cv2.VideoWriter(csv_yol.replace(".csv", ".mp4"),
                                            cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
                video.write(surucu.son_kare)

        if kalan <= 0 and tur != "bitti":
            i += 1
            kalan = asamalar[i][2]
            if tur == "kayit":
                dosya.flush()

        # --- çizim ---
        ekran.fill(ARKA)
        alan = pygame.Rect((GEN - KAMERA_W) // 2, 16, KAMERA_W, KAMERA_H)
        if surucu.son_kare is not None:
            kare = cv2.cvtColor(cv2.resize(surucu.son_kare, (KAMERA_W, KAMERA_H)), cv2.COLOR_BGR2RGB)
            ekran.blit(pygame.image.frombuffer(kare.tobytes(), (KAMERA_W, KAMERA_H), "RGB"), alan)
        if not surucu.yuz_var:
            ekran.blit(f_o.render("Yüz görünmüyor", True, (240, 140, 50)), (alan.x + 12, alan.y + 12))
        elif kalibre_basladi and surucu.kalibre_bitti:
            # Canlı ölçüm: "dikkatli" kaydında BAKMIYOR yazıyorsa kalibrasyon kaymış demektir
            bakmiyor = abs(surucu.yaw) > 25 or abs(surucu.pitch) > 20
            olcum = (f"EAR {surucu.ear:.2f}   yaw {surucu.yaw:+.0f}°   pitch {surucu.pitch:+.0f}°   "
                     + ("YOLA BAKMIYOR" if bakmiyor else "yola bakıyor"))
            ekran.blit(f_k.render(olcum, True, (240, 140, 50) if bakmiyor else BEYAZ),
                       (alan.x + 12, alan.bottom - 28))

        tur, etiket, toplam = asamalar[i]
        y = alan.bottom + 18
        if tur == "kalibrasyon" and not kalibre_basladi:
            baslik, renk = "Kalibrasyon: hazır olunca BOŞLUK", BEYAZ
            satirlar = ["Ekrana (yola) bakar gibi düz bakın, gözler açık.",
                        "BOŞLUK'a bastıktan sonra 3-4 sn böyle kalın."]
        elif tur == "kalibrasyon":
            baslik, renk = "Kalibrasyon: düz bakın, gözler açık", BEYAZ
            satirlar = ["Birkaç saniye içinde kayıt başlayacak."]
        elif tur == "hazirlik":
            baslik, renk = f"Hazırlanın: {SINIF_ADLARI[etiket]}  ({kalan:0.0f})", RENK[etiket]
            satirlar = TALIMAT[etiket]
        elif tur == "kayit":
            baslik, renk = f"KAYIT: {SINIF_ADLARI[etiket]}", RENK[etiket]
            satirlar = TALIMAT[etiket]
        else:
            baslik, renk = "Bitti! Teşekkürler.", BEYAZ
            satirlar = [f"Kaydedildi: {csv_yol}", "Pencereyi kapatmak için ESC."]
        if duraklat and tur != "bitti":
            baslik += "   [DURAKLATILDI]"
        ekran.blit(f_b.render(baslik, True, renk), (40, y))
        for j, s in enumerate(satirlar):
            ekran.blit(f_o.render(s, True, BEYAZ), (40, y + 56 + j * 32))

        if tur in ("kayit", "hazirlik") and toplam > 0:
            cubuk = pygame.Rect(40, YUK - 76, GEN - 80, 14)
            pygame.draw.rect(ekran, KOYU, cubuk, border_radius=7)
            dolu = cubuk.copy()
            dolu.width = int(cubuk.width * max(0.0, 1 - kalan / toplam))
            pygame.draw.rect(ekran, renk, dolu, border_radius=7)
            asama_no = sum(1 for a in asamalar[:i + 1] if a[0] == "kayit")
            toplam_kayit = sum(1 for a in asamalar if a[0] == "kayit")
            ekran.blit(f_k.render(f"Kayıt {asama_no}/{toplam_kayit}   kalan {kalan:0.0f} sn", True, GRI),
                       (40, YUK - 104))
        yardim = "BOŞLUK: kalibrasyonu başlat" if tur == "kalibrasyon" else "BOŞLUK: duraklat"
        ekran.blit(f_k.render(f"{yardim}   N: sonraki aşama   ESC: bitir", True, GRI), (40, YUK - 40))
        pygame.display.flip()

    dosya.close()
    if video is not None:
        video.release()
    surucu.kapat()
    pygame.quit()
    print(f"Kaydedildi: {csv_yol}")
    print("Kare sayıları:", ", ".join(f"{SINIF_ADLARI[k]}={v}" for k, v in satir_say.items()))


if __name__ == "__main__":
    main()

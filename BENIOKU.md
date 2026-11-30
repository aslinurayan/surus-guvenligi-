# Sürüş Güvenliği ve Kaza Erken Uyarı Motoru: Demo

Bilgisayar kamerası sürücüyü izler. Pygame yol simülasyonu öndeki aracın mesafesini ve TTC değerini üretir. Füzyon motoru ikisini birleştirir ve alarmı **yalnızca gerçek risk olduğunda** verir.

## Kurulum

```bash
pip install -r requirements.txt
```

Python 3.10–3.12 önerilir (mediapipe bu sürümlerde sorunsuz çalışır).
İlk çalıştırmada yüz modeli (`face_landmarker.task`, yaklaşık 3.6 MB) internetten otomatik indirilir.

## Çalıştırma

| Komut | Ne yapar |
|---|---|
| `python surus_guvenligi_demo.py` | Kamera ve simülasyon birlikte çalışır (asıl demo) |
| `python surus_guvenligi_demo.py --otomatik` | 30 sn'lik hazır senaryo döngüsünü oynatır, kamera gerekmez (**sunum yedeği**) |
| `python surus_guvenligi_demo.py --kamerasiz` | Kamera olmadan çalışır, sürücüyü D ve S tuşlarıyla simüle edersiniz |
| `python surus_guvenligi_demo.py --kamera 1` | Harici kamera kullanır |

Kamera modunda ilk 2 saniye **düz bakın ve gözlerinizi açık tutun**. Sistem bu sürede EAR eşiğini size göre kalibre eder. Gerekirse `C` tuşuyla kalibrasyonu yeniden yapabilirsiniz.

## Tuşlar

- **Yukarı / Aşağı (veya Boşluk):** gaz / fren
- **Sol / Sağ:** şerit değiştir. Risk her zaman kendi şeridinizdeki öndeki araca göre hesaplanır.
- **B:** önünüzdeki araç (hangi şeritteyseniz) ani fren yapar
- **D (basılı tut):** sürücü yola bakmıyor
- **S (basılı tut):** sürücünün gözleri kapalı. Bu iki tuş kamera modunda da çalışır.
- **C:** kalibrasyon. **R:** sıfırla. **ESC / Q:** çıkış

## Sınıfta demo akışı (yaklaşık 2 dk)

1. Kameraya bakın. Dikkat skoru 1.00, seviye NORMAL.
2. Başınızı 1–2 sn yana çevirin. Yol güvenli olduğu için sadece sarı **BİLGİ** ve tek bir yumuşak ton çıkar. 3 sn'den uzun bakmazsanız **UYARI**, gözlerinizi 1.5 sn'den uzun kapatırsanız **ACİL** çalar.
3. Yola bakarken **B** tuşuna basın. Öndeki araç fren yapar ve TTC 2.5 sn'nin altına inince turuncu **UYARI** çıkar.
4. Başınızı çevirin ve **B** tuşuna basın. Eşik 4.0 sn'ye çıktığı için kırmızı **ACİL** alarm çok daha erken gelir.
5. Sağ alttaki sayaçları gösterin: füzyon, "sadece yol" ve "sadece sürücü" sistemlerine göre daha az gereksiz alarm üretir.

## Karar mantığı

```
TTC = mesafe / yaklaşma hızı
TTC_eşik = 2.5 + 1.5 × (1 − dikkat)      # dikkatli 2.5 sn, dikkatsiz 4.0 sn
dikkatli  + yol güvenli  → NORMAL
dikkatsiz + yol güvenli  → BİLGİ (sessiz)
dikkatli  + TTC < eşik   → UYARI
dikkatsiz + TTC < eşik   → ACİL (ayrıca TTC < 1.5 sn her durumda ACİL)
gözler ≥ 1.5 sn kapalı   → ACİL  (mikro uyku, yol ne olursa olsun)
yola ≥ 3 sn bakmama      → UYARI (yol ne olursa olsun)
```

BİLGİ seviyesi sesli alarm çalmaz; yalnızca bir kez yumuşak bir ton ve sarı bant verir.

Dikkat skoru şunlardan hesaplanır: göz kapalı kalma süresi (EAR), yola bakmama süresi (baş yönü), PERCLOS (son 30 sn'de gözlerin kapalı olduğu oran) ve esneme (MAR).

Her oturum `oturum_kaydi_<tarih>.csv` dosyasına kaydedilir (hız, mesafe, TTC, EAR, dikkat, seviye). Bu veriyi rapordaki grafikler için kullanabilirsiniz.

## Makine öğrenmesi: veri toplama ve model eğitimi

Video çekmenize gerek yok. Kamera karşısında üç durumu sırayla canlandırırsınız. Program her karede yüz ölçümlerini (EAR, MAR, baş yönü) **etiketiyle birlikte** `veri/` klasörüne CSV olarak kaydeder.

```bash
python3 veri_topla.py --kisi asli          # her durum 3 dk (toplam ~10 dk)
python3 veri_topla.py --kisi mehmet --sure 120 --tekrar 2   # 2 dk'lık, iki tur
```

Ekran sırayla şunları söyler. Her kayıttan önce 6 sn hazırlanma süresi var:

1. **Kalibrasyon:** ekrana düz bakın ve **BOŞLUK**'a basın. 3–4 sn böyle kalın. Kayıt sırasında kamera görüntüsünün altında canlı EAR/yaw/pitch görünür. "Dikkatli" kaydında **YOLA BAKMIYOR** yazıyorsa kalibrasyon kaymıştır, ESC ile çıkıp yeniden başlayın.
2. **Dikkatli:** normal bir sürücü gibi ekrana bakın.
3. **Dikkati dağınık:** telefona, yana, aşağıya bakın. Ara ara ekrana dönebilirsiniz.
4. **Uykulu:** gözleri yavaş kırpın, 1–3 sn kapalı tutun, esneyin, başınızı hafifçe düşürün.

Tuşlar: **BOŞLUK** duraklat/devam, **N** sonraki aşama, **ESC** bitir (o ana kadarki kayıt saklanır). Ayrıca video da kaydetmek isterseniz `--video` ekleyin.

Her ekip üyesi kendi adıyla bir kez kayıt alsın. Farklı ışık koşulları ve gözlüklü/gözlüksüz kayıtlar modeli güçlendirir.

### Kaydı depoya göndermek

Kayıt bitince `veri/` klasöründe oluşan kendi CSV dosyanızı depoya ekleyin. Dosyanın adını değiştirmeyin.

- **Git kullanmadan:** GitHub'da depodaki `veri/` klasörünü açın, **Add file → Upload files** ile CSV'yi sürükleyin ve **Commit changes**'e basın.
- **Git ile:** `git pull`, `git add veri/<dosya>.csv`, `git commit -m "<ad> kaydı"`, `git push`.

Video (`*.mp4`) ve demo oturum kayıtları (`oturum_kaydi_*.csv`) `.gitignore` ile depo dışında tutulur.

### Modeli eğitmek

```bash
python3 model_egit.py
```

- `veri/` içindeki bütün CSV'ler 2 sn'lik pencerelere bölünür (0.5 sn adımla). Her pencereden 20 özellik çıkarılır: göz kırpma sayısı ve süresi, gözün kapalı kalma oranı, esneme, baş açıları, yola bakmama süresi vb.
- Model: **Random Forest**.
- Değerlendirme: 2 veya daha fazla kişi varsa **bir kişiyi dışarıda bırakarak** test edilir. Model, test edildiği kişiyi eğitimde hiç görmez.
- Aynı pencerelerde **kural tabanlı sistemle** karşılaştırılır. Raporda ikisinin doğruluk ve F1 değerleri yan yana yazar.
- Çıktılar `sonuclar/` klasörüne yazılır: `rapor.txt`, `karisiklik_matrisi.png`, `dikkat_modeli.joblib`.

## Hazır veri setleri: UTA-RLDD ve DMD

Kendi kayıtlarımıza ek olarak iki hazır veri seti kullanıyoruz. Videolar depoya **eklenmez**. Her bilgisayarda yerel bir klasöre indirilir. `videodan_veri.py` bu videoları işler ve `veri/` klasörüne yalnızca küçük CSV dosyaları yazar.

| Kaynak | Kullanılan kısım | Sınıflar |
|---|---|---|
| UTA-RLDD | Fold 1 (her kişinin `0` ve `10` videoları) | dikkatli (0), uykulu (10). `5` atlanır |
| DMD | Distraction oturumları, sadece yüz kamerası (`*face*.mp4` ve etiket `.json`) | safe_drive → dikkatli; texting, phonecall, radio, drinking, reach, hair_and_makeup, talking_to_passenger → dağınık |
| Kendi kayıtlarımız | `veri_topla.py` | üç sınıf |

```bash
python3 videodan_veri.py --kaynak rldd --klasor <RLDD_Fold1_klasoru>
python3 videodan_veri.py --kaynak dmd  --klasor <DMD_klasoru> --etiketleri-listele   # önce etiket eşlemesini kontrol et
python3 videodan_veri.py --kaynak dmd  --klasor <DMD_klasoru>
python3 model_karsilastir.py
```

- Varsayılan olarak her video ve sınıf için en fazla 3 dk, saniyede 15 kare işlenir. Bunu `--dakika` ve `--fps` ile değiştirebilirsiniz.
- Kişi kimlikleri `rldd_<no>` ve `dmd_<grup><no>` biçimindedir. Birden fazla kişi olduğunda değerlendirme otomatik olarak "bir kişiyi dışarıda bırak" yöntemine geçer.
- `model_karsilastir.py` ayrıca **veri setleri arası test** yapar: bir kaynak test için ayrılır, model diğer kaynaklarla eğitilir. Sonuç `sonuclar/karsilastirma/kaynaklar_arasi.csv` dosyasına yazılır.
- Her sınıf en az iki kaynaktan gelir (dikkatli: hepsi, dağınık: DMD ve kendi, uykulu: RLDD ve kendi). Böylece model sınıf yerine veri setini öğrenmez.

## Web sayfaları (`web/`)

- `web/kayit.html`: kurulum gerektirmeyen kayıt sayfası. `veri_topla.py` ile aynı ölçümleri (EAR, MAR, baş açısı) aynı kalibrasyon kurallarıyla tarayıcıda hesaplar ve aynı CSV formatını üretir. Video kaydedilmez.
- `web/uygulama.html`: son uygulamanın tarayıcı sürümü (kamera, yol simülasyonu, füzyon motoru; kamera, klavye ve otomatik senaryo modları).
- `netlify.toml`: Netlify yalnızca `web/` klasörünü yayınlar. Ana adres kayıt sayfasını, `/uygulama.html` uygulamayı açar. Netlify bu repoya bağlıysa dala yapılan her push siteyi kendiliğinden günceller.

### Kayıtların otomatik toplanması (Google Apps Script)

Kayıt bitince sayfa CSV'yi bir Apps Script adresine gönderir; script dosyayı GitHub'daki `veri/` klasörüne ekler. Script Google Drive'a erişmez; istediği tek izin "harici bir hizmete bağlanma"dır (GitHub API).

1. https://script.google.com → **Yeni proje**. `apps_script/kayit_toplayici.gs` içeriğini yapıştırıp kaydedin.
2. GitHub → Settings → Developer settings → **Fine-grained tokens**: yalnızca bu repo, **Contents: Read and write**. Apps Script'te **Proje Ayarları → Script Özellikleri** bölümüne `GITHUB_TOKEN` adıyla ekleyin. Token'ı koda yazmayın.
3. **Dağıt → Yeni dağıtım → Web uygulaması**: "Şu kullanıcı olarak çalıştır: Ben", "Erişimi olanlar: Herkes". Çıkan `/exec` adresini `web/kayit.html` içindeki `KAYIT_URL` değerine yazın.
Son güncelleme: kayıt sayfası yayında.

## Deneyler (sunumdaki sonuçlar)

| Deney | Komut | Çıktı |
|---|---|---|
| 1 · Kendi veri setimiz, 3 sınıf, bir kişiyi dışarıda bırak | `python3 model_karsilastir.py --kaynak kendi --cikti sonuclar/deney1_kendi` | `sonuclar/deney1_kendi/` |
| 2 · UTA-RLDD, uyanık/uykulu, bir kişiyi dışarıda bırak | `python3 model_karsilastir.py --kaynak rldd --cikti sonuclar/deney2_rldd` | `sonuclar/deney2_rldd/` |
| 3 · Veri setleri arası (kendi ↔ RLDD) | `python3 veri_setleri_arasi.py` | `sonuclar/deney3_veri_setleri_arasi/` |

`--kaynak`, kişi adının `_` öncesindeki ön eke göre filtreler (`rldd_...` → `rldd`; ön eki olmayan kendi kayıtlarımız → `kendi`).

## Eğitilmiş modeli uygulamaya aktarmak

```bash
python3 model_disa_aktar.py
```

Deney 1'deki lojistik regresyonu kendi veri setimizin tamamıyla eğitir. Parametreleri `web/dikkat_modeli.json` dosyasına yazar ve `web/uygulama.html` içine gömer. Uygulama her 0,5 saniyede son 2 saniyeden `ozellikler.py` ile birebir aynı 20 özelliği hesaplar; füzyon motoru kural skoru ile modelin "dikkatli" olasılığından düşük olanı kullanır (hangisi dikkatsizliği önce görürse); sürücü 0,4 sn yola bakınca kurallara dönülür. Panelden "Sadece kurallar" da seçilebilir. Yeni kayıt eklendiğinde bu komutu tekrar çalıştırmak yeterlidir.

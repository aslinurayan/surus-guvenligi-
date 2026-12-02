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
| `start.bat` (Windows, çift tık) | Kütüphaneleri kontrol eder/kurar, canlı demo / yedek / kamerasız / modelsiz seçimi sunar |
| `python demo.py` | Kamera ve simülasyon birlikte çalışır (asıl demo) |
| `python demo.py --otomatik` | 30 sn'lik hazır senaryo döngüsünü oynatır, kamera gerekmez (**sunum yedeği**) |
| `python demo.py --kamerasiz` | Kamera olmadan çalışır, sürücüyü D ve S tuşlarıyla simüle edersiniz |
| `python demo.py --kamera 1` | Harici kamera kullanır |
| `python demo.py --modelsiz` | Eğitilmiş model panelini kapatır (yalnızca kural tabanlı dikkat skoru) |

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

### Canlı model paneli (`live_model.py`)

Kamera görüntüsünün sağ üstündeki kutu, 7 kişinin verisiyle eğitilmiş Random Forest'ın (5 sn pencere, 20 özellik) canlı tahminidir: Dikkatli / Dağınık / Uykulu olasılıkları her 0,5 sn'de güncellenir. Kalibrasyondan sonraki ilk 5 sn pencere dolarken "izleniyor" yazar.

- Özellikler eğitimdekiyle aynı kodla (`features.pencere_ozellikleri`) ve aynı ölçümlerle (`SurucuIzleyici`) hesaplanır.
- Model **yalnızca gösterilir**; uyarıları kural tabanlı dikkat skoru ve füzyon motoru verir. Model yeni bir kişide yanılsa bile demo güvenli kalır.
- `results/demo_model.joblib` yoksa ya da bilgisayardaki scikit-learn sürümü farklıysa model ilk açılışta `data/` klasöründen birkaç saniyede yeniden eğitilir.
- `python live_model.py --test`: her kişiyi dışarıda bırakıp kaydını canlıdaymış gibi kare kare oynatır (7 kişi, 1520 canlı tahmin, doğruluk %75,8).

Her oturum `session_<tarih>.csv` dosyasına kaydedilir (hız, mesafe, TTC, EAR, dikkat, seviye). Bu veriyi rapordaki grafikler için kullanabilirsiniz.

## Makine öğrenmesi: veri toplama ve model eğitimi

Video çekmenize gerek yok. Kamera karşısında üç durumu sırayla canlandırırsınız. Program her karede yüz ölçümlerini (EAR, MAR, baş yönü) **etiketiyle birlikte** `data/` klasörüne CSV olarak kaydeder.

```bash
python3 collect.py --kisi asli          # her durum 3 dk (toplam ~10 dk)
python3 collect.py --kisi mehmet --sure 120 --tekrar 2   # 2 dk'lık, iki tur
```

Ekran sırayla şunları söyler. Her kayıttan önce 6 sn hazırlanma süresi var:

1. **Kalibrasyon:** ekrana düz bakın ve **BOŞLUK**'a basın. 3–4 sn böyle kalın. Kayıt sırasında kamera görüntüsünün altında canlı EAR/yaw/pitch görünür. "Dikkatli" kaydında **YOLA BAKMIYOR** yazıyorsa kalibrasyon kaymıştır, ESC ile çıkıp yeniden başlayın.
2. **Dikkatli:** normal bir sürücü gibi ekrana bakın.
3. **Dikkati dağınık:** telefona, yana, aşağıya bakın. Ara ara ekrana dönebilirsiniz.
4. **Uykulu:** gözleri yavaş kırpın, 1–3 sn kapalı tutun, esneyin, başınızı hafifçe düşürün.

Tuşlar: **BOŞLUK** duraklat/devam, **N** sonraki aşama, **ESC** bitir (o ana kadarki kayıt saklanır). Ayrıca video da kaydetmek isterseniz `--video` ekleyin.

Her ekip üyesi kendi adıyla bir kez kayıt alsın. Farklı ışık koşulları ve gözlüklü/gözlüksüz kayıtlar modeli güçlendirir.

### Kaydı depoya göndermek

Kayıt bitince `data/` klasöründe oluşan kendi CSV dosyanızı depoya ekleyin. Dosyanın adını değiştirmeyin.

- **Git kullanmadan:** GitHub'da depodaki `data/` klasörünü açın, **Add file → Upload files** ile CSV'yi sürükleyin ve **Commit changes**'e basın.
- **Git ile:** `git pull`, `git add data/<dosya>.csv`, `git commit -m "<ad> kaydı"`, `git push`.

Video (`*.mp4`) ve demo oturum kayıtları (`session_*.csv`) `.gitignore` ile depo dışında tutulur.

### Modeli eğitmek

```bash
python3 train.py
```

- `data/` içindeki bütün CSV'ler 2 sn'lik pencerelere bölünür (0.5 sn adımla). Her pencereden 20 özellik çıkarılır: göz kırpma sayısı ve süresi, gözün kapalı kalma oranı, esneme, baş açıları, yola bakmama süresi vb.
- Model: **Random Forest**.
- Değerlendirme: 2 veya daha fazla kişi varsa **bir kişiyi dışarıda bırakarak** test edilir. Model, test edildiği kişiyi eğitimde hiç görmez.
- Aynı pencerelerde **kural tabanlı sistemle** karşılaştırılır. Raporda ikisinin doğruluk ve F1 değerleri yan yana yazar.
- Çıktılar `results/` klasörüne yazılır: `report.txt`, `confusion.png`, `model.joblib`.

## Dış veri seti (UTA-RLDD) ve model karşılaştırması

### Veri: `data_rldd/`

UTA-RLDD gerçek uykululuk veri setinden (Ghoddoosian vd., 2019) 12 katılımcının
uyanık (0 → `dikkatli`) ve uykulu (10 → `uykulu`) videolarının ilk 5 dakikası.
Videolar `colab/rldd.ipynb` ile Google Colab'da işlendi: aynı MediaPipe noktaları,
aynı EAR / MAR / yaw / pitch formülleri, `collect.py` ile aynı CSV sütunları.
Kalibrasyon her kişinin uyanık videosunun ilk 60 saniyesinden alındı. Video saklanmaz.

- Katılımcılar: Fold1 01–06, Fold5 55–60
- 24 CSV, 207.537 kare, 30 fps. Bu veride "dikkati dağınık" sınıfı yok.

### Model karşılaştırması: `compare.py`

6 model (LR, k-NN, SVM, Karar Ağacı, Random Forest, Gradient Boosting) ve kural tabanlı
sistem aynı katlarda karşılaştırılır. 2+ kişi varsa leave-one-person-out, tek kişi varsa
`train.py` ile aynı bloklu 5 katlı doğrulama kullanılır.

```bash
python compare.py                                   # data/ (sunumdaki A tablosu)
python compare.py --veri data_rldd --cikti results/rldd_2s
python compare.py --veri data_rldd --pencere 60 --cikti results/rldd_60s
```

Çıktılar: `metrics.csv` (Accuracy, Precision, Recall, F1, ROC-AUC), `stats.csv`
(ortalama, medyan, mod, std), `class_counts.csv`, `report.txt`, `roc.png`, `metrics.png`,
karışıklık matrisleri, `importance.png`, `distributions.png`.

### Hiperparametre ayarı: `tune.py`

İç içe doğrulama: dış döngüde bir kişi test için ayrılır, iç döngüde kalan kişilerle
RandomizedSearchCV (15 ayar, kişiye göre GroupKFold, makro F1) çalışır.

```bash
python tune.py --veri data_rldd --pencere 60 --cikti results/tune_60s
```

### Özet sonuçlar

Tüm sonuçlar leave-one-person-out: model test ettiği kişiyi hiç görmez.

```bash
python compare.py --veri data --cikti results/own_2s
python compare.py --veri data --pencere 5 --cikti results/own_5s
```

| Deney | En iyi model | Doğruluk | F1 | ROC-AUC |
|---|---|---|---|---|
| A: kendi kayıtlarımız, 7 kişi, 3 sınıf, 2 sn | Lojistik Regresyon | 0,722 | 0,721 | 0,861 |
| A: kendi kayıtlarımız, 7 kişi, 3 sınıf, 5 sn | Random Forest | 0,780 | 0,781 | 0,909 |
| B: UTA-RLDD, 12 kişi, 2 sınıf, 2 sn | SVM | 0,684 | 0,678 | 0,738 |
| B: UTA-RLDD, 12 kişi, 2 sınıf, 60 sn | Lojistik Regresyon | 0,764 | 0,761 | 0,823 |

### Veri setleri arası test: `cross.py`

Bir veri setiyle eğitip diğerinde test eder (yalnızca dikkatli / uykulu). Çıktılar `results/cross/` klasörüne yazılır.

```bash
python cross.py
```

## Web sayfaları (`web/`)

- `web/record.html`: kurulum gerektirmeyen kayıt sayfası. `collect.py` ile aynı ölçümleri tarayıcıda hesaplar, aynı CSV biçimini üretir. Video kaydedilmez.
- `web/app.html`: uygulamanın tarayıcı sürümü (kamera, yol simülasyonu, füzyon motoru, eğitilmiş model).
- `netlify.toml`: Netlify yalnızca `web/` klasörünü yayınlar. Ana adres kayıt sayfasını, `/app.html` uygulamayı açar.
- `python export.py`: lojistik regresyonu `data/` ile eğitir, `web/model.json` dosyasına yazar ve `web/app.html` içine gömer.

### Kayıtların otomatik toplanması (Google Apps Script)

Kayıt sayfası CSV'yi `apps_script/collector.gs` betiğine gönderir; betik dosyayı GitHub'da `recordings` dalının `data/` klasörüne ekler. Kayıtlar kontrol edildikten sonra `main` dalına alınır.

1. https://script.google.com adresinde projeye `apps_script/collector.gs` içeriğini yapıştırın.
2. GitHub'da yalnızca bu depo için **Contents: Read and write** izinli bir fine-grained token oluşturun; Apps Script'te **Proje Ayarları → Script Özellikleri** bölümüne `GITHUB_TOKEN` adıyla ekleyin. Token'ı koda yazmayın.
3. Betiği web uygulaması olarak dağıtın ("Erişimi olanlar: Herkes"). `/exec` adresi `web/record.html` içindeki `KAYIT_URL` ile aynı olmalı.

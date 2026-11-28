/**
 * Kayıt toplayıcı (Google Apps Script)
 * ====================================
 * web/kayit.html kayıt bitince CSV'yi buraya gönderir. Bu script:
 *   1) CSV'yi Drive klasörünüze kaydeder,
 *   2) GITHUB_TOKEN tanımlıysa aynı dosyayı GitHub'daki veri/ klasörüne ekler.
 *
 * Kurulum: BENIOKU.md -> "Kayıtların otomatik toplanması".
 * Token KODA YAZILMAZ: Proje Ayarları -> Script Özellikleri -> GITHUB_TOKEN.
 */
const KLASOR_ID = 'BURAYA_DRIVE_KLASOR_ID';           // Drive klasör linkindeki /folders/ sonrası
const REPO = 'aslinurayan/surus-guvenligi-';
const DAL = 'claude/youthful-lovelace-gbr732';
const BASLIK = 'kisi,etiket,zaman_s,yuz_var,ear,ear_ref,mar,yaw,pitch';

function doPost(e) {
  try {
    const veri = JSON.parse(e.postData.contents);
    const ad = String(veri.dosya || '');
    const csv = String(veri.csv || '');
    // Yalnızca kayit.html'in ürettiği biçimi kabul et (ad_YYYYMMDD_HHMMSS)
    if (!/^[a-z0-9]{1,40}_\d{8}_\d{6}$/.test(ad)) return yanit({ ok: false, hata: 'geçersiz dosya adı' });
    if (!csv.startsWith(BASLIK) || csv.length > 5 * 1024 * 1024) return yanit({ ok: false, hata: 'geçersiz CSV' });

    DriveApp.getFolderById(KLASOR_ID).createFile(ad + '.csv', csv, MimeType.CSV);

    let github = 'token yok';
    const token = PropertiesService.getScriptProperties().getProperty('GITHUB_TOKEN');
    if (token) {
      const r = UrlFetchApp.fetch(`https://api.github.com/repos/${REPO}/contents/veri/${ad}.csv`, {
        method: 'put',
        headers: { Authorization: 'Bearer ' + token, Accept: 'application/vnd.github+json' },
        payload: JSON.stringify({
          message: `${ad} kaydı (kayit.html)`,
          content: Utilities.base64Encode(csv, Utilities.Charset.UTF_8),
          branch: DAL,
        }),
        muteHttpExceptions: true,
      });
      github = r.getResponseCode();
    }
    return yanit({ ok: true, github: github });
  } catch (hata) {
    return yanit({ ok: false, hata: String(hata) });
  }
}

function doGet() {
  return yanit({ ok: true, mesaj: 'Kayıt toplayıcı çalışıyor' });
}

function yanit(o) {
  return ContentService.createTextOutput(JSON.stringify(o)).setMimeType(ContentService.MimeType.JSON);
}

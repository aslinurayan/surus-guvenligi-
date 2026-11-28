/**
 * Kayıt toplayıcı (Google Apps Script)
 * ====================================
 * web/kayit.html kayıt bitince CSV'yi buraya gönderir; bu script dosyayı GitHub'daki
 * veri/ klasörüne ekler. Google Drive'a ERİŞMEZ (Drive izni istenmez); tek izin
 * "harici bir hizmete bağlanma" (GitHub API).
 *
 * Kurulum: BENIOKU.md -> "Kayıtların otomatik toplanması".
 * Token KODA YAZILMAZ: Proje Ayarları -> Script Özellikleri -> GITHUB_TOKEN.
 */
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

    const token = PropertiesService.getScriptProperties().getProperty('GITHUB_TOKEN');
    if (!token) return yanit({ ok: false, hata: 'GITHUB_TOKEN tanımlı değil' });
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
    const kod = r.getResponseCode();
    if (kod !== 201 && kod !== 200) return yanit({ ok: false, hata: 'GitHub ' + kod });
    return yanit({ ok: true, github: kod });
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

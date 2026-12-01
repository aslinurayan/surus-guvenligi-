@echo off
chcp 65001 >nul
cd /d "%~dp0"
title Surus Guvenligi Demo
echo ==================================================
echo   Surus Guvenligi Erken Uyari Motoru - Demo
echo ==================================================
where python >nul 2>nul
if errorlevel 1 (
  echo [HATA] Python bulunamadi. python.org'dan Python 3.11 kurun
  echo        ve kurulumda "Add python.exe to PATH" kutusunu isaretleyin.
  pause
  exit /b 1
)
python --version
python -c "import sys; v=sys.version_info; print('[UYARI] MediaPipe icin Python 3.9-3.12 onerilir.' if v>=(3,13) or v<(3,9) else '[OK] Python surumu uygun')"
echo.
echo Kutuphaneler kontrol ediliyor / kuruluyor (ilk seferde birkac dakika surer)...
python -m pip install -q -r requirements.txt
python -c "import pygame, cv2, mediapipe, numpy; print('[OK] pygame, opencv, mediapipe, numpy hazir')" || echo [UYARI] Bir kutuphane eksik: demo kamerasiz/klavye moduna duser.
python -c "import sklearn; print('[OK] scikit-learn hazir (model paneli acik)')" || echo [UYARI] scikit-learn yok: model paneli kapali calisir.
if not exist face_landmarker.task echo [UYARI] face_landmarker.task yok: ilk acilista internetten indirilecek.
echo.
echo 1) Canli demo  (kamera + simulasyon + egitilmis model paneli)
echo 2) Yedek       (otomatik senaryo, kamera gerekmez)
echo 3) Kamerasiz   (surucuyu D / S tuslariyla simule et)
echo 4) Canli demo, model paneli KAPALI (sadece kural tabanli dikkat skoru)
echo.
set /p SECIM=Seciminiz [1/2/3/4]: 
if "%SECIM%"=="2" (
  python surus_guvenligi_demo.py --otomatik
) else if "%SECIM%"=="3" (
  python surus_guvenligi_demo.py --kamerasiz
) else if "%SECIM%"=="4" (
  python surus_guvenligi_demo.py --modelsiz
) else (
  echo.
  echo Ekranin sag ustunde "Kalibrasyon: 2 sn duz bakin" yazmali.
  echo "klavye modu" yaziyorsa kamera veya mediapipe calismiyor demektir.
  echo Gonullu oturunca C tusuna basip 2 sn duz baktirin.
  echo Model kutusu (kamera goruntusunun sag ustu) 5 sn izledikten sonra tahmin verir.
  python surus_guvenligi_demo.py
)
echo.
pause

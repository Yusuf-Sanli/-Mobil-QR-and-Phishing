# -Mobil-QR-and-Phishing
# Proje: Açıklanabilir Yapay Zeka (XAI) Destekli Mobil QR ve Oltalama Analiz Kalkanı

## 1. Proje Amacı ve Kapsamı
Bu proje; mobil kamera üzerinden okutulan QR kodların (Quishing) ve paylaşılan şüpheli bağlantıların arkasındaki gerçek hedef URL'yi yakalayan, makine öğrenimi ile zararlılık olasılığını hesaplayan, **SHAP (Açıklanabilir Yapay Zeka)** yöntemiyle kararın teknik gerekçelerini son kullanıcıya anlaşılır Türkçe cümlelerle açıklayan ve tehdit düzeyine göre somut güvenlik önerileri sunan uçtan uca bir mobil güvenlik sistemidir.

## 2. Klasör Yapısı ve 4 Temel Yazılım Modülü
Ana Kök Klasör: `qr-oltalama-kalkani/`

1. **Modül 1 — Veri ve Öznitelik Çıkarıcı (`yapay_zeka_motoru/oznitelik_cikarici.py`):**
   - Kısaltılmış veya maskelenmiş QR bağlantılarında HTTP yönlendirme (redirect) zincirini takip ederek nihai hedef adresi çözer.
   - Ham URL metninden; karakter entropisi (Shannon), URL/alan adı uzunluğu, özel karakter sayıları, IP adresi kullanımı, şüpheli uzantı (TLD) ve marka taklidi (typosquatting) dahil **17 adet sayısal öznitelik** çıkarır.
   - **Mevcut Durum:** İlk sürümü kodlandı ve test edildi. Sonraki adımda `.edu.tr`, `.com.tr` gibi çok parçalı ulusal uzantılarda alt alan adı (subdomain) sayısını hatasız ayırmak için `tldextract` kütüphanesi entegre edilecektir.

2. **Modül 2 — Makine Öğrenimi ve XAI Motoru (`yapay_zeka_motoru/model_egitimi.py`):**
   - Açık kaynaklı Phishing / Malicious URLs veri setini `oznitelik_cikarici.py` üzerinden geçirerek **XGBoost** ve **Random Forest** sınıflandırıcı modellerini eğitir ve kıyaslar.
   - En yüksek performansı veren modeli `yapay_zeka_motoru/kayitli_modeller/` klasörüne `.joblib` formatında kaydeder.
   - **SHAP (`TreeExplainer`)** kullanarak her bir tahmin için risk skorunu tetikleyen en baskın 3 özniteliği belirler ve bunları son kullanıcının anlayacağı Türkçe gerekçe şablonlarına dönüştürür.

3. **Modül 3 — Arka Uç API ve Tavsiye Motoru (`arka_uc_sunucu/ana_sunucu.py`):**
   - **FastAPI** ve **Uvicorn** tabanlı REST API servisidir.
   - Mobil uygulamadan gelen JSON isteğini (`{"qr_url": "..."}`) alır; Modül 1 ve Modül 2'yi çalıştırarak risk olasılığını hesaplar.
   - Risk seviyesini (**Güvenli**, **Şüpheli**, **Yüksek Risk**) sınıflandırır ve kullanıcıya eyleme dönük Türkçe güvenlik tavsiyeleriyle birlikte JSON yanıtı döndürür.

4. **Modül 4 — Mobil İstemci ve QR Okuyucu (`mobil_uygulama/`):**
   - **Flutter (Dart)** ile geliştirilecek Android uygulamasıdır.
   - Telefon kamerası üzerinden gerçek zamanlı QR kod tarama ve manuel bağlantı yapıştırma özellikleri sunar.
   - Arka uç sunucusundan dönen risk skorunu, SHAP gerekçelerini ve güvenlik önerilerini renk kodlu kartlar halinde kullanıcıya gösterir.

## 3. Teknoloji Yığını ve Başarı Metrikleri
- **Arka Uç & Yapay Zeka:** Python 3.11+, Pandas, NumPy, Scikit-learn, XGBoost, SHAP, Requests, `tldextract`, FastAPI, Uvicorn, Joblib.
- **Mobil Uygulama:** Flutter / Dart, Kamera QR Tarama SDK, HTTP/JSON istemcisi.
- **Test Ortamı:** Yerel geliştirme bilgisayarı (sunucu + model eğitimi) ve harici Android test cihazı (APK üzerinden gerçek kamera QR tarama testleri).
- **Değerlendirme Metrikleri:** Siber güvenlikte zararlı bağlantıyı kaçırmamak (False Negative riskini en aza indirmek) adına öncelikli metrik **Recall (Duyarlılık)** olacaktır. Yanlış alarmları dengelemek için **F1-Score** ve **ROC-AUC** izlenecek; mobil akıcılık için toplam API yanıt süresinin $< 500\text{ ms}$ olması hedeflenecektir.

## 4. Geliştirme Adımları (Yol Haritası)
- **Adım 1:** Proje mimarisi ve `oznitelik_cikarici.py` ön testleri .
- **Adım 2:** `oznitelik_cikarici.py` içinde `tldextract` iyileştirmesi ve `model_egitimi.py` ile XGBoost + SHAP eğitimi *(Sıradaki Adım)*.
- **Adım 3:** `arka_uc_sunucu/ana_sunucu.py` FastAPI servisi ve Türkçe güvenlik öneri motorunun kurulması.
- **Adım 4:** `mobil_uygulama/` altında Flutter QR okuyucu arayüzünün geliştirilmesi.
- **Adım 5:** Bilgisayar sunucusu ile Android test telefonu arasında canlı QR senaryolarıyla uçtan uca test ve doğrulama.

## 5. Geliştirme Kuralları (AI Asistan / IDE İçin)
- Tüm modülleri tek seferde oluşturma; her adımda yalnızca ilgili dosyayı düzenle ve onay al.
- Kod içi açıklamaları ve kullanıcıya dönen risk/tavsiye mesajlarını Türkçe yaz.
- Mevcut `yapay_zeka_motoru/oznitelik_cikarici.py` içindeki 17 öznitelik isimlendirmesini koruyarak model eğitimi ve API katmanıyla tam uyumlu tut.

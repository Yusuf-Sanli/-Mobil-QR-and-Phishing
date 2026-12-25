import pandas as pd
import requests

BASE_URL = "http://127.0.0.1:8000"

# Kalibrasyon/egitim listesinde yer almayan sabit dogrulama URL'leri (check_redirects=False)
FIXED_TEST_URLS = [
    (0, "https://www.wikipedia.org/wiki/Oltalama"),
    (0, "https://www.python.org/downloads/"),
    (0, "https://www.microsoft.com/tr-tr/"),
    (0, "https://www.yok.gov.tr/"),
    (0, "https://www.bbc.com/turkce"),
    (0, "https://stackoverflow.com/questions"),
    (1, "http://kargo-teslimat-onayi.xyz/odeme?ref=98213&kart=dogrula"),
    (1, "http://guvenli-giris-garanti-bilgi.top/musteri/login.php?id=5541"),
    (1, "http://hesap.dogrulama.banka-guvenlik.tk/auth/verify?token=ab12cd"),
    (1, "http://91.214.124.88/giris/banka.html?session=441"),
    (1, "https://hediye-kupon-kazandiniz.online/claim?user=verify@win.com"),
    (1, "http://destek-edevlet-odeme-iade.site/basvuru/form.php?tc=99"),
]


def run_tests():
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 220)
    pd.set_option("display.expand_frame_repr", False)

    print("1. Sağlık Kontrolü (GET /health):")
    health_resp = requests.get(f"{BASE_URL}/health", timeout=10)
    assert health_resp.status_code == 200, f"Health başarısız: {health_resp.status_code} {health_resp.text}"
    print("  ", health_resp.json())

    print("\n2. Geçersiz / Boş Girdi Kontrolü (POST /analyze):")
    empty_resp = requests.post(f"{BASE_URL}/analyze", json={"url": "   "}, timeout=10)
    print(f"   Boş URL HTTP kodu      : {empty_resp.status_code} (Beklenen: 422)")
    assert empty_resp.status_code == 422, f"Beklenen 422, gelen: {empty_resp.status_code}"

    malformed_resp = requests.post(
        f"{BASE_URL}/analyze",
        json={"url": "http://[gecersiz-url", "check_redirects": False},
        timeout=10,
    )
    print(f"   Bozuk URL HTTP kodu    : {malformed_resp.status_code} (Beklenen: 200, çökmemeli)")
    assert malformed_resp.status_code == 200, f"Bozuk URL çöktü: {malformed_resp.status_code} {malformed_resp.text}"

    print("\n3. Sabit Doğrulama URL Testleri (check_redirects=False):")
    rows = []
    matched = 0
    for expected, url in FIXED_TEST_URLS:
        resp = requests.post(
            f"{BASE_URL}/analyze",
            json={"url": url, "check_redirects": False},
            timeout=15,
        )
        assert resp.status_code == 200, f"API hatası ({url}): {resp.status_code} {resp.text}"
        data = resp.json()
        ok = data["prediction"] == expected
        matched += int(ok)
        top_reason = (
            data["top_risk_factors"][0]["explanation_tr"]
            if data["top_risk_factors"]
            else (data["top_safe_factors"][0]["explanation_tr"] if data["top_safe_factors"] else "-")
        )
        rows.append(
            {
                "Beklenen": "Zararlı (1)" if expected == 1 else "Güvenli (0)",
                "Tahmin": f"{data['label_tr']} ({data['prediction']})",
                "Risk (%)": f"%{data['risk_percent']:.2f}",
                "Sonuç": "DOĞRU" if ok else "HATA",
                "Süre (ms)": data["latency_ms"],
                "URL": url[:58] + ("..." if len(url) > 58 else ""),
                "En Güçlü SHAP Etkeni": top_reason,
            }
        )

    result_df = pd.DataFrame(rows)
    print(result_df.to_string(index=False))
    print(f"\nÖZET: {matched}/{len(FIXED_TEST_URLS)} sabit doğrulama URL'si beklenen sınıfla eşleşti.")


if __name__ == "__main__":
    run_tests()

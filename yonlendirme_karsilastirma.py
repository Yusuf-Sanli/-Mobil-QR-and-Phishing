import os
import sys
import time
import pandas as pd
import requests

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from oznitelik_cikarici import resolve_redirect_chain

API_URL = "http://127.0.0.1:8000/analyze"

# Güvenlik ve süre için yalnızca zararsız yönlendirme test URL'leri ve çözülemeyen sentetik örnekler kullanılır.
# (veri_seti.csv içindeki eski/canlı zararlı adreslere doğrudan istek atılmaması önerilir.)
REDIRECT_TEST_URLS = [
    ("Güvenli (HTTP→HTTPS)", "http://wikipedia.org"),
    ("Güvenli (HTTP→HTTPS)", "http://python.org"),
    ("Güvenli (HTTP→HTTPS)", "http://microsoft.com"),
    ("Güvenli (HTTP→HTTPS)", "http://github.com"),
    ("Güvenli (HTTP→HTTPS)", "http://bbc.com"),
    ("Güvenli (HTTP→HTTPS)", "http://stackoverflow.com"),
    ("Ulaşılamaz/Sentetik", "http://kargo-teslimat-onayi.invalid/odeme?ref=98213"),
    ("Ulaşılamaz/Sentetik", "http://hesap-dogrulama-ornek.invalid/auth/verify?token=ab12cd"),
    ("Ulaşılamaz/Sentetik", "http://destek-odeme-iade.invalid/basvuru/form.php?tc=99"),
]


def call_analyze(url: str, check_redirects: bool) -> dict:
    start = time.perf_counter()
    resp = requests.post(
        API_URL,
        json={"url": url, "check_redirects": check_redirects},
        timeout=20,
    )
    resp.raise_for_status()
    data = resp.json()
    data["total_ms"] = round((time.perf_counter() - start) * 1000, 2)
    return data


def main():
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 260)
    pd.set_option("display.expand_frame_repr", False)

    rows = []
    label_changed = 0

    for kategori, url in REDIRECT_TEST_URLS:
        r_info = resolve_redirect_chain(url, timeout=5)
        res_off = call_analyze(url, check_redirects=False)
        res_on = call_analyze(url, check_redirects=True)

        degisti = res_off["prediction"] != res_on["prediction"]
        label_changed += int(degisti)

        rows.append(
            {
                "Kategori": kategori,
                "URL": url,
                "Erişim": "Evet" if r_info["reachable"] else "Hayır",
                "Yönl.": int(res_on["features"].get("redirect_count", r_info["redirect_count"])),
                "Son URL (Kısa)": r_info["final_url"][:40] + ("..." if len(r_info["final_url"]) > 40 else ""),
                "Risk Kapalı (%)": res_off["risk_percent"],
                "Risk Açık (%)": res_on["risk_percent"],
                "Fark": round(res_on["risk_percent"] - res_off["risk_percent"], 2),
                "Sınıf Değişti": "EVET" if degisti else "Hayır",
                "Süre Kapalı (ms)": res_off["latency_ms"],
                "Süre Açık (ms)": res_on["latency_ms"],
            }
        )

    df = pd.DataFrame(rows)
    print("\nYÖNLENDİRME TAKİBİ (check_redirects False vs True) KARŞILAŞTIRMA TABLOSU:")
    print(df.to_string(index=False))

    print("\nÖZET:")
    print(f"- Test edilen URL sayısı           : {len(df)}")
    print(f"- Erişilebilen URL sayısı          : {(df['Erişim'] == 'Evet').sum()}/{len(df)}")
    print(f"- En az 1 yönlendirme yapan URL    : {(df['Yönl.'] >= 1).sum()}/{len(df)}")
    print(f"- Karar sınıfı değişen URL sayısı  : {label_changed}/{len(df)}")
    print(f"- Ort. süre (check_redirects=False): {df['Süre Kapalı (ms)'].mean():.2f} ms")
    print(f"- Ort. süre (check_redirects=True) : {df['Süre Açık (ms)'].mean():.2f} ms")
    print(f"- Ort. mutlak risk farkı           : {df['Fark'].abs().mean():.2f} puan")


if __name__ == "__main__":
    main()

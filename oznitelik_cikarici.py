import collections
import ipaddress
import math
from urllib.parse import urlparse

import requests
import tldextract

SUSPICIOUS_TLDS = {
    ".xyz", ".top", ".tk", ".ml", ".ga", ".cf", ".gq", ".buzz", ".club", ".online", ".site"
}

OFFICIAL_BRAND_DOMAINS = {
    "ziraat": {"ziraatbank.com.tr", "ziraat.com.tr"},
    "garanti": {"garantibbva.com.tr", "garanti.com.tr"},
    "isbank": {"isbank.com.tr"},
    "vakifbank": {"vakifbank.com.tr"},
    "halkbank": {"halkbank.com.tr"},
    "akbank": {"akbank.com"},
    "yapikredi": {"yapikredi.com.tr"},
    "edevlet": {"turkiye.gov.tr"},
    "turkiye": {"turkiye.gov.tr"},
    "ptt": {"ptt.gov.tr"},
    "paypal": {"paypal.com"},
    "apple": {"apple.com"},
    "google": {"google.com", "google.com.tr"},
    "instagram": {"instagram.com"},
}

FEATURE_META_TR = {
    "url_length": ("URL uzunluğu", lambda v: f"{int(v)} karakter"),
    "hostname_length": ("Alan adı uzunluğu", lambda v: f"{int(v)} karakter"),
    "path_length": ("URL dizin yolu (path) uzunluğu", lambda v: f"{int(v)} karakter"),
    "url_entropy": ("URL karakter entropisi", lambda v: f"{v:.4f}"),
    "hostname_entropy": ("Alan adı karakter entropisi", lambda v: f"{v:.4f}"),
    "dot_count": ("Alan adındaki nokta (.) sayısı", lambda v: f"{int(v)} adet"),
    "hyphen_count": ("Alan adındaki tire (-) sayısı", lambda v: f"{int(v)} adet"),
    "at_symbol_count": ("URL içindeki '@' sembolü sayısı", lambda v: f"{int(v)} adet"),
    "question_mark_count": ("URL içindeki '?' sayısı", lambda v: f"{int(v)} adet"),
    "equal_sign_count": ("URL içindeki '=' parametre sayısı", lambda v: f"{int(v)} adet"),
    "digit_ratio": ("URL rakam oranı", lambda v: f"%{v * 100:.2f}"),
    "is_https": ("HTTPS protokolü", lambda v: "Var (1)" if int(v) == 1 else "Yok / HTTP (0)"),
    "has_ip_address": ("Ham IP adresi kullanımı", lambda v: "Evet (1)" if int(v) == 1 else "Hayır (0)"),
    "subdomain_count": ("Alt alan adı (subdomain) sayısı", lambda v: f"{int(v)} adet"),
    "has_suspicious_tld": ("Riskli alan adı uzantısı (TLD)", lambda v: "Evet (1)" if int(v) == 1 else "Hayır (0)"),
    "brand_impersonation": ("Marka/kurum adı taklidi", lambda v: "Tespit edildi (1)" if int(v) == 1 else "Yok (0)"),
    "redirect_count": ("HTTP yönlendirme sayısı", lambda v: f"{int(v)} adet"),
}


def get_registered_domain(ext) -> str:
    if hasattr(ext, "top_domain_under_public_suffix"):
        return (ext.top_domain_under_public_suffix or "").lower()
    return (getattr(ext, "registered_domain", None) or "").lower()


def safe_normalize_and_parse(raw_url: str):
    clean_url = str(raw_url).strip()
    normalized_url = (
        clean_url if clean_url.startswith(("http://", "https://")) else "http://" + clean_url
    )
    try:
        parsed = urlparse(normalized_url)
        hostname = (parsed.hostname or "").lower()
        path = parsed.path or ""
        scheme = parsed.scheme.lower()
    except ValueError:
        hostname = ""
        path = ""
        scheme = "http"
    return normalized_url, hostname, path, scheme


def calculate_shannon_entropy(text: str) -> float:
    if not text:
        return 0.0
    length = len(text)
    counts = collections.Counter(text)
    return round(-sum((c / length) * math.log2(c / length) for c in counts.values()), 4)


def resolve_redirect_chain(url: str, timeout: int = 5) -> dict:
    target = url if url.startswith(("http://", "https://")) else "http://" + url
    try:
        response = requests.head(
            target,
            allow_redirects=True,
            timeout=timeout,
            headers={"User-Agent": "Mozilla/5.0 (Security-Scanner-Bot)"},
        )
        return {
            "final_url": response.url,
            "redirect_count": len(response.history),
            "reachable": True,
        }
    except requests.RequestException:
        return {"final_url": target, "redirect_count": 0, "reachable": False}


def extract_url_features(url: str, check_redirects: bool = False) -> dict:
    redirect_count = 0
    target_url = str(url).strip()

    if check_redirects:
        redirect_info = resolve_redirect_chain(target_url)
        target_url = redirect_info["final_url"]
        redirect_count = redirect_info["redirect_count"]

    normalized_url, hostname, path, scheme = safe_normalize_and_parse(target_url)

    has_ip = 0
    if hostname:
        try:
            ipaddress.ip_address(hostname)
            has_ip = 1
        except ValueError:
            has_ip = 0

    try:
        extracted = tldextract.extract(normalized_url)
        sub_parts = [p for p in extracted.subdomain.split(".") if p and p.lower() != "www"]
        registered_domain = get_registered_domain(extracted)
        suffix = f".{extracted.suffix.lower()}" if extracted.suffix else ""
    except Exception:
        sub_parts = []
        registered_domain = ""
        suffix = ""

    subdomain_count = 0 if has_ip else len(sub_parts)
    clean_hostname = hostname[4:] if hostname.startswith("www.") else hostname
    has_suspicious_tld = int(suffix in SUSPICIOUS_TLDS)

    brand_impersonation = 0
    for brand, official_domains in OFFICIAL_BRAND_DOMAINS.items():
        if brand in clean_hostname and registered_domain not in official_domains:
            brand_impersonation = 1
            break

    digit_count = sum(c.isdigit() for c in normalized_url)
    digit_ratio = round(digit_count / max(1, len(normalized_url)), 4)

    return {
        "url_length": len(normalized_url),
        "hostname_length": len(clean_hostname),
        "path_length": len(path),
        "url_entropy": calculate_shannon_entropy(normalized_url),
        "hostname_entropy": calculate_shannon_entropy(clean_hostname),
        "dot_count": clean_hostname.count("."),
        "hyphen_count": clean_hostname.count("-"),
        "at_symbol_count": normalized_url.count("@"),
        "question_mark_count": normalized_url.count("?"),
        "equal_sign_count": normalized_url.count("="),
        "digit_ratio": digit_ratio,
        "is_https": int(scheme == "https"),
        "has_ip_address": has_ip,
        "subdomain_count": subdomain_count,
        "has_suspicious_tld": has_suspicious_tld,
        "brand_impersonation": brand_impersonation,
        "redirect_count": redirect_count,
    }


def extract_root_domain(url: str) -> str:
    normalized_url, hostname, _, _ = safe_normalize_and_parse(url)
    try:
        ext = tldextract.extract(normalized_url)
        reg = get_registered_domain(ext)
        if reg:
            return reg
        if ext.domain:
            return ext.domain.lower()
    except Exception:
        pass
    return hostname or normalized_url.lower()

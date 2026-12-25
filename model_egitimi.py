import collections
import glob
import importlib.util
import ipaddress
import math
import os
import subprocess
import sys
from urllib.parse import urlparse

# Eksik paket varsa otomatik kur (VS Code ve Kaggle uyumlu, !pip hatasi vermez)
for _pkg in ("tldextract", "shap", "xgboost"):
    if importlib.util.find_spec(_pkg) is None:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", _pkg])

import joblib
import numpy as np
import pandas as pd
import requests
import shap
import tldextract
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from xgboost import XGBClassifier

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)
pd.set_option("display.expand_frame_repr", False)

DATASET_URL = "https://www.kaggle.com/datasets/himadri07/malicious-urls-dataset-15k-rows"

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


# ==============================================================================
# YARDIMCI ORTAM FONKSİYONLARI
# ==============================================================================
def is_notebook_env() -> bool:
    try:
        from IPython import get_ipython
        shell = get_ipython()
        return shell is not None and shell.__class__.__name__ != "TerminalInteractiveShell"
    except Exception:
        return False


def show_table(df: pd.DataFrame, index: bool = False) -> None:
    if is_notebook_env():
        from IPython.display import display
        display(df)
    else:
        print(df.to_string(index=index))


def find_dataset_csv() -> str:
    kaggle_csvs = sorted(glob.glob("/kaggle/input/**/*.csv", recursive=True))
    if kaggle_csvs:
        return kaggle_csvs[0]

    search_dirs = [os.getcwd()]
    if "__file__" in globals():
        search_dirs.insert(0, os.path.dirname(os.path.abspath(__file__)))

    for base_dir in search_dirs:
        candidate = os.path.join(base_dir, "veri_seti.csv")
        if os.path.exists(candidate):
            return candidate
        nested = os.path.join(base_dir, "yapay_zeka_motoru", "veri_seti.csv")
        if os.path.exists(nested):
            return nested

    raise FileNotFoundError(
        "Veri seti bulunamadı. Kaggle'da Input menüsünden Malicious URLs CSV dosyasını ekleyin "
        "veya yerelde veri_seti.csv dosyasını yapay_zeka_motoru klasöründe bulundurun."
    )


def get_model_output_path() -> str:
    if os.path.isdir("/kaggle/working"):
        return "/kaggle/working/oltalama_modeli.joblib"
    base_dir = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
    out_dir = os.path.join(base_dir, "kayitli_modeller")
    os.makedirs(out_dir, exist_ok=True)
    return os.path.join(out_dir, "oltalama_modeli.joblib")


def get_registered_domain(ext) -> str:
    top_domain = getattr(ext, "top_domain_under_public_suffix", None)
    if top_domain:
        return top_domain.lower()
    legacy_domain = getattr(ext, "registered_domain", None)
    if legacy_domain:
        return legacy_domain.lower()
    return ""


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


# ==============================================================================
# MODÜL 1: URL ÖZNİTELİK ÇIKARICI
# ==============================================================================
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
        return {"final_url": response.url, "redirect_count": len(response.history), "reachable": True}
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


# ==============================================================================
# MODÜL 2: DENGELEME, KARIŞIKLIK MATRİSLERİ, YANLIŞ POZİTİF VE SHAP ANALİZİ
# ==============================================================================
def get_calibration_dataset() -> pd.DataFrame:
    safe_urls = [
        "https://www.bandirma.edu.tr/tr/www/Sayfa/Goster/Ogrenci-12",
        "https://www.turkiye.gov.tr/hizmetler/adli-sicil-kaydi",
        "https://www.ziraatbank.com.tr/tr/bireysel/kartlar",
        "https://www.garantibbva.com.tr/tr/bireysel/krediler",
        "https://www.isbank.com.tr/internet-subesi",
        "https://www.vakifbank.com.tr/bireysel-bankacilik",
        "https://www.halkbank.com.tr/tr/bireysel.html",
        "https://www.akbank.com/tr-tr/Sayfalar/default.aspx",
        "https://www.ptt.gov.tr/Sayfalar/GonderiTakip.aspx",
        "https://www.kaggle.com/code/yusufanli/yusufsanligrad",
        "https://github.com/torvalds/linux/releases",
        "https://www.google.com/search?q=bilgisayar+muhendisligi",
        "https://www.apple.com/tr/iphone/",
        "https://www.instagram.com/accounts/login/",
    ]
    phish_urls = [
        "http://giris-ziraatbank-onay.xyz/login?session=89421&user=verify",
        "https://ziraat-mobil-guncelleme.xyz/giris.php?id=4412",
        "http://edevlet-iade-basvuru.top/kimlik-dogrula?tc=1",
        "https://turkiye-gov-yardim.online/basvuru/form.html",
        "http://guvenli.hesap.dogrulama.vakifbank-tr.tk/auth",
        "https://garanti-kredi-iptal.site/onay?kod=9981",
        "http://ptt-kargo-ucret-iade.buzz/odeme/kart-bilgi",
        "https://isbank-guvenlik-uyarisi.club/musteri/giris",
        "http://akbank-chip-para-onay.cf/kampanya?u=123",
        "https://halkbank-fatura-destek.gq/islem/tamamla",
        "http://apple-id-kilit-acma.xyz/signin@verify.com/login",
        "https://instagram-mavi-tik-formu.top/dogrulama?token=a89f",
        "http://185.220.101.45/ziraat/giris.html",
        "https://yapikredi-hesap-bloke.online/cozum?ref=774",
        "http://paypal-guvenlik-merkezi.tk/update/account",
    ]
    cal_df = pd.DataFrame(
        [{"url": u, "raw_type": "benign_cal", "label": 0} for u in safe_urls]
        + [{"url": u, "raw_type": "phishing_cal", "label": 1} for u in phish_urls]
    )
    cal_df["root_domain"] = cal_df["url"].apply(extract_root_domain)
    return cal_df


def get_positive_shap_values(explainer: shap.TreeExplainer, X_sample: pd.DataFrame) -> np.ndarray:
    shap_vals = explainer.shap_values(X_sample)
    if isinstance(shap_vals, list):
        return np.asarray(shap_vals[1])[0]
    shap_arr = np.asarray(shap_vals)
    if shap_arr.ndim == 3:
        return shap_arr[0, :, 1]
    if shap_arr.ndim == 2:
        return shap_arr[0]
    return shap_arr


def format_shap_row(feature_name: str, feature_value: float, shap_val: float) -> dict:
    label, val_fmt = FEATURE_META_TR.get(feature_name, (feature_name, lambda v: f"{v:.4f}"))
    effect = "Riski artırdı" if shap_val > 0 else "Riski azalttı"
    return {
        "Öznitelik": feature_name,
        "Gerçek Değer": val_fmt(feature_value),
        "SHAP Katkısı": f"{shap_val:+.4f}",
        "Açıklama": f"{label} ({val_fmt(feature_value)}) — {effect}",
    }


def format_dist(df_part: pd.DataFrame, label_val: int) -> str:
    cnt = int((df_part["label"] == label_val).sum())
    pct = (cnt / len(df_part) * 100) if len(df_part) > 0 else 0.0
    return f"{cnt} (%{pct:.2f})"


def run_pipeline():
    csv_path = find_dataset_csv()
    raw_df = pd.read_csv(csv_path)

    cols = {c.lower().strip(): c for c in raw_df.columns}
    if "url" not in cols:
        raise KeyError(f"Veri setinde 'url' sütunu bulunamadı. Mevcut sütunlar: {list(raw_df.columns)}")
    url_col = cols["url"]
    label_col = cols.get("type") or cols.get("label")
    if label_col is None:
        raise KeyError(f"Veri setinde 'type' veya 'label' sütunu bulunamadı. Mevcut sütunlar: {list(raw_df.columns)}")

    df = raw_df[[url_col, label_col]].dropna().copy()
    df.columns = ["url", "raw_type"]
    df["url"] = df["url"].astype(str).str.strip()
    df = df[df["url"] != ""].drop_duplicates(subset=["url"]).copy()
    df["raw_type"] = df["raw_type"].astype(str).str.strip().str.lower()
    benign_tags = {"benign", "good", "legitimate", "0"}
    df["label"] = df["raw_type"].apply(lambda x: 0 if x in benign_tags else 1)
    df["root_domain"] = df["url"].apply(extract_root_domain)

    print(f"VERİ SETİ BAĞLANTISI: {DATASET_URL}")
    print(f"OKUNAN DOSYA        : {csv_path}")

    print("\n1. HAM VERİ SETİ ALT SINIF DAĞILIMI (Tekilleştirilmiş):")
    raw_dist_df = pd.DataFrame(
        [
            {"Alt Sınıf": k, "Adet": int(v), "Oran (%)": f"%{v / len(df) * 100:.2f}"}
            for k, v in df["raw_type"].value_counts().items()
        ]
    )
    show_table(raw_dist_df, index=False)

    # Alan adi bazli ayrik bolme -> Test kumesi dogal dagiliminda sabit kalir
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    train_idx, test_idx = next(sgkf.split(df, df["label"], groups=df["root_domain"]))

    train_raw_df = df.iloc[train_idx].copy()
    test_df = df.iloc[test_idx].copy().reset_index(drop=True)
    test_domains = set(test_df["root_domain"])

    # Kalibrasyon ornekleri test kumesiyle cakismiyorsa yalnizca egitime eklenir
    cal_df = get_calibration_dataset()
    cal_safe_for_train = cal_df[
        (~cal_df["root_domain"].isin(test_domains))
        & (~cal_df["url"].isin(train_raw_df["url"]))
    ].copy()
    train_before_df = pd.concat(
        [train_raw_df, cal_safe_for_train], ignore_index=True
    ).drop_duplicates(subset=["url"])

    # Dengeleme yalnizca egitim kumesine uygulanir (undersampling)
    n_minority = int(min((train_before_df["label"] == 0).sum(), (train_before_df["label"] == 1).sum()))
    train_after_df = (
        pd.concat(
            [
                train_before_df[train_before_df["label"] == 0].sample(n=n_minority, random_state=42),
                train_before_df[train_before_df["label"] == 1].sample(n=n_minority, random_state=42),
            ],
            ignore_index=True,
        )
        .sample(frac=1.0, random_state=42)
        .reset_index(drop=True)
    )

    overlap_before = len(set(train_before_df["root_domain"]).intersection(test_domains))
    overlap_after = len(set(train_after_df["root_domain"]).intersection(test_domains))
    assert overlap_before == 0 and overlap_after == 0, "Eğitim ve test arasında alan adı sızıntısı var!"

    summary_table = pd.DataFrame(
        [
            {
                "Veri Kümesi": "Ham Veri Seti (Tekilleştirilmiş)",
                "Toplam URL": len(df),
                "Benzersiz Alan Adı": df["root_domain"].nunique(),
                "Ortak Alan Adı": "-",
                "Güvenli (0)": format_dist(df, 0),
                "Zararlı (1)": format_dist(df, 1),
            },
            {
                "Veri Kümesi": "Eğitim (Dengeleme Öncesi)",
                "Toplam URL": len(train_before_df),
                "Benzersiz Alan Adı": train_before_df["root_domain"].nunique(),
                "Ortak Alan Adı": overlap_before,
                "Güvenli (0)": format_dist(train_before_df, 0),
                "Zararlı (1)": format_dist(train_before_df, 1),
            },
            {
                "Veri Kümesi": "Eğitim (Dengeleme Sonrası)",
                "Toplam URL": len(train_after_df),
                "Benzersiz Alan Adı": train_after_df["root_domain"].nunique(),
                "Ortak Alan Adı": overlap_after,
                "Güvenli (0)": format_dist(train_after_df, 0),
                "Zararlı (1)": format_dist(train_after_df, 1),
            },
            {
                "Veri Kümesi": "Test (Doğal Dağılım - Sabit)",
                "Toplam URL": len(test_df),
                "Benzersiz Alan Adı": test_df["root_domain"].nunique(),
                "Ortak Alan Adı": "-",
                "Güvenli (0)": format_dist(test_df, 0),
                "Zararlı (1)": format_dist(test_df, 1),
            },
        ]
    )

    print("\n2. EĞİTİM / TEST KÜMELERİ, ALAN ADI SAYILARI VE SINIF DAĞILIMLARI:")
    print(
        f"   Not: {len(cal_df)} kalibrasyon URL'sinden {len(cal_safe_for_train)} adedi "
        "test kümesiyle çakışmadığı için yalnızca eğitim kümesine eklendi."
    )
    show_table(summary_table, index=False)

    # Oznitelik cikarimi (Yonlendirme takibi kapali - Baseline)
    X_train_before = pd.DataFrame(
        [extract_url_features(u, check_redirects=False) for u in train_before_df["url"]]
    )
    y_train_before = train_before_df["label"].astype(int).values

    X_train_after = pd.DataFrame(
        [extract_url_features(u, check_redirects=False) for u in train_after_df["url"]]
    )
    y_train_after = train_after_df["label"].astype(int).values

    X_test = pd.DataFrame([extract_url_features(u, check_redirects=False) for u in test_df["url"]])
    y_test = test_df["label"].astype(int).values
    feature_names = list(X_test.columns)

    scenarios = [
        ("Dengeleme Öncesi", X_train_before, y_train_before),
        ("Dengeleme Sonrası", X_train_after, y_train_after),
    ]

    comparison_rows = []
    cm_tables = {}
    best_balanced_model = None
    best_balanced_name = ""
    best_balanced_f1 = -1.0

    for scenario_name, X_tr, y_tr in scenarios:
        models = {
            "Random Forest": RandomForestClassifier(n_estimators=150, n_jobs=-1, random_state=42),
            "XGBoost": XGBClassifier(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.1,
                n_jobs=-1,
                eval_metric="logloss",
                random_state=42,
            ),
        }
        for model_name, clf in models.items():
            clf.fit(X_tr, y_tr)
            y_pred = clf.predict(X_test)
            y_prob = clf.predict_proba(X_test)[:, 1]

            prec = precision_score(y_test, y_pred, pos_label=1, zero_division=0)
            rec = recall_score(y_test, y_pred, pos_label=1, zero_division=0)
            f1 = f1_score(y_test, y_pred, pos_label=1, zero_division=0)
            auc = roc_auc_score(y_test, y_prob)
            tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()

            comparison_rows.append(
                {
                    "Eğitim Durumu": scenario_name,
                    "Model": model_name,
                    "Precision": f"{prec:.4f}",
                    "Recall": f"{rec:.4f}",
                    "F1-Score": f"{f1:.4f}",
                    "ROC-AUC": f"{auc:.4f}",
                    "TP": int(tp),
                    "FP": int(fp),
                    "FN": int(fn),
                    "TN": int(tn),
                }
            )

            cm_tables[f"{scenario_name} — {model_name}"] = pd.DataFrame(
                [[int(tn), int(fp)], [int(fn), int(tp)]],
                index=["Gerçek: Güvenli (0)", "Gerçek: Zararlı (1)"],
                columns=["Tahmin: Güvenli (0)", "Tahmin: Zararlı (1)"],
            )

            if scenario_name == "Dengeleme Sonrası" and f1 >= best_balanced_f1:
                best_balanced_f1 = f1
                best_balanced_model = clf
                best_balanced_name = model_name

    comparison_table = pd.DataFrame(comparison_rows)
    print("\n3. DENGELEME ÖNCESİ VE SONRASI MODEL KARŞILAŞTIRMASI (AYNI DOĞAL TEST KÜMESİNDE):")
    show_table(comparison_table, index=False)

    print("\n4. KARIŞIKLIK MATRİSLERİ (CONFUSION MATRIX) — TÜM 4 MODEL:")
    for title, cm_df in cm_tables.items():
        print(f"\n>>> {title}")
        show_table(cm_df, index=True)

    y_pred_best = best_balanced_model.predict(X_test)
    print(f"\n5. DETAYLI SINIFLANDIRMA RAPORU — {best_balanced_name} (Dengeleme Sonrası, Doğal Test):")
    print(
        classification_report(
            y_test, y_pred_best, target_names=["Güvenli (0)", "Oltalama/Zararlı (1)"]
        )
    )

    model_path = get_model_output_path()
    joblib.dump({"model": best_balanced_model, "feature_names": feature_names}, model_path)
    print(f"6. Model kaydedildi: {model_path}")

    # SHAP: 1 Dogru (TP) + 1 Yanlis (FP; yoksa FN) siniflandirma ornegi
    print("\n7. SHAP (XAI) KARAR AÇIKLAMASI — 1 DOĞRU VE 1 YANLIŞ SINIFLANDIRMA ÖRNEĞİ:")
    explainer = shap.TreeExplainer(best_balanced_model)
    test_probs = best_balanced_model.predict_proba(X_test)[:, 1]

    tp_candidates = np.where((y_test == 1) & (y_pred_best == 1) & (test_probs > 0.85))[0]
    if len(tp_candidates) == 0:
        tp_candidates = np.where((y_test == 1) & (y_pred_best == 1))[0]

    fp_candidates = np.where((y_test == 0) & (y_pred_best == 1))[0]
    wrong_title = "ÖRNEK B — YANLIŞ SINIFLANDIRMA (False Positive / Yanlış Alarm)"
    if len(fp_candidates) == 0:
        fp_candidates = np.where((y_test == 1) & (y_pred_best == 0))[0]
        wrong_title = "ÖRNEK B — YANLIŞ SINIFLANDIRMA (False Negative / Kaçırılan Zararlı)"

    examples = []
    if len(tp_candidates) > 0:
        examples.append(("ÖRNEK A — DOĞRU SINIFLANDIRMA (True Positive / Doğru Yakalanan Zararlı)", int(tp_candidates[0])))
    if len(fp_candidates) > 0:
        examples.append((wrong_title, int(fp_candidates[0])))

    for title, idx in examples:
        u = test_df.iloc[idx]["url"]
        true_lbl = "Zararlı/Oltalama (1)" if y_test[idx] == 1 else "Güvenli (0)"
        pred_lbl = "Zararlı/Oltalama (1)" if y_pred_best[idx] == 1 else "Güvenli (0)"
        prob = round(float(test_probs[idx]) * 100, 2)

        X_s = X_test.iloc[[idx]]
        shap_c = get_positive_shap_values(explainer, X_s)
        x_row = X_s.iloc[0]

        contribs = [(fn, float(x_row[fn]), float(sv)) for fn, sv in zip(feature_names, shap_c)]
        top_pos = [c for c in sorted(contribs, key=lambda x: x[2], reverse=True) if c[2] > 0.005][:3]
        top_neg = [c for c in sorted(contribs, key=lambda x: x[2]) if c[2] < -0.005][:2]

        print(f"\n[{title}]")
        print(f"  URL           : {u}")
        print(f"  Gerçek Etiket : {true_lbl} | Model Tahmini: {pred_lbl} (Risk Olasılığı: %{prob})")

        rows_shap = [format_shap_row(fn, val, sv) for fn, val, sv in top_pos + top_neg]
        if rows_shap:
            show_table(pd.DataFrame(rows_shap), index=False)
        else:
            print("  Belirgin eşik üstü SHAP katkısı bulunamadı.")


if __name__ == "__main__":
    run_pipeline()

import re
import pandas as pd
import numpy as np


def detect_column_type(series):
    clean = series.dropna()
    if len(clean) == 0:
        return "unknown"
    if pd.api.types.is_bool_dtype(clean):
        return "boolean"
    if pd.api.types.is_numeric_dtype(clean):
        return "numeric"
    if pd.api.types.is_datetime64_any_dtype(clean):
        return "datetime"
    sample = clean.astype(str).head(30)
    date_like = sample.str.contains(r"\d{1,4}[-/]\d{1,2}[-/]\d{1,4}", regex=True).mean()
    if date_like > 0.8:
        parsed = pd.to_datetime(sample, errors="coerce")
        if parsed.notna().mean() > 0.8:
            return "datetime"
    unique_ratio = clean.nunique() / max(len(clean), 1)
    if unique_ratio < 0.3 or clean.nunique() <= 20:
        return "categorical"
    return "string"


def make_json_value(value):
    if pd.isna(value):
        return None
    if isinstance(value, np.generic):
        return value.item()
    if hasattr(value, "isoformat"):
        try:
            return value.isoformat()
        except Exception:
            pass
    return value


def get_basic_stats(series):
    clean = series.dropna()
    stats = {
        "count": int(series.shape[0]),
        "non_null_count": int(clean.shape[0]),
        "null_count": int(series.isna().sum()),
        "null_pct": float(series.isna().mean() * 100),
        "unique_count": int(clean.nunique())
    }
    if len(clean) == 0:
        return stats
    if pd.api.types.is_numeric_dtype(clean):
        stats.update({
            "min": make_json_value(clean.min()),
            "max": make_json_value(clean.max()),
            "mean": make_json_value(clean.mean()),
            "median": make_json_value(clean.median()),
            "std": make_json_value(clean.std())
        })
    mode = clean.mode()
    stats["mode"] = make_json_value(mode.iloc[0]) if len(mode) else None
    return stats


def get_distribution(series):
    clean = series.dropna()
    if len(clean) == 0:
        return []
    if pd.api.types.is_numeric_dtype(clean):
        bins = min(10, max(3, int(np.sqrt(len(clean)))))
        counts, edges = np.histogram(clean.astype(float), bins=bins)
        values = []
        for i in range(len(counts)):
            values.append({
                "bin_start": float(edges[i]),
                "bin_end": float(edges[i + 1]),
                "count": int(counts[i])
            })
        return values
    counts = clean.astype(str).value_counts().head(20)
    return [{"value": str(idx), "count": int(value)} for idx, value in counts.items()]


def detect_semantic_type(series, column_name):
    name = str(column_name).lower()
    clean = series.dropna().astype(str)
    keywords = {
        "email": ["email", "e_mail", "mail"],
        "phone": ["phone", "mobile", "contact"],
        "ssn": ["ssn", "social_security"],
        "zipcode": ["zip", "postal", "postcode"],
        "date": ["date", "dob", "time", "created", "updated"],
        "id": ["id", "identifier", "key"],
        "name": ["name", "first", "last"],
        "url": ["url", "website", "link"]
    }
    for semantic_type, words in keywords.items():
        if any(word in name for word in words):
            return semantic_type
    if len(clean) == 0:
        return "general"
    sample = clean.head(100)
    email_rate = sample.str.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$").mean()
    phone_rate = sample.str.match(r"^[\d\-\+\(\)\s]{7,}$").mean()
    zip_rate = sample.str.match(r"^\d{5}(-\d{4})?$").mean()
    if email_rate > 0.8:
        return "email"
    if phone_rate > 0.8:
        return "phone"
    if zip_rate > 0.8:
        return "zipcode"
    return "general"


def profile_dataframe(df):
    profile = {}
    row_count = int(len(df))
    for col in df.columns:
        series = df[col]
        basic_stats = get_basic_stats(series)
        profile[col] = {
            "data_type": detect_column_type(series),
            "semantic_type": detect_semantic_type(series, col),
            "basic_stats": basic_stats,
            "distribution": get_distribution(series),
            "unique_count": basic_stats.get("unique_count", 0),
            "row_count": row_count
        }
    return profile

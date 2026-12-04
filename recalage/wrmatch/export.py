"""Exports du résultat : CSV, Excel, GeoJSON."""
from __future__ import annotations

import io
import json

import pandas as pd

from .pipeline import MatchResult


def _plain(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[c]):
            df[c] = df[c].dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ").str.replace(r"\d{3}Z$", "Z", regex=True)
    return df


def to_csv(result: MatchResult) -> bytes:
    return _plain(result.table).to_csv(index=False).encode("utf-8")


def to_excel(result: MatchResult) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        _plain(result.table).to_excel(xw, sheet_name="images", index=False)
        result.by_street().to_excel(xw, sheet_name="par rue", index=False)
    return buf.getvalue()


def to_geojson(result: MatchResult) -> bytes:
    """Points recalés (avec la position GPS d'origine en propriété)."""
    feats = []
    for r in _plain(result.table).to_dict("records"):
        has_snap = pd.notna(r.get("snap_lat"))
        lon, lat = (r["snap_lon"], r["snap_lat"]) if has_snap else (r["lon"], r["lat"])
        props = {k: (None if isinstance(v, float) and pd.isna(v) else v) for k, v in r.items()}
        feats.append({"type": "Feature", "geometry": {"type": "Point", "coordinates": [lon, lat]}, "properties": props})
    return json.dumps({"type": "FeatureCollection", "features": feats}, ensure_ascii=False, default=str).encode("utf-8")

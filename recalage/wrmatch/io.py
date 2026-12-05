"""Import des résultats WebRecord.

Formats acceptés :
- ZIP exporté par WebRecord (images/*.jpg + captures.csv [+ captures.geojson]) ;
- ZIP ou dossier de JPEG géotagués sans CSV (positions lues dans l'EXIF) ;
- captures.csv ou captures.geojson seuls (pas d'aperçu des images) ;
- plusieurs de ces sources à la fois, par ex. les parties d'un export découpé
  (webrecord_…_part01de12_….zip, …) : voir merge().
"""
from __future__ import annotations

import io
import json
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import pandas as pd

REQUIRED = ["filename", "lat", "lon"]
IMG_EXT = (".jpg", ".jpeg")


@dataclass
class Dataset:
    """Captures (une ligne par image) + accès aux octets des images."""
    df: pd.DataFrame
    source: str
    _image_loader: Callable[[str], bytes | None] | None = field(default=None, repr=False)

    def image_bytes(self, filename: str) -> bytes | None:
        return self._image_loader(filename) if self._image_loader else None

    @property
    def has_images(self) -> bool:
        return self._image_loader is not None

    def __len__(self) -> int:
        return len(self.df)


# --------------------------------------------------------------------- entrées

def merge(datasets: list[Dataset]) -> Dataset:
    """Réunit plusieurs jeux (parties d'un export découpé) en un seul, trié par date.

    Une image présente dans deux parties n'est gardée qu'une fois.
    """
    if not datasets:
        raise ValueError("Aucune donnée")
    if len(datasets) == 1:
        return datasets[0]
    df = pd.concat([d.df for d in datasets], ignore_index=True)
    df = (df.drop_duplicates("filename")
            .sort_values(["time", "filename"], na_position="last").reset_index(drop=True))
    loaders = [d._image_loader for d in datasets if d._image_loader]

    def loader(fn: str) -> bytes | None:
        for ld in loaders:
            if (b := ld(fn)) is not None:
                return b
        return None

    return Dataset(df, f"{len(datasets)} fichiers ({datasets[0].source}, …)", loader if loaders else None)


def load_path(path: str | Path) -> Dataset:
    p = Path(path)
    if p.is_dir():
        return _load_dir(p)
    return load_bytes(p.read_bytes(), p.name)


def load_bytes(data: bytes, name: str) -> Dataset:
    low = name.lower()
    if low.endswith(".zip"):
        return _load_zip(data, name)
    if low.endswith(".csv"):
        return Dataset(_normalize(pd.read_csv(io.BytesIO(data))), name)
    if low.endswith((".geojson", ".json")):
        return Dataset(_from_geojson(json.loads(data)), name)
    if low.endswith(IMG_EXT):
        df = _normalize(pd.DataFrame([_exif_row(Path(name).name, data)]).dropna(subset=["lat"]))
        return Dataset(df, name, lambda f: data if f == Path(name).name else None)
    raise ValueError(f"Format non reconnu : {name}")


def _load_zip(data: bytes, name: str) -> Dataset:
    zf = zipfile.ZipFile(io.BytesIO(data))
    names = [n for n in zf.namelist() if not n.endswith("/") and "__MACOSX" not in n]
    by_base = {Path(n).name: n for n in names if n.lower().endswith(IMG_EXT)}

    def loader(fn: str) -> bytes | None:
        member = by_base.get(Path(fn).name)
        return zf.read(member) if member else None

    csv = next((n for n in names if Path(n).name == "captures.csv"), None)
    gj = next((n for n in names if Path(n).name == "captures.geojson"), None)
    if csv:
        df = _normalize(pd.read_csv(io.BytesIO(zf.read(csv))))
    elif gj:
        df = _from_geojson(json.loads(zf.read(gj)))
    elif by_base:
        rows = [_exif_row(base, zf.read(m)) for base, m in sorted(by_base.items())]
        df = _normalize(pd.DataFrame(rows).dropna(subset=["lat"]))
    else:
        raise ValueError("ZIP sans captures.csv, captures.geojson ni images JPEG")
    return Dataset(df, name, loader if by_base else None)


def _load_dir(d: Path) -> Dataset:
    files = {f.name: f for f in d.rglob("*") if f.suffix.lower() in IMG_EXT}

    def loader(fn: str) -> bytes | None:
        f = files.get(Path(fn).name)
        return f.read_bytes() if f else None

    csvs = sorted(d.rglob("captures.csv"))  # plusieurs si les parties d'un export ont été décompressées ici
    if csvs:
        df = pd.concat([_normalize(pd.read_csv(c)) for c in csvs], ignore_index=True)
        df = (df.drop_duplicates("filename")
                .sort_values(["time", "filename"], na_position="last").reset_index(drop=True))
    else:
        rows = [_exif_row(n, f.read_bytes()) for n, f in sorted(files.items())]
        df = _normalize(pd.DataFrame(rows).dropna(subset=["lat"]))
    return Dataset(df, str(d), loader if files else None)


# --------------------------------------------------------------------- normalisation

def _normalize(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Colonnes manquantes : {', '.join(missing)}")
    df = df.copy()
    df["filename"] = df["filename"].astype(str).map(lambda s: Path(s).name)
    for c in ("lat", "lon", "alt", "accuracy_m", "speed_mps", "heading_deg"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in ("speed_mps", "heading_deg", "accuracy_m"):
        if c not in df.columns:
            df[c] = float("nan")
    if "time_iso" in df.columns:
        df["time"] = pd.to_datetime(df["time_iso"], errors="coerce", utc=True)
    elif "time" in df.columns:
        df["time"] = pd.to_datetime(df["time"], errors="coerce", utc=True)
    else:
        df["time"] = pd.NaT
    df = df.dropna(subset=["lat", "lon"])
    df = df.sort_values(["time", "filename"], na_position="last").reset_index(drop=True)
    return df


def _from_geojson(gj: dict) -> pd.DataFrame:
    rows = []
    for f in gj.get("features", []):
        g = f.get("geometry") or {}
        if g.get("type") != "Point":
            continue
        props = dict(f.get("properties") or {})
        lon, lat = g["coordinates"][:2]
        rows.append({
            "filename": props.get("filename", f"point_{len(rows):05d}"),
            "lat": lat, "lon": lon,
            "time_iso": props.get("time"),
            "speed_mps": props.get("speed"),
            "heading_deg": props.get("heading"),
            "accuracy_m": props.get("accuracy"),
        })
    return _normalize(pd.DataFrame(rows))


def _exif_row(name: str, data: bytes) -> dict:
    """Position, cap, vitesse et date depuis l'EXIF GPS d'un JPEG."""
    from PIL import Image

    row = {"filename": name, "lat": None, "lon": None}
    try:
        exif = Image.open(io.BytesIO(data)).getexif()
        gps = exif.get_ifd(0x8825)
    except Exception:
        return row
    if not gps or 2 not in gps or 4 not in gps:
        return row

    def deg(v):
        d, m, s = (float(x) for x in v)
        return d + m / 60 + s / 3600

    row["lat"] = deg(gps[2]) * (-1 if gps.get(1) == "S" else 1)
    row["lon"] = deg(gps[4]) * (-1 if gps.get(3) == "W" else 1)
    if 6 in gps:
        row["alt"] = float(gps[6]) * (-1 if gps.get(5) == 1 else 1)
    if 17 in gps:
        row["heading_deg"] = float(gps[17])
    elif 15 in gps:
        row["heading_deg"] = float(gps[15])
    if 13 in gps:
        unit = {"K": 1 / 3.6, "M": 0.44704, "N": 0.514444}.get(gps.get(12, "K"), 1 / 3.6)
        row["speed_mps"] = float(gps[13]) * unit
    if 31 in gps:
        row["accuracy_m"] = float(gps[31])
    if 29 in gps and 7 in gps:
        h, mi, s = (float(x) for x in gps[7])
        row["time_iso"] = f"{gps[29].replace(':', '-')}T{int(h):02d}:{int(mi):02d}:{s:06.3f}Z"
    return row

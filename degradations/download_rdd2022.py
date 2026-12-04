"""Télécharge RDD2022 (CRDDC'2022) depuis FigShare et extrait les pays choisis.

Les liens S3 du dépôt sekilab renvoient 403 : on utilise l'archive FigShare
(13,3 Go, un seul ZIP). Le téléchargement reprend là où il s'est arrêté.

    python download_rdd2022.py                       # pays par défaut
    python download_rdd2022.py --countries Japan India
    python download_rdd2022.py --countries all

Source : https://figshare.com/articles/dataset/21431547 (citer l'article ci-dessous)
Arya et al., « RDD2022: A multi-national image dataset for automatic road damage detection », Geoscience Data Journal, 2024.
"""
from __future__ import annotations

import argparse
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

URL = "https://ndownloader.figshare.com/files/38030910"
SIZE = 13_264_172_619
ALL_COUNTRIES = ["Japan", "India", "Czech", "United_States", "China_MotorBike", "China_Drone", "Norway"]
# Norway : 9,9 Go d'images très larges (3650×2035) ; China_Drone : vue aérienne, pas
# une caméra embarquée. Exclus par défaut, car éloignés des images WebRecord.
DEFAULT_COUNTRIES = ["Japan", "India", "Czech", "United_States", "China_MotorBike"]

HERE = Path(__file__).resolve().parent


def download(dest: Path, chunk: int = 8 << 20) -> None:
    part = dest.with_suffix(".zip.part")
    if dest.exists() and dest.stat().st_size == SIZE:
        print(f"Déjà téléchargé : {dest}")
        return
    done = part.stat().st_size if part.exists() else 0
    while done < SIZE:
        req = urllib.request.Request(URL, headers={"Range": f"bytes={done}-", "User-Agent": "rdd-downloader"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r, open(part, "ab") as f:
                if r.status != 206 and done:
                    raise RuntimeError("le serveur ne gère pas la reprise")
                t0, d0 = time.time(), done
                while buf := r.read(chunk):
                    f.write(buf)
                    done += len(buf)
                    rate = (done - d0) / max(time.time() - t0, 1e-3) / 1e6
                    print(f"\r{done / 1e9:6.2f} / {SIZE / 1e9:.2f} Go  {rate:5.1f} Mo/s", end="", flush=True)
        except Exception as exc:  # noqa: BLE001 - coupure réseau : on reprend
            print(f"\nInterrompu ({exc}), reprise dans 5 s…")
            time.sleep(5)
    print()
    part.rename(dest)


def _extract_train(z: zipfile.ZipFile, out: Path, country: str) -> int:
    """Extrait les fichiers <pays>/train/… d'une archive (quel que soit le préfixe)."""
    n = 0
    for m in z.infolist():
        if m.is_dir():
            continue
        parts = Path(m.filename).parts
        if country not in parts[:-1]:
            continue
        i = parts.index(country)
        if "train" not in parts[i + 1:-1]:
            continue
        target = out / Path(*parts[i:])
        n += 1
        if target.exists() and target.stat().st_size == m.file_size:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with z.open(m) as src, open(target, "wb") as dst:
            while buf := src.read(1 << 20):
                dst.write(buf)
    return n


def extract(zpath: Path, out: Path, countries: list[str]) -> None:
    # L'archive FigShare contient un ZIP par pays (stocké sans compression, donc lisible
    # directement sans l'extraire sur disque).
    with zipfile.ZipFile(zpath) as z:
        names = {Path(m.filename).stem: m for m in z.infolist() if m.filename.lower().endswith(".zip")}
        for country in countries:
            if country in names:
                with z.open(names[country]) as f, zipfile.ZipFile(f) as inner:
                    n = _extract_train(inner, out, country)
            else:
                n = _extract_train(z, out, country)
            print(f"{country:16s} {n} fichiers extraits dans {out / country}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--countries", nargs="+", default=DEFAULT_COUNTRIES,
                    help=f"pays à extraire ({', '.join(ALL_COUNTRIES)}) ou 'all'")
    ap.add_argument("--data", type=Path, default=HERE / "data", help="dossier de données")
    a = ap.parse_args()
    countries = ALL_COUNTRIES if a.countries == ["all"] else a.countries
    if bad := set(countries) - set(ALL_COUNTRIES):
        sys.exit(f"Pays inconnus : {bad}")
    a.data.mkdir(parents=True, exist_ok=True)
    zpath = a.data / "RDD2022.zip"
    download(zpath)
    extract(zpath, a.data / "RDD2022", countries)


if __name__ == "__main__":
    main()

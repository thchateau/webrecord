"""Point d'entrée unique pour les interfaces (Streamlit, CLI, API...)."""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable

import pandas as pd

from .damage import CLASSES, DAMAGE_COLUMNS
from .io import Dataset
from .matching import MatchParams, match_points, street_geometries
from .osm import StreetNetwork, fetch_network

DEFAULT_CACHE = Path.home() / ".cache" / "wrmatch" / "osm_tiles"

# Colonnes du tableau « image → rue » (ordre d'affichage / d'export).
TABLE_COLUMNS = [
    "filename", "street", "match_status", "snap_dist_m", "highway", "alt_street",
    "time", "lat", "lon", "snap_lat", "snap_lon", "heading_deg", "heading_diff_deg", "osm_way_id",
]


@dataclass
class MatchResult:
    table: pd.DataFrame          # une ligne par image
    network: StreetNetwork
    params: MatchParams
    detections: pd.DataFrame | None = None   # une ligne par boîte retenue (seuil appliqué)
    damage_conf: float | None = None

    @property
    def has_damage(self) -> bool:
        return self.detections is not None

    def with_damage(self, detections: pd.DataFrame, conf: float = 0.25) -> "MatchResult":
        """Ajoute les dégradations détectées (wrmatch.damage.detect_dataset), filtrées au seuil `conf`.

        Colonnes ajoutées au tableau : une par type de dégradation (nombre de boîtes),
        `n_degradations` et `degradations` (résumé lisible).
        """
        det = detections[detections["score"] >= conf].copy()
        street = self.table.set_index("filename")["street"]
        det.insert(1, "street", det["filename"].map(street))
        counts = (det.assign(col=det["code"].map(lambda c: CLASSES[c].column if c in CLASSES else c))
                  .pivot_table(index="filename", columns="col", values="score", aggfunc="size", fill_value=0)
                  .reindex(columns=DAMAGE_COLUMNS, fill_value=0))
        t = self.table.drop(columns=[c for c in [*DAMAGE_COLUMNS, "n_degradations", "degradations"]
                                     if c in self.table.columns])
        t = t.join(counts, on="filename")
        t[DAMAGE_COLUMNS] = t[DAMAGE_COLUMNS].fillna(0).astype(int)
        t["n_degradations"] = t[DAMAGE_COLUMNS].sum(axis=1)
        t["degradations"] = t.apply(_summary, axis=1)
        pos = t.columns.get_loc("match_status") + 1   # après le statut, pour l'affichage
        cols = list(t.columns)
        for c in ["degradations", "n_degradations", *DAMAGE_COLUMNS][::-1]:
            cols.remove(c)
            cols.insert(pos, c)
        return replace(self, table=t[cols], detections=det.reset_index(drop=True), damage_conf=conf)

    def by_street(self) -> pd.DataFrame:
        """Synthèse par rue : nombre d'images, première/dernière image, et dégradations si détectées."""
        t = self.table.dropna(subset=["street"])
        base = ["street", "n_images", "first_image", "last_image", "mean_dist_m"]
        if t.empty:
            return pd.DataFrame(columns=base + (["n_images_degradees", *DAMAGE_COLUMNS] if self.has_damage else []))
        g = t.groupby("street", sort=False)
        df = pd.DataFrame({
            "n_images": g.size(),
            "first_image": g["filename"].first(),
            "last_image": g["filename"].last(),
            "mean_dist_m": g["snap_dist_m"].mean().round(1),
        })
        sort = ["n_images"]
        if self.has_damage:
            df["n_images_degradees"] = g["n_degradations"].apply(lambda s: int((s > 0).sum()))
            df["part_degradee_pct"] = (100 * df["n_images_degradees"] / df["n_images"]).round(0).astype(int)
            for c in DAMAGE_COLUMNS:
                df[c] = g[c].sum()
            df["degradations"] = df.apply(_summary, axis=1)
            sort = ["n_images_degradees", "n_images"]
        return df.reset_index().sort_values(sort, ascending=False, kind="stable").reset_index(drop=True)

    def streets_for_map(self) -> list[dict]:
        return street_geometries(self.network, self.params)

    def stats(self) -> dict:
        t = self.table
        return {
            "images": len(t),
            "recalées": int(t["street"].notna().sum()),
            "ambiguës": int((t["match_status"] == "ambigu").sum()),
            "sans rue": int(t["street"].isna().sum()),
            "rues distinctes": int(t["street"].nunique()),
            "distance médiane (m)": round(float(t["snap_dist_m"].median()), 1) if t["snap_dist_m"].notna().any() else None,
            **({"images dégradées": int((t["n_degradations"] > 0).sum())} if self.has_damage else {}),
        }


def get_network(
    dataset: Dataset,
    params: MatchParams,
    cache_dir: str | Path | None = DEFAULT_CACHE,
    progress: Callable[[int, int], None] | None = None,
) -> StreetNetwork:
    return fetch_network(
        dataset.df["lat"], dataset.df["lon"],
        margin_m=params.max_distance_m + 30, cache_dir=cache_dir, progress=progress,
    )


def run_matching(
    dataset: Dataset,
    params: MatchParams | None = None,
    network: StreetNetwork | None = None,
    cache_dir: str | Path | None = DEFAULT_CACHE,
    progress: Callable[[int, int], None] | None = None,
) -> MatchResult:
    params = params or MatchParams()
    if network is None:
        network = get_network(dataset, params, cache_dir, progress)
    table = match_points(dataset.df, network, params)
    cols = [c for c in TABLE_COLUMNS if c in table.columns] + [c for c in table.columns if c not in TABLE_COLUMNS]
    return MatchResult(table[cols], network, params)


def _summary(row) -> str:
    """« 2 fissures longitudinales, 1 nid de poule » à partir des colonnes de comptage."""
    parts = []
    for c in CLASSES.values():
        n = int(row.get(c.column, 0) or 0)
        if n:
            parts.append(f"{n} {c.label if n == 1 else c.plural}")
    return ", ".join(parts)

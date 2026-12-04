"""Point d'entrée unique pour les interfaces (Streamlit, CLI, API...)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import pandas as pd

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

    def by_street(self) -> pd.DataFrame:
        """Synthèse par rue : nombre d'images, première/dernière image."""
        t = self.table.dropna(subset=["street"])
        if t.empty:
            return pd.DataFrame(columns=["street", "n_images", "first_image", "last_image", "mean_dist_m"])
        g = t.groupby("street", sort=False)
        return (
            pd.DataFrame({
                "n_images": g.size(),
                "first_image": g["filename"].first(),
                "last_image": g["filename"].last(),
                "mean_dist_m": g["snap_dist_m"].mean().round(1),
            })
            .reset_index()
            .sort_values("n_images", ascending=False, kind="stable")
            .reset_index(drop=True)
        )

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

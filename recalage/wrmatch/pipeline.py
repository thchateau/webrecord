"""Point d'entrée unique pour les interfaces (Streamlit, CLI, API...)."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable

import pandas as pd

from .damage import CLASSES, DamageClass, class_of
from .io import Dataset
from .matching import MatchParams, match_points, street_geometries
from .osm import StreetNetwork, fetch_network
from .segments import build_segments, condition_of, damage_index, score_of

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
    segments: pd.DataFrame | None = None     # géométrie des segments (with_segments)
    segment_length_m: float | None = None
    min_images: int = 3                      # en dessous : segment « peu fiable »
    classes: list[DamageClass] = field(default_factory=lambda: list(CLASSES.values()))  # classes du modèle
    weights: dict[str, float] = field(default_factory=dict)   # poids par code, remplace DamageClass.weight

    @property
    def has_damage(self) -> bool:
        return self.detections is not None

    @property
    def damage_columns(self) -> list[str]:
        """Colonnes de comptage, une par classe du modèle."""
        return [c.column for c in self.classes]

    @property
    def effective_weights(self) -> dict[str, float]:
        """Poids utilisés pour le score, par code de classe."""
        return {c.code: self.weights.get(c.code, c.weight) for c in self.classes}

    def with_damage(self, detections: pd.DataFrame, conf: float = 0.25,
                    classes: list[DamageClass] | None = None) -> "MatchResult":
        """Ajoute les dégradations détectées (wrmatch.damage.detect_dataset), filtrées au seuil `conf`.

        `classes` : classes du modèle (DamageDetector.classes) ; par défaut, celles du
        modèle RDD2022 complétées des codes présents dans `detections`.
        Colonnes ajoutées au tableau : une par classe (nombre de boîtes),
        `n_degradations` et `degradations` (résumé lisible).
        """
        if classes is None:
            classes = list(CLASSES.values())
            classes += [class_of(c) for c in dict.fromkeys(detections["code"]) if c not in CLASSES]
        classes = list(classes)
        cols_d = [c.column for c in classes]
        col_of = {c.code: c.column for c in classes}
        det = detections[detections["score"] >= conf].copy()
        street = self.table.set_index("filename")["street"]
        det.insert(1, "street", det["filename"].map(street))
        counts = (det.assign(col=det["code"].map(lambda c: col_of.get(c, c)))
                  .pivot_table(index="filename", columns="col", values="score", aggfunc="size", fill_value=0)
                  .reindex(columns=cols_d, fill_value=0))
        old = self.damage_columns if self.has_damage else []
        t = self.table.drop(columns=[c for c in [*old, *cols_d, "n_degradations", "degradations"]
                                     if c in self.table.columns])
        t = t.join(counts, on="filename")
        t[cols_d] = t[cols_d].fillna(0).astype(int)
        t["n_degradations"] = t[cols_d].sum(axis=1)
        t["degradations"] = t.apply(lambda r: _summary(r, classes), axis=1) if len(t) else ""
        pos = t.columns.get_loc("match_status") + 1   # après le statut, pour l'affichage
        cols = list(t.columns)
        for c in ["degradations", "n_degradations", *cols_d][::-1]:
            cols.remove(c)
            cols.insert(pos, c)
        return replace(self, table=t[cols], detections=det.reset_index(drop=True), damage_conf=conf,
                       classes=classes)

    def with_segments(self, length_m: float = 100.0, weights: dict[str, float] | None = None,
                      min_images: int | None = None) -> "MatchResult":
        """Découpe les rues parcourues en segments d'environ `length_m` (voir wrmatch.segments).

        Ajoute au tableau `segment_id` et `segment` (libellé). `weights` : poids par
        code de dégradation pour le score (défaut : DamageClass.weight de chaque classe).
        `min_images` : nombre d'images en dessous duquel le score d'un segment est
        marqué peu fiable (colonne `fiable` de by_segment ; défaut 3).
        """
        segs, ids = build_segments(self.table, self.network, self.params.highway_classes, length_m)
        t = self.table.drop(columns=[c for c in ("segment_id", "segment") if c in self.table.columns])
        pos = t.columns.get_loc("street") + 1
        t.insert(pos, "segment_id", ids)
        t.insert(pos + 1, "segment", ids.map(segs.set_index("segment_id")["segment"]) if len(segs) else None)
        return replace(self, table=t, segments=segs, segment_length_m=length_m,
                       weights=dict(self.weights if weights is None else weights),
                       min_images=self.min_images if min_images is None else int(min_images))

    def _damage_stats(self, g, n_images: pd.Series) -> pd.DataFrame:
        """Colonnes de dégradations et score pour un groupby du tableau (par rue ou par segment)."""
        df = pd.DataFrame(index=n_images.index)
        df["n_images_degradees"] = g["n_degradations"].apply(lambda s: int((s > 0).sum())).reindex(df.index).fillna(0).astype(int)
        df["part_degradee_pct"] = (100 * df["n_images_degradees"] / n_images.where(n_images > 0)).round(0)
        for c in self.damage_columns:
            df[c] = g[c].sum().reindex(df.index).fillna(0).astype(int)
        df["degradations"] = df.apply(lambda r: _summary(r, self.classes), axis=1) if len(df) else ""
        df["indice"] = damage_index(df, n_images, self.weights, self.classes).round(2)
        df["score"] = score_of(df["indice"])
        df["etat"] = df["score"].map(lambda v: condition_of(v).label)
        return df

    def by_segment(self) -> pd.DataFrame:
        """Une ligne par segment : images, fiabilité, dégradations, indice pondéré, score 0–100 et état.

        `fiable` : au moins `min_images` images (un score sur 1 ou 2 images est très
        incertain). Trié : segments fiables du plus dégradé au meilleur, puis peu
        fiables, puis non couverts.
        """
        if self.segments is None:
            raise ValueError("appeler d'abord with_segments()")
        segs = self.segments.set_index("segment_id")
        t = self.table.dropna(subset=["segment_id"])
        g = t.groupby("segment_id")
        df = segs[["street", "segment", "start_m", "end_m", "length_m"]].copy()
        df["n_images"] = g.size().reindex(df.index).fillna(0).astype(int)
        df["fiable"] = df["n_images"] >= max(1, self.min_images)
        df["first_image"] = g["filename"].first().reindex(df.index)
        if self.has_damage:
            df = df.join(self._damage_stats(g, df["n_images"]))
        else:
            df["etat"] = df["n_images"].map(lambda n: "non couvert" if n == 0 else "")
        df["path"] = segs["path"]
        df = df.reset_index()
        if self.has_damage:
            df = df.sort_values(["fiable", "score", "n_images"], ascending=[False, True, False],
                                na_position="last", kind="stable")
            df = pd.concat([df[df["n_images"] > 0], df[df["n_images"] == 0]])   # non couverts à la fin
        return df.reset_index(drop=True)

    def by_street(self) -> pd.DataFrame:
        """Synthèse par rue : nombre d'images, première/dernière image, et dégradations si détectées."""
        t = self.table.dropna(subset=["street"])
        base = ["street", "n_images", "first_image", "last_image", "mean_dist_m"]
        if t.empty:
            return pd.DataFrame(columns=base + (["n_images_degradees", *self.damage_columns] if self.has_damage else []))
        g = t.groupby("street", sort=False)
        df = pd.DataFrame({
            "n_images": g.size(),
            "first_image": g["filename"].first(),
            "last_image": g["filename"].last(),
            "mean_dist_m": g["snap_dist_m"].mean().round(1),
        })
        sort = ["n_images"]
        if self.has_damage:
            df = df.join(self._damage_stats(g, df["n_images"]))
            df["part_degradee_pct"] = df["part_degradee_pct"].astype(int)
            df = df.reset_index().sort_values(["score", "n_images"], ascending=[True, False], kind="stable")
            return df.reset_index(drop=True)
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


def _summary(row, classes: list[DamageClass]) -> str:
    """« 2 fissures longitudinales, 1 nid de poule » à partir des colonnes de comptage."""
    parts = []
    for c in classes:
        n = int(row.get(c.column, 0) or 0)
        if n:
            parts.append(f"{n} {c.label if n == 1 else c.plural}")
    return ", ".join(parts)

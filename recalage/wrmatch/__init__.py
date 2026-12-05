"""wrmatch : recalage sur les rues OSM des images géolocalisées WebRecord.

Le paquet est indépendant de toute interface : Streamlit (apps/streamlit_app.py),
la ligne de commande (python -m wrmatch) ou une future API web utilisent
uniquement les fonctions de `wrmatch.pipeline`.
"""
from .io import Dataset, load_path, load_bytes
from .matching import MatchParams
from .osm import StreetNetwork, fetch_network, load_osm_file
from .pipeline import MatchResult, run_matching
from .segments import DEFAULT_WEIGHTS

__all__ = [
    "Dataset", "load_path", "load_bytes",
    "MatchParams", "StreetNetwork", "fetch_network", "load_osm_file",
    "MatchResult", "run_matching", "DEFAULT_WEIGHTS",
]
__version__ = "0.1.0"

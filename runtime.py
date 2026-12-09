"""Infraestructura común: entorno, caché de modelos entre archivos, modelos de HF y memoria de MLX."""
import logging
import os
import sys
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


def configure() -> None:
    """Desactiva la telemetría de huggingface_hub. Llamar antes de importar los modelos."""
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")


@dataclass
class RuntimeResources:
    """Modelos ya cargados y embeddings de muestras, compartidos entre archivos (modo carpeta)."""
    vad_model: Any = None
    diarizer: Any = None
    transcriber: Any = None
    embedder: Any = None
    sample_embeddings: dict[tuple[str, float], np.ndarray] = field(default_factory=dict)


def resolve_hf_model(repo_id: str) -> str:
    """Carpeta local del modelo. Solo usa la red si no está en la caché (la primera vez)."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        return snapshot_download(repo_id, local_files_only=True)
    except LocalEntryNotFoundError:
        logger.info("Descargando modelo %s (solo la primera vez)...", repo_id)
        return snapshot_download(repo_id)


def is_cached(repo_id: str) -> bool:
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        snapshot_download(repo_id, local_files_only=True)
        return True
    except LocalEntryNotFoundError:
        return False


def release_memory() -> None:
    """Vacía la caché de buffers de MLX (si MLX ya está cargado; no lo importa)."""
    mx = sys.modules.get("mlx.core")
    if mx is not None:
        mx.clear_cache()


@contextmanager
def cache_limit(gigabytes: float):
    """Limita la caché de buffers de MLX dentro del bloque.

    MLX guarda los buffers que libera para reutilizarlos; con arrays de tamaño
    variable (trozos de audio, tramos de voz) la caché crece sin parar (6,7 GB
    medidos). Con el límite, la salida y la velocidad no cambian.
    """
    import mlx.core as mx

    previous = mx.set_cache_limit(int(gigabytes * 1e9))
    try:
        yield
    finally:
        mx.set_cache_limit(previous)
        mx.clear_cache()


def metal_available() -> bool:
    try:
        import mlx.core as mx
        return bool(mx.metal.is_available())
    except (ImportError, AttributeError):
        return False

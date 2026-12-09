"""Tests de infraestructura: memoria de MLX, modelos offline-first y privacidad."""
import os

import runtime


def test_cache_limit_is_restored_and_cache_emptied():
    import mlx.core as mx

    before = mx.set_cache_limit(123_000_000)
    with runtime.cache_limit(0.25):
        assert mx.set_cache_limit(250_000_000) == 250_000_000
    assert mx.set_cache_limit(before) == 123_000_000
    assert mx.get_cache_memory() == 0


def test_models_resolve_locally_and_download_only_if_missing(monkeypatch):
    import huggingface_hub
    from huggingface_hub.errors import LocalEntryNotFoundError

    calls = []

    def fake_snapshot(repo_id, local_files_only=False):
        calls.append((repo_id, local_files_only))
        if local_files_only and repo_id == "org/nuevo":
            raise LocalEntryNotFoundError("no está en caché")
        return f"/cache/{repo_id}"

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot)
    assert runtime.resolve_hf_model("org/cacheado") == "/cache/org/cacheado"
    assert calls == [("org/cacheado", True)]  # sin red
    assert runtime.resolve_hf_model("org/nuevo") == "/cache/org/nuevo"
    assert calls[-1] == ("org/nuevo", False)


def test_runtime_env_disables_telemetry(monkeypatch):
    monkeypatch.delenv("HF_HUB_DISABLE_TELEMETRY", raising=False)
    runtime.configure()
    assert os.environ["HF_HUB_DISABLE_TELEMETRY"] == "1"

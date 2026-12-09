"""Tests del CLI: argumentos, búsqueda de archivos y modo carpeta."""
import pytest

import main


def test_defaults_and_removed_flags():
    args = main.build_parser().parse_args(["audio.mp3"])
    assert (args.output, args.sim_threshold, args.no_vad, args.mode, args.glossary) == \
        ("output", 0.6, False, "clean", None)
    for removed in ["--demucs", "--no-denoise", "--analyze-only", "--model"]:
        with pytest.raises(SystemExit):
            main.build_parser().parse_args(["audio.mp3", removed])


def test_find_input_files_filters_and_sorts(tmp_path):
    for name in ["b.mp4", "a.m4a", "notas.txt"]:
        (tmp_path / name).write_bytes(b"")
    (tmp_path / "speakers").mkdir()
    assert [p.split("/")[-1] for p in main._find_input_files(str(tmp_path))] == ["a.m4a", "b.mp4"]


def test_folder_mode_continues_after_failure_and_exits_1(monkeypatch, tmp_path):
    (tmp_path / "input" / "speakers").mkdir(parents=True)
    for name in ["a.mp3", "b.mp3", "glossary.txt"]:
        (tmp_path / "input" / name).write_bytes(b"")
    monkeypatch.chdir(tmp_path)
    processed = []

    def fake_run(config):
        processed.append((config.audio_path.split("/")[-1], config.samples_dir,
                          config.glossary_path))
        if config.audio_path.endswith("a.mp3"):
            raise RuntimeError("fallo simulado")

    monkeypatch.setattr(main, "run_full_pipeline", fake_run)
    with pytest.raises(SystemExit) as exc:
        main.run_pipeline(main.build_parser().parse_args([]))
    assert exc.value.code == 1
    assert processed == [("a.mp3", "input/speakers", "input/glossary.txt"),
                         ("b.mp3", "input/speakers", "input/glossary.txt")]

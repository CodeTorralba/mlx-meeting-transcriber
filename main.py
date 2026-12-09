"""CLI para transcripción con diarización.

Uso:
    python main.py                              # Modo carpeta: input/ → output/
    python main.py audio.mp3                    # Archivo específico
    python main.py audio.mp3 --samples input/speakers/ --lang es --speakers 3
    python main.py audio.mp3 --glossary input/glossary.txt
    python main.py --help
"""
import argparse
import logging
import os
import sys

from runtime import configure as _configure_runtime

_configure_runtime()  # antes de importar las librerías de modelos

from asr import TRANSCRIPT_MODES
from diarization import MAX_SPEAKERS
from pipeline import PipelineConfig, run_full_pipeline
from runtime import RuntimeResources
from speaker_id import DEFAULT_THRESHOLD

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".mp3", ".wav", ".m4a", ".ogg", ".flac", ".webm", ".aac",
                        ".mp4", ".mkv", ".avi", ".mov"}
INPUT_DIR = "input"
OUTPUT_DIR = "output"
GLOSSARY_FILE = "glossary.txt"

# Loggers de terceros que se silencian (a WARNING) fuera de --verbose
THIRD_PARTY_LOGGERS = [
    "mlx_audio", "transformers", "httpx", "httpcore", "httpx2", "httpcore2",
    "huggingface_hub", "urllib3", "filelock",
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Transcribe audio con identificacion de hablantes.",
        epilog=(
            "Ejemplos de uso:\n"
            "  python main.py                              # Modo carpeta\n"
            "  python main.py input/debate.mp3\n"
            "  python main.py input/debate.mp3 --samples input/speakers/ --lang es\n"
            "  python main.py input/debate.mp3 --speakers 3\n"
            "  python main.py input/debate.mp3 --glossary input/glossary.txt\n"
            "\n"
            "Formatos: mp3, wav, m4a, ogg, flac, webm, aac, mp4, mkv, avi, mov\n"
            "\n"
            "Modo carpeta:\n"
            "  Sin archivo, procesa todo input/ y escribe en output/.\n"
            "  Las muestras de voz de input/speakers/ y el glosario input/glossary.txt\n"
            "  se usan automaticamente si existen.\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("audio", nargs="?", default=None,
                        help="Archivo de audio/video (si se omite: modo carpeta input/ -> output/)")
    parser.add_argument("--samples", default=None,
                        help="Directorio con muestras de voz (un archivo por hablante)")
    parser.add_argument("--lang", default=None, choices=["es", "en"],
                        help="Idioma del audio (por defecto: auto-deteccion)")
    parser.add_argument("--speakers", type=int, default=None,
                        help=f"Numero de hablantes, 1-{MAX_SPEAKERS} (por defecto: auto-deteccion)")
    parser.add_argument("--mode", default="clean", choices=TRANSCRIPT_MODES, dest="mode",
                        help="clean: sin muletillas ni repeticiones, sobre todo en ingles "
                             "(en castellano apenas cambia); verbatim: literal")
    parser.add_argument("--glossary", default=None,
                        help="Fichero de correcciones fijas, una por linea: 'incorrecto => correcto'")
    parser.add_argument("--output", default=OUTPUT_DIR,
                        help="Directorio de salida (por defecto: output/)")
    parser.add_argument("--sim-threshold", type=float, default=DEFAULT_THRESHOLD,
                        dest="sim_threshold",
                        help="Similitud minima (0-1) para identificar hablantes con "
                             f"--samples (por defecto: {DEFAULT_THRESHOLD}, estricto)")
    parser.add_argument("--no-vad", action="store_true", dest="no_vad",
                        help="No detectar voz ni recortar silencios")
    parser.add_argument("--verbose", action="store_true",
                        help="Logging nivel DEBUG")
    return parser


def _find_input_files(input_dir: str) -> list[str]:
    """Archivos soportados de un directorio, ordenados alfabéticamente."""
    return sorted(
        os.path.join(input_dir, entry)
        for entry in os.listdir(input_dir)
        if os.path.isfile(os.path.join(input_dir, entry))
        and os.path.splitext(entry)[1].lower() in SUPPORTED_EXTENSIONS
    )


def _build_config(args: argparse.Namespace, audio_path: str,
                  resources: RuntimeResources) -> PipelineConfig:
    return PipelineConfig(
        audio_path=audio_path,
        output_dir=args.output,
        samples_dir=args.samples,
        lang=args.lang,
        num_speakers=args.speakers,
        transcript_mode=args.mode,
        glossary_path=args.glossary,
        skip_vad=args.no_vad,
        sim_threshold=args.sim_threshold,
        resources=resources,
    )


def run_pipeline(args: argparse.Namespace) -> None:
    """Ejecuta el pipeline en modo archivo o en modo carpeta.

    En modo carpeta los modelos se cargan una vez y se reutilizan; si algún
    archivo falla se continúa con el resto y se sale con código 1 al final.
    """
    resources = RuntimeResources()
    if args.audio:
        if not os.path.exists(args.audio):
            logger.error("Archivo no encontrado: %s", args.audio)
            sys.exit(1)
        run_full_pipeline(_build_config(args, args.audio, resources))
        return

    if not os.path.isdir(INPUT_DIR):
        logger.error("Directorio '%s/' no encontrado: crealo con archivos de audio/video "
                     "o indica un archivo.", INPUT_DIR)
        sys.exit(1)
    files = _find_input_files(INPUT_DIR)
    if not files:
        logger.error("No se encontraron archivos soportados en '%s/'", INPUT_DIR)
        sys.exit(1)

    speakers_dir = os.path.join(INPUT_DIR, "speakers")
    if args.samples is None and os.path.isdir(speakers_dir):
        args.samples = speakers_dir
        logger.info("Muestras de voz detectadas en: %s", speakers_dir)
    glossary = os.path.join(INPUT_DIR, GLOSSARY_FILE)
    if args.glossary is None and os.path.isfile(glossary):
        args.glossary = glossary
        logger.info("Glosario detectado: %s", glossary)

    logger.info("Procesando %d archivo(s) de '%s/'...", len(files), INPUT_DIR)
    failed = 0
    for i, audio_path in enumerate(files, 1):
        logger.info("=" * 60)
        logger.info("Archivo %d/%d: %s", i, len(files), os.path.basename(audio_path))
        logger.info("=" * 60)
        try:
            run_full_pipeline(_build_config(args, audio_path, resources))
        except Exception as e:
            logger.error("Error procesando %s: %s", audio_path, e)
            logger.debug("Traceback completo:", exc_info=True)
            failed += 1
    if failed:
        logger.error("%d de %d archivo(s) fallaron.", failed, len(files))
        sys.exit(1)


def _setup_logging(verbose: bool = False) -> None:
    """Logging con formato [HH:MM:SS]; silencia librerías de terceros salvo en --verbose."""
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="[%(asctime)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    if not verbose:
        for name in THIRD_PARTY_LOGGERS:
            logging.getLogger(name).setLevel(logging.WARNING)


def main() -> None:
    args = build_parser().parse_args()
    _setup_logging(verbose=args.verbose)
    run_pipeline(args)


if __name__ == "__main__":
    main()

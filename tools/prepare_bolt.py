"""Comprueba los archivos de Bolt. Solo --download activa el acceso a la red."""
import argparse
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BOLT = ("nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16", "45cdd367821cb229f1484dfa665954f738f710dc")
DRAFT = ("google/gemma-4-E4B-it-assistant", "8d0031ea8c2109e2b1e86bb9368a4539b537f80a")
FILES = (
    ("checkpoint", BOLT, "tokenizer.json", 32169626,
     "cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f"),
    ("assistant", DRAFT, "model.safetensors", 159138208,
     "12875062fc25c51e8fa9b62abd2de7ad48b7d63f8559d5d604fbd5a3d6bcff16"),
    ("bolt", BOLT, "model-00001-of-00001.safetensors", 15882494698,
     "15006dbbfc99dbde9cc3fb5742b08976837b6ddc9db05b1ceb8b223de8cfc520"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Obtener archivos faltantes en models/")
    args = parser.parse_args()
    if not (ROOT / "config.json").is_file():
        sys.exit("Primero copia config.example.json a config.json.")
    sys.path.insert(0, str(ROOT))
    from core.settings import CFG

    for key, (repo, revision), name, size, expected in FILES:
        path = CFG[key] / name if key == "checkpoint" else CFG[key]
        if not path.exists() and args.download:
            if not path.resolve().is_relative_to((ROOT / "models").resolve()) or path.name != name:
                sys.exit(f"Usa las rutas de la plantilla para descargar {key}.")
            try:
                from huggingface_hub import hf_hub_download
            except ImportError:
                sys.exit("Instala huggingface_hub para usar --download.")
            hf_hub_download(repo_id=repo, filename=name, revision=revision, local_dir=path.parent)
        if not path.is_file() or path.stat().st_size != size:
            sys.exit(f"Falta {key} o su tamaño es incorrecto. Revisa config.json.")
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                sys.exit(f"SHA-256 incorrecto para {key}. Comprueba la revisión de origen.")
        print(f"{key} verificado")


if __name__ == "__main__":
    main()

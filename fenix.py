"""Inicio y validación de F80."""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
APP = ROOT / "f80"


def load(file):
    settings = json.loads(file.read_text(encoding="utf-8-sig"))
    template = json.loads((ROOT / "config.example.json").read_text())
    if not isinstance(settings, dict) or settings.keys() != template.keys():
        raise ValueError("Revisa las claves de config.example.json")
    for key, sample in template.items():
        value = settings[key]
        if type(value) != type(sample) or (isinstance(value, str) and not value.strip()):
            raise ValueError(key)
    for key, low, high in [
        ("port", 1024, 65535), ("context", 1, 512),
        ("max_tokens", 1, 512), ("default_tokens", 1, settings["max_tokens"]),
        ("max_body_bytes", 1, 24000)
    ]:
        if not low <= settings[key] <= high:
            raise ValueError(f"{key} fuera de {low}..{high}")
    for key in ("weights", "checkpoint", "mtp", "aux"):
        settings[key] = (file.parent / Path(settings[key]).expanduser()).resolve()
    return settings


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["check", "build", "run"])
    args = parser.parse_args()
    cfg = load(ROOT / "config.json")
    sys.path.insert(0, str(APP))
    os.environ["FENIX_NVRTC"] = cfg["nvrtc"]
    folder = APP / "src/fenix_gpu"
    if args.action == "build":
        from src.fenix_gpu.build import compile_cuda
        compile_cuda(folder / "fenix.cu", folder / "fenix.cubin")
        return
    files = {cfg["weights"]: None, cfg["mtp"]: None,
             ROOT / "quiet512/projection-variants.cubin": None,
             folder / "fenix.cubin": None,
             cfg["aux"] / "masked_embedding.centroids.weight.raw": 1048576,
             cfg["aux"] / "masked_embedding.token_ordering.raw": 2097152}
    for name in ("config.json", "tokenizer.json", "generation_config.json"):
        files[cfg["checkpoint"] / name] = None
    for path, size in files.items():
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Falta o está vacío {path.name}")
        if size and path.stat().st_size != size:
            raise ValueError(f"Tamaño incorrecto de {path.name}")
    if args.action == "check":
        print("Configuración y archivos presentes")
        return
    os.environ["FENIX_AUX"] = str(cfg["aux"])
    import chat_server
    chat_server.main(cfg)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as err:
        sys.exit(str(err))

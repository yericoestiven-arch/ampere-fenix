"""Configuración local de F94. Las rutas relativas parten de esta carpeta."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def load(path):
    cfg = json.loads(path.read_text(encoding="utf-8-sig"))
    if set(cfg) != {"bolt", "assistant", "tokenizer", "port", "policy"}:
        raise ValueError("Revisa las claves de config.example.json")
    if type(cfg["port"]) is not int or not 1024 <= cfg["port"] <= 65535:
        raise ValueError("Puerto incorrecto")
    p = cfg["policy"]
    if not isinstance(p, list) or len(p) != 7 or any(type(v) is not int for v in p):
        raise ValueError("Se esperan siete enteros en policy")
    if not (0 <= p[0] <= p[4] <= p[2] <= 100000 and p[2] > 0 and
            p[1] in (0, 1) and p[3] == 1 and p[5] in (1, 4) and p[6] in (0, 1)):
        raise ValueError("Política fuera del rango admitido")
    for key in ("bolt", "assistant", "tokenizer"):
        cfg[key] = (path.parent / Path(cfg[key]).expanduser()).resolve()
    for key, size in (("bolt",15882494698), ("assistant",159138208)):
        if cfg[key].stat().st_size != size:
            raise ValueError("Tamaño inesperado de " + key)
    if not cfg["tokenizer"].is_file():
        raise ValueError("Falta tokenizer.json")
    return cfg

CFG = load(ROOT / "config.json")

if __name__ == "__main__":
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(CFG["tokenizer"]))
    if [tok.token_to_id(t) for t in ("<bos>", "<|turn>", "<turn|>")] != [2,105,106]:
        raise ValueError("Tokenizador incompatible")
    print("Configuración y marcadores correctos")

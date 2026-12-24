import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = {"nemotron": "nemotron", "gemma": "gemma4"}

def load(path):
    cfg = json.loads(path.read_text(encoding="utf-8-sig"))
    sample = json.loads((ROOT/"config.example.json").read_text())
    if not isinstance(cfg,dict) or cfg.keys()!=sample.keys():
        raise ValueError("Revisa las claves de config.example.json")
    for key,value in cfg.items():
        if type(value)!=type(sample[key]) or (isinstance(value,str) and not value.strip()):
            raise ValueError(key)
    if not 1024 <= cfg["port"] <= 65535 or cfg["default_model"] not in MODELS:
        raise ValueError("Puerto o modelo inválido")
    p=cfg["policy"]
    if len(p)!=7 or any(type(i)!=int for i in p) or not (
            0<=p[0]<=p[4]<=p[2]<=100000 and p[2]>0 and p[1] in (0,1)
            and p[3]==1 and p[5] in (1,4) and p[6] in (0,1)):
        raise ValueError("Política inválida")
    for key in ("weights","checkpoint","mtp","aux","bolt","assistant"):
        cfg[key]=(path.parent/Path(cfg[key]).expanduser()).resolve()
    return cfg

CFG=load(ROOT/"config.json")

def check(name):
    folder=ROOT/"engines"/MODELS[name]/"src/fenix_gpu"
    files={CFG["checkpoint"]/"tokenizer.json":None}
    if name=="gemma":
        files.update({folder/"fenix.cubin":None, ROOT/"kernels/projection-variants.cubin":None,
            CFG["weights"]:None, CFG["mtp"]:97817696,
            CFG["checkpoint"]/"config.json":None, CFG["checkpoint"]/"generation_config.json":None,
            CFG["aux"]/"masked_embedding.centroids.weight.raw":1048576,
            CFG["aux"]/"masked_embedding.token_ordering.raw":2097152})
    else:
        files.update({folder/"bolt93b.cubin":None, CFG["bolt"]:15882494698,
                      CFG["assistant"]:159138208,folder.parents[1]/"tuned.json":None})
    for path,size in files.items():
        if not path.is_file() or not path.stat().st_size or (size and path.stat().st_size!=size):
            raise ValueError(f"Archivo ausente o incompatible para {name}: {path.name}")

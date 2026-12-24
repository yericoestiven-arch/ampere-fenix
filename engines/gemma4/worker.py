import sys, os, json, time, ctypes as c
from pathlib import Path
from types import SimpleNamespace
from tokenizers import Tokenizer
sys.path.append(str(Path(__file__).resolve().parents[2]))
from core.settings import CFG
os.environ.update(POLICY='maskwarp4hotcool3',FENIX_MTP=str(CFG['mtp']),FENIX_AUX=str(CFG['aux']),FENIX_CHECKPOINT=str(CFG['checkpoint']))
from resident import LabDevice, Resident, guard
from src.fenix_gpu.model import run
import threading
class Engine:
    def __init__(self, weights, checkpoint):
        self.weights = weights
        with weights.open("rb") as fp:
            if not fp.read(8):
                raise RuntimeError("Archivo de pesos vacío")
        self.tokenizer = Tokenizer.from_file(str(checkpoint / "tokenizer.json"))
        spec = json.loads((checkpoint / "generation_config.json").read_text())
        self.stops = set(spec["eos_token_id"])
        self.forbidden = tuple(self.tokenizer.id_to_token(i)
                               for i in self.tokenizer.get_added_tokens_decoder())
        for marker, expected in (("<bos>", 2), ("<|turn>", 105), ("<turn|>", 106)):
            if self.tokenizer.token_to_id(marker) != expected:
                raise RuntimeError("Tokenizer no corresponde a Gemma 4 E2B")
        self.lock = threading.Lock()
        self.g = LabDevice().__enter__()
        self.w = Resident(self.g, weights)
        self.w.load()
        from src.fenix_gpu.model import prepare_graph
        prepare_graph(self.g,self.w)
        self.g.call('cuCtxSetCurrent', c.c_void_p())
        self.open_channel=self.tokenizer.token_to_id("<|channel>")
        self.close_channel=self.tokenizer.token_to_id("<channel|>")

    def generate(self, ids, steps, push):
        started = time.monotonic()
        first = None
        last = None
        def on_token(output):
            nonlocal first,last
            if output[-1] in self.stops:
                return
            if first is None:
                first = time.monotonic() - started
            last=time.monotonic()
            visible=[]
            hidden=False
            for token in output:
                if token==self.open_channel:hidden=True
                elif token==self.close_channel:hidden=False
                elif not hidden:visible.append(token)
            text=self.tokenizer.decode(visible, skip_special_tokens=True).rstrip("\ufffd")
            if text:push({"type":"text","text":text})
        args = SimpleNamespace(mode="texto",ids=ids,pasos=steps,base=False,contrastar=False,
                               por_pares=False, stop_ids=self.stops,on_token=on_token)
        g,w=self.g,self.w
        g.call("cuCtxSetCurrent",g.ctx)
        try:
            guard(800000)
            w.ple.clear()
            result = run(g,w,args)
        finally:
            g.call("cuCtxSetCurrent",c.c_void_p())
        output = [i for i in result["ids_salida"] if i not in self.stops]
        rate=(len(output)-1)/(last-started-first) if len(output)>1 and last-started>first else None
        push({"type":"done","tokens":len(output),"tps":round(rate,2) if rate else None,"ttft_s":None if first is None else round(first,2),
              "seconds":round(time.monotonic()-started,2),"finish":result["fin"]})


def send(obj):
    print(json.dumps(obj,ensure_ascii=False),flush=True)

if __name__=='__main__':
    eng=Engine(CFG['weights'],CFG['checkpoint'])
    send(dict(type='ready',reserved=eng.g.reserved))
    for line in sys.stdin:
        ids,n=json.loads(line)
        eng.generate(ids,n,send)

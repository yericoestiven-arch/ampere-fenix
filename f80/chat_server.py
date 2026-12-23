"""Chat privado en loopback para el Gemma nativo de Ampere Fénix."""
import ipaddress
import json
import os
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

from tokenizers import Tokenizer
from resident import LabDevice, Resident, guard
import ctypes as c
from src.fenix_gpu.model import run

os.environ["POLICY"]="maskwarp4hotcool3"
LABEL = "F80 · MTP adaptativo"
ROOT = Path(__file__).resolve().parent

class ChatInput(ValueError):
    pass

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

    def prepare(self, payload):
        try:
            messages = payload["messages"]
            steps = payload.get("max_tokens", DEFAULT)
        except (KeyError, TypeError, AttributeError):
            raise ChatInput("Falta el mensaje")
        if not isinstance(messages, list) or not 1 <= len(messages) <= 11 or len(messages) % 2 == 0:
            raise ChatInput("La conversación debe terminar con un mensaje tuyo")
        if type(steps) is not int or not 1 <= steps <= LIMIT:
            raise ChatInput(f"El límite de respuesta debe estar entre 1 y {LIMIT}")
        parts = []
        for i, x in enumerate(messages):
            role = "user" if i % 2 == 0 else "assistant"
            if not isinstance(x, dict) or x.get("role") != role:
                raise ChatInput("Orden de mensajes inválido")
            s = x.get("content")
            if not isinstance(s, str) or not 1 <= len(s.strip()) <= 3000:
                raise ChatInput("Escribe un mensaje de entre 1 y 3,000 caracteres")
            s = s.strip()
            if any(marker and marker in s for marker in self.forbidden):
                raise ChatInput("El mensaje contiene marcas internas del modelo")
            parts.append("<|turn>" + ("user" if role == "user" else "model") +
                         "\n" + s + "<turn|>\n")
        omitted = 0
        while True:
            ids = self.tokenizer.encode("<bos>" + "".join(parts) + "<|turn>model\n",
                                        add_special_tokens=False).ids
            if len(ids) <= CONTEXT:
                return ids, steps, omitted
            if len(parts) == 1:
                raise ChatInput(f"El mensaje ocupa {len(ids)} tokens con la plantilla; el límite es {CONTEXT}. Acórtalo.")
            parts = parts[2:]
            omitted += 1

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

def make_handler(engine, port):
    html = (ROOT / "chat.html").read_text(encoding="utf-8")
    gate = secrets.token_urlsafe(32)
    hosts = {f"127.0.0.1:{port}",f"localhost:{port}"}
    origins = {"http://"+host for host in hosts}
    options = "".join(f'<option{" selected" if n == DEFAULT else ""}>{n}</option>'
                      for n in sorted({32, 64, 128, 256, LIMIT, DEFAULT}) if n <= LIMIT)
    html = html.replace("__CTX__", str(CONTEXT)).replace("__OPTIONS__", options)
    page = html.replace("__FENIX_NONCE__", gate).replace("__MOTOR__",LABEL).encode()
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass  # No persistir mensajes ni datos del chat.
        def allow(self):
            return self.headers_get("Host") in hosts and ipaddress.ip_address(self.client_address[0]).is_loopback
        def headers_get(self, name, fallback=""):
            return self.headers.get(name,fallback)
        def json_response(self, code, data):
            self.send_response(code)
            self.send_header("Content-Type","application/json; charset=utf-8")
            self.send_header("Cache-Control","no-store")
            self.end_headers()
            self.wfile.write(json.dumps(data, ensure_ascii=False).encode())
        def do_GET(self):
            if not self.allow():
                self.json_response(403, {"error":"Acceso local únicamente"}); return
            if self.path == "/":
                self.page_response()
            elif self.path == "/health":
                self.json_response(200,{"model":"Gemma 4 E2B QAT","backend":"Fénix "+LABEL+" · SM87",
                                        "context":CONTEXT,"max_tokens":LIMIT,"busy":engine.lock.locked()})
            else:
                self.json_response(404,{"error":"No existe"})
        def page_response(self):
            self.send_response(200)
            self.send_header("Content-Type","text/html; charset=utf-8")
            self.send_header("Cache-Control","no-store")
            self.send_header("X-Content-Type-Options","nosniff")
            self.send_header("X-Frame-Options","DENY")
            self.send_header("Referrer-Policy","no-referrer")
            self.send_header("Content-Security-Policy","default-src 'none'; style-src 'unsafe-inline'; "
                             f"script-src 'nonce-{gate}'; connect-src 'self'; base-uri 'none'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(page)
        def do_POST(self):
            if self.path != "/api/chat":
                self.json_response(404,{"error":"No existe"}); return
            if (not self.allow() or self.headers_get("Origin") not in origins or
                not secrets.compare_digest(self.headers_get("X-Fenix-Session").encode(),gate.encode()) or
                not self.headers_get("Content-Type").lower().startswith("application/json")):
                self.json_response(403,{"error":"Abre Ampere Fénix desde la página local"}); return
            try:
                n = int(self.headers_get("Content-Length"))
                if not 0 < n <= MAX_BODY:
                    raise ValueError
            except ValueError:
                self.json_response(413,{"error":"Mensaje demasiado grande o vacío"}); return
            self.connection.settimeout(12)
            try:
                data = json.loads(self.rfile.read(n))
                if not isinstance(data,dict):
                    raise ChatInput("Petición inválida")
                ids,steps,omitted = engine.prepare(data)
            except (ValueError,TimeoutError) as exc:
                self.json_response(400,{"error":str(exc) if isinstance(exc,ChatInput) else "No se pudo leer el mensaje"}); return
            if not engine.lock.acquire(blocking=False):
                self.json_response(429,{"error":"Gemma está respondiendo otro mensaje. Espera a que termine."}); return
            def push(obj):
                self.wfile.write((json.dumps(obj,ensure_ascii=False)+"\n").encode())
                self.wfile.flush()
            try:
                self.send_response(200)
                self.send_header("Content-Type","application/x-ndjson; charset=utf-8")
                self.send_header("Cache-Control","no-store")
                self.send_header("X-Content-Type-Options","nosniff")
                self.end_headers()
                push({"type":"start","tokens":len(ids),"omitted":omitted})
                engine.generate(ids,steps,push)
            except (BrokenPipeError,ConnectionResetError,TimeoutError):
                pass
            except (RuntimeError,MemoryError,ValueError,ArithmeticError,OSError) as exc:
                print(f"Generación interrumpida: {exc}",flush=True)
                try: push({"type":"error","text":"Fénix detuvo la generación. Revisa el registro de la Jetson."})
                except OSError: pass
            finally:
                engine.lock.release()
    return Handler

def main(cfg):
    global CONTEXT, LIMIT, MAX_BODY, DEFAULT
    CONTEXT, LIMIT = cfg["context"], cfg["max_tokens"]
    MAX_BODY, DEFAULT = cfg["max_body_bytes"], cfg["default_tokens"]
    a = SimpleNamespace(**cfg)
    os.environ["FENIX_MTP"]=str(a.mtp.resolve())
    os.environ["FENIX_CHECKPOINT"]=str(a.checkpoint.resolve())
    os.environ["CUDA_CACHE_DISABLE"] = "1"
    guard(2550000)
    eng = Engine(a.weights, a.checkpoint)
    with ThreadingHTTPServer(("127.0.0.1",a.port), make_handler(eng,a.port)) as server:
        print(f"Ampere Fénix · Gemma 4 E2B · http://127.0.0.1:{a.port}",flush=True)
        server.serve_forever()

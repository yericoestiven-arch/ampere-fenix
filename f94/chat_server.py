"""Chat privado en loopback para Nemotron de Ampere Fénix."""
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
from cuda.src.fenix_gpu.device import guard
from settings import CFG
LABEL = "F94"
ROOT = Path(__file__).resolve().parent
CHECKPOINT = CFG["tokenizer"]
CONTEXT = 4096
LIMIT = 2048
MAX_BODY = 1_048_576

class ChatInput(ValueError):
    pass

class Engine:
    def prepare(self, payload):
        try:
            messages = payload["messages"]
            steps = payload.get("max_tokens")
        except (KeyError, TypeError, AttributeError):
            raise ChatInput("Falta el mensaje")
        if not isinstance(messages, list) or not 1 <= len(messages) <= 65 or len(messages) % 2 == 0:
            raise ChatInput("La conversación debe terminar con un mensaje tuyo")
        if steps is not None and (type(steps) is not int or steps<1):
            raise ChatInput("Elige un número positivo o sin límite")
        parts = []
        for i, x in enumerate(messages):
            role = "user" if i % 2 == 0 else "assistant"
            if not isinstance(x, dict) or x.get("role") != role:
                raise ChatInput("Orden de mensajes inválido")
            s = x.get("content")
            if not isinstance(s, str) or not 1 <= len(s.strip()) <= 32768:
                raise ChatInput("Escribe un mensaje de entre 1 y 32.768 caracteres")
            s = s.strip()
            if any(marker and marker in s for marker in self.forbidden):
                raise ChatInput("El mensaje contiene marcas internas del modelo")
            parts.append("<|turn>" + ("user" if role == "user" else "model") +
                         "\n" + s + "<turn|>\n")
        if getattr(self,"validate_only",False):return messages,steps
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

def make_handler(engine, port):
    html = (ROOT / "chat.html").read_text(encoding="utf-8")
    gate = secrets.token_urlsafe(32)
    hosts = {f"127.0.0.1:{port}",f"localhost:{port}"}
    origins = {"http://"+host for host in hosts}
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
                self.json_response(200,{"model":engine.active,"backend":"Fénix "+LABEL,"models":["nemotron",],"default_tokens":None,
                                        "context":CONTEXT,"max_tokens":None,"total_context":6144,"busy":engine.lock.locked()})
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
                messages,steps = engine.prepare(data)
                model=data.get("model","nemotron")
                if model not in ("nemotron",):raise ChatInput("Modelo inválido")
            except (ValueError,TimeoutError) as exc:
                self.json_response(400,{"error":str(exc) if isinstance(exc,ChatInput) else "No se pudo leer el mensaje"}); return
            if not engine.lock.acquire(blocking=False):
                self.json_response(429,{"error":"Fénix está respondiendo otro mensaje. Espera a que termine."}); return
            def push(obj):
                self.wfile.write((json.dumps(obj,ensure_ascii=False)+"\n").encode())
                self.wfile.flush()
            try:
                self.send_response(200)
                self.send_header("Content-Type","application/x-ndjson; charset=utf-8")
                self.send_header("Cache-Control","no-store")
                self.send_header("X-Content-Type-Options","nosniff")
                self.end_headers()
                engine.stream(model,messages,steps,push)
            except ChatInput as exc:
                push({"type":"error","text":str(exc)})
            except (BrokenPipeError,ConnectionResetError,TimeoutError):
                pass
            except (RuntimeError,MemoryError,ValueError,ArithmeticError,OSError,KeyError) as exc:
                print(f"Generación interrumpida: {exc}",flush=True)
                try: push({"type":"error","text":"Fénix detuvo la generación. Revisa el registro de la Jetson."})
                except OSError: pass
            finally:
                engine.lock.release()
    return Handler

def main():
    port = CFG['port']
    os.environ["CUDA_CACHE_DISABLE"] = "1"
    guard(2550000)
    import sys
    sys.modules.setdefault("chat_server",sys.modules[__name__])
    from engines import Router
    eng = Router()
    eng.select("nemotron")
    with ThreadingHTTPServer(("127.0.0.1",port), make_handler(eng,port)) as server:
        print(f"Ampere Fénix · F94 · http://127.0.0.1:{port}",flush=True)
        server.serve_forever()

if __name__ == "__main__":
    main()

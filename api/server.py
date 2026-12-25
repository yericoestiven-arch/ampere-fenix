import ipaddress, json, secrets
from http.server import BaseHTTPRequestHandler
from core.settings import ROOT, CFG, MODELS
from core.prompt import ChatInput, CONTEXT, LIMIT
LABEL="F110"
MAX_BODY=1_048_576

def make_handler(engine, port):
    html = (ROOT / "web/chat.html").read_text(encoding="utf-8")
    gate = secrets.token_urlsafe(32)
    hosts = {f"127.0.0.1:{port}",f"localhost:{port}"}
    origins = {"http://"+host for host in hosts}
    html=html.replace("__DEFAULT__",CFG["default_model"])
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
            try:
                self.get_local()
            except (BrokenPipeError,ConnectionResetError):
                return
        def get_local(self):
            if not self.allow():
                self.json_response(403, {"error":"Acceso local únicamente"}); return
            if self.path == "/":
                self.page_response()
            elif self.path == "/health":
                self.json_response(200,{"model":engine.active if engine.proc and engine.proc.poll() is None else None,"backend":"Fénix "+LABEL,"models":list(MODELS),"default_tokens":None,"total_context":6144,
                                        "context":CONTEXT,"max_tokens":None,"busy":engine.lock.locked()})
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
                model=data.get("model",CFG["default_model"])
                if not isinstance(model,str) or model not in MODELS:raise ChatInput("Modelo inválido")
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

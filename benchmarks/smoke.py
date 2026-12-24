"""Verifica el servicio F110 local. Cambia de modelo y al final restaura la selección inicial."""
import json, re
from pathlib import Path
from urllib import request, error

config=json.loads((Path(__file__).resolve().parents[1]/"config.json").read_text(encoding="utf-8-sig"))
url="http://127.0.0.1:"+str(config["port"])
def health():
    with request.urlopen(url+"/health",timeout=8) as r:
        return json.load(r)

state=health()
assert state["backend"]=="Fénix F110" and not state["busy"]
initial=state["model"]
with request.urlopen(url+"/") as r:
    assert "F110" in r.read().decode()
    nonce=re.search(r"script-src 'nonce-([^']+)'",r.headers["Content-Security-Policy"])[1]

def chat(model,n=128,token=nonce):
    payload=dict(model=model,messages=[dict(role="user",content="Escribe un cuento sobre el mar.")],max_tokens=n)
    req=request.Request(url+"/api/chat",data=json.dumps(payload).encode(),headers={
        "X-Fenix-Session":token,"Origin":url,"Content-Type":"application/json"})
    with request.urlopen(req,timeout=210) as r:
        events=[json.loads(line) for line in r]
    last=events[-1]
    assert last["type"]=="done" and events[-2]["type"]=="text" and events[-2]["text"].strip(),last
    assert health()["model"]==model
    print(model,last["tokens"],last["tps"],last["ttft_s"],flush=True)

for args,code in [(("unknown",8),400),((initial,2049),400),((initial,8,"invalid"),403)]:
    try:
        chat(*args)
    except error.HTTPError as err:
        assert err.code==code
    else:
        raise AssertionError(code)
print("400/400/403 OK",flush=True)
chat(initial)
try:
    chat("gemma" if initial=="nemotron" else "nemotron")
finally:
    chat(initial,16)

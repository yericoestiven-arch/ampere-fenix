import json, subprocess, sys, threading, atexit, selectors
from pathlib import Path
from tokenizers import Tokenizer
from core.prompt import Engine,ChatInput
from core.settings import CFG,ROOT,MODELS,check
CHECKPOINT=CFG['checkpoint']/'tokenizer.json'

class Router:
    validate_only=True
    prepare=Engine.prepare
    def __init__(self):
        self.lock=threading.Lock()
        tok=Tokenizer.from_file(str(CHECKPOINT))
        self.forbidden=tuple(tok.id_to_token(i) for i in tok.get_added_tokens_decoder())
        self.tokenizer=tok
        self.active=None
        self.proc=None
        atexit.register(self.close)
    def close(self):
        self.active=None
        if self.proc:
            p=self.proc
            if p.poll() is None:
                p.terminate()
                try:p.wait(6)
                except subprocess.TimeoutExpired:p.kill();p.wait()
            if p.stdin:p.stdin.close()
            if p.stdout:p.stdout.close()
            self.proc=None
    def select(self,name):
        if self.active==name and self.proc and self.proc.poll() is None:return
        if name not in MODELS:raise ChatInput('Modelo inválido')
        try:
            check(name)
        except (OSError,ValueError) as exc:
            raise ChatInput("Faltan archivos para el modelo solicitado") from exc
        self.close()
        try:
            path=ROOT/'engines'/MODELS[name]
            self.proc=subprocess.Popen([sys.executable,'-B','-u','worker.py'],cwd=path,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
            with selectors.DefaultSelector() as sel:
                sel.register(self.proc.stdout,selectors.EVENT_READ)
                if not sel.select(150):raise RuntimeError('Carga CUDA agotada')
            msg=json.loads(self.proc.stdout.readline())
            if msg.get('type')!='ready':raise RuntimeError('Carga CUDA fallida')
            print(name,'CUDA, reserva',msg['reserved'],flush=True)
            self.active=name
        except Exception:
            self.close()
            raise
    def stream(self,name,messages,n,push):
        if self.active!=name:push(dict(type='loading'))
        self.select(name)
        try:
            return self.generate(name,messages,n,push)
        except ChatInput:raise
        except Exception:
            self.close()
            raise
    def generate(self,name,messages,n,push):
        import types
        cfg=types.SimpleNamespace(tokenizer=self.tokenizer,forbidden=self.forbidden)
        ids,n,omit=Engine.prepare(cfg,dict(messages=messages,max_tokens=n))
        if name=='nemotron' and ids[:1]==[2]:ids=ids[1:]
        available=6144-len(ids)
        n=min(n or available,available)
        push(dict(type='start',tokens=len(ids),omitted=omit))
        self.proc.stdin.write(json.dumps([ids,n])+'\n')
        self.proc.stdin.flush()
        visible=[]
        hide=False
        start=self.tokenizer.token_to_id('<|channel>')
        end=self.tokenizer.token_to_id('<channel|>')
        for line in self.proc.stdout:
            msg=json.loads(line)
            if msg['type']=='done':
                if msg.get('finish')=='length' and n==available:msg['finish']='context'
                push(msg)
                return
            if msg['type']=='text':
                push(msg)
                continue
            token=msg['id']
            if token==start:hide=True
            elif token==end:hide=False
            elif not hide:
                visible.append(token)
                text=self.tokenizer.decode(visible,skip_special_tokens=True).rstrip('\ufffd')
                if text:push(dict(type='text',text=text))
        raise RuntimeError('Motor interrumpido')

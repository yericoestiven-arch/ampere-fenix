"""Medición intercalada de proyecciones residentes. Cada salida se valida en GPU."""
from contextlib import ExitStack
import datetime,hashlib
from pathlib import Path
from .device import F,guard

ROOT=Path(__file__).resolve().parents[2]
PREFIX='model.language_model.'

def measure(g,variants,count,repeats):
    samples={key:[] for key in variants}
    keys=list(variants)
    for f in variants.values():g.time(f,repeats)
    for i in range(count):
        order=keys[i%len(keys):]+keys[:i%len(keys)]
        if (i//len(keys))%2:order.reverse()
        for key in order:
            samples[key].append(g.time(variants[key],repeats))
    return samples

def profile(g,w,reverse=False):
    cases=[(i,op) for op in ('down_proj','gate_proj') for i in (0,15,34)]
    if reverse:cases.reverse()
    out=[]
    fp=g.buf('stimulus16',4*12288)
    x=g.buf('stimulus',8*12288)
    ref=g.buf('ref',8*12288)
    y=g.buf('out',8*12288)
    for layer,op in cases:
        guard(720000)
        key=PREFIX+f'layers.{layer}.mlp.{op}'
        cap=1536*12288
        a=w.matrix(key,'a','base',capacity=cap,verify=True)
        b=w.matrix(key,'b','vec',capacity=cap,verify=True)
        k,n=a.k,a.n
        w.copy(PREFIX+'embed_tokens.weight',128*1536*2,4*k,fp)
        g.linear('convert',2*k,fp,x,2*k,F(1))
        a.project(x,ref,2,tile=256)
        g.ok()
        specs={'W1_B4_256':(a,1,4,256),'W1_B4':(a,1,4,0),'W1_vec':(b,1,4,0),
               'W2_B4':(a,2,4,0),'W2_vec':(b,2,4,0)}
        with ExitStack() as stack:
            streams={}
            for name,(m,width,warps,tile) in specs.items():
                fn=lambda:m.project(x,y,width,warps,tile)
                fn()
                g.sync()
                launch=stack.enter_context(g.graph(fn))
                g.call('cuMemsetD32Async',y,0x7fc00000,2*n,g.stream)
                launch()
                g.compare(y,ref,width*n)
                g.ok()
                streams[name]=launch
            samples=measure(g,streams,10,12)
        out.append(dict(capa=layer,operacion=op,K=k,salidas=n,us=samples,errores=0,**guard(650000)))
    return out

def report(g,w,mode,data):
    g.ok()
    return dict(fecha=datetime.datetime.now().astimezone().isoformat(),modo=mode,sm=87,
                inicio=g.initial,fin=guard(625000),bytes_reservados=g.reserved,
                bytes_leidos=w.read_bytes,errores_gpu=0,
                cubin={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                       [ROOT/'projection-variants.cubin',Path(__file__).with_name('fenix.cubin')]},
                resultados=data)

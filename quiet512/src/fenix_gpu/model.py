import ctypes as ct
"""Ruta de texto específica para el staging Gemma 4 E2B INT4-G32 de la Jetson."""
import json
from pathlib import Path
from contextlib import ExitStack
from .device import P, F, guard, plus
from .bench import PREFIX, measure

D=1536
L=35
A=256
PLE=A*L
MAX_CONTEXT=2048

def validate(w):
    p=w.config_path
    cfg=json.loads(p.read_text())['text_config']
    expected=dict(num_hidden_layers=L,hidden_size=D,num_attention_heads=8,num_key_value_heads=1,
        intermediate_size=6144,num_kv_shared_layers=20,head_dim=256,global_head_dim=512,
        use_double_wide_mlp=True,hidden_size_per_layer_input=A,rms_norm_eps=1e-6,
        sliding_window=512,final_logit_softcapping=30.,vocab_size=262144,
        layer_types=['sliding_attention']*4+['full_attention'])
    expected['layer_types']*=7
    for name,value in expected.items():
        if cfg.get(name)!=value:raise ValueError('Configuración no compatible: '+name)
    for name,d in [('embed_tokens',D),('embed_tokens_per_layer',PLE)]:
        e=w.index[PREFIX+name+'.weight']
        if e['dtype']!='F16' or e['shape']!=[262144,d]: raise ValueError(name)
    if w.dims('lm_head')!=(D,262144): raise ValueError('lm_head')

def norm(g,x,w,y,d,rows,res=None,scalar=None,factor=1.):
    assert d in (256,1536)
    g.launch('rms_norm',rows,256,x,w or P(),y,d,res or P(),scalar or P(),F(factor))

def embed(g,w,ids):
    if not 1<=len(ids)<=2 or any(type(i)!=int or not 0<=i<262144 for i in ids):
        raise ValueError('Se requieren uno o dos IDs en [0,262144)')
    z=g.buf('embedding16',4*D)
    r=g.buf('identidad16',4*PLE)
    x=g.buf('embedding',8*D)
    ple=g.buf('ple',8*PLE)
    for t,i in enumerate(ids):
        w.copy(PREFIX+'embed_tokens.weight',i*2*D,2*D,plus(z,t*2*D))
        w.copy(PREFIX+'embed_tokens_per_layer.weight',i*2*PLE,2*PLE,plus(r,t*2*PLE))
    width=len(ids)
    g.linear('convert',width*D,z,x,width*D,F(D**.5))
    if not hasattr(w,'projection_ple'):
        w.projection_ple=w.matrix(PREFIX+'per_layer_model_projection','ple_model')
    m=w.projection_ple
    if (m.k,m.n)!=(D,PLE):raise ValueError('Proyección PLE')
    m.project(x,ple,width)
    norm(g,ple,w.half(PREFIX+'per_layer_projection_norm.weight',A),ple,A,width*L,factor=D**-.5)
    g.linear('ple_mix',width*PLE,ple,r,width*PLE)
    return x,ple

class Block:
    """Una capa. Pesos reutilizables por ranura, KV persistente por capa productora."""
    def __init__(self,g,w,index,layout='vec',slot='capa',history='sesion'):
        if not 0<=index<L:raise ValueError(index)
        self.g,self.i,self.layout=g,index,layout
        self.local=index%5!=4
        self.d=d=256 if self.local else 512
        self.cap=513 if self.local else MAX_CONTEXT
        self.own=index<15
        donor=index if self.own else (13 if self.local else 14)
        self.ff=ff=6144 if self.own else 12288
        prefix=PREFIX+f'layers.{index}.'
        if index==0:w.prefetch(0)
        w.prefetch(index+1)
        self.kc,self.vc=[g.buf(history+str(donor)+suffix,self.cap*d*4) for suffix in ('K','V')]
        def mat(name,k,n,kmax,nmax):
            key=prefix+name
            if w.dims(key)!=(k,n): raise ValueError(key)
            return w.matrix(key,slot+name,layout,capacity=kmax*nmax)
        order=[
            ('mq','self_attn.q_proj',D,d*8,D,4096),
            ('mo','self_attn.o_proj',d*8,D,4096,D),
            ('mgate','mlp.gate_proj',D,ff,D,12288),
            ('mup','mlp.up_proj',D,ff,D,12288),
            ('mdown','mlp.down_proj',ff,D,12288,D),
            ('pin','per_layer_input_gate',D,A,D,A),
            ('pout','per_layer_projection',A,D,A,D)]
        if self.own:
            order[1:1]=[('mk','self_attn.k_proj',D,d,D,512),('mv','self_attn.v_proj',D,d,D,512)]
        if layout=='vec':order.sort(key=lambda m:w.index[prefix+m[1]+'.weight']['data_offsets'][0])
        for field,*params in order:setattr(self,field,mat(*params))
        def wt(name,d=D):return w.half(prefix+name+'.weight',d)
        self.input=wt('input_layernorm')
        self.qw=wt('self_attn.q_norm',d)
        self.kw=wt('self_attn.k_norm',d) if self.own else P()
        self.post=wt('post_attention_layernorm')
        self.preff=wt('pre_feedforward_layernorm')
        self.postff=wt('post_feedforward_layernorm')
        self.postple=wt('post_per_layer_input_norm')
        self.scalar=w.half(prefix+'layer_scalar',1)
        for name,length in [('q',4096),('k',512),('v',512),('attn',4096),('tmp',D),
                            ('gate',12288),('up',12288),('res',D),('normed',D)]:
            setattr(self,name,g.buf('scratch.'+name,8*length))

    def forward(self,x,ple,y,pos,width=1,tile=0,grouped=True):
        if pos<-1 or width not in (1,2) or pos+width>MAX_CONTEXT:raise ValueError('Contexto inválido')
        g,d=self.g,self.d
        def project(m,a,b):m.project(a,b,width,tile=tile)
        norm(g,x,self.input,self.normed,D,width)
        project(self.mq,self.normed,self.q)
        if self.own:
            project(self.mk,self.normed,self.k)
            project(self.mv,self.normed,self.v)
        g.launch('prepare',width*(10 if self.own else 8),d//2,self.q,self.k,self.v,
                 self.qw,self.kw,self.kc,self.vc,d,self.cap,pos,int(self.own))
        g.launch('attention'+str(d),width*8,d,self.q,self.kc,self.vc,self.attn,self.cap,
                 pos,int(self.local),shared=self.cap*4)
        project(self.mo,self.attn,self.tmp)
        norm(g,self.tmp,self.post,self.res,D,width,x)
        norm(g,self.res,self.preff,self.normed,D,width)
        if grouped and self.layout=='vec':
            self.mgate.pair(self.mup,self.normed,self.gate,self.up,width)
        else:
            project(self.mgate,self.normed,self.gate)
            project(self.mup,self.normed,self.up)
        g.linear('gelu_mul',width*self.ff,self.gate,self.up,self.ff,self.ff,0,width*self.ff)
        project(self.mdown,self.gate,self.tmp)
        norm(g,self.tmp,self.postff,self.res,D,width,self.res)
        project(self.pin,self.res,self.gate)
        g.linear('gelu_mul',width*A,self.gate,ple,A,PLE,self.i*A,width*A)
        project(self.pout,self.gate,self.tmp)
        norm(g,self.tmp,self.postple,y,D,width,self.res,self.scalar)

def block_bench(g,w,reverse):
    x,ple=embed(g,w,[128,129])
    a=Block(g,w,0,'base','anterior','ref')
    b=Block(g,w,0,'vec','nueva','vec')
    out={}
    for width in ([2,1] if reverse else [1,2]):
        ref=g.buf('ref',8*D)
        y=g.buf('y',8*D)
        fns={'original_tramos':lambda:a.forward(x,ple,ref,0,width,tile=256),
             'original_completa':lambda:a.forward(x,ple,y,0,width),
             'vec_separada':lambda:b.forward(x,ple,y,0,width,grouped=False),
             'vec_agrupada':lambda:b.forward(x,ple,y,0,width)}
        with ExitStack() as stack:
            variants={}
            for label,fn in fns.items():
                fn()
                g.ok()
                v=stack.enter_context(g.graph(fn))
                v()
                if label!='original_tramos':g.compare(ref,y,D*width)
                g.ok()
                variants[label]=v
            if reverse:variants=dict(reversed(list(variants.items())))
            out['W'+str(width)]=measure(g,variants,8,3)
    return out

def head(g,w,x,width=1,verify=False,chunk=8192,base_only=False):
    """Salida codiciosa con softcap. Los logits quedan en GPU."""
    if width not in (1,2) or chunk not in (1024,2048,4096,8192):raise ValueError('Forma de salida')
    assert width==1 and not verify and not base_only
    y=g.buf('logits',4*262144)
    ps=g.buf('partial_scores',1024)
    pi=g.buf('partial_indices',1024)
    ids=g.buf('ids',8)
    scores=g.buf('max',8)
    times=[]
    def select(z,s,i):
        g.launch('best',width,256,z,s,i,chunk,first,g.errors)
    if verify:
        old=g.buf('logits_ref',8*8192)
        iref=g.buf('ids_ref',8)
        sref=g.buf('max_ref',8)
    for first in range(0,262144,chunk):
        if first%65536==0:guard(650000)
        m=w.matrix('lm_head','head','base' if base_only else 'vec',first,chunk,8192*D,verify)
        if verify:
            a=w.matrix('lm_head','h_ref','base',first,chunk,8192*D,True)
            def baseline():
                a.project(x,old,width,tile=1024)
                select(old,sref,iref)
            def variant():
                m.project(x,y,width)
                select(y,scores,ids)
            g.ok()
            if (first//chunk)%2:
                t1=g.time(variant)
                t0=g.time(baseline)
            else:
                t0=g.time(baseline)
                t1=g.time(variant)
            g.compare(old,y,chunk*width)
            g.compare(sref,scores,width)
            g.compare(iref,ids,width)
            g.ok()
            times.append([t0,t1])
        else:
            m.project(x,plus(y,first*4),width)
    g.launch('partial_best',256,256,y,ps,pi,1024,0,g.errors)
    g.launch('finish_best',1,256,pi,ps,scores,ids,256,0,g.errors)
    if getattr(g,'capturing',False):return ids
    g.ok()
    return {'ids':g.ids(ids,width),'filas':262144,'puntuaciones':width*262144,
            'tiempos_us_base_vec':times}

def edges(g,w):
    """Filas impares, límites del archivo y ventana llena. La GPU decide la igualdad."""
    rows=[(0,1),(1,1),(11,7),(262135,9),(262143,1)]
    for mode in ('base','vec'):
        for start,n in rows:
            w.matrix('lm_head','borde',mode,start,n,capacity=D*9,verify=True)
            g.ok()
    d=256
    toks=517
    idx=PREFIX+'embed_tokens.weight'
    h=g.buf('datos16',toks*d*2)
    w.copy(idx,128*D*2,toks*d*2,h)
    full=g.buf('completa',toks*d*4)
    ring=g.buf('circular',513*d*4)
    g.linear('convert',toks*d,h,full,toks*d,F(1))
    q=g.buf('consulta',16*d*4)
    g.linear('convert',16*d,h,q,16*d,F(1))
    a,b=g.buf('a',16*d*4),g.buf('b',16*d*4)
    for pos in (510,511,512,513,515):
        # Reconstruye el anillo después de escribir las dos posiciones consultadas.
        end=pos+2
        keep=min(513,end)
        split=end-keep
        def copy_at(i,n):
            if n:g.call('cuMemcpyDtoDAsync_v2',plus(ring,(i%513)*d*4),
                        plus(full,i*d*4),n*d*4,g.stream)
        copy_at(split,min(keep,513-split))
        if end>513:copy_at(513,end-513)
        for data,out,cap in [(full,a,toks),(ring,b,513)]:
            g.launch('attention'+str(d),16,256,q,data,data,out,cap,pos,1,shared=cap*4)
        g.compare(a,b,16*d)
        g.ok()
    # Puntuaciones empatadas en dos tramos. Debe conservarse el primer ID.
    zero=g.buf('empate',4096)
    g.call('cuMemsetD32Async',zero,0,1024,g.stream)
    best=g.buf('score',4)
    chosen=g.buf('elegido',4)
    for start in (0,1024):
        g.launch('best',1,256,zero,best,chosen,1024,start,g.errors)
    g.compare(zero,chosen,1)
    g.ok()
    return dict(filas=rows,anillo_513_vs_historial=[510,511,512,513,515],empate='ID 0',errores=0)

def prefill(g,w,ids):
    """Recorrer el prefijo por capas. Cada matriz se prepara una sola vez por prefijo."""
    count=len(ids)
    if not 1<=count<=512:raise ValueError('Prefijo fuera de la capacidad de laboratorio')
    inputs=g.buf('prefijo',512*D*4)
    ple_all=g.buf('ple_total',512*PLE*4)
    ping=g.buf('pre0',512*D*4)
    pong=g.buf('pre1',512*D*4)
    for start in range(0,count,2):
        part=ids[start:start+2]
        x,ple=embed(g,w,part)
        for target,source,d in ((inputs,x,D),(ple_all,ple,PLE)):
            g.call('cuMemcpyDtoDAsync_v2',plus(target,start*d*4),source,len(part)*d*4,g.stream)
    for i in range(L):
        if i%4==0:guard(680000)
        block=Block(g,w,i)
        out=ping if i%2==0 else pong
        # 0..14 generan la caché de todas las posiciones. En 15..34 basta la última consulta.
        for pos in (range(0,count,2) if i<15 else (count-1,)):
            block.forward(plus(inputs,pos*D*4),plus(ple_all,pos*PLE*4),
                          plus(out,pos*D*4),pos,min(count-pos,2))
        inputs=out
    return plus(inputs,(count-1)*D*4)

def tokens(g,w,args):
    ids=list(args.ids)
    if not 1<=len(ids)<=512 or any(not 0<=i<262144 for i in ids):
        raise ValueError('Entre 1 y 512 IDs válidos')
    if not 1<=args.pasos<=MAX_CONTEXT-len(ids):raise ValueError('Salida fuera del contexto disponible')
    layout='base' if args.base else 'vec'
    w.lookahead=not (args.base or args.contrastar or args.por_pares)
    pos=0
    outputs=[]
    final_weight=w.half(PREFIX+'norm.weight',D)
    ping,pong=[g.buf(name,8*D) for name in ('ping','pong')]
    hidden=g.buf('final',4*D)
    pieces=[ids[i:i+2] for i in range(0,len(ids),2)]
    batch_times=[]
    by_layer=not (args.base or args.por_pares or args.contrastar)
    if by_layer:pieces=[ids]
    def first_pass():
        last=prefill(g,w,ids)
        norm(g,last,final_weight,hidden,D,1)
        outputs.append(head(g,w,hidden)['ids'][0])
        g.ok()
    first_pass()
    pos=len(ids)
    g.launch('setPos',1,1,pos)
    play=g.chat_play
    def replay():
        token=outputs[-1]
        w.copy(PREFIX+'embed_tokens.weight',token*2*D,2*D,g.buf('embedding16',4*D))
        w.copy(PREFIX+'embed_tokens_per_layer.weight',token*2*PLE,2*PLE,g.buf('identidad16',4*PLE))
        play()
        args.on_token(outputs)
        guard(730000)
        g.sync()
        if g.chat_words[1]:raise ArithmeticError('Error GPU')
        outputs.append(int(g.chat_words[0]))
    try:
        for j in range(args.pasos-1):
            if outputs[-1] in args.stop_ids:break
            replay()
            pos+=1
        args.on_token(outputs)
    finally:
        g.sync()
    return dict(ruta=layout,anticipacion_prefijo=by_layer,prefill='capas' if by_layer else 'pares',ids_entrada=ids,ids_salida=outputs,posiciones=pos,
                capas=L,contraste=args.contrastar,intervalos_gpu_us_con_esperas=batch_times,
                contexto_maximo=MAX_CONTEXT,modo="greedy",fin="stop" if outputs[-1] in args.stop_ids else "length")

def run(g,w,args):
    validate(w)
    if args.mode=='bloque':return block_bench(g,w,args.inverso)
    if args.mode=='cabeza':return head(g,w,embed(g,w,[128,129])[0],2,True)
    if args.mode=='bordes':return edges(g,w)
    if args.mode=='texto':return tokens(g,w,args)
    raise ValueError(args.mode)

def prepare_graph(g,w):
    layout='vec'
    final_weight=w.half(PREFIX+'norm.weight',D)
    ping,pong=[g.buf(name,8*D) for name in ('ping','pong')]
    hidden=g.buf('final',4*D)
    w.projection_ple=w.matrix(PREFIX+'per_layer_model_projection','ple_model')
    g.buf('embedding16',4*D)
    g.buf('identidad16',4*PLE)
    for key,size in [('logits',4*262144),('partial_scores',1024),('partial_indices',1024),('ids',8),('max',8)]:
        g.buf(key,size)
    g.chat_result=g.host(8)
    g.chat_words=(ct.c_uint*2).from_address(g.chat_result.value)
    def body():
        z=g.buf('embedding16',4*D)
        r=g.buf('identidad16',4*PLE)
        g.linear('convert',D,z,x0,D,F(D**.5))
        w.projection_ple.project(x0,ple0,1)
        norm(g,ple0,w.half(PREFIX+'per_layer_projection_norm.weight',A),ple0,A,L,factor=D**-.5)
        g.linear('ple_mix',PLE,ple0,r,PLE)
        for i in range(L):
            y=ping if i%2==0 else pong
            Block(g,w,i,layout).forward(x0 if i==0 else (pong if i%2==0 else ping),ple0,y,-1,1)
        norm(g,y,final_weight,hidden,D,1)
        head(g,w,hidden)
        g.call('cuMemcpyDtoHAsync_v2',g.chat_result,g.buf('ids',8),ct.c_size_t(4),g.stream)
        g.call('cuMemcpyDtoHAsync_v2',ct.c_void_p(g.chat_result.value+4),g.errors,ct.c_size_t(4),g.stream)
    x0=g.buf('embedding',8*D)
    ple0=g.buf('ple',8*PLE)
    if not hasattr(g,'chat_play'):
        g.capturing=True
        try:
            g.chat_graph=g.graph(body)
            g.chat_play=g.chat_graph.__enter__()
        finally:
            g.capturing=False

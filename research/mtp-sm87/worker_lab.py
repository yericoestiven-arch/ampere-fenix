from pathlib import Path
import time,sys
root=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(root),str(root/'engines/nemotron')]
from core.settings import CFG
from src.fenix_gpu.device import *
class Bolt(Device):
 def room(self,n):
  guard(650000+(n+1023)//1024)
  if self.reserved+n>3990*2**20:raise MemoryError
def run(g):
 w={}
 import contextlib,os
 D,A,cap=2560,10752,6144
 sizes={}
 stage=g.buf('stage',16<<20)
 def read(f,off,n,dest):
  g.sync()
  data=os.pread(f.fileno(),n,off)
  assert len(data)==n
  g.call('cuMemcpyHtoD_v2',dest,data,c.c_size_t(n))
 aliases=dict(zip('input_layernorm self_attn.q_proj self_attn.k_proj self_attn.v_proj self_attn.o_proj self_attn.q_norm self_attn.k_norm post_attention_layernorm pre_feedforward_layernorm mlp.gate_proj mlp.up_proj mlp.down_proj post_feedforward_layernorm per_layer_input_gate per_layer_projection post_per_layer_input_norm layer_scalar norm per_layer_model_projection per_layer_projection_norm'.split(),'attn_norm attn_q attn_k attn_v attn_output attn_q_norm attn_k_norm post_attention_norm ffn_norm ffn_gate ffn_up ffn_down post_ffw_norm inp_gate proj post_norm layer_output_scale output_norm per_layer_model_proj per_layer_proj_norm'.split()))
 rows={}
 for draft in (False,True):
  f=open(CFG['assistant' if draft else 'bolt'],'rb')
  length=int.from_bytes(f.read(8),'little')
  for key,info in json.loads(f.read(length)).items():
   if key=='__metadata__' or not draft and not key.startswith('model.language_model.'):continue
   a,b=info['data_offsets'];off=a+length+8
   name=key.split('language_model.')[-1].removesuffix('.weight')
   if draft:name=name.removeprefix('model.')
   pre='d.' if draft else ''
   if name.startswith('layers.'):
    _,i,name=name.split('.',2);pre+='blk.'+i+'.'
    if int(i)>=24 and name in ('self_attn.k_proj','self_attn.v_proj','self_attn.k_norm'):continue
   key=pre+aliases.get(name,name)
   shape=info['shape']
   if not draft and name.startswith('embed_tokens'):
    rows[name]=(f,off)
    if name.endswith('layer'):continue
   if len(shape)==1 and info['dtype']=='BF16':
    n=shape[0];read(f,off,n*2,stage)
    w[key]=g.buf(key,n*4);g.linear('cast90',n,stage,w[key],n,F(1))
   elif draft or name=='per_layer_model_projection' or len(shape)==1:
    w[key]=g.buf(key,b-a);read(f,off,b-a,w[key])
    sizes[key]=shape
   else:
    m,k=shape;assert b-a==m*k*2 and k%256==0
    sizes[key]=shape
    w[key]=g.buf(key,k*m*18//32)
    step=(16<<20)//(2*k)
    for start in range(0,m,step):
     n=min(m-start,step)*k
     read(f,off+start*k*2,n*2,stage)
     g.launch('pack90',n//128,128,stage,w[key],k,m,start,0)
 strides={}
 def buf(i,n):
  ptr=g.buf('scratch'+str(i),16*n);strides[ptr.value]=4*n;return ptr
 x,h,tmp,res,p,r,gate,up,q,att,k,v,logits,part,out=[buf(i,n) for i,n in enumerate([D,D,D,D,A,A,10240,10240,4096,4096,1024,1024,262144,256,1])]
 def mv(name,a,b):
  m,n=sizes[name]
  strides[b.value]=4*m
  if b is q:strides[att.value]=4*m
  if name=='per_layer_model_proj':g.launch('bolt_mv',m//4,128,w[name],a,b,n,16)
  else:g.launch('vec1',m//16,128,w[name],P(),a,b,n,m)
 def norm(a,name,b,skip=P(),scalar=P(),n=D,count=1,scale=1.):
  g.launch('bolt_norm',count,256,a,w[name],b,n,skip,scalar,F(scale))
 def body(prefill=False):
  mv('per_layer_model_proj',x,p)
  norm(p,'per_layer_proj_norm',p,n=256,count=42,scale=1.)
  g.launch('mix',42,256,p,r)
  for i in range(42):
   pre='blk.%d.'%i
   local=i%6!=5;d=256 if local else 512
   own=i<24
   donor=i if own else (22 if local else 23)
   kc,vc=[g.buf(t+str(donor),cap*d*8) for t in ('K','V')]
   norm(x,pre+'attn_norm',h)
   mv(pre+'attn_q',h,q)
   if own:
    mv(pre+'attn_k',h,k)
    mv(pre+'attn_v',h,v)
   g.launch('prepare',12 if own else 8,d//2,q,k,v,w[pre+'attn_q_norm'],w.get(pre+'attn_k_norm',P()),kc,vc,d,cap,-1,int(own))
   if prefill and i==23:return
   g.launch('attention'+str(d),8,d,q,kc,vc,att,cap,-1,int(local),shared=(512 if d==256 else cap)*4)
   mv(pre+'attn_output',att,tmp)
   if fused:g.launch('joint90',1,256,tmp,w[pre+'post_attention_norm'],x,res,w[pre+'ffn_norm'],h)
   else:
    norm(tmp,pre+'post_attention_norm',res,x)
    norm(res,pre+'ffn_norm',h)
   mv(pre+'ffn_gate',h,gate)
   mv(pre+'ffn_up',h,up)
   g.linear('gelu_mul',10240,gate,up,10240,10240,0,10240)
   mv(pre+'ffn_down',gate,tmp)
   norm(tmp,pre+'post_ffw_norm',res,res)
   mv(pre+'inp_gate',res,gate)
   g.linear('gelu_mul',256,gate,p,256,A,i*256,256)
   mv(pre+'proj',gate,tmp)
   norm(tmp,pre+'post_norm',x,res,w[pre+'layer_output_scale'])
  norm(x,'output_norm',h)
  mv('embed_tokens',h,logits)
  g.launch('max84',256,256,logits,part,P())
  g.launch('max84',1,256,logits,out,part)
 def at(a,j):
  return plus(a,j*strides[a.value]) if isinstance(a,P) and a.value in strides else a
 real=g.launch
 def batch(width,pre):
  def emit(op,grid,threads,*args,shared=0):
   if op=='vec1':
    label,block=choices[f'{width}:{args[-1]}:{args[-2]}'] if small else ('vec',128)
    return real(label+str(width),grid*128//block,block,*args)
   # Una fila de bloques por candidato. prepare termina antes de attention.
   if op in ('bolt_norm','joint90','prepare','attention256','attention512','gelu_mul'):
    return real(op,grid,threads,*args,shared=shared,lanes=width)
   for j in range(width):
    vals=[at(a,j) for a in args]
    if op=='prepare' or op.startswith('attention'):vals[-2]=-1-j
    real(op,grid,threads,*vals,shared=shared)
  g.launch=emit
  try:body(pre)
  finally:g.launch=real
 cat,z,u,o,qq,aa,gg,uu,sc,ids,dout=[g.buf('draft'+str(i),n*4) for i,n in enumerate([5120,256,256,256,2048,2048,2048,2048,4096,4096,2])]
 def draftbody(delta,project):
  def dm(name,a,b):
   m,n=sizes[name]
   g.launch('bolt_mv',m//4,128,w[name],a,b,n,16)
  dm('d.pre_projection',cat,z)
  for i in range(4):
   pre='d.blk.%d.'%i
   d=256 if i<3 else 512
   kc,vc=[g.buf(t+str(22+int(i==3)),cap*d*8) for t in ('K','V')]
   norm(z,pre+'attn_norm',u,n=256)
   dm(pre+'attn_q',u,qq)
   g.launch('rotate_draft',4,d//2,qq,w[pre+'attn_q_norm'],d,delta)
   g.launch('attention'+str(d),4,d,qq,kc,vc,aa,cap,-1,int(i<3),shared=(512 if d==256 else cap)*4)
   dm(pre+'attn_output',aa,o)
   norm(o,pre+'post_attention_norm',z,z,n=256)
   norm(z,pre+'ffn_norm',u,n=256)
   dm(pre+'ffn_gate',u,gg);dm(pre+'ffn_up',u,uu)
   g.linear('gelu_mul',2048,gg,uu,2048,2048,0,2048)
   dm(pre+'ffn_down',gg,o)
   norm(o,pre+'post_ffw_norm',z,z,w[pre+'layer_output_scale'],n=256)
  norm(z,'d.output_norm',u,n=256)
  if project:dm('d.post_projection',u,plus(cat,D*4))
  g.launch('centroid',512,128,w['d.masked_embedding.centroids'],u,sc)
  g.launch('choose103' if fast else 'choose_groups',512 if fast else 1,128 if fast else 256,sc,w['d.masked_embedding.token_ordering'],ids,4096,g.errors)
  g.launch('rank90',1024,128,w['d.embed_tokens'],u,ids,sc)
  g.launch('pick90',1,256,sc,ids,dout)
 cache=g.buf('rows',512*(D+A)*2)
 tags=[-1]*512
 def embed(t,j):
  assert 0<=t<262144
  slot=t%512
  offset=plus(cache,slot*(D+A)*2)
  for name,n,dest,factor,ptr in [('embed_tokens',D,x,D**.5,offset),('embed_tokens_per_layer',A,r,16,plus(offset,D*2))]:
   if tags[slot]!=t:
    f,off=rows[name];read(f,off+t*n*2,n*2,ptr)
   g.linear('cast90',n,ptr,at(dest,j),n,F(factor))
  tags[slot]=t
 def step(ts,pos,kind,ready=0):
  assert pos+len(ts)<=cap
  for j in range(ready,len(ts)):embed(ts[j],j)
  g.launch('setPos',1,1,pos)
  graphs[compact,kind]()
  if not kind.startswith('pre'):return g.ids(out,len(ts))
 def copy(a,b):g.call('cuMemcpyDtoDAsync_v2',a,b,c.c_size_t(D*4),g.stream)
 graphs={}
 for index in range(24):
  for name in ("K","V"):g.buf(name+str(index),cap*(512 if index%6==5 else 256)*8)
 with contextlib.ExitStack() as stack:
  lab=False
  settings=CFG['policy']
  choices=json.loads(Path('tuned.json').read_text())
  for small in [1]:
   for kind,width in [('pre',1),('pre2',2),('pre3',3),('pre4',4),('fused',1),('pair',2),('triple',3),('four',4)]:
    if width==4 and not (lab or settings[2]):continue
    fused=not kind.startswith('pre')
    graphs[small,kind]=stack.enter_context(g.graph(lambda:batch(width,kind.startswith('pre'))))
  drafts={}
  for fast in (False,True):
   for delta in [0]:
    for project in (True,False):
     drafts[fast,delta,project]=stack.enter_context(g.graph(lambda:draftbody(delta,project)))
  def send(**obj):print(json.dumps(obj),flush=True)
  send(type='ready',reserved=g.reserved)
  for line in sys.stdin:
   data=json.loads(line)
   prompt,n,mode=data
   cost=calls=proposed=kept=0
   threshold,offset,fourth,compact,second,chunk,lookup=data[2] if lab else settings
   tried=accepted=thirds=hits=0
   score=0
   if not (1<=len(prompt)<=4096 and 1<=n<=2048):raise ValueError('Límites')
   begin=time.perf_counter()
   for pos in range(0,len(prompt)-1,chunk):
    if pos%32==0:guard(650000)
    part_ids=prompt[pos:min(pos+chunk,len(prompt)-1)]
    step(part_ids,pos,('pre','pre2','pre3','pre4')[len(part_ids)-1])
   history=prompt.copy()
   table={}
   def remember(i):
    for length in (3,5,8):
     if i>=length:table[tuple(history[i-length:i])]=i
   if lookup:
    for j in range(3,len(history)):remember(j)
   reused=0
   result=step(prompt[-1:],len(prompt)-1,'fused')
   first=last=time.perf_counter()
   lane=cool=0
   emitted=0
   while True:
    stop=False
    for token in result[emitted:]:
     if token in (1,106):
      stop=True
      break
     emitted+=1
     send(type='token',id=token)
    if stop or emitted>=n:break
    if emitted%16<4:guard(650000)
    pos=len(prompt)+emitted-1
    ready=0
    ts=result[-1:]
    if lookup:
     for idx in range(len(history),len(prompt)+emitted):
      history.append(result[idx-len(prompt)])
      remember(idx)
     for length in (8,5,3):
      start=table.get(tuple(history[-length:]))
      if start is not None and len(history)-start>=3:
       ts+=history[start:start+min(3,n-emitted-1)]
       reused+=1
       break
    if len(ts)==1 and emitted+1<n:
     ready=int(mode!=0)
     embed(ts[0],0);copy(cat,x);copy(plus(cat,D*4),at(h,lane))
     g.launch('setPos',1,1,pos-1)
     depth=3 if fourth else 2
     for j in range(depth):
      fn=drafts[mode!=0,offset,j+1<depth]
      if calls==0:profile=fn
      fn()
      calls+=1
      guess,prob=g.ids(dout,2)
      bonus=score*3000
      if mode==2 and score>=1:
       bonus=score*1500
       if prob<(15000 if j==0 else 30000)-bonus:break
      elif prob<threshold-bonus:break
      ts.append(guess)
      if not j:tried+=1
      if j==1:thirds+=1
      if j+1==depth or emitted+len(ts)>=n or guess in (1,106) or prob<((52000 if j==0 else 62000) if mode==2 and score>=1 else (second if j==0 else fourth))-bonus:break
      slot=j+1 if mode else 1
      embed(guess,slot);copy(cat,at(x,slot))
      if mode:ready+=1
    pred=step(ts,pos,('fused','pair','triple','four')[len(ts)-1],ready)
    lane=0
    while lane+1<len(ts) and pred[lane]==ts[lane+1] and pred[lane] not in (1,106):lane+=1
    if len(ts)>1:
     score=max(-4,min(4,score+(1 if lane==len(ts)-1 else -1)))
    proposed+=len(ts)-1;kept+=lane
    accepted+=int(lane>0);hits+=int(lane>=2)

    result.extend(pred[:1+lane])
    if pred[0] not in (1,106):last=time.perf_counter()
   cost=g.time(profile,32) if calls else 0
   g.ok()
   send(type='done',stats=[round(cost,2),calls,proposed,kept],tokens=emitted,tps=round((emitted-1)/(last-first),2) if emitted>1 else None,ttft_s=round(first-begin,3),seconds=round(time.perf_counter()-begin,3),finish='stop' if stop else 'length')
if __name__=='__main__':
 with Bolt() as g:run(g)

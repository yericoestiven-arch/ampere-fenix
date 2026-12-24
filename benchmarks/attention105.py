from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from engines.nemotron.src.fenix_gpu.device import Device,guard
cap=6144
with Device() as g:
 def buf(label,n):
  p=g.buf(label,n*4)
  g.launch('seed93',n//256,256,p)
  return p
 q,a,b=[buf(t,4*8*512) for t in ('q','a','b')]
 k,v=[buf(t,2*cap*512) for t in ('k','v')]
 for d in (256,512):
  for heads,width in [(4,1),(8,1),(8,2),(8,3),(8,4)]:
   for pos in (0,63,127,510,511,512,4095,cap-width):
    guard(650000)
    g.launch('setPos',1,1,pos)
    def run(name,o):
     g.launch(name+str(d),heads,d,q,k,v,o,cap,-1,int(d==256),shared=(512 if d==256 else cap)*4,lanes=width)
    run('attention',a);run('fast105_',b)
    g.compare(a,b,heads*d*width)
    g.ok()
    if pos in (127,511,4095) and heads==8 and width==2:
     with g.graph(lambda:run('attention',a)) as ref,g.graph(lambda:run('fast105_',b)) as opt:
      print('us',d,pos+1,round(g.time(ref,64),2),round(g.time(opt,64),2))
print('80 CUDA comparisons OK')

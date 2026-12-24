import json,statistics,time
from pathlib import Path
from core.cuda import P,guard,THERMAL
def tune(g,w,sizes,old):
 src=g.buf('sample',4*10240*4)
 dst=g.buf('sampleOut',4*262144*4)
 ref=g.buf('sampleRef',4*262144*4)
 g.launch('seed93',160,256,src)
 choices=old.copy()
 shapes={tuple(v):k for k,v in sizes.items() if not k.startswith('d.') and len(v)==2}
 with open('timing110.jsonl','x') as f:
  for width in (1,2,3,4):
   for m,n in [(10240,2560),(2560,10240),(262144,2560),(2048,2560),(4096,2560)]:
    while max(int(t.read_text()) for t in THERMAL)>69500:time.sleep(1)
    guard(700000)
    wt=w[shapes[m,n]]
    def run(label,block,d):
     g.launch(label+str(width),m*8//block,block,wt,P(),src,d,n,m)
    shape=f'{width}:{m}:{n}'
    base=tuple(old[shape])
    run(*base,ref)
    times={base:[]}
    for prefix in ['hot', 'cold', 'late', 'keep', 'bypass', 'alt', 'short', 'deep']:
     for block in (64,128,256):
      label=prefix+str(n)+'_'
      run(label,block,dst)
      g.compare(dst,ref,m*width)
      g.ok()
      times[label,block]=[]
    reps=1 if m==262144 else 8
    for i in range(7):
     for variant in (list(times) if i%2==0 else reversed(times)):
      times[variant].append(g.time(lambda:run(*variant,dst),reps))
    med={k:statistics.median(v) for k,v in times.items()}
    best=min(med,key=med.get)
    if med[best]<med[base]*.975:choices[shape]=best
    print(json.dumps([shape,base,choices[shape],med[base],med[tuple(choices[shape])]]),file=f,flush=True)
 Path('fast110.json').write_text(json.dumps(choices,indent=1))
 return choices

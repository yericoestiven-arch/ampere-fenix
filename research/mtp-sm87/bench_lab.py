import sys,json,subprocess,pathlib,os
ROOT=pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
if len(sys.argv)!=2 or pathlib.Path(sys.argv[1]).exists():
 raise SystemExit("Indica una ruta de salida nueva")
from tokenizers import Tokenizer
from core.settings import CFG
tok=Tokenizer.from_file(str(CFG['checkpoint']/'tokenizer.json'))
prompts=['Escribe un cuento sobre el mar.', 'Implementa una cola en Python y escribe pruebas unitarias.', 'Explica paso a paso cuánto es 137 por 29 y comprueba el resultado.', 'Explica cómo funciona la atención en un transformer.', 'Resume en español y enumera los datos. '+('The library opens at eight and closes at five. '*55)]
prompts.append('Genera una función de búsqueda binaria en Python y explica su complejidad.')
out=[]
with subprocess.Popen([sys.executable,'-Bu',str(pathlib.Path(__file__).with_name('worker_lab.py').resolve())],cwd=ROOT/'engines/nemotron',stdin=-1,stdout=-1,text=True) as proc:
 try:
  def read():return json.loads(proc.stdout.readline())
  print(read())
  for i,k in [(-1,0)]+[(i,k) for i in range(4) for k in [(i+j)%3 for j in range(3)]]+[(i,k) for i in (5,4,3,2,1,0) for k in reversed([(i+j)%3 for j in range(3)])]:
   from core.cuda import THERMAL
   import time
   while max(int(p.read_text()) for p in THERMAL)>(67000 if i==4 else 69000):time.sleep(2)
   ids=tok.encode('<bos><|turn>user\n'+prompts[max(i,0)]+'<turn|>\n<|turn>model\n',add_special_tokens=False).ids
   print(json.dumps([ids,16 if i<0 else 128,k]),file=proc.stdin,flush=True)
   seq=[]
   while True:
    a=read()
    if a['type']=='done':break
    seq.append(a['id'])
   assert len(seq)>1
   print(i,k,len(seq),a['tps'],a['ttft_s'],a['stats'])
   if i>=0:out.append([i,k,seq,a])
 finally:proc.stdin.close()
assert proc.returncode==0
json.dump(out,open(sys.argv[1],'x'))

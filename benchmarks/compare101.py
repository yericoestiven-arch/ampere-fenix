"""Con el chat parado, ejecutar desde la raíz con una ruta nueva para el resultado."""
import sys,json,subprocess,pathlib

def rate(rows):
 counts=[(len(seq)-1,metrics['tps']) for seq,metrics in rows]
 return sum(n for n,_ in counts)/sum(n/speed for n,speed in counts)

if len(sys.argv)==4 and sys.argv[1]=='--compare':
 a,b=[json.loads(pathlib.Path(p).read_text()) for p in sys.argv[2:]]
 if len(a)!=10 or len(b)!=10:
  raise SystemExit('Se requieren dos rondas completas por versión')
 for i,((seq,_),(candidate,_)) in enumerate(zip(a,b)):
  if seq!=candidate:
   raise SystemExit(f'Diferencia en la secuencia {i+1}')
 print(f'{sum(len(s) for s,_ in a)} IDs idénticos')
 for name,subset in [('total',slice(None)),('ida',slice(5)),('vuelta',slice(5,None))]:
  ref,test=rate(a[subset]),rate(b[subset])
  print(f'{name} {ref:.2f} -> {test:.2f} t/s ({test/ref-1:+.2%})')
 raise SystemExit(0)
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
if len(sys.argv)!=2 or pathlib.Path(sys.argv[1]).exists():
 raise SystemExit("Indica una ruta de salida nueva para el JSON")
from tokenizers import Tokenizer
from core.settings import CFG
tok=Tokenizer.from_file(str(CFG['checkpoint']/'tokenizer.json'))
prompts=['Escribe un cuento sobre el mar.', 'Implementa una cola en Python y escribe pruebas unitarias.', 'Explica paso a paso cuánto es 137 por 29 y comprueba el resultado.', 'Explica cómo funciona la atención en un transformer.', 'Resume en español y enumera los datos. '+('The library opens at eight and closes at five. '*55)]
out=[]
with subprocess.Popen([sys.executable,'-Bu','worker.py'],cwd='engines/nemotron',stdin=-1,stdout=-1,text=True) as proc:
 try:
  def read():return json.loads(proc.stdout.readline())
  print(read())
  for i in [-1,*range(5),*reversed(range(5))]:
   ids=tok.encode('<bos><|turn>user\n'+prompts[max(i,0)]+'<turn|>\n<|turn>model\n',add_special_tokens=False).ids
   print(json.dumps([ids,16 if i<0 else 128]),file=proc.stdin,flush=True)
   seq=[]
   while True:
    a=read()
    if a['type']=='done':break
    seq.append(a['id'])
   assert len(seq)>1
   print(i,len(seq),a['tps'],a['ttft_s'],a['stats'])
   if i>=0:out.append([seq,a])
 finally:proc.stdin.close()
assert proc.returncode==0
with open(sys.argv[1],'x') as f:
 json.dump(out,f)

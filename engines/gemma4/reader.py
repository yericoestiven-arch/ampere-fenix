import glob,struct
import os
f=open(os.environ['FENIX_MTP'],'rb')
def r(t):return struct.unpack('<'+t,f.read(struct.calcsize('<'+t)))[0]
def st():return f.read(r('Q'))
def value(t):
 if t==8:return st()
 if t==9:
  k=r('I');n=r('Q')
  if n<100:return [value(k) for i in range(n)]
  for i in range(n):value(k)
 else:return r('BbHhIif?xxQqd'[t])
f.seek(8);n=r('Q');m=r('Q')
for i in range(m):
 k=st();v=value(r('I'))
tensors={}
for i in range(n):
 k=st();ds=[r('Q') for j in range(r('I'))];t=r('I');offset=r('Q')
 tensors[k.decode()]=(ds,t,offset)
origin=(f.tell()+31)//32*32

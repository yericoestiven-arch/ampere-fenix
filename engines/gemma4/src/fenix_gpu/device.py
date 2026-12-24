from core.cuda import Device as CudaDevice, guard, plus, P, I, F
from pathlib import Path
import ctypes as c
import json, math, os, struct
from contextlib import contextmanager

folder=Path(__file__).resolve().parent

class Device(CudaDevice):
    module_paths=(folder/'fenix.cubin',folder.parents[3]/'kernels/projection-variants.cubin')

class Weights:
    """Índice único. Doble búfer de lectura y eventos para evitar sobrescrituras."""
    def __init__(self,g,path):
        self.g=g
        self.path=Path(path)
        self.file=self.path.open('rb',buffering=0)
        size=os.fstat(self.file.fileno()).st_size
        h,=struct.unpack('<Q',self.file.read(8))
        if not 2<h<=4194304:raise ValueError('Cabecera inválida')
        self.index=json.loads(self.file.read(h))
        self.origin=8+h
        self.index.pop('__metadata__',None)
        prev=0
        for key,info in sorted(self.index.items(),key=lambda e:e[1]['data_offsets'][0]):
            a,b=info['data_offsets']
            unit={'U8':1,'F16':2,'F32':4}[info['dtype']]
            if not (a==prev and a<=b<=size-self.origin and b-a==math.prod(info['shape'])*unit):
                raise ValueError('Índice incoherente '+key)
            prev=b
        if prev+self.origin!=size:raise ValueError('Tamaño inesperado')
        self.capacity=12*2**20
        self.slots=[(g.host(self.capacity),g.event()) for _ in range(2)]
        self.cursor=0
        self.read_bytes=0
        self.lookahead=False
        self.mapped=True
        self.gpu_slots=[]
        for ptr,_ in self.slots:
            device=P()
            g.call('cuMemHostGetDevicePointer_v2',c.byref(device),ptr,0)
            self.gpu_slots.append(device)
    def __enter__(self):return self
    def __exit__(self,*exc):self.file.close()
    def read(self,key,offset,n,tail=None):
        g=self.g
        a,b=self.index[key]['data_offsets']
        if not (0<n<=self.capacity and 0<=offset<=b-a-n):raise ValueError((key,offset,n))
        idx=self.cursor%2
        ptr,ev=self.slots[idx]
        if self.cursor>=2:g.call('cuEventSynchronize',ev)
        self.file.seek(self.origin+a+offset)
        buf=(c.c_ubyte*n).from_address(ptr.value)
        if self.file.readinto(buf)!=n:raise EOFError(key)
        self.read_bytes+=n
        if tail:
            scale,off,nb=tail
            lo,hi=self.index[scale]['data_offsets']
            if not (0<=off and off+nb<=hi-lo and n+nb<=self.capacity):raise ValueError(scale)
            if lo+off!=a+offset+n:self.file.seek(self.origin+lo+off)
            arr=(c.c_ubyte*nb).from_address(ptr.value+n)
            if self.file.readinto(arr)!=nb:raise EOFError(scale)
            self.read_bytes+=nb
        self.cursor+=1
        return ptr,ev,self.gpu_slots[idx]
    def copy(self,key,offset,n,dest):
        g=self.g
        ptr,ev,_=self.read(key,offset,n)
        g.call('cuMemcpyHtoDAsync_v2',dest,ptr,c.c_size_t(n),g.stream)
        g.call('cuEventRecord',ev,g.stream)
    def prefetch(self,layer):
        """Lectura anticipada acotada. POSIX solo da una indicación al sistema de archivos."""
        if not hasattr(os,'posix_fadvise') or not self.lookahead:return
        if not hasattr(self,'ranges'):
            self.ranges={}
            for key,e in self.index.items():
                if key.startswith('model.language_model.layers.'):
                    i=int(key.split('.')[3])
                    a,b=e['data_offsets']
                    lo,hi=self.ranges.get(i,(a,b))
                    self.ranges[i]=(min(lo,a),max(hi,b))
        if layer not in self.ranges:return
        lo,hi=self.ranges[layer]
        try:
            for off in range(lo,hi,2**21):
                os.posix_fadvise(self.file.fileno(),self.origin+off,min(2**21,hi-off),os.POSIX_FADV_WILLNEED)
        except OSError:
            self.lookahead=False

    def half(self,key,size):
        if self.index[key]['dtype']!='F16' or math.prod(self.index[key]['shape'])!=size:
            raise ValueError(key)
        if key not in self.g.pool:
            p=self.g.buf(key,size*2)
            self.copy(key,0,size*2,p)
        return self.g.buf(key,size*2)
    def dims(self,key):
        e=self.index[key+'.weight']
        s=self.index[key+'.weight_scale']
        p,k=e['shape']
        if e['dtype']!='U8' or s['dtype']!='F32' or s['shape']!=[2*p,k//32] or k%256:
            raise ValueError(key)
        return k,2*p
    def matrix(self,key,slot,layout='vec',first=0,rows=None,capacity=0,verify=False):
        k,total=self.dims(key)
        n=total if rows is None else rows
        if not (0<=first<total and 0<n<=total-first and layout in ('vec','base')):
            raise ValueError((key,first,n,layout))
        g=self.g
        length=max(capacity,k*n)
        assert not verify and layout=='vec' and k%256==0
        w=g.buf(slot+'.q',length*9//16)
        s=g.buf('scratch_scale',8*1024*1024)
        odd=first%2
        nb=((n+odd+1)//2)*k
        vec=int(layout=='vec')
        direct=vec and self.mapped
        if direct:
            host,ev,raw=self.read(key+'.weight',(first//2)*k,nb,(key+'.weight_scale',first*k//8,n*k//8))
            g.call('cuMemcpyHtoDAsync_v2',s,plus(host,nb),c.c_size_t(n*k//8),g.stream)
        else:
            raw=g.buf('staging',self.capacity)
            self.copy(key+'.weight',(first//2)*k,nb,raw)
            self.copy(key+'.weight_scale',first*k//8,n*k//8,s)
        g.linear('pack4',n*k//8,raw,w,k,n,odd,vec,s)
        g.linear('scales_ok',n*k//32,s,n*k//32,g.errors)
        if verify:g.linear('check4',n*k,raw,w,k,n,odd,vec,g.errors)
        if direct:g.call('cuEventRecord',ev,g.stream)
        return Matrix(g,w,s,k,n,layout)

class Matrix:
    def __init__(self,g,w,s,k,n,layout):
        self.g,self.w,self.s,self.k,self.n,self.layout=g,w,s,k,n,layout
    def project(self,x,y,width=1,warps=2,tile=0):
        warps=BLOCK
        if width not in (1,2,3,4) or warps not in (2,4,8):raise ValueError('Variantes W1/W2 y B4/B8')
        if tile:
            if self.layout!='base' or tile<=0:raise ValueError('Tramos solo para la referencia')
            if width==2 and self.n%tile==0:
                tmp=self.g.buf('referencia_intercalada',12288*8)
                for i in range(0,self.n,tile):
                    self.g.launch('q4_w2',(tile+3)//4,128,plus(self.w,i*self.k//2),
                        plus(self.s,i*self.k//8),x,plus(tmp,8*i),self.k,tile)
                self.g.linear('merge2',self.n*2,tmp,y,self.n,tile)
                return
            for j in range(width):
                for i in range(0,self.n,tile):
                    n=min(tile,self.n-i)
                    self.g.launch('q4_w1',(n+3)//4,128,plus(self.w,i*self.k//2),
                        plus(self.s,i*self.k//8),plus(x,4*j*self.k),plus(y,4*(j*self.n+i)),self.k,n)
            return
        name=('vec'+str(width) if self.layout=='vec' else
              'q4_w'+str(width)+('_b8' if warps==8 else ''))
        if self.k==1536:name="fast"+str(width)
        self.g.launch(name,((self.n//4)+warps-1)//warps,warps*32,self.w,self.s,x,y,self.k,self.n)
    def pair(self,other,x,y,z,width):
        if (self.k,self.n,self.layout)!=(other.k,other.n,'vec') or other.layout!='vec':
            raise ValueError('Dimensiones o formatos diferentes')
        assert self.k==1536
        self.g.launch('pair'+str(width),((self.n//2)+BLOCK-1)//BLOCK,BLOCK*32,self.w,self.s,other.w,other.s,x,y,z,self.k,self.n)

MODE=__import__("os").getenv("POLICY","")
BLOCK=4 if "warp4" in MODE else 8 if "warp8" in MODE else 2

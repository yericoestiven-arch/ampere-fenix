"""Control CUDA para SM87. Cómputo, conversión y validación en el dispositivo."""
import ctypes as c
import json, math, os, struct
from pathlib import Path
from contextlib import contextmanager

P, I, F = c.c_uint64, c.c_int, c.c_float
def plus(p,n):
    return P(p.value+n)

THERMAL=tuple(t for t in Path('/sys/class/thermal').glob('thermal_zone*/temp')
              if t.with_name('type').read_text().strip() in ('cpu-thermal','gpu-thermal','tj-thermal'))
def guard(limit=950000):
    avail=int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])
    if avail<limit: raise MemoryError(f'MemAvailable {avail} KiB, mínimo {limit}')
    temperatures=[int(t.read_text()) for t in THERMAL]
    if not temperatures or max(temperatures)>=75000:
        raise RuntimeError(f'Guarda térmica {temperatures}')
    return {'disponible_KiB':avail,'temperatura_mC':max(temperatures)}

class Device:
    def __init__(self):
        self.initial=guard()
        self.lib=c.CDLL('libcuda.so.1')
        self.call('cuInit',0)
        dev=I()
        self.call('cuDeviceGet',c.byref(dev),0)
        self.dev=dev
        for attr,required in [(75,8),(76,7)]:
            val=I()
            self.call('cuDeviceGetAttribute',c.byref(val),attr,dev)
            if val.value!=required: raise RuntimeError('Se requiere SM87')
        self.stream=None
        self.pool={}
        self.pinned=[]
        self.events=[]
        self.modules=[]
        self.graphs=[]
        self.functions={}
        self.reserved=0
    def __enter__(self):
        self.ctx=self.handle('cuDevicePrimaryCtxRetain',self.dev)
        try:
            self.call('cuCtxSetCurrent',self.ctx)
            self.stream=self.handle('cuStreamCreate',1)
            for path in self.module_paths:
                self.modules.append(self.handle('cuModuleLoad',os.fsencode(path)))
            self.errors=self.buf('contadores',4)
            self.call('cuMemsetD32Async',self.errors,0,c.c_size_t(1),self.stream)
            self.begin,self.end=self.event(),self.event()
            return self
        except BaseException:
            self.__exit__()
            raise
    def __exit__(self,*exc):
        try:
            if self.stream:
                self.sync()
                for graph in self.graphs: self.call('cuGraphExecDestroy',graph)
                for mod in self.modules: self.call('cuModuleUnload',mod)
                for ptr,_ in self.pool.values(): self.call('cuMemFree_v2',ptr)
                for p in self.pinned: self.call('cuMemFreeHost',p)
                for ev in self.events: self.call('cuEventDestroy_v2',ev)
                self.call('cuStreamDestroy_v2',self.stream)
        finally:
            self.call('cuCtxSetCurrent',c.c_void_p())
            self.call('cuDevicePrimaryCtxRelease_v2',self.dev)
    def call(self,name,*args):
        rc=getattr(self.lib,name)(*args)
        if rc: raise RuntimeError(f'{name}: CUDA {rc}')
    def handle(self,name,*args):
        ptr=c.c_void_p()
        self.call(name,c.byref(ptr),*args)
        return ptr
    def sync(self):
        self.call('cuStreamSynchronize',self.stream)
    def event(self):
        ev=self.handle('cuEventCreate',0)
        self.events.append(ev)
        return ev
    def room(self,n):
        free,total=c.c_size_t(),c.c_size_t()
        self.call('cuMemGetInfo_v2',c.byref(free),c.byref(total))
        if free.value<n+96*2**20 or self.reserved+n>256*2**20:
            raise MemoryError('Reserva excesiva para la sesión de laboratorio')
        guard(650000)
    def buf(self,key,n):
        if key not in self.pool:
            self.room(n)
            ptr=P()
            self.call('cuMemAlloc_v2',c.byref(ptr),c.c_size_t(n))
            self.pool[key]=(ptr,n)
            self.reserved+=n
        ptr,capacity=self.pool[key]
        if n>capacity: raise ValueError((key,n,capacity))
        return ptr
    def host(self,n):
        self.room(n)
        p=self.handle('cuMemHostAlloc',c.c_size_t(n),2)
        self.pinned.append(p)
        self.reserved+=n
        return p
    def launch(self,name,grid,threads,*args,shared=0,lanes=1):
        if name not in self.functions:
            mod=self.modules[int(len(self.modules)>1 and name.startswith("q4_"))]
            self.functions[name]=self.handle('cuModuleGetFunction',mod,name.encode())
        vals=[I(x) if type(x)==int else x for x in args]
        params=(c.c_void_p*len(vals))(*(c.cast(c.byref(a),c.c_void_p) for a in vals))
        self.call('cuLaunchKernel',self.functions[name],grid,lanes,1,threads,1,1,
                  shared,self.stream,params,c.c_void_p())
    def linear(self,name,n,*args):
        self.launch(name,(n+255)//256,256,*args)
    def ids(self,ptr,n):
        self.sync()
        values=(c.c_uint*n)()
        self.call('cuMemcpyDtoH_v2',values,ptr,c.c_size_t(4*n))
        return list(values)
    def ok(self):
        count=self.ids(self.errors,1)[0]
        if count:raise ArithmeticError(f'{count} discrepancias o valores inválidos en GPU')
    def compare(self,a,b,n):
        self.linear('check',n,a,b,n,self.errors)
    @contextmanager
    def graph(self,fn):
        self.sync()
        self.call('cuStreamBeginCapture_v2',self.stream,1)
        graph=c.c_void_p()
        try:
            fn()
        finally:
            self.call('cuStreamEndCapture',self.stream,c.byref(graph))
        try:
            ex=self.handle('cuGraphInstantiateWithFlags',graph,P(0))
        finally:
            self.call('cuGraphDestroy',graph)
        self.graphs.append(ex)
        try:
            yield lambda:self.call('cuGraphLaunch',ex,self.stream)
        finally:
            self.sync()
            self.call('cuGraphExecDestroy',ex)
            self.graphs.remove(ex)
    def time(self,fn,repeats=1):
        self.call('cuEventRecord',self.begin,self.stream)
        for _ in range(repeats):fn()
        self.call('cuEventRecord',self.end,self.stream)
        self.call('cuEventSynchronize',self.end)
        ms=F()
        self.call('cuEventElapsedTime',c.byref(ms),self.begin,self.end)
        return ms.value*1000/repeats

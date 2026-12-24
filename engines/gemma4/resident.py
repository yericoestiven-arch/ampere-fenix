"""Ensayo aislado SM87. Ejecutar desde la raíz del proyecto, misma fuente y mismo CUBIN."""
import ctypes as c
import json, sys, time, datetime, os
from types import SimpleNamespace
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
from src.fenix_gpu.device import Device,Weights,guard,plus
from src.fenix_gpu.model import D,PLE,PREFIX,Block,L,validate,tokens
from src.fenix_gpu.bench import report

MIB=2**20
class LabDevice(Device):
    def room(self,n):
        # Solo esta prueba admite un conjunto residente de hasta 2.375 GiB.
        if self.reserved+n>2660*MIB:raise MemoryError('Límite de la sesión residente')
        guard(800000+(n+1023)//1024)
        free,total=c.c_size_t(),c.c_size_t()
        self.call('cuMemGetInfo_v2',c.byref(free),c.byref(total))
        if free.value<n+256*MIB:raise MemoryError('Margen CUDA insuficiente')

class Resident(Weights):
    def __init__(self,g,path):
        super().__init__(g,path)
        self.mats={}
        self.ple={}
        self.table={}
        self.hits=0
        self.locked=False
        self.preloaded=False
        self.misses=0
    def prefetch(self,layer):
        pass
    def matrix(self,key,slot,layout='vec',first=0,rows=None,capacity=0,verify=False):
        if layout!='vec':raise ValueError('Solo CUDA vectorial')
        ident=(key,first,rows)
        if ident not in self.mats:
            if self.preloaded:raise RuntimeError('Matriz fuera del conjunto residente')
            self.mats[ident]=super().matrix(key,'resident-'+str(len(self.mats)),layout,first,rows,0,verify)
        return self.mats[ident]
    def load(self):
        g=self.g
        validate(self)
        self.half(PREFIX+'norm.weight',D)
        self.half(PREFIX+'per_layer_projection_norm.weight',256)
        self.matrix(PREFIX+'per_layer_model_projection','ple_model')
        for i in range(L):
            Block(g,self,i)
            g.ok()
        for first in range(0,262144,8192):
            self.matrix('lm_head','head','vec',first,8192)
        self.cache=g.buf('cache_ple',4096*PLE*2)
        g.ok()
        self.preloaded=True
    def copy(self,key,offset,n,dest):
        if not self.preloaded:return super().copy(key,offset,n,dest)
        if key==PREFIX+'embed_tokens.weight':
            row,rem=divmod(offset,2*D)
            if rem or n!=2*D:raise ValueError('Forma entrada')
            return super().copy(key,offset,n,dest)
        elif key==PREFIX+'embed_tokens_per_layer.weight':
            row,rem=divmod(offset,2*PLE)
            if rem or n!=2*PLE or row>=262144:raise ValueError('Forma PLE')
            if row not in self.ple:
                if self.locked:raise RuntimeError('Falta de fila con el archivo cerrado')
                if len(self.ple)>=4096:return super().copy(key,offset,n,dest)
                src=plus(self.cache,len(self.ple)*n)
                super().copy(key,offset,n,src)
                self.ple[row]=src
                self.misses+=1
            else:self.hits+=1
            src=self.ple[row]
        else:raise RuntimeError('Se solicitó un peso que debía estar residente')
        self.g.call('cuMemcpyDtoDAsync_v2',dest,src,n,self.g.stream)

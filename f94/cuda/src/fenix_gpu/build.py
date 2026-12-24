"""Construye un CUBIN SM87 con el NVRTC local. No instala paquetes."""
import os
import ctypes as ct
from pathlib import Path

def compile_cuda(source, target):
    lib=ct.CDLL(os.environ.get("FENIX_NVRTC","libnvrtc.so.13"))
    prog=ct.c_void_p()
    P=ct.byref
    def call(name,*args):
        rc=getattr(lib,name)(*args)
        if rc: raise RuntimeError(f"{name}: {rc}")
    call("nvrtcCreateProgram",P(prog),source.read_bytes(),b"fenix.cu",0,None,None)
    try:
        flags=[b"--gpu-architecture=sm_87",b"--std=c++17",b"--fmad=true"]
        rc=lib.nvrtcCompileProgram(prog,len(flags),(ct.c_char_p*len(flags))(*flags))
        n=ct.c_size_t()
        if rc:
            call("nvrtcGetProgramLogSize",prog,P(n))
            log=ct.create_string_buffer(n.value)
            call("nvrtcGetProgramLog",prog,log)
            raise RuntimeError(log.value.decode())
        call("nvrtcGetCUBINSize",prog,P(n))
        data=ct.create_string_buffer(n.value)
        call("nvrtcGetCUBIN",prog,data)
        with target.open('xb') as f:
            f.write(data.raw)
    finally:
        call("nvrtcDestroyProgram",P(prog))

if __name__=="__main__":
    root=Path(__file__).resolve().parent
    compile_cuda(root/"bolt93.cu",root/"bolt93b.cubin")

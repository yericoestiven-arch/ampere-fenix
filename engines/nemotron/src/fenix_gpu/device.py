from core.cuda import Device as CudaDevice, guard, plus, P, I, F
from pathlib import Path
import ctypes as c
import json, math, os, struct
from contextlib import contextmanager

folder=Path(__file__).resolve().parent

class Device(CudaDevice):
    module_paths=(folder/'bolt93b.cubin',)

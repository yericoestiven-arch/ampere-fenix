"""Fénix F100. Un servidor local y un único trabajador CUDA a la vez."""
import argparse
import os
import sys
from http.server import ThreadingHTTPServer
from core.settings import ROOT, CFG, MODELS, check

def main():
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["build","check","run"])
    p.add_argument("--model",choices=list(MODELS))
    args=p.parse_args()
    names=[args.model] if args.model else list(MODELS)
    if args.action=="build":
        from core.build import compile_cuda
        os.environ['FENIX_NVRTC']=CFG['nvrtc']
        for name in names:
            folder=ROOT/"engines"/MODELS[name]/"src/fenix_gpu"
            gemma=name=="gemma"
            compile_cuda(folder/("fenix.cu" if gemma else "bolt93.cu"),
                         folder/("fenix.cubin" if gemma else "bolt93b.cubin"),not gemma)
        return
    if args.action=="check":
        for name in names:
            check(name)
            print(name,"archivos presentes")
        return
    if args.model:
        CFG["default_model"]=args.model
    os.environ["CUDA_CACHE_DISABLE"]="1"
    from api.server import make_handler
    from core.router import Router
    router=Router()
    port=CFG["port"]
    try:
        router.select(CFG["default_model"])
        with ThreadingHTTPServer(("127.0.0.1",port),make_handler(router,port)) as server:
            print(f"Fénix F100 · http://127.0.0.1:{port}",flush=True)
            server.serve_forever()
    finally:
        router.close()

if __name__=="__main__":
    main()

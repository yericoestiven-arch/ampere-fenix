// Ampere Fénix. Kernels SM87 compilados en memoria con NVRTC, sin fast-math.
using U = unsigned;
using H = unsigned short;
using B = unsigned char;
#define KERNEL extern "C" __global__
#define IDX (blockIdx.x * blockDim.x + threadIdx.x)
__device__ float half_to_float(H v) {
    float f;
    asm("cvt.f32.f16 %0,%1;" : "=f"(f) : "h"(v));
    return f;
}
__device__ float sum32(float a) {
    #pragma unroll
    for(int i=16;i;i>>=1) a = __fadd_rn(a,__shfl_xor_sync(0xffffffff,a,i));
    return a;
}
__device__ float reduce(float x, bool maximum=false) {
    __shared__ float shared[32];
    int lane=threadIdx.x&31, warp=threadIdx.x>>5;
    #pragma unroll
    for(int i=16;i;i>>=1) {
        float b=__shfl_xor_sync(0xffffffff,x,i);
        x=maximum?fmaxf(x,b):x+b;
    }
    if(!lane) shared[warp]=x;
    __syncthreads();
    x=lane<blockDim.x/32 ? shared[lane] : (maximum?-3.4e38f:0.f);
    __syncthreads();
    #pragma unroll
    for(int i=16;i;i>>=1) {
        float b=__shfl_xor_sync(0xffffffff,x,i);
        x=maximum?fmaxf(x,b):x+b;
    }
    return x;
}
KERNEL void convert(const H *x,float *y,int n,float scale) {
    int i=IDX;
    if(i<n) y[i]=half_to_float(x[i])*scale;
}
// Archivo: dos filas por byte. Salida clásica: dos columnas adyacentes.
// Salida vectorial: ocho grupos de 32 columnas por baldosa, un uint por hilo.
KERNEL void pack4(const B *src, U *dst,int k,int rows,int odd,int vector,const float *s) {
    int i=IDX;
    if(i>=rows*(k/8)) return;
    int row=i/(k/8), j=i%(k/8);
    const B *srcrow=src+((row+odd)>>1)*k;
    int shift=4*((row+odd)&1);
    int col=(j/4)*32+(j%4)*4;
    U q=0;
    #pragma unroll
    for(int u=0;u<8;u++)
        q |= U(((srcrow[col+(u/4)*16+u%4]>>shift)&15)^8)<<(4*u);
    int tile=(row/4)*(k/64)+(j/32)*4+(row%4);
    dst[(tile/4)*144+4*(i%32)+row%4]=q;
    if(i%32<8) {
        H bits; float scale=s[(i/32)*8+i%32];
        asm("cvt.rn.f16.f32 %0,%1;":"=h"(bits):"f"(scale));
        ((H*)(dst+(tile/4)*144+128))[4*(i%32)+row%4]=bits;
    }
}
KERNEL void check4(const B *raw,const B *out,int k,int n,int odd,int vector,U *bad) {
    int i=IDX;
    if(i>=n*k) return;
    int r=i/k,c=i%k;
    int src=(raw[((r+odd)/2)*k+c]>>(4*((r+odd)%2)))&15;
    int mapped=vector ? (c/256)*256+(c%32)*8+(c/32)%8 : c;
    int dst=(out[r*(k/2)+mapped/2]>>(4*(mapped%2)))&15;
    if(dst!=(src^8)) atomicAdd(bad,1u);
}
KERNEL void scales_ok(const float* s,int n,U* bad) {
    int i=IDX;
    if(i<n && (!(s[i]>0) || !isfinite(s[i]))) atomicAdd(bad,1u);
}
KERNEL void check(const U *a,const U *b,int n,U *bad) {
    int i=IDX;
    if(i<n && (a[i]!=b[i] || (a[i]&0x7f800000)==0x7f800000)) atomicAdd(bad,1u);
}
template<int W> __device__ void mv(const U *w,const float *s,const float *x,
                                   float *y,int k,int n,int row) {
    if(W==1)row*=4;
    if(row>=n)return;
    int lane=threadIdx.x&31;
    w+=(row/4)*(k/256)*144;
    float a[4]={0,0,0,0};
    for(int c=0;c<k;c+=256){
        const U* tile=w+(c/256)*144;
        uint4 v=((const uint4*)tile)[lane];
        uint2 scales=((const uint2*)(tile+128))[lane/4];
        U bits[4]={v.x,v.y,v.z,v.w};
        float scale[4]={half_to_float(scales.x),half_to_float(scales.x>>16),half_to_float(scales.y),half_to_float(scales.y>>16)};
        const float4 *input=(const float4*)(x+c+(lane/4)*32+(lane%4)*4);
        float4 f=input[0],g=input[4];
        float xx[8]={f.x,f.y,f.z,f.w,g.x,g.y,g.z,g.w};
        #pragma unroll
        for(int j=0;j<(W==1?4:2);j++){
            int index=W==1?j:row%4;
            U q=bits[index];
            float partial=0;
            #pragma unroll
            for(int u=0;u<8;u++){
                float r=__uint_as_float(0x4b000000u|((q>>(u*4))&15))-8388616.f;
                partial=__fmaf_rn(r,(W==2&&j==1)?x[k+c+(lane/4)*32+(lane%4)*4+(u/4)*16+u%4]:xx[u],partial);
            }
            a[j]=__fmaf_rn(partial,scale[index],a[j]);
        }
    }
    #pragma unroll
    for(int j=0;j<(W==1?4:2);j++){
        float acc=sum32(a[j]);
        if(!lane)y[row+(W==1?j:j*n)]=acc;
    }
}
#define PROJ(W) KERNEL void vec##W(const U *w,const float *s,const float *x,float *y,int k,int n) { mv<W>(w,s,x,y,k,n,IDX/32); }
PROJ(1)
PROJ(2)
// Una sola operación gate/up para las formas que comparten activación y ancho.
#define PAIR(W) KERNEL void pair##W(const U* a,const float* sa,const U* b,const float* sb,const float* x,float* y,float* z,int k,int n) { int r=IDX/32; int nr=W==1?n/4:n; bool up=r>=nr; mv<W>(up?b:a,up?sb:sa,x,up?z:y,k,n,up?r-nr:r); }
PAIR(1)
PAIR(2)
template<int d> __device__ __forceinline__ void rn(const float* x,const H* weight,float* y,const float* residual,const H* scalar,float factor) {
    int base=blockIdx.x*d+threadIdx.x;
    float temp[d/256],v=0;
    #pragma unroll
    for(int u=0;u<d/256;u++){
        float f=x[base+u*256]*factor;
        temp[u]=f;
        v+=f*f;
    }
    float r=rsqrtf(reduce(v)/d+1.e-6f);
    #pragma unroll
    for(int u=0;u<d/256;u++){
        int i=base+u*256;
        float f=temp[u]*r*(weight?half_to_float(weight[threadIdx.x+u*256]):1.f);
        if(residual)f+=residual[i];
        y[i]=scalar?f*half_to_float(scalar[0]):f;
    }
}
KERNEL void rms_norm(const float* x,const H* weight,float* y,int d,const float* residual,const H* scalar,float factor){
    if(d==1536)rn<1536>(x,weight,y,residual,scalar,factor);
    else rn<256>(x,weight,y,residual,scalar,factor);
}
KERNEL void ple_mix(float *proj, const H *row, int n) {
    int i=IDX;
    if(i<n) proj[i]=(proj[i]+16.f*half_to_float(row[i]))*0.7071067811865475f;
}
KERNEL void gelu_mul(float *g,const float *u,int width,int stride,int off,int n) {
    int i=IDX;
    if(i>=n) return;
    float v=g[i];
    float gelu=.5f*v*(1.f+tanhf(.7978845608028654f*(v+.044715f*v*v*v)));
    g[i]=gelu*u[(i/width)*stride+off+i%width];
}
// El anillo local retiene una posición extra para consultas de dos entradas.
__device__ int currentPos;
KERNEL void setPos(int p){ currentPos=p; }
KERNEL void prepare(float *q,const float *k,const float *v,const H *qw,const H *kw,
                    float *kc,float *vc,int d,int cap,int pos,int own) {
    if(pos<0)pos=currentPos;
    int t=threadIdx.x,h=blockIdx.x%(own?10:8),tok=blockIdx.x/(own?10:8);
    bool query=h<8, val=h==9;
    const float* x=query ? q+(tok*8+h)*d : (val?v:k)+tok*d;
    float* dst=query ? q+(tok*8+h)*d : (val?vc:kc)+((pos+tok)%cap)*d;
    float a=x[t],b=x[t+d/2];
    float inv=rsqrtf(reduce(a*a+b*b)/d+1.e-6f);
    a*=inv; b*=inv;
    if(!val) {
        const H *w=query?qw:kw;
        a*=half_to_float(w[t]); b*=half_to_float(w[t+d/2]);
        if(d==256 || t<d/8) {
            float theta=(pos+tok)*powf(d==256?10000.f:1000000.f,-2.f*t/d);
            float sn,cs; sincosf(theta,&sn,&cs);
            float z=a*cs-b*sn;
            b=b*cs+a*sn; a=z;
        }
    }
    dst[t]=a; dst[t+d/2]=b;
}
template<int d> __device__ __forceinline__ void attend(const float* q,const float* kc,const float* vc,float* out,
                      int cap,int pos,int local) {
    if(pos<0)pos=currentPos;
    extern __shared__ float logits[];
    int t=threadIdx.x, lane=t%32,warp=t/32,b=blockIdx.x;
    int last=pos+b/8, first=local?max(0,last-511):0;
    int n=last-first+1;
    float top=-3.4e38f;
    for(int j=warp;j<n;j+=blockDim.x/32) {
        int off=first+j; int base=(off<cap?off:off%cap)*d;
        float a=0;
        for(int z=lane;z<d;z+=32) a+=q[b*d+z]*kc[base+z];
        a=sum32(a);
        if(!lane) logits[j]=a;
        top=fmaxf(top,a);
    }
    top=reduce(top,true);
    float sum=0;
    for(int j=t;j<n;j+=blockDim.x) {
        float a=expf(logits[j]-top); logits[j]=a; sum+=a;
    }
    float inv=1.f/reduce(sum);
    for(int j=t;j<n;j+=blockDim.x) logits[j]*=inv;
    __syncthreads();
    for(int z=t;z<d;z+=blockDim.x) {
        float a=0;
        int start=first>=cap?first%cap:first;
        const float* v=vc+z;
        int end=min(n,cap-start);
        #pragma unroll 16
        for(int j=0;j<end;j++) a+=logits[j]*v[(start+j)*d];
        #pragma unroll 16
        for(int j=end;j<n;j++) a+=logits[j]*v[(j-end)*d];
        out[b*d+z]=a;
    }
}

#define ATTN(N) KERNEL void attention##N(const float* q,const float* kc,const float* vc,float* out,int cap,int pos,int local){ attend<N>(q,kc,vc,out,cap,pos,local); }
ATTN(256)
ATTN(512)
// Reducción estable. En empate gana el ID más bajo, tras el softcap.
KERNEL void best(const float *x,float *scores,int *ids,int n,int offset,U *bad) {
    __shared__ int which[256];
    __shared__ float vals[256];
    int t=threadIdx.x, b=blockIdx.x;
    float s=offset?scores[b]:-3.4e38f;
    int id=offset?ids[b]:2147483647;
    for(int i=t;i<n;i+=256) {
        float v=x[b*n+i];
        if(!isfinite(v)) atomicAdd(bad,1u);
        float a=30.f*tanhf(v/30.f);
        if(a>s || (a==s && offset+i<id)) {s=a; id=offset+i;}
    }
    vals[t]=s; which[t]=id; __syncthreads();
    for(int k=128;k;k/=2) {
        if(t<k && (vals[t+k]>vals[t] || (vals[t+k]==vals[t] && which[t+k]<which[t]))) {
            vals[t]=vals[t+k]; which[t]=which[t+k];
        }
        __syncthreads();
    }
    if(!t) {scores[b]=vals[0]; ids[b]=which[0];}
}

// Reúne en GPU los dos vectores que el CUBIN anterior entrega por tramo.
KERNEL void merge2(const float *x,float *y,int rows,int tile) {
    int i=IDX;
    if(i>=2*rows) return;
    int r=i%rows, b=i/rows;
    y[i]=x[2*(r/tile)*tile+b*tile+r%tile];
}

KERNEL void partial_best(const float *x,float *scores,int *ids,int n,int offset,U *bad) {
    __shared__ int which[256];
    __shared__ float vals[256];
    int t=threadIdx.x, b=blockIdx.x;
    float s=-3.4e38f; offset=b*n;
    int id=2147483647;
    for(int i=t;i<n;i+=256) {
        float v=x[b*n+i];
        if(!isfinite(v)) atomicAdd(bad,1u);
        float a=30.f*tanhf(v/30.f);
        if(a>s || (a==s && offset+i<id)) {s=a; id=offset+i;}
    }
    vals[t]=s; which[t]=id; __syncthreads();
    for(int k=128;k;k/=2) {
        if(t<k && (vals[t+k]>vals[t] || (vals[t+k]==vals[t] && which[t+k]<which[t]))) {
            vals[t]=vals[t+k]; which[t]=which[t+k];
        }
        __syncthreads();
    }
    if(!t) {scores[b]=vals[0]; ids[b]=which[0];}
}


KERNEL void finish_best(const int *src,const float *x,float *scores,int *ids,int n,int offset,U *bad) {
    __shared__ int which[256];
    __shared__ float vals[256];
    int t=threadIdx.x, b=blockIdx.x;
    float s=offset?scores[b]:-3.4e38f;
    int id=offset?ids[b]:2147483647;
    for(int i=t;i<n;i+=256) {
        float v=x[b*n+i];
        if(!isfinite(v)) atomicAdd(bad,1u);
        float a=v;
        if(a>s || (a==s && src[i]<id)) {s=a; id=src[i];}
    }
    vals[t]=s; which[t]=id; __syncthreads();
    for(int k=128;k;k/=2) {
        if(t<k && (vals[t+k]>vals[t] || (vals[t+k]==vals[t] && which[t+k]<which[t]))) {
            vals[t]=vals[t+k]; which[t]=which[t+k];
        }
        __syncthreads();
    }
    if(!t) {++currentPos; scores[b]=vals[0]; ids[b]=which[0];}
}

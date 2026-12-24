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
    dst[(tile/4)*128+4*(i%32)+row%4]=q;
    if(i%32<8) {
        H bits; float scale=s[(i/32)*8+i%32];
        asm("cvt.rn.f16.f32 %0,%1;":"=h"(bits):"f"(scale));
        ((H*)(dst+rows*(k/8)+(tile/4)*16))[4*(i%32)+row%4]=bits;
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
template<int W,bool local=false> __device__ __forceinline__ void mv(const U *w,const float *s,const float *x,
                                   float *y,int k,int n,int row) {
    row*=4;
    if(row>=n)return;
    int lane=threadIdx.x&31;
    const U* scalesBase=w+n*(k/8)+(row/4)*(k/256)*16;
    w+=(row/4)*(k/256)*128;
    float acc[W][4]={};
    #pragma unroll 1
    for(int c=0;c<k;c+=256){
        const U* tile=w+(c/256)*128;
        uint4 v=__ldcs(((const uint4*)tile)+lane);
        uint2 scales=__ldcs(((const uint2*)(scalesBase+(c/256)*16))+lane/4);
        U bits[4]={v.x,v.y,v.z,v.w};
        float scale[4]={half_to_float(scales.x),half_to_float(scales.x>>16),half_to_float(scales.y),half_to_float(scales.y>>16)};
        float xx[W][8];
        #pragma unroll
        for(int t=0;t<W;t++){
            const float4* p=(const float4*)(x+t*k+c+(lane/4)*32+(lane%4)*4);
            float4 f=__ldg(p),h=__ldg(p+4);
            xx[t][0]=f.x;xx[t][1]=f.y;xx[t][2]=f.z;xx[t][3]=f.w;
            xx[t][4]=h.x;xx[t][5]=h.y;xx[t][6]=h.z;xx[t][7]=h.w;
        }
        #pragma unroll
        for(int j=0;j<4;j++){
            float partial[W]={};
            #pragma unroll
            for(int u=0;u<8;u++){
                constexpr int group=4;
                int shift=4*(u%group);
                U base=(150u-shift)<<23;
                U aligned=bits[j]>>(4*(u/group)*group);
                float r=__uint_as_float(base|(aligned&(15u<<shift)))-__uint_as_float(base|(8u<<shift));
                #pragma unroll
                for(int t=0;t<W;t++) partial[t]=__fmaf_rn(r,xx[t][u],partial[t]);
            }
            #pragma unroll
            for(int t=0;t<W;t++)acc[t][j]=__fmaf_rn(partial[t],scale[j],acc[t][j]);
        }
    }
    #pragma unroll
    for(int t=0;t<W;t++){
        #pragma unroll
        for(int j=0;j<4;j++){
            float a=sum32(acc[t][j]);
            if(!lane)y[local?t*16+4*(threadIdx.x/32)+j:t*n+row+j]=a;
        }
    }
}
#define PROJ(W) KERNEL void vec##W(const U *w,const float *s,const float *x,float *y,int k,int n) { mv<W>(w,s,x,y,k,n,IDX/32); }
PROJ(1)
PROJ(2)
PROJ(3)
PROJ(4)
// Una sola operación gate/up para las formas que comparten activación y ancho.
#define PAIR(W) KERNEL void pair##W(const U* a,const float* sa,const U* b,const float* sb,const float* x,float* y,float* z,int k,int n) { int r=IDX/32; int nr=n/4; bool up=r>=nr; mv<W>(up?b:a,up?sb:sa,x,up?z:y,1536,n,up?r-nr:r); }
PAIR(1)
PAIR(2)
PAIR(3)
PAIR(4)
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
__device__ int branching;
KERNEL void branchMode(int enabled){branching=enabled;}
KERNEL void repair(float *key,float *value,int pos,int d,int cap){
 int i=threadIdx.x;
 key[((pos+1)%cap)*d+i]=key[((pos+2)%cap)*d+i];
 value[((pos+1)%cap)*d+i]=value[((pos+2)%cap)*d+i];
}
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
            float theta=(pos+tok-int(branching && tok==2))*powf(d==256?10000.f:1000000.f,-2.f*t/d);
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
    bool sibling=branching && b/8==2; int last=pos+b/8-int(sibling), first=local?max(0,last-511):0;
    int n=last-first+1;
    float top=-3.4e38f;
    for(int j=warp;j<n;j+=blockDim.x/32) {
        int off=first+j+int(sibling && j==n-1); int base=(off<cap?off:off%cap)*d;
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
        int lim=n-int(sibling); int end=min(lim,cap-start);
        #pragma unroll 16
        for(int j=0;j<end;j++) a+=logits[j]*v[(start+j)*d];
        #pragma unroll 16
        for(int j=end;j<lim;j++) a+=logits[j]*v[(j-end)*d];
        if(sibling)a+=logits[lim]*v[((last+1)%cap)*d];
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


KERNEL void tiled_best(const float *x,float *scores,int *ids,int n,int offset,U *bad) {
    __shared__ int which[256];
    __shared__ float vals[256];
    int t=threadIdx.x, b=blockIdx.x;
    float s=-3.4e38f; int stride=offset; offset=b*n;
    int id=2147483647;
    for(int i=t;i<n;i+=256) {
        float v=x[(b/8)*8192*stride+(b%8)*1024+i];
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

__device__ int draftPos;
KERNEL void offset_draft(int delta){draftPos=currentPos-1;}
// Separar escalas por bloque Q8_0 de los valores enteros.
KERNEL void unpack8(const H* src,H* values,H* scales,int n){
    int i=IDX;
    if(i<n){ values[i]=src[i+i/16+1]; if(i%16==0)scales[i/16]=src[i+i/16]; }
}
KERNEL void packnorm(const float *v,H *h,int n){
    int t=IDX;
    if(t<n){ H x; asm("cvt.rn.f16.f32 %0,%1;":"=h"(x):"f"(v[t]));h[t]=x; }
}
KERNEL void q8dot(const uint2 *w,const H* scales,const float4* x,float *out,int k){
    int lane=threadIdx.x%32,row=IDX/32;
    float r=0;
    #pragma unroll 1
    for(int c=0;c<k;c+=256){
        int i=row*k+c+lane*8;
        uint2 q=w[i/8];
        float4 a=x[c/4+2*lane],b=x[c/4+2*lane+1];
        float p[8]={a.x,a.y,a.z,a.w,b.x,b.y,b.z,b.w};
        float v=0;
        #pragma unroll
        for(int j=0;j<8;j++){
            float u=(float)(signed char)((j<4?q.x:q.y)>>(8*(j%4)));
            v=__fmaf_rn(u,p[j],v);
        }
        r=__fmaf_rn(v,half_to_float(scales[i/32]),r);
    }
    r=sum32(r); if(!lane)out[row]=r;
}
KERNEL void rotate_draft(float *q,const H* w,int d,int delta){
    int t=threadIdx.x;
    float *v=q+blockIdx.x*d;
    float a=v[t],b=v[t+d/2];
    float inv=rsqrtf(reduce(a*a+b*b)/d+1.e-6f);
    a*=inv*half_to_float(w[t]); b*=inv*half_to_float(w[t+d/2]);
    if(d==256 || t<d/8){
        float theta=(currentPos+delta)*powf(d==256?10000.f:1000000.f,-2.f*t/d);
        float sn,cs;sincosf(theta,&sn,&cs);
        float x=a*cs-b*sn; b=b*cs+a*sn; a=x;
    }
    v[t]=a; v[t+d/2]=b;
}
KERNEL void draftatt256(const float* q,const float* k,const float* v,float* out,int cap){attend<256>(q,k,v,out,cap,draftPos,1);}
KERNEL void draftatt512(const float* q,const float* k,const float* v,float* out,int cap){attend<512>(q,k,v,out,cap,draftPos,0);}
KERNEL void draft2(const uint2 *w,const H* scales,const float4* x,float *out,int k){
    int lane=threadIdx.x%32,row=IDX/32;
    #pragma unroll
    for(int t=0;t<2;t++){
    int ix=row*2+t; float r=0;
    for(int c=0;c<256;c+=256){
        int i=ix*k+c+lane*8;
        uint2 q=w[i/8];
        float4 a=x[c/4+2*lane],b=x[c/4+2*lane+1];
        float p[8]={a.x,a.y,a.z,a.w,b.x,b.y,b.z,b.w};
        float v=0;
        #pragma unroll
        for(int j=0;j<8;j++){
            float u=(float)(signed char)((j<4?q.x:q.y)>>(8*(j%4)));
            v=__fmaf_rn(u,p[j],v);
        }
        r=__fmaf_rn(v,half_to_float(scales[i/32]),r);
    }
    r=sum32(r); if(!lane)out[ix]=r;
    }
}
KERNEL void draft4(const uint2 *w,const H* scales,const float4* x,float *out,int k){
    int lane=threadIdx.x%32,row=IDX/32;
    #pragma unroll
    for(int t=0;t<4;t++){
    int ix=row*4+t; float r=0;
    for(int c=0;c<256;c+=256){
        int i=ix*k+c+lane*8;
        uint2 q=w[i/8];
        float4 a=x[c/4+2*lane],b=x[c/4+2*lane+1];
        float p[8]={a.x,a.y,a.z,a.w,b.x,b.y,b.z,b.w};
        float v=0;
        #pragma unroll
        for(int j=0;j<8;j++){
            float u=(float)(signed char)((j<4?q.x:q.y)>>(8*(j%4)));
            v=__fmaf_rn(u,p[j],v);
        }
        r=__fmaf_rn(v,half_to_float(scales[i/32]),r);
    }
    r=sum32(r); if(!lane)out[ix]=r;
    }
}
KERNEL void draft8(const uint2 *w,const H* scales,const float4* x,float *out,int k){
    int lane=threadIdx.x%32,row=IDX/32;
    #pragma unroll
    for(int t=0;t<8;t++){
    int ix=row*8+t; float r=0;
    for(int c=0;c<256;c+=256){
        int i=ix*k+c+lane*8;
        uint2 q=w[i/8];
        float4 a=x[c/4+2*lane],b=x[c/4+2*lane+1];
        float p[8]={a.x,a.y,a.z,a.w,b.x,b.y,b.z,b.w};
        float v=0;
        #pragma unroll
        for(int j=0;j<8;j++){
            float u=(float)(signed char)((j<4?q.x:q.y)>>(8*(j%4)));
            v=__fmaf_rn(u,p[j],v);
        }
        r=__fmaf_rn(v,half_to_float(scales[i/32]),r);
    }
    r=sum32(r); if(!lane)out[ix]=r;
    }
}

KERNEL void short_pack(const signed char* src,const H* scales,U* packed){
    int row=IDX/32,lane=IDX%32,group=row*8+lane/4;
    int base=group*32+(lane%4)*4;
    U bits=0;
    #pragma unroll
    for(int j=0;j<8;j++){
        int q=src[base+(j/4)*16+j%4];
        int rounded=__float2int_rn(q*(7.f/127.f));
        bits|=U(min(15,max(0,rounded+8)))<<(4*j);
    }
    U *p=packed+(row/4)*144;
    p[lane*4+row%4]=bits;
    if(!(lane%4)){
        float f=half_to_float(scales[group])*(127.f/7.f);
        H h;asm("cvt.rn.f16.f32 %0,%1;":"=h"(h):"f"(f));
        ((H*)(p+128))[lane+row%4]=h;
    }
}
KERNEL void rerank(const signed char* w,const H* scales,const float* x,const int *ids,float *scores,float gain){
    int warp=IDX/32,lane=IDX%32;
    int row=ids[warp],off=row*256+lane*8;
    float v=0;
    #pragma unroll
    for(int j=0;j<8;j++)v=__fmaf_rn(float(w[off+j]),x[lane*8+j],v);
    v=sum32(v*half_to_float(scales[off/32]));
    if(lane==0)scores[warp]=gain>0.f?v*gain:30.f*tanhf(v/30.f);
}
KERNEL void synth(float *x,int seed){
    U a=(seed+123u)*747796405u+IDX*2891336453u;
    a=((a>>((a>>28)+4))^a)*277803737u;
    x[IDX]=float(int((a>>22)^a))*4.656612873e-10f;
}
KERNEL void hits(const int *a,const int *b,U *out){if(a[0]==b[0])atomicAdd(out,1u);}
KERNEL void confidence(const float *scores,const int *ids,const int *selected,float *margin,int limit){
 int t=threadIdx.x;
 float first=-3.4e38f,second=-3.4e38f;
 for(int j=t;j<limit;j+=256){
  if(ids[j]==*selected)first=scores[j];else second=fmaxf(second,scores[j]);
 }
 float a=reduce(first,true);
 __syncthreads();
 float b=reduce(second,true);
 __syncthreads();
 float z=0.f;
 for(int j=t;j<limit;j+=256)z+=expf(scores[j]-a);
 float total=reduce(z);
 if(!t){margin[0]=a-b; margin[2]=1.f/total; margin[3]=expf(b-a)/total;}
 __syncthreads();
 for(int j=t;j<limit;j+=256)
  if(ids[j]!=*selected && scores[j]==b)atomicMin(((unsigned*)margin)+1,(unsigned)ids[j]);
}

KERNEL void all_best(const float *x,float *scores,int *ids,int n,int offset,U *bad) {
    __shared__ int which[256];
    __shared__ float vals[256];
    int t=threadIdx.x, b=blockIdx.x%256; x+=(blockIdx.x/256)*8192;
    float s=-3.4e38f; int stride=offset; offset=b*n;
    int id=2147483647;
    for(int i=t;i<n;i+=256) {
        float v=x[(b/8)*8192*stride+(b%8)*1024+i];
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
    if(!t) {scores[blockIdx.x]=vals[0]; ids[blockIdx.x]=which[0];}
}


KERNEL void all_finish(const int *src,const float *x,float *scores,int *ids,int n,int offset,U *bad) {
    __shared__ int which[256];
    __shared__ float vals[256];
    int t=threadIdx.x, b=blockIdx.x;
    float s=-3.4e38f;
    int id=2147483647;
    for(int i=t;i<n;i+=256) {
        float v=x[b*n+i];
        if(!isfinite(v)) atomicAdd(bad,1u);
        float a=v;
        if(a>s || (a==s && src[b*n+i]<id)) {s=a; id=src[b*n+i];}
    }
    vals[t]=s; which[t]=id; __syncthreads();
    for(int k=128;k;k/=2) {
        if(t<k && (vals[t+k]>vals[t] || (vals[t+k]==vals[t] && which[t+k]<which[t]))) {
            vals[t]=vals[t+k]; which[t]=which[t+k];
        }
        __syncthreads();
    }
    if(!t) {if(!b)currentPos+=gridDim.x; scores[b]=vals[0]; ids[b]=which[0];}
}

KERNEL void centroid(const H *w,const float *x,float *score){
    int i=IDX/32,t=IDX%32;
    float s=0;
    #pragma unroll
    for(int j=t;j<256;j+=32)s=__fmaf_rn(__uint_as_float(U(w[i*256+j])<<16),x[j],s);
    s=sum32(s);
    if(!t)score[i]=s;
}
KERNEL void choose_groups(const float *score,const long long *order,int *ids,int limit,U *errors){
    __shared__ float v[2048];
    __shared__ int ix[2048];
    int t=threadIdx.x;
    for(int i=t;i<2048;i+=256){v[i]=score[i];ix[i]=i;}
    __syncthreads();
    for(int k=2;k<=2048;k*=2){
        for(int step=k/2;step;step/=2){
            for(int a=t;a<1024;a+=256){
                int i=(a/step)*2*step+(a%step),j=i+step;
                float x=v[i],y=v[j];
                int l=ix[i],r=ix[j];
                if((x<y||(x==y&&l>r))==((i&k)==0)){
                    v[i]=y;v[j]=x;ix[i]=r;ix[j]=l;
                }
            }
            __syncthreads();
        }
    }
    for(int i=t;i<limit;i+=256){
        long long id=order[128*ix[i/128]+i%128];
        if(id<0||id>=262144){atomicAdd(errors,1u);id=0;}
        ids[i]=int(id);
    }
}

#define SPECIAL(W) KERNEL void fast##W(const U* w,const float* s,const float* x,float* y,int k,int n){mv<W>(w,s,x,y,1536,n,IDX/32);}
SPECIAL(1)
SPECIAL(2)
SPECIAL(3)
SPECIAL(4)

KERNEL void postnorm(const float* x,const H* w,const float* residual,float* y,const H* after,float* z){
 int t=threadIdx.x,base=blockIdx.x*1536+t;
 float a[6],ss=0;
 #pragma unroll
 for(int j=0;j<6;++j){a[j]=x[base+j*256];ss+=a[j]*a[j];}
 float r=rsqrtf(reduce(ss)/1536+1.e-6f);
 __syncthreads();
 ss=0;
 #pragma unroll
 for(int j=0;j<6;++j){
  float f=a[j]*r*half_to_float(w[t+j*256])+residual[base+j*256];
  y[base+j*256]=a[j]=f;ss+=f*f;
 }
 r=rsqrtf(reduce(ss)/1536+1.e-6f);
 #pragma unroll
 for(int j=0;j<6;++j)z[base+j*256]=a[j]*r*half_to_float(after[t+j*256]);
}
template<int W> __device__ __forceinline__ void gelpair(const U* a,const U* b,const float* x,float* y,int n){
 __shared__ float vals[W*16];
 int warp=threadIdx.x/32;
 mv<W,true>(warp>=2?b:a,nullptr,x,vals,1536,n,blockIdx.x*2+(warp%2));
 __syncthreads();
 int t=threadIdx.x;
 if(t<W*8){
  int i=(t/8)*16+t%8;
  float v=vals[i];
  float gelu=.5f*v*(1.f+tanhf(.7978845608028654f*(v+.044715f*v*v*v)));
  y[(t/8)*n+blockIdx.x*8+t%8]=gelu*vals[i+8];
 }
}

KERNEL void gateact1(const U* a,const U* b,const float* x,float* y,int n){gelpair<1>(a,b,x,y,n);}
KERNEL void qkv1(const U* q,const U* k,const U* v,const float* x,float* a,float* b,float* c,int d){
 int i=IDX/32;
 int h=i/(d/4);
 mv<1>(h<8?q:h==8?k:v,nullptr,x,h<8?a:h==8?b:c,1536,h<8?8*d:d,h<8?i:i%(d/4));
}

KERNEL void gateact2(const U* a,const U* b,const float* x,float* y,int n){gelpair<2>(a,b,x,y,n);}
KERNEL void qkv2(const U* q,const U* k,const U* v,const float* x,float* a,float* b,float* c,int d){
 int i=IDX/32;
 int h=i/(d/4);
 mv<2>(h<8?q:h==8?k:v,nullptr,x,h<8?a:h==8?b:c,1536,h<8?8*d:d,h<8?i:i%(d/4));
}

KERNEL void gateact3(const U* a,const U* b,const float* x,float* y,int n){gelpair<3>(a,b,x,y,n);}
KERNEL void qkv3(const U* q,const U* k,const U* v,const float* x,float* a,float* b,float* c,int d){
 int i=IDX/32;
 int h=i/(d/4);
 mv<3>(h<8?q:h==8?k:v,nullptr,x,h<8?a:h==8?b:c,1536,h<8?8*d:d,h<8?i:i%(d/4));
}

KERNEL void gateact4(const U* a,const U* b,const float* x,float* y,int n){gelpair<4>(a,b,x,y,n);}
KERNEL void qkv4(const U* q,const U* k,const U* v,const float* x,float* a,float* b,float* c,int d){
 int i=IDX/32;
 int h=i/(d/4);
 mv<4>(h<8?q:h==8?k:v,nullptr,x,h<8?a:h==8?b:c,1536,h<8?8*d:d,h<8?i:i%(d/4));
}

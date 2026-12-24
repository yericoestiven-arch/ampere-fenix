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
    g+=blockIdx.y*width; u+=blockIdx.y*stride;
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
KERNEL void prepare(float *q,const float *k,const float *v,const float *qw,const float *kw,
                    float *kc,float *vc,int d,int cap,int pos,int own) {
    int row=blockIdx.y; q+=row*8*d; if(own){k+=row*2*d; v+=row*2*d;} pos-=row;
    if(pos<0)pos=currentPos-1-pos;
    int t=threadIdx.x,h=blockIdx.x%(own?12:8),tok=blockIdx.x/(own?12:8);
    bool query=h<8, val=h>=10;
    const float* x=query ? q+(tok*8+h)*d : (val?v:k)+(h%2)*d;
    float* dst=query ? q+(tok*8+h)*d : (val?vc:kc)+(h%2)*cap*d+((pos+tok)%cap)*d;
    float a=x[t],b=x[t+d/2];
    float inv=rsqrtf(reduce(a*a+b*b)/d+1.e-6f);
    a*=inv; b*=inv;
    if(!val) {
        const float *w=query?qw:kw;
        a*=w[t]; b*=w[t+d/2];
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
    if(pos<0)pos=currentPos-1-pos;
    extern __shared__ float logits[];
    int t=threadIdx.x, lane=t%32,warp=t/32,b=blockIdx.x;
    int group=b/(gridDim.x==4?2:4);kc+=group*cap*d;vc+=group*cap*d;bool sibling=branching && b/8==2; int last=pos+b/8-int(sibling), first=local?max(0,last-511):0;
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

#define ATTN(N) KERNEL void attention##N(const float* q,const float* kc,const float* vc,float* out,int cap,int pos,int local){ int row=blockIdx.y; attend<N>(q+row*8*N,kc,vc,out+row*8*N,cap,pos-row,local); }
ATTN(256) ATTN(512)
__device__ float q8(const B*p,int i){
 p+=34*(i/32);return half_to_float(*(const H*)p)*((const signed char*)p)[2+i%32];
}
KERNEL void lookup(const B*w,float*y,int n,float scale){
 int i=IDX;if(i<n)y[i]=q8(w,i)*scale;
}
KERNEL void bolt_mv(const B*w,const float*x,float*y,int k,int typ){
 int r=IDX/32,l=threadIdx.x%32;
 float s=0;
 if(typ==8){
  const B*p=w+r*(k/32*34);
  for(int j=0;j<k;j+=64){
   const H* a=(const H*)(p+34*((j>>5)+(l>>4)));
   int u=a[1+(l&15)];
   float d=half_to_float(a[0]);
   int i=j+2*l;
   float2 v=((const float2*)x)[i/2];
   s+=v.x*(d*(signed char)(u&255));
   s+=v.y*(d*(signed char)(u>>8));
  }
 }else if(typ==16){
  const H*p=(const H*)w+r*k;
  for(int j=l;j<k;j+=32)s+=x[j]*__uint_as_float(U(p[j])<<16);
 }else{
 int size=typ==4?144:210;
 const B*p=w+r*(k/256*size);
 int u=(l%16)*2;
 p+=(l/16)*size;
 for(int j=(l/16)*256;j<k;j+=512,p+=2*size){
 if(typ==4){
 float d=half_to_float(*(const H*)p),m=half_to_float(*(const H*)(p+2));
 const B*a=p+4;
 #pragma unroll
 for(int z=0;z<8;z++){
 int sc=z<4?a[z]&63:(a[z+4]&15)|((a[z-4]>>6)<<4);
 int mn=z<4?a[z+4]&63:(a[z+4]>>4)|((a[z]>>6)<<4);
 int packed=*(const H*)(p+16+32*(z/2)+u)>>(4*(z%2));
 float2 val=*(const float2*)(x+j+32*z+u);
 s+=val.x*(d*sc*(packed&15)-m*mn);
 s+=val.y*(d*sc*((packed>>8)&15)-m*mn);
 }
 }else{
 float d=half_to_float(*(const H*)(p+208));
 #pragma unroll
 for(int z=0;z<8;z++){
 int low=*(const H*)(p+64*(z/4)+32*(z%2)+u)>>(4*((z%4)/2));
 int high=*(const H*)(p+128+32*(z/4)+u)>>(2*(z%4));
 int scale=((const signed char*)p)[192+2*z+u/16];
 float2 val=*(const float2*)(x+j+32*z+u);
 s+=val.x*(d*scale*((low&15)+16*(high&3)-32));
 s+=val.y*(d*scale*(((low>>8)&15)+16*((high>>8)&3)-32));
 }
 }
 }
 }
 s=sum32(s);if(!l)y[r]=s;
}
KERNEL void bolt_norm(const float*x,const float*w,float*y,int n,const float*res,const float*scalar,float scale){
    int offset=blockIdx.y*gridDim.x*n; x+=offset; y+=offset; if(res) res+=offset;
 int t=threadIdx.x,b=blockIdx.x*n;float ss=0;
 for(int i=t;i<n;i+=256)ss+=x[b+i]*x[b+i];
 float a=rsqrtf(reduce(ss)/n+(n==256 && gridDim.x==42?.00256f:1.e-6f));
 __syncthreads();
 for(int i=t;i<n;i+=256)y[b+i]=(x[b+i]*a*w[i]*scale+(res?res[b+i]:0.f))*(scalar?*scalar:1.f);
}
KERNEL void mix(float*x,const float*p){x[IDX]=(x[IDX]+p[IDX])*.7071067811865475f;}
KERNEL void best(const float*x,int*out){
 __shared__ int ids[256];
 int t=threadIdx.x,b=t;
 for(int i=t+256;i<262144;i+=256)if(x[i]>x[b])b=i;
 ids[t]=b;__syncthreads();
 for(int i=128;i;i/=2){if(t<i&&x[ids[t+i]]>x[ids[t]])ids[t]=ids[t+i];__syncthreads();}
 if(!t)*out=isfinite(x[ids[0]])?ids[0]:-1;
}
KERNEL void max84(const float*x,int*out,const int*prev){
 __shared__ int a[256];
 int t=threadIdx.x,b=prev?prev[t]:IDX;
 for(int j=1;j<(prev?1:4);j++){
  int i=prev?prev[t+256*j]:IDX+j*65536;
  if(x[i]>x[b]||(x[i]==x[b]&&((i%256)*1024+i/256)<((b%256)*1024+b/256)))b=i;
 }
 a[t]=b;__syncthreads();
 for(int j=128;j;j/=2){
  if(t<j){int i=a[t+j],k=a[t];if(x[i]>x[k]||(x[i]==x[k]&&((i%256)*1024+i/256)<((k%256)*1024+k/256)))a[t]=i;}
  __syncthreads();
 }
 if(!t)out[blockIdx.x]=a[0];
}
KERNEL void rotate_draft(float *q,const float* w,int d,int delta){
    int t=threadIdx.x;
    float *v=q+blockIdx.x*d;
    float a=v[t],b=v[t+d/2];
    float inv=rsqrtf(reduce(a*a+b*b)/d+1.e-6f);
    a*=inv*w[t]; b*=inv*w[t+d/2];
    if(d==256 || t<d/8){
        float theta=(currentPos+delta)*powf(d==256?10000.f:1000000.f,-2.f*t/d);
        float sn,cs;sincosf(theta,&sn,&cs);
        float x=a*cs-b*sn; b=b*cs+a*sn; a=x;
    }
    v[t]=a; v[t+d/2]=b;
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
__device__ float bf(H x){return __uint_as_float(U(x)<<16);}
KERNEL void cast90(const H*x,float*y,int n,float f){if(IDX<n)y[IDX]=bf(x[IDX])*f;}
KERNEL void pack90(const H*src,U*dst,int k,int n,int start,int eight){
 int i=IDX/32,l=threadIdx.x%32;
 int row=start+i/(k/32),z=i%(k/32);
 float v=bf(src[IDX]),a=fmaxf(v/7.f,-v/8.f);
 if(eight)a=fabsf(v)/127.f;
 for(int j=16;j;j/=2)a=fmaxf(a,__shfl_xor_sync(0xffffffff,a,j));
 if(a==0)a=1.f;
 H sc;asm("cvt.rn.f16.f32 %0,%1;":"=h"(sc):"f"(a));
 int q=__float2int_rn(v/a);
 if(eight){
  // packed head84 layout, two pairs of activations per lane
  if(!l)((H*)(((B*)dst)+671088640))[row*80+z]=sc;
  ((signed char*)dst)[row*2560+(z/4)*128+(z%2)*64+(l/2)*4+(z%4)/2*2+l%2]=max(-127,min(q,127));
  return;
 }
 int tile=(row/4)*(k/256)+z/8;
 if(!l)((H*)(dst+n*(k/8)))[tile*32+(z%8)*4+row%4]=sc;
 U word=0;
 for(int j=0;j<8;j++)word|=U(__shfl_sync(0xffffffff,max(0,min(15,q+8)),(l%4)*4+j%4+16*(j/4)))<<(4*j);
 if(l<4)dst[tile*128+((z%8)*4+l)*4+row%4]=word;
}
KERNEL void joint90(const float*x,const float*w,const float*res,float*y,const float*after,float*z){
    int offset=blockIdx.y*2560; x+=offset; res+=offset; y+=offset; z+=offset;
 int t=threadIdx.x;
 float a[10],ss=0;
 #pragma unroll
 for(int j=0;j<10;j++){a[j]=x[t+j*256];ss+=a[j]*a[j];}
 float r=rsqrtf(reduce(ss)/2560+1.e-6f);__syncthreads();ss=0;
 #pragma unroll
 for(int j=0;j<10;j++){int i=t+j*256;float f=a[j]*r*w[i]+res[i];y[i]=a[j]=f;ss+=f*f;}
 r=rsqrtf(reduce(ss)/2560+1.e-6f);
 #pragma unroll
 for(int j=0;j<10;j++)z[t+j*256]=a[j]*r*after[t+j*256];
}
KERNEL void rank90(const H*w,const float*x,const int*ids,float*y){
 int i=IDX/32,l=IDX%32;float s=0;
 for(int j=l;j<256;j+=32)s+=x[j]*bf(w[ids[i]*256+j]);
 s=sum32(s);if(!l)y[i]=s;
}
KERNEL void pick90(float*y,int*ids,int*out){
 __shared__ int bests[256];
 int t=threadIdx.x,b=t;
 for(int i=t+256;i<4096;i+=256)if(y[i]>y[b])b=i;
 bests[t]=b;__syncthreads();
 for(int j=128;j;j/=2){if(t<j&&y[bests[t+j]]>y[bests[t]])bests[t]=bests[t+j];__syncthreads();}
 b=bests[0];float s=0;
 for(int i=t;i<4096;i+=256)s+=expf(.7f*(y[i]-y[b]));
 float prob=1.f/reduce(s);
 if(!t){out[0]=ids[b];out[1]=int(prob*100000);}
}
KERNEL void head84(const B*w,const float*x,float*y){
 int r=IDX/32,l=threadIdx.x%32;
 const H*sc=(const H*)(w+671088640)+80*r;
 float s=0;
 #pragma unroll 4
 for(int j=0;j<20;j++){
  U u=((const U*)w)[r*640+j*32+l];
  #pragma unroll
  for(int h=0;h<2;h++){
   float d=half_to_float(sc[4*j+2*h+l/16]);
   float2 v=((const float2*)x)[64*j+32*h+l];
   s+=v.x*(d*(signed char)(u>>(16*h)));
   s+=v.y*(d*(signed char)(u>>(16*h+8)));
  }
 }
 s=sum32(s);if(!l)y[r]=s;
}

template<int W,bool local=false> __device__ __forceinline__ void cachemv(const U *w,const float *s,const float *x,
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
        uint4 v=__ldg(((const uint4*)tile)+lane);
        uint2 scales=__ldg(((const uint2*)(scalesBase+(c/256)*16))+lane/4);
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
KERNEL void cache1(const U*w,const float*s,const float*x,float*y,int k,int n){cachemv<1>(w,s,x,y,k,n,IDX/32);}
KERNEL void cache2(const U*w,const float*s,const float*x,float*y,int k,int n){cachemv<2>(w,s,x,y,k,n,IDX/32);}
KERNEL void cache3(const U*w,const float*s,const float*x,float*y,int k,int n){cachemv<3>(w,s,x,y,k,n,IDX/32);}
KERNEL void cache4(const U*w,const float*s,const float*x,float*y,int k,int n){cachemv<4>(w,s,x,y,k,n,IDX/32);}

template<int W,bool local=false> __device__ __forceinline__ void pipemv(const U *w,const float *s,const float *x,
                                   float *y,int k,int n,int row) {
    row*=4;
    if(row>=n)return;
    int lane=threadIdx.x&31;
    const U* scalesBase=w+n*(k/8)+(row/4)*(k/256)*16;
    w+=(row/4)*(k/256)*128;
    float acc[W][4]={};
    #pragma unroll 2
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
KERNEL void pipe1(const U*w,const float*s,const float*x,float*y,int k,int n){pipemv<1>(w,s,x,y,k,n,IDX/32);}
KERNEL void pipe2(const U*w,const float*s,const float*x,float*y,int k,int n){pipemv<2>(w,s,x,y,k,n,IDX/32);}
KERNEL void pipe3(const U*w,const float*s,const float*x,float*y,int k,int n){pipemv<3>(w,s,x,y,k,n,IDX/32);}
KERNEL void pipe4(const U*w,const float*s,const float*x,float*y,int k,int n){pipemv<4>(w,s,x,y,k,n,IDX/32);}

template<int W,bool local=false> __device__ __forceinline__ void fourmv(const U *w,const float *s,const float *x,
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
                constexpr int group=5;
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
KERNEL void four1(const U*w,const float*s,const float*x,float*y,int k,int n){fourmv<1>(w,s,x,y,k,n,IDX/32);}
KERNEL void four2(const U*w,const float*s,const float*x,float*y,int k,int n){fourmv<2>(w,s,x,y,k,n,IDX/32);}
KERNEL void four3(const U*w,const float*s,const float*x,float*y,int k,int n){fourmv<3>(w,s,x,y,k,n,IDX/32);}
KERNEL void four4(const U*w,const float*s,const float*x,float*y,int k,int n){fourmv<4>(w,s,x,y,k,n,IDX/32);}

template<int W,bool local=false> __device__ __forceinline__ void regmv(const U *w,const float *s,const float *x,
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
        #pragma unroll
        for(int t=0;t<W;t++){
        float xx[W][8];
        {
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
                partial[t]=__fmaf_rn(r,xx[t][u],partial[t]);
            }
            acc[t][j]=__fmaf_rn(partial[t],scale[j],acc[t][j]);
        }
    }}
    #pragma unroll
    for(int t=0;t<W;t++){
        #pragma unroll
        for(int j=0;j<4;j++){
            float a=sum32(acc[t][j]);
            if(!lane)y[local?t*16+4*(threadIdx.x/32)+j:t*n+row+j]=a;
        }
    }
}
KERNEL void reg1(const U*w,const float*s,const float*x,float*y,int k,int n){regmv<1>(w,s,x,y,k,n,IDX/32);}
KERNEL void reg2(const U*w,const float*s,const float*x,float*y,int k,int n){regmv<2>(w,s,x,y,k,n,IDX/32);}
KERNEL void reg3(const U*w,const float*s,const float*x,float*y,int k,int n){regmv<3>(w,s,x,y,k,n,IDX/32);}
KERNEL void reg4(const U*w,const float*s,const float*x,float*y,int k,int n){regmv<4>(w,s,x,y,k,n,IDX/32);}

template<int W,bool local=false> __device__ __forceinline__ void halfmv(const U *w,const float *s,const float *x,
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
                U z=bits[j]>>(4*(u%4));
                U f=(z&0x000f000fU)|0x64006400U;
                float r=half_to_float(u<4?H(f):H(f>>16))-1032.f;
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
KERNEL void half1(const U*w,const float*s,const float*x,float*y,int k,int n){halfmv<1>(w,s,x,y,k,n,IDX/32);}
KERNEL void half2(const U*w,const float*s,const float*x,float*y,int k,int n){halfmv<2>(w,s,x,y,k,n,IDX/32);}
KERNEL void half3(const U*w,const float*s,const float*x,float*y,int k,int n){halfmv<3>(w,s,x,y,k,n,IDX/32);}
KERNEL void half4(const U*w,const float*s,const float*x,float*y,int k,int n){halfmv<4>(w,s,x,y,k,n,IDX/32);}

KERNEL void equal93(const U*x,const U*y,U*err,int n){if(IDX<n && x[IDX]!=y[IDX])atomicAdd(err,1);}
KERNEL void seed93(float*x){x[IDX]=float(int((IDX*731)%1999)-999)/300.f;}

// SM87: una urdimbre de 32 hilos por centroide, descarte al salir del top 32.
KERNEL void choose103(const float* score,const long long* order,int* ids,int limit,U* errors){
 int row=IDX/32, lane=threadIdx.x%32;
 float x=score[row];
 if(!isfinite(x)){if(!lane)atomicAdd(errors,1u);return;}
 int rank=0;
 for(int i=lane;i<2048;i+=32){
   float y=score[i];
   rank+=__popc(__ballot_sync(0xffffffffu,y>x || (y==x && i<row)));
   if(rank>=limit/128)return;
 }
 for(int j=lane;j<128;j+=32){
   long long id=order[row*128+j];
   if(id<0 || id>=262144){atomicAdd(errors,1u);id=0;}
   ids[rank*128+j]=int(id);
 }
}

// F105: contexto lineal de hasta cap posiciones, sin ramas ni anillo.
// Cada fila Y es una propuesta causal. Mantener el orden de las sumas de F104.
template<int D> __device__ __forceinline__ void linear105(
 const float* __restrict__ q,const float* __restrict__ k,const float* __restrict__ v,
 float* __restrict__ out,int cap,int pos,int local){
 extern __shared__ float logits[];
 const int t=threadIdx.x, lane=t&31, head=blockIdx.x;
 const int end=currentPos-pos+int(blockIdx.y);
 const int first=local?max(0,end-512):0;
 const int n=end-first;
 const int group=head/(gridDim.x==4?2:4);
 const int offset=(group*cap+first)*D;
 k+=offset; v+=offset;
 const int base=(int(blockIdx.y)*8+head)*D;
 float query[D/32];
 #pragma unroll
 for(int i=0;i<D/32;i++)query[i]=q[base+lane+32*i];
 float top=-3.4e38f;
 #pragma unroll 2
 for(int j=t/32;j<n;j+=D/32){
   float a=0;
   #pragma unroll
   for(int i=0;i<D/32;i++)a+=query[i]*k[j*D+lane+32*i];
   a=sum32(a);
   if(!lane)logits[j]=a;
   top=fmaxf(top,a);
 }
 top=reduce(top,true);
 float sum=0;
 for(int j=t;j<n;j+=D){
   float a=expf(logits[j]-top);logits[j]=a;sum+=a;
 }
 float inv=1.f/reduce(sum);
 for(int j=t;j<n;j+=D)logits[j]*=inv;
 __syncthreads();
 float result=0;
 #pragma unroll 16
 for(int j=0;j<n;j++)result+=logits[j]*v[j*D+t];
 out[base+t]=result;
}
#define FAST105(D) KERNEL void fast105_##D(const float*q,const float*k,const float*v,float*out,int cap,int pos,int local){linear105<D>(q,k,v,out,cap,pos,local);}
FAST105(256) FAST105(512)

template<int W,int k,bool local=false> __device__ __forceinline__ void tile106(const U *w,const float *s,const float *x,
                                   float *y,int n,int row) {
    row*=4;
    if(row>=n)return;
    int lane=threadIdx.x&31;
    const U* scalesBase=w+n*(k/8)+(row/4)*(k/256)*16;
    w+=(row/4)*(k/256)*128;
    float acc[W][4]={};
    #pragma unroll 2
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
KERNEL void tile2560_1(const U*w,const float*s,const float*x,float*y,int k,int n){tile106<1,2560>(w,s,x,y,n,IDX/32);}
KERNEL void tile2560_2(const U*w,const float*s,const float*x,float*y,int k,int n){tile106<2,2560>(w,s,x,y,n,IDX/32);}
KERNEL void tile2560_3(const U*w,const float*s,const float*x,float*y,int k,int n){tile106<3,2560>(w,s,x,y,n,IDX/32);}
KERNEL void tile2560_4(const U*w,const float*s,const float*x,float*y,int k,int n){tile106<4,2560>(w,s,x,y,n,IDX/32);}
KERNEL void tile10240_1(const U*w,const float*s,const float*x,float*y,int k,int n){tile106<1,10240>(w,s,x,y,n,IDX/32);}
KERNEL void tile10240_2(const U*w,const float*s,const float*x,float*y,int k,int n){tile106<2,10240>(w,s,x,y,n,IDX/32);}
KERNEL void tile10240_3(const U*w,const float*s,const float*x,float*y,int k,int n){tile106<3,10240>(w,s,x,y,n,IDX/32);}
KERNEL void tile10240_4(const U*w,const float*s,const float*x,float*y,int k,int n){tile106<4,10240>(w,s,x,y,n,IDX/32);}

template<int W,int k,bool local=false> __device__ __forceinline__ void stream106(const U *w,const float *s,const float *x,
                                   float *y,int n,int row) {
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
        uint2 scales=__ldg(((const uint2*)(scalesBase+(c/256)*16))+lane/4);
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
                constexpr int group=5;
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
KERNEL void stream2560_1(const U*w,const float*s,const float*x,float*y,int k,int n){stream106<1,2560>(w,s,x,y,n,IDX/32);}
KERNEL void stream2560_2(const U*w,const float*s,const float*x,float*y,int k,int n){stream106<2,2560>(w,s,x,y,n,IDX/32);}
KERNEL void stream2560_3(const U*w,const float*s,const float*x,float*y,int k,int n){stream106<3,2560>(w,s,x,y,n,IDX/32);}
KERNEL void stream2560_4(const U*w,const float*s,const float*x,float*y,int k,int n){stream106<4,2560>(w,s,x,y,n,IDX/32);}
KERNEL void stream10240_1(const U*w,const float*s,const float*x,float*y,int k,int n){stream106<1,10240>(w,s,x,y,n,IDX/32);}
KERNEL void stream10240_2(const U*w,const float*s,const float*x,float*y,int k,int n){stream106<2,10240>(w,s,x,y,n,IDX/32);}
KERNEL void stream10240_3(const U*w,const float*s,const float*x,float*y,int k,int n){stream106<3,10240>(w,s,x,y,n,IDX/32);}
KERNEL void stream10240_4(const U*w,const float*s,const float*x,float*y,int k,int n){stream106<4,10240>(w,s,x,y,n,IDX/32);}

template<int W,int k,bool local=false> __device__ __forceinline__ void tri106(const U *w,const float *s,const float *x,
                                   float *y,int n,int row) {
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
                constexpr int group=3;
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
KERNEL void tri2560_1(const U*w,const float*s,const float*x,float*y,int k,int n){tri106<1,2560>(w,s,x,y,n,IDX/32);}
KERNEL void tri2560_2(const U*w,const float*s,const float*x,float*y,int k,int n){tri106<2,2560>(w,s,x,y,n,IDX/32);}
KERNEL void tri2560_3(const U*w,const float*s,const float*x,float*y,int k,int n){tri106<3,2560>(w,s,x,y,n,IDX/32);}
KERNEL void tri2560_4(const U*w,const float*s,const float*x,float*y,int k,int n){tri106<4,2560>(w,s,x,y,n,IDX/32);}
KERNEL void tri10240_1(const U*w,const float*s,const float*x,float*y,int k,int n){tri106<1,10240>(w,s,x,y,n,IDX/32);}
KERNEL void tri10240_2(const U*w,const float*s,const float*x,float*y,int k,int n){tri106<2,10240>(w,s,x,y,n,IDX/32);}
KERNEL void tri10240_3(const U*w,const float*s,const float*x,float*y,int k,int n){tri106<3,10240>(w,s,x,y,n,IDX/32);}
KERNEL void tri10240_4(const U*w,const float*s,const float*x,float*y,int k,int n){tri106<4,10240>(w,s,x,y,n,IDX/32);}

template<int W,int k,bool local=false> __device__ __forceinline__ void duo106(const U *w,const float *s,const float *x,
                                   float *y,int n,int row) {
    row*=4;
    if(row>=n)return;
    int lane=threadIdx.x&31;
    const U* scalesBase=w+n*(k/8)+(row/4)*(k/256)*16;
    w+=(row/4)*(k/256)*128;
    float acc[W][4]={};
    #pragma unroll 2
    for(int c=0;c<k;c+=256){
        const U* tile=w+(c/256)*128;
        uint4 v=__ldcs(((const uint4*)tile)+lane);
        uint2 scales=__ldg(((const uint2*)(scalesBase+(c/256)*16))+lane/4);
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
                constexpr int group=5;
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
KERNEL void duo2560_1(const U*w,const float*s,const float*x,float*y,int k,int n){duo106<1,2560>(w,s,x,y,n,IDX/32);}
KERNEL void duo2560_2(const U*w,const float*s,const float*x,float*y,int k,int n){duo106<2,2560>(w,s,x,y,n,IDX/32);}
KERNEL void duo2560_3(const U*w,const float*s,const float*x,float*y,int k,int n){duo106<3,2560>(w,s,x,y,n,IDX/32);}
KERNEL void duo2560_4(const U*w,const float*s,const float*x,float*y,int k,int n){duo106<4,2560>(w,s,x,y,n,IDX/32);}
KERNEL void duo10240_1(const U*w,const float*s,const float*x,float*y,int k,int n){duo106<1,10240>(w,s,x,y,n,IDX/32);}
KERNEL void duo10240_2(const U*w,const float*s,const float*x,float*y,int k,int n){duo106<2,10240>(w,s,x,y,n,IDX/32);}
KERNEL void duo10240_3(const U*w,const float*s,const float*x,float*y,int k,int n){duo106<3,10240>(w,s,x,y,n,IDX/32);}
KERNEL void duo10240_4(const U*w,const float*s,const float*x,float*y,int k,int n){duo106<4,10240>(w,s,x,y,n,IDX/32);}

template<int W,int k,bool local=false> __device__ __forceinline__ void hot110(const U *w,const float *s,const float *x,
                                   float *y,int n,int row) {
    row*=4;
    if(row>=n)return;
    int lane=threadIdx.x&31;
    const U* scalesBase=w+n*(k/8)+(row/4)*(k/256)*16;
    w+=(row/4)*(k/256)*128;
    float acc[W][4]={};
    #pragma unroll 2
    for(int c=0;c<k;c+=256){
        const U* tile=w+(c/256)*128;
        uint4 v=__ldg(((const uint4*)tile)+lane);
        uint2 scales=__ldg(((const uint2*)(scalesBase+(c/256)*16))+lane/4);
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
                constexpr int group=5;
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
KERNEL void hot2560_1(const U*w,const float*s,const float*x,float*y,int k,int n){hot110<1,2560>(w,s,x,y,n,IDX/32);}
KERNEL void hot2560_2(const U*w,const float*s,const float*x,float*y,int k,int n){hot110<2,2560>(w,s,x,y,n,IDX/32);}
KERNEL void hot2560_3(const U*w,const float*s,const float*x,float*y,int k,int n){hot110<3,2560>(w,s,x,y,n,IDX/32);}
KERNEL void hot2560_4(const U*w,const float*s,const float*x,float*y,int k,int n){hot110<4,2560>(w,s,x,y,n,IDX/32);}
KERNEL void hot10240_1(const U*w,const float*s,const float*x,float*y,int k,int n){hot110<1,10240>(w,s,x,y,n,IDX/32);}
KERNEL void hot10240_2(const U*w,const float*s,const float*x,float*y,int k,int n){hot110<2,10240>(w,s,x,y,n,IDX/32);}
KERNEL void hot10240_3(const U*w,const float*s,const float*x,float*y,int k,int n){hot110<3,10240>(w,s,x,y,n,IDX/32);}
KERNEL void hot10240_4(const U*w,const float*s,const float*x,float*y,int k,int n){hot110<4,10240>(w,s,x,y,n,IDX/32);}

template<int W,int k,bool local=false> __device__ __forceinline__ void cold110(const U *w,const float *s,const float *x,
                                   float *y,int n,int row) {
    row*=4;
    if(row>=n)return;
    int lane=threadIdx.x&31;
    const U* scalesBase=w+n*(k/8)+(row/4)*(k/256)*16;
    w+=(row/4)*(k/256)*128;
    float acc[W][4]={};
    #pragma unroll 2
    for(int c=0;c<k;c+=256){
        const U* tile=w+(c/256)*128;
        uint4 v=__ldcg(((const uint4*)tile)+lane);
        uint2 scales=__ldg(((const uint2*)(scalesBase+(c/256)*16))+lane/4);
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
                constexpr int group=5;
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
KERNEL void cold2560_1(const U*w,const float*s,const float*x,float*y,int k,int n){cold110<1,2560>(w,s,x,y,n,IDX/32);}
KERNEL void cold2560_2(const U*w,const float*s,const float*x,float*y,int k,int n){cold110<2,2560>(w,s,x,y,n,IDX/32);}
KERNEL void cold2560_3(const U*w,const float*s,const float*x,float*y,int k,int n){cold110<3,2560>(w,s,x,y,n,IDX/32);}
KERNEL void cold2560_4(const U*w,const float*s,const float*x,float*y,int k,int n){cold110<4,2560>(w,s,x,y,n,IDX/32);}
KERNEL void cold10240_1(const U*w,const float*s,const float*x,float*y,int k,int n){cold110<1,10240>(w,s,x,y,n,IDX/32);}
KERNEL void cold10240_2(const U*w,const float*s,const float*x,float*y,int k,int n){cold110<2,10240>(w,s,x,y,n,IDX/32);}
KERNEL void cold10240_3(const U*w,const float*s,const float*x,float*y,int k,int n){cold110<3,10240>(w,s,x,y,n,IDX/32);}
KERNEL void cold10240_4(const U*w,const float*s,const float*x,float*y,int k,int n){cold110<4,10240>(w,s,x,y,n,IDX/32);}

template<int W,int k,bool local=false> __device__ __forceinline__ void late110(const U *w,const float *s,const float *x,
                                   float *y,int n,int row) {
    row*=4;
    if(row>=n)return;
    int lane=threadIdx.x&31;
    const U* scalesBase=w+n*(k/8)+(row/4)*(k/256)*16;
    w+=(row/4)*(k/256)*128;
    float acc[W][4]={};
    #pragma unroll 2
    for(int c=0;c<k;c+=256){
        const U* tile=w+(c/256)*128;
        uint4 v=__ldlu(((const uint4*)tile)+lane);
        uint2 scales=__ldg(((const uint2*)(scalesBase+(c/256)*16))+lane/4);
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
                constexpr int group=5;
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
KERNEL void late2560_1(const U*w,const float*s,const float*x,float*y,int k,int n){late110<1,2560>(w,s,x,y,n,IDX/32);}
KERNEL void late2560_2(const U*w,const float*s,const float*x,float*y,int k,int n){late110<2,2560>(w,s,x,y,n,IDX/32);}
KERNEL void late2560_3(const U*w,const float*s,const float*x,float*y,int k,int n){late110<3,2560>(w,s,x,y,n,IDX/32);}
KERNEL void late2560_4(const U*w,const float*s,const float*x,float*y,int k,int n){late110<4,2560>(w,s,x,y,n,IDX/32);}
KERNEL void late10240_1(const U*w,const float*s,const float*x,float*y,int k,int n){late110<1,10240>(w,s,x,y,n,IDX/32);}
KERNEL void late10240_2(const U*w,const float*s,const float*x,float*y,int k,int n){late110<2,10240>(w,s,x,y,n,IDX/32);}
KERNEL void late10240_3(const U*w,const float*s,const float*x,float*y,int k,int n){late110<3,10240>(w,s,x,y,n,IDX/32);}
KERNEL void late10240_4(const U*w,const float*s,const float*x,float*y,int k,int n){late110<4,10240>(w,s,x,y,n,IDX/32);}

template<int W,int k,bool local=false> __device__ __forceinline__ void keep110(const U *w,const float *s,const float *x,
                                   float *y,int n,int row) {
    row*=4;
    if(row>=n)return;
    int lane=threadIdx.x&31;
    const U* scalesBase=w+n*(k/8)+(row/4)*(k/256)*16;
    w+=(row/4)*(k/256)*128;
    float acc[W][4]={};
    #pragma unroll 1
    for(int c=0;c<k;c+=256){
        const U* tile=w+(c/256)*128;
        uint4 v=__ldg(((const uint4*)tile)+lane);
        uint2 scales=__ldg(((const uint2*)(scalesBase+(c/256)*16))+lane/4);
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
                constexpr int group=5;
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
KERNEL void keep2560_1(const U*w,const float*s,const float*x,float*y,int k,int n){keep110<1,2560>(w,s,x,y,n,IDX/32);}
KERNEL void keep2560_2(const U*w,const float*s,const float*x,float*y,int k,int n){keep110<2,2560>(w,s,x,y,n,IDX/32);}
KERNEL void keep2560_3(const U*w,const float*s,const float*x,float*y,int k,int n){keep110<3,2560>(w,s,x,y,n,IDX/32);}
KERNEL void keep2560_4(const U*w,const float*s,const float*x,float*y,int k,int n){keep110<4,2560>(w,s,x,y,n,IDX/32);}
KERNEL void keep10240_1(const U*w,const float*s,const float*x,float*y,int k,int n){keep110<1,10240>(w,s,x,y,n,IDX/32);}
KERNEL void keep10240_2(const U*w,const float*s,const float*x,float*y,int k,int n){keep110<2,10240>(w,s,x,y,n,IDX/32);}
KERNEL void keep10240_3(const U*w,const float*s,const float*x,float*y,int k,int n){keep110<3,10240>(w,s,x,y,n,IDX/32);}
KERNEL void keep10240_4(const U*w,const float*s,const float*x,float*y,int k,int n){keep110<4,10240>(w,s,x,y,n,IDX/32);}

template<int W,int k,bool local=false> __device__ __forceinline__ void bypass110(const U *w,const float *s,const float *x,
                                   float *y,int n,int row) {
    row*=4;
    if(row>=n)return;
    int lane=threadIdx.x&31;
    const U* scalesBase=w+n*(k/8)+(row/4)*(k/256)*16;
    w+=(row/4)*(k/256)*128;
    float acc[W][4]={};
    #pragma unroll 1
    for(int c=0;c<k;c+=256){
        const U* tile=w+(c/256)*128;
        uint4 v=__ldcg(((const uint4*)tile)+lane);
        uint2 scales=__ldg(((const uint2*)(scalesBase+(c/256)*16))+lane/4);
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
                constexpr int group=5;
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
KERNEL void bypass2560_1(const U*w,const float*s,const float*x,float*y,int k,int n){bypass110<1,2560>(w,s,x,y,n,IDX/32);}
KERNEL void bypass2560_2(const U*w,const float*s,const float*x,float*y,int k,int n){bypass110<2,2560>(w,s,x,y,n,IDX/32);}
KERNEL void bypass2560_3(const U*w,const float*s,const float*x,float*y,int k,int n){bypass110<3,2560>(w,s,x,y,n,IDX/32);}
KERNEL void bypass2560_4(const U*w,const float*s,const float*x,float*y,int k,int n){bypass110<4,2560>(w,s,x,y,n,IDX/32);}
KERNEL void bypass10240_1(const U*w,const float*s,const float*x,float*y,int k,int n){bypass110<1,10240>(w,s,x,y,n,IDX/32);}
KERNEL void bypass10240_2(const U*w,const float*s,const float*x,float*y,int k,int n){bypass110<2,10240>(w,s,x,y,n,IDX/32);}
KERNEL void bypass10240_3(const U*w,const float*s,const float*x,float*y,int k,int n){bypass110<3,10240>(w,s,x,y,n,IDX/32);}
KERNEL void bypass10240_4(const U*w,const float*s,const float*x,float*y,int k,int n){bypass110<4,10240>(w,s,x,y,n,IDX/32);}

template<int W,int k,bool local=false> __device__ __forceinline__ void alt110(const U *w,const float *s,const float *x,
                                   float *y,int n,int row) {
    row*=4;
    if(row>=n)return;
    int lane=threadIdx.x&31;
    const U* scalesBase=w+n*(k/8)+(row/4)*(k/256)*16;
    w+=(row/4)*(k/256)*128;
    float acc[W][4]={};
    #pragma unroll 2
    for(int c=0;c<k;c+=256){
        const U* tile=w+(c/256)*128;
        uint4 v=__ldcs(((const uint4*)tile)+lane);
        uint2 scales=__ldg(((const uint2*)(scalesBase+(c/256)*16))+lane/4);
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
KERNEL void alt2560_1(const U*w,const float*s,const float*x,float*y,int k,int n){alt110<1,2560>(w,s,x,y,n,IDX/32);}
KERNEL void alt2560_2(const U*w,const float*s,const float*x,float*y,int k,int n){alt110<2,2560>(w,s,x,y,n,IDX/32);}
KERNEL void alt2560_3(const U*w,const float*s,const float*x,float*y,int k,int n){alt110<3,2560>(w,s,x,y,n,IDX/32);}
KERNEL void alt2560_4(const U*w,const float*s,const float*x,float*y,int k,int n){alt110<4,2560>(w,s,x,y,n,IDX/32);}
KERNEL void alt10240_1(const U*w,const float*s,const float*x,float*y,int k,int n){alt110<1,10240>(w,s,x,y,n,IDX/32);}
KERNEL void alt10240_2(const U*w,const float*s,const float*x,float*y,int k,int n){alt110<2,10240>(w,s,x,y,n,IDX/32);}
KERNEL void alt10240_3(const U*w,const float*s,const float*x,float*y,int k,int n){alt110<3,10240>(w,s,x,y,n,IDX/32);}
KERNEL void alt10240_4(const U*w,const float*s,const float*x,float*y,int k,int n){alt110<4,10240>(w,s,x,y,n,IDX/32);}

template<int W,int k,bool local=false> __device__ __forceinline__ void short110(const U *w,const float *s,const float *x,
                                   float *y,int n,int row) {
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
        uint2 scales=__ldg(((const uint2*)(scalesBase+(c/256)*16))+lane/4);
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
KERNEL void short2560_1(const U*w,const float*s,const float*x,float*y,int k,int n){short110<1,2560>(w,s,x,y,n,IDX/32);}
KERNEL void short2560_2(const U*w,const float*s,const float*x,float*y,int k,int n){short110<2,2560>(w,s,x,y,n,IDX/32);}
KERNEL void short2560_3(const U*w,const float*s,const float*x,float*y,int k,int n){short110<3,2560>(w,s,x,y,n,IDX/32);}
KERNEL void short2560_4(const U*w,const float*s,const float*x,float*y,int k,int n){short110<4,2560>(w,s,x,y,n,IDX/32);}
KERNEL void short10240_1(const U*w,const float*s,const float*x,float*y,int k,int n){short110<1,10240>(w,s,x,y,n,IDX/32);}
KERNEL void short10240_2(const U*w,const float*s,const float*x,float*y,int k,int n){short110<2,10240>(w,s,x,y,n,IDX/32);}
KERNEL void short10240_3(const U*w,const float*s,const float*x,float*y,int k,int n){short110<3,10240>(w,s,x,y,n,IDX/32);}
KERNEL void short10240_4(const U*w,const float*s,const float*x,float*y,int k,int n){short110<4,10240>(w,s,x,y,n,IDX/32);}

template<int W,int k,bool local=false> __device__ __forceinline__ void deep110(const U *w,const float *s,const float *x,
                                   float *y,int n,int row) {
    row*=4;
    if(row>=n)return;
    int lane=threadIdx.x&31;
    const U* scalesBase=w+n*(k/8)+(row/4)*(k/256)*16;
    w+=(row/4)*(k/256)*128;
    float acc[W][4]={};
    #pragma unroll 4
    for(int c=0;c<k;c+=256){
        const U* tile=w+(c/256)*128;
        uint4 v=__ldcs(((const uint4*)tile)+lane);
        uint2 scales=__ldg(((const uint2*)(scalesBase+(c/256)*16))+lane/4);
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
                constexpr int group=5;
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
KERNEL void deep2560_1(const U*w,const float*s,const float*x,float*y,int k,int n){deep110<1,2560>(w,s,x,y,n,IDX/32);}
KERNEL void deep2560_2(const U*w,const float*s,const float*x,float*y,int k,int n){deep110<2,2560>(w,s,x,y,n,IDX/32);}
KERNEL void deep2560_3(const U*w,const float*s,const float*x,float*y,int k,int n){deep110<3,2560>(w,s,x,y,n,IDX/32);}
KERNEL void deep2560_4(const U*w,const float*s,const float*x,float*y,int k,int n){deep110<4,2560>(w,s,x,y,n,IDX/32);}
KERNEL void deep10240_1(const U*w,const float*s,const float*x,float*y,int k,int n){deep110<1,10240>(w,s,x,y,n,IDX/32);}
KERNEL void deep10240_2(const U*w,const float*s,const float*x,float*y,int k,int n){deep110<2,10240>(w,s,x,y,n,IDX/32);}
KERNEL void deep10240_3(const U*w,const float*s,const float*x,float*y,int k,int n){deep110<3,10240>(w,s,x,y,n,IDX/32);}
KERNEL void deep10240_4(const U*w,const float*s,const float*x,float*y,int k,int n){deep110<4,10240>(w,s,x,y,n,IDX/32);}

// Compartir la proyección BF16 de las 42 capas entre candidatos. Mantener la acumulación FP32.
template<int W> __device__ __forceinline__ void ple110(const H* __restrict__ w, const float* __restrict__ x,float* __restrict__ y){
 const int row=IDX/32,lane=threadIdx.x&31;
 float s[W]={};
 #pragma unroll 8
 for(int j=lane;j<2560;j+=32){
  float v=bf(w[row*2560+j]);
  #pragma unroll
  for(int t=0;t<W;t++)s[t]=__fmaf_rn(x[t*2560+j],v,s[t]);
 }
 #pragma unroll
 for(int t=0;t<W;t++){float a=sum32(s[t]);if(!lane)y[t*10752+row]=a;}
}
#define PLE110(W) KERNEL void ple110_##W(const H*w,const float*x,float*y,int k,int typ){ple110<W>(w,x,y);}
PLE110(1) PLE110(2) PLE110(3) PLE110(4)

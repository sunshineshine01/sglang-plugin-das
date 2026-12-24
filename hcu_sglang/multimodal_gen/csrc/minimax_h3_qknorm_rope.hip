#include <hip/hip_runtime.h>
using B = unsigned short;
struct alignas(8) Vec { B a[4]; };
__device__ __forceinline__ float f(B a){return __uint_as_float(((unsigned)a)<<16);}
__device__ __forceinline__ B b(float x){unsigned v=__float_as_uint(x); return (v+32767+((v>>16)&1))>>16;}
template<bool R> __global__ void h3(const Vec* x,const Vec* wq,const Vec* wk,const Vec* cs,Vec* y){
 int id=blockIdx.x*blockDim.x+threadIdx.x;
 int t=id/(112*32),h=id/32%112,l=id%32;
 Vec a=x[t*(168*32)+h*32+l],w=(h<56?wq:wk)[l];
 float ss=0;
 #pragma unroll
 for(int j=0;j<4;j++) ss+=f(a.a[j])*f(a.a[j]);
 #pragma unroll
 for(int s=16;s>0;s>>=1) ss+=__shfl_down(ss,s,32);
 float norm=rsqrtf(__shfl(ss,0,32)*0.0078125f+1.e-5f);
 Vec d;
 #pragma unroll
 for(int j=0;j<4;j++) d.a[j]=b((f(a.a[j])*norm)*f(w.a[j]));
 if(R){
    int other=l<12?l+12:(l<24?l-12:l);
    Vec p;
    auto v=*reinterpret_cast<uint2*>(&d);
    v.x=__shfl(v.x,other,32);v.y=__shfl(v.y,other,32);
    p=*reinterpret_cast<Vec*>(&v);
    if(l<24){
        int r=t*24+l%12;
        Vec co=cs[r],si=cs[r+12];
        #pragma unroll
        for(int j=0;j<4;j++){
            float u=f(d.a[j])*f(co.a[j]),v0=f(p.a[j])*f(si.a[j]);
            d.a[j]=b(l<12?u-v0:u+v0);
        }
    }
 }
 y[id]=d;
}
extern "C" int launch(const Vec*x,const Vec*q,const Vec*k,const Vec*c,Vec*y,hipStream_t stream,int m,int rot,int threads){
 int grid=m*(112*32)/threads;
 if(rot)h3<true><<<grid,threads,0,stream>>>(x,q,k,c,y);
 else h3<false><<<grid,threads,0,stream>>>(x,q,k,c,y);
 return hipGetLastError();
}

#include "kernels_core.cuh"
#include <cmath>
#include <cfloat>
namespace i2m {
__device__ float f(bf16 x){return __bfloat162float(x);} 
__device__ bf16 b(float x){return __float2bfloat16_rn(x);}
__device__ float sumblock(float x){__shared__ float a[8],res_s;int lane=threadIdx.x&31,warp=threadIdx.x>>5;for(int d=16;d;d>>=1)x+=__shfl_xor_sync(0xffffffffu,x,d);if(!lane)a[warp]=x;__syncthreads();if(warp==0){float v=lane<(blockDim.x>>5)?a[lane]:0.f;for(int d=16;d;d>>=1)v+=__shfl_xor_sync(0xffffffffu,v,d);if(!lane)res_s=v;}__syncthreads();float out=res_s;__syncthreads();return out;}
__device__ void sumblock2(float& x,float& y){
 __shared__ float ax[8],ay[8],rx,ry;int lane=threadIdx.x&31,warp=threadIdx.x>>5;
 for(int d=16;d;d>>=1){x+=__shfl_xor_sync(0xffffffffu,x,d);y+=__shfl_xor_sync(0xffffffffu,y,d);}
 if(!lane){ax[warp]=x;ay[warp]=y;}__syncthreads();
 if(warp==0){float a=lane<(blockDim.x>>5)?ax[lane]:0.f,c=lane<(blockDim.x>>5)?ay[lane]:0.f;for(int d=16;d;d>>=1){a+=__shfl_xor_sync(0xffffffffu,a,d);c+=__shfl_xor_sync(0xffffffffu,c,d);}if(!lane){rx=a;ry=c;}}__syncthreads();x=rx;y=ry;__syncthreads();
}
__global__ void norm(const int32_t* ids,const bf16* x,const bf16* g,bf16* y,int H,float eps){int t=blockIdx.x;auto p=x+(ids?size_t(ids[t])*H:size_t(t)*H);float s=0;for(int v=threadIdx.x;v<(H+7)/8;v+=256){int j=v*8;int4 pack;if(H%8==0&&j+7<H)pack=*reinterpret_cast<const int4*>(p+j);const bf16* el=H%8==0&&j+7<H?reinterpret_cast<const bf16*>(&pack):nullptr;for(int r=0;r<8&&j+r<H;r++){float z=f(el?el[r]:p[j+r]);s+=z*z;}}float z=rsqrtf(sumblock(s)/H+eps);for(int v=threadIdx.x;v<(H+7)/8;v+=256){int j=v*8;int4 pack;if(H%8==0&&j+7<H)pack=*reinterpret_cast<const int4*>(p+j);const bf16* el=H%8==0&&j+7<H?reinterpret_cast<const bf16*>(&pack):nullptr;for(int r=0;r<8&&j+r<H;r++)y[size_t(t)*H+j+r]=b(f(el?el[r]:p[j+r])*z*(g?f(g[j+r]):1));}}
void launch_embed_rmsnorm(const int32_t* ids,const bf16* x,const bf16* g,bf16* y,int T,int H,float e,cudaStream_t s){if(T>0) norm<<<T,256,0,s>>>(ids,x,g,y,H,e);}
void launch_rmsnorm(const bf16* x,const bf16* g,bf16* y,int T,int H,float e,cudaStream_t s){if(T>0) norm<<<T,256,0,s>>>(nullptr,x,g,y,H,e);}
__global__ void mix(const bf16* st,int n,const bf16* p,const bf16* a,const float* q,const bf16* g,bf16* ob,float* of,float eps,bool nv,int T,int H){int t=blockIdx.x,qi=blockIdx.y,tid=threadIdx.x,count=n+(p||a?1:0);if(!count)return;extern __shared__ float tmp[];__shared__ float fixed[32];float* zs=count<=16?fixed:tmp;float* ws=count<=16?fixed+16:tmp+count;
 for(int k=0;k<count;k++){float ss=0,dot=0;for(int j=tid;j<H;j+=blockDim.x){float v=k<n?f(st[(size_t(k)*T+t)*H+j]):(p?f(p[size_t(t)*H+j]):0)+(a?f(a[size_t(t)*H+j]):0);ss+=v*v;dot+=v*q[size_t(qi)*H+j];}sumblock2(ss,dot);if(!tid){float inverse=rsqrtf(ss/H+1e-6f);zs[k]=nv?inverse:1.f;ws[k]=dot*inverse;}__syncthreads();}
 if(!tid){float mx=-INFINITY,den=0;for(int k=0;k<count;k++)mx=fmaxf(mx,ws[k]);for(int k=0;k<count;k++){ws[k]=expf(ws[k]-mx);den+=ws[k];}for(int k=0;k<count;k++)ws[k]/=den;}__syncthreads();
 if(H<=4096){
 float cached[16];float outss=0;int nr=0;
 for(int j=tid;j<H;j+=blockDim.x){float out=0;for(int k=0;k<count;k++){float v=k<n?f(st[(size_t(k)*T+t)*H+j]):(p?f(p[size_t(t)*H+j]):0)+(a?f(a[size_t(t)*H+j]):0);out+=ws[k]*v*zs[k];}cached[nr++]=out;if(g)outss+=out*out;if(of)of[(size_t(qi)*T+t)*H+j]=out;}
 if(g){outss=sumblock(outss);float z=rsqrtf(outss/H+eps);nr=0;for(int j=tid;j<H;j+=blockDim.x)ob[(size_t(qi)*T+t)*H+j]=b(cached[nr++]*z*f(g[size_t(qi)*H+j]));}
 }else{
 float outss=0;for(int j=tid;j<H;j+=blockDim.x){float out=0;for(int k=0;k<count;k++){float v=k<n?f(st[(size_t(k)*T+t)*H+j]):(p?f(p[size_t(t)*H+j]):0)+(a?f(a[size_t(t)*H+j]):0);out+=ws[k]*v*zs[k];}if(g)outss+=out*out;if(of)of[(size_t(qi)*T+t)*H+j]=out;}if(g){outss=sumblock(outss);float z=rsqrtf(outss/H+eps);for(int j=tid;j<H;j+=blockDim.x){float out=0;for(int k=0;k<count;k++){float v=k<n?f(st[(size_t(k)*T+t)*H+j]):(p?f(p[size_t(t)*H+j]):0)+(a?f(a[size_t(t)*H+j]):0);out+=ws[k]*v*zs[k];}ob[(size_t(qi)*T+t)*H+j]=b(out*z*f(g[size_t(qi)*H+j]));}}}}

__global__ void mix_vec(const bf16* st,int n,const bf16* p,const bf16* a,const float* q,const bf16* g,bf16* ob,float* of,float eps,bool nv,int T,int H){
 int t=blockIdx.x,qi=blockIdx.y,tid=threadIdx.x,count=n+(p||a?1:0);if(!count)return;
 extern __shared__ float tmp[];__shared__ float fixed[32];float* zs=count<=16?fixed:tmp;float* ws=count<=16?fixed+16:tmp+count;
 for(int k=0;k<count;k++){float ss=0,dot=0;for(int v=tid;v<H/8;v+=256){int j=v*8;int4 v1{},v2{};if(k<n)v1=*reinterpret_cast<const int4*>(st+(size_t(k)*T+t)*H+j);else{if(p)v1=*reinterpret_cast<const int4*>(p+size_t(t)*H+j);if(a)v2=*reinterpret_cast<const int4*>(a+size_t(t)*H+j);}const bf16* x=reinterpret_cast<const bf16*>(&v1);const bf16* y=reinterpret_cast<const bf16*>(&v2);float4 q0=*reinterpret_cast<const float4*>(q+size_t(qi)*H+j),q1=*reinterpret_cast<const float4*>(q+size_t(qi)*H+j+4);float qq[8]={q0.x,q0.y,q0.z,q0.w,q1.x,q1.y,q1.z,q1.w};for(int r=0;r<8;r++){float z=f(x[r])+(k<n?0.f:f(y[r]));ss+=z*z;dot+=z*qq[r];}}sumblock2(ss,dot);if(!tid){float inv=rsqrtf(ss/H+1e-6f);zs[k]=nv?inv:1.f;ws[k]=dot*inv;}__syncthreads();}
 if(!tid){float mx=-INFINITY,den=0;for(int k=0;k<count;k++)mx=fmaxf(mx,ws[k]);for(int k=0;k<count;k++){ws[k]=expf(ws[k]-mx);den+=ws[k];}for(int k=0;k<count;k++)ws[k]=(ws[k]/den)*zs[k];}__syncthreads();
 float cache[16]={};float ss=0;int vi=0;for(int v=tid;v<H/8;v+=256,vi++){int j=v*8;float* o=cache+8*vi;for(int k=0;k<count;k++){int4 v1{},v2{};if(k<n)v1=*reinterpret_cast<const int4*>(st+(size_t(k)*T+t)*H+j);else{if(p)v1=*reinterpret_cast<const int4*>(p+size_t(t)*H+j);if(a)v2=*reinterpret_cast<const int4*>(a+size_t(t)*H+j);}const bf16* x=reinterpret_cast<const bf16*>(&v1);const bf16* y=reinterpret_cast<const bf16*>(&v2);for(int r=0;r<8;r++)o[r]+=ws[k]*(f(x[r])+(k<n?0.f:f(y[r])));}for(int r=0;r<8;r++)ss+=o[r]*o[r];if(of){*reinterpret_cast<float4*>(of+(size_t(qi)*T+t)*H+j)=make_float4(o[0],o[1],o[2],o[3]);*reinterpret_cast<float4*>(of+(size_t(qi)*T+t)*H+j+4)=make_float4(o[4],o[5],o[6],o[7]);}}
 if(g){float z=rsqrtf(sumblock(ss)/H+eps);vi=0;for(int v=tid;v<H/8;v+=256,vi++){int j=v*8;int4 gp=*reinterpret_cast<const int4*>(g+size_t(qi)*H+j),op;const bf16* gg=reinterpret_cast<const bf16*>(&gp);bf16* oo=reinterpret_cast<bf16*>(&op);for(int r=0;r<8;r++)oo[r]=b(cache[vi*8+r]*z*f(gg[r]));*reinterpret_cast<int4*>(ob+(size_t(qi)*T+t)*H+j)=op;}}
}
__global__ void bank_mix4(const bf16* bank,const float* q,float* out,int T) {
 constexpr int H=2304;int t=blockIdx.x,tid=threadIdx.x,j=tid*8,lane=tid%32,warp=tid/32;
 __shared__ float sums[9][10]; int4 a=*reinterpret_cast<const int4*>(bank+size_t(t)*H+j),b0=*reinterpret_cast<const int4*>(bank+size_t(T+t)*H+j);
 const bf16* ap=reinterpret_cast<const bf16*>(&a);const bf16* bp=reinterpret_cast<const bf16*>(&b0);float x[8],y[8],v[10]={};
 for(int r=0;r<8;r++){x[r]=f(ap[r]);y[r]=f(bp[r]);v[0]+=x[r]*x[r];v[1]+=y[r]*y[r];}
 for(int k=0;k<4;k++){float4 q0=*reinterpret_cast<const float4*>(q+size_t(k)*H+j),q1=*reinterpret_cast<const float4*>(q+size_t(k)*H+j+4);float z[8]={q0.x,q0.y,q0.z,q0.w,q1.x,q1.y,q1.z,q1.w};for(int r=0;r<8;r++){v[2+k*2]+=x[r]*z[r];v[3+k*2]+=y[r]*z[r];}}
 for(int i=0;i<10;i++){for(int d=16;d;d>>=1)v[i]+=__shfl_xor_sync(0xffffffffu,v[i],d);if(!lane)sums[warp][i]=v[i];}__syncthreads();
 for(int i=0;i<10;i++){v[i]=lane<9?sums[lane][i]:0.f;for(int d=16;d;d>>=1)v[i]+=__shfl_xor_sync(0xffffffffu,v[i],d);}
 float zx=rsqrtf(v[0]/H+1e-6f),zy=rsqrtf(v[1]/H+1e-6f);
 for(int k=0;k<4;k++){float u=v[2+k*2]*zx,w=v[3+k*2]*zy,m=fmaxf(u,w),a0=expf(u-m),a1=expf(w-m),den=a0+a1;a0=(a0/den)*zx;a1=(a1/den)*zy;float z[8];for(int r=0;r<8;r++)z[r]=a0*x[r]+a1*y[r];float* o=out+(size_t(k)*T+t)*H+j;*reinterpret_cast<float4*>(o)=make_float4(z[0],z[1],z[2],z[3]);*reinterpret_cast<float4*>(o+4)=make_float4(z[4],z[5],z[6],z[7]);}
}
void launch_attn_res_bank_mix4(const bf16* bank,const float* q,float* out,int T,int H,cudaStream_t s){if(T>0){if(H==2304)bank_mix4<<<T,288,0,s>>>(bank,q,out,T);else launch_attn_res_mix(bank,1,bank+size_t(T)*H,nullptr,q,nullptr,nullptr,out,0,true,4,T,H,s);}}
__global__ void bank_norms(const bf16* bank,float* norms,int T) {
 constexpr int H=2304;int t=blockIdx.x,tid=threadIdx.x,j=tid*8,lane=tid%32,warp=tid/32;
 __shared__ float sums[9][2]; int4 a=*reinterpret_cast<const int4*>(bank+size_t(t)*H+j),b0=*reinterpret_cast<const int4*>(bank+size_t(T+t)*H+j);
 const bf16* ap=reinterpret_cast<const bf16*>(&a);const bf16* bp=reinterpret_cast<const bf16*>(&b0);float x=0,y=0;
 for(int r=0;r<8;r++){float p=f(ap[r]),q=f(bp[r]);x+=p*p;y+=q*q;}
 for(int d=16;d;d>>=1){x+=__shfl_xor_sync(0xffffffffu,x,d);y+=__shfl_xor_sync(0xffffffffu,y,d);}if(!lane){sums[warp][0]=x;sums[warp][1]=y;}__syncthreads();
 x=lane<9?sums[lane][0]:0.f;y=lane<9?sums[lane][1]:0.f;for(int d=16;d;d>>=1){x+=__shfl_xor_sync(0xffffffffu,x,d);y+=__shfl_xor_sync(0xffffffffu,y,d);}if(!tid){norms[t*2]=rsqrtf(x/H+1e-6f);norms[t*2+1]=rsqrtf(y/H+1e-6f);}
}
__global__ void bank_weights(const bf16* bank,const float* allq,const float* norms,float* out,int T) {
 constexpr int H=2304;int t=blockIdx.x,tid=threadIdx.x,j=tid*8,lane=tid%32,warp=tid/32; const float* q=allq+size_t(blockIdx.y)*4*H;
 __shared__ float sums[9][8]; int4 a=*reinterpret_cast<const int4*>(bank+size_t(t)*H+j),b0=*reinterpret_cast<const int4*>(bank+size_t(T+t)*H+j);
 const bf16* ap=reinterpret_cast<const bf16*>(&a);const bf16* bp=reinterpret_cast<const bf16*>(&b0);float x[8],y[8],v[8]={};
 for(int r=0;r<8;r++){x[r]=f(ap[r]);y[r]=f(bp[r]);}
 for(int k=0;k<4;k++){float4 q0=*reinterpret_cast<const float4*>(q+size_t(k)*H+j),q1=*reinterpret_cast<const float4*>(q+size_t(k)*H+j+4);float z[8]={q0.x,q0.y,q0.z,q0.w,q1.x,q1.y,q1.z,q1.w};for(int r=0;r<8;r++){v[k*2]+=x[r]*z[r];v[1+k*2]+=y[r]*z[r];}}
 for(int i=0;i<8;i++){for(int d=16;d;d>>=1)v[i]+=__shfl_xor_sync(0xffffffffu,v[i],d);if(!lane)sums[warp][i]=v[i];}__syncthreads();
 for(int i=0;i<8;i++){v[i]=lane<9?sums[lane][i]:0.f;for(int d=16;d;d>>=1)v[i]+=__shfl_xor_sync(0xffffffffu,v[i],d);}
 float zx=norms[t*2],zy=norms[t*2+1];
 for(int k=0;k<4;k++){float u=v[k*2]*zx,w=v[1+k*2]*zy,m=fmaxf(u,w),a0=expf(u-m),a1=expf(w-m),den=a0+a1;a0=(a0/den)*zx;a1=(a1/den)*zy;if(!tid){out[((size_t(blockIdx.y)*4+k)*T+t)*2]=a0;out[((size_t(blockIdx.y)*4+k)*T+t)*2+1]=a1;}}
}
void launch_bank_weights(const bf16* bank,const float* q,float* norms,float* weights,int T,int layers,cudaStream_t stream){if(T){bank_norms<<<T,288,0,stream>>>(bank,norms,T);bank_weights<<<dim3(T,layers),288,0,stream>>>(bank,q,norms,weights,T);}}

// One vector per thread, keeping each source resident through mixing.
template<int count>
__global__ void mix_cached(const bf16* st,int n,const bf16* p,const bf16* a,const float* q,const bf16* g,bf16* ob,float* of,float eps,bool nv,int T) {
 constexpr int H=2304; int t=blockIdx.x,qi=blockIdx.y,tid=threadIdx.x,lane=tid%32,warp=tid/32,j=tid*8;

 __shared__ float sums[9][10]; float src[5][8],ss[5]={},dot[5]={};
 float4 q0=*reinterpret_cast<const float4*>(q+size_t(qi)*H+j),q1=*reinterpret_cast<const float4*>(q+size_t(qi)*H+j+4);
 float qq[8]={q0.x,q0.y,q0.z,q0.w,q1.x,q1.y,q1.z,q1.w};
 #pragma unroll
 for(int k=0;k<count;k++) {int4 v1{},v2{}; if(k<n)v1=*reinterpret_cast<const int4*>(st+(size_t(k)*T+t)*H+j);else {if(p)v1=*reinterpret_cast<const int4*>(p+size_t(t)*H+j);if(a)v2=*reinterpret_cast<const int4*>(a+size_t(t)*H+j);} const bf16* x=reinterpret_cast<const bf16*>(&v1);const bf16* y=reinterpret_cast<const bf16*>(&v2);
  for(int r=0;r<8;r++){float z=f(x[r])+(k<n?0.f:f(y[r]));src[k][r]=z;ss[k]+=z*z;dot[k]+=z*qq[r];}
  for(int d=16;d;d>>=1){ss[k]+=__shfl_xor_sync(0xffffffffu,ss[k],d);dot[k]+=__shfl_xor_sync(0xffffffffu,dot[k],d);} if(!lane){sums[warp][2*k]=ss[k];sums[warp][2*k+1]=dot[k];}
 }
 __syncthreads(); float w[5],z[5],mx=-INFINITY,den=0;
 #pragma unroll
 for(int k=0;k<count;k++){float x=lane<9?sums[lane][2*k]:0.f,y=lane<9?sums[lane][2*k+1]:0.f;for(int d=16;d;d>>=1){x+=__shfl_xor_sync(0xffffffffu,x,d);y+=__shfl_xor_sync(0xffffffffu,y,d);}float inv=rsqrtf(x/H+1e-6f);z[k]=nv?inv:1.f;w[k]=y*inv;mx=fmaxf(mx,w[k]);}
 #pragma unroll
 for(int k=0;k<count;k++){w[k]=expf(w[k]-mx);den+=w[k];}
 #pragma unroll
 for(int k=0;k<count;k++)w[k]=(w[k]/den)*z[k];
 float out[8]={},os=0;
 #pragma unroll
 for(int k=0;k<count;k++)for(int r=0;r<8;r++)out[r]+=w[k]*src[k][r];
 if(of){*reinterpret_cast<float4*>(of+(size_t(qi)*T+t)*H+j)=make_float4(out[0],out[1],out[2],out[3]);*reinterpret_cast<float4*>(of+(size_t(qi)*T+t)*H+j+4)=make_float4(out[4],out[5],out[6],out[7]);}
 if(g){for(int r=0;r<8;r++)os+=out[r]*out[r];for(int d=16;d;d>>=1)os+=__shfl_xor_sync(0xffffffffu,os,d);if(!lane)sums[warp][0]=os;__syncthreads();os=lane<9?sums[lane][0]:0;for(int d=16;d;d>>=1)os+=__shfl_xor_sync(0xffffffffu,os,d);float scale=rsqrtf(os/H+eps);int4 gp=*reinterpret_cast<const int4*>(g+size_t(qi)*H+j),op;const bf16* gg=reinterpret_cast<const bf16*>(&gp);bf16* oo=reinterpret_cast<bf16*>(&op);for(int r=0;r<8;r++)oo[r]=b(out[r]*scale*f(gg[r]));*reinterpret_cast<int4*>(ob+(size_t(qi)*T+t)*H+j)=op;}
}
void launch_attn_res_mix(const bf16* st,int n,const bf16* p,const bf16* a,const float* q,const bf16* g,bf16* ob,float* of,float e,bool nv,int nq,int T,int H,cudaStream_t s){if(T>0&&nq>0){int count=n+(p||a?1:0);if(H==2304 && count>=1 && count<=5){
#define MIX_CACHED_CASE(N) case N: mix_cached<N><<<dim3(T,nq),288,0,s>>>(st,n,p,a,q,g,ob,of,e,nv,T); break;
 switch(count){MIX_CACHED_CASE(1) MIX_CACHED_CASE(2) MIX_CACHED_CASE(3) MIX_CACHED_CASE(4) MIX_CACHED_CASE(5)}
#undef MIX_CACHED_CASE
 }else if(H%8==0 && H<=4096)mix_vec<<<dim3(T,nq),256,count>16?2*count*sizeof(float):0,s>>>(st,n,p,a,q,g,ob,of,e,nv,T,H);else mix<<<dim3(T,nq),256,count>16?2*count*sizeof(float):0,s>>>(st,n,p,a,q,g,ob,of,e,nv,T,H);}}
__global__ void pair(const float* d,const float* m,bf16* out,int ds,int T,int H,float eps){int row=blockIdx.x,s=row/T,t=row%T;auto x=d+(size_t(ds==1?0:s)*T+t)*H;auto y=m+size_t(row)*H;float a=0,c=0;for(int v=threadIdx.x;v<(H+3)/4;v+=256){int j=v*4;float4 dx,dy;if(H%4==0&&j+3<H){dx=*reinterpret_cast<const float4*>(x+j);dy=*reinterpret_cast<const float4*>(y+j);a+=dx.x*dx.x+dx.y*dx.y+dx.z*dx.z+dx.w*dx.w;c+=dy.x*dy.x+dy.y*dy.y+dy.z*dy.z+dy.w*dy.w;}else for(int r=0;r<4&&j+r<H;r++){a+=x[j+r]*x[j+r];c+=y[j+r]*y[j+r];}}sumblock2(a,c);float za=rsqrtf(a/H+eps),zc=rsqrtf(c/H+eps);if(H%8==0){for(int v=threadIdx.x;v<H/8;v+=256){int j=v*8;int4 ox,oy;bf16* px=reinterpret_cast<bf16*>(&ox);bf16* py=reinterpret_cast<bf16*>(&oy);float4 x0=*reinterpret_cast<const float4*>(x+j),x1=*reinterpret_cast<const float4*>(x+j+4),y0=*reinterpret_cast<const float4*>(y+j),y1=*reinterpret_cast<const float4*>(y+j+4);float xx[8]={x0.x,x0.y,x0.z,x0.w,x1.x,x1.y,x1.z,x1.w},yy[8]={y0.x,y0.y,y0.z,y0.w,y1.x,y1.y,y1.z,y1.w};for(int r=0;r<8;r++){px[r]=b(xx[r]*za);py[r]=b(yy[r]*zc);}*reinterpret_cast<int4*>(out+size_t(row)*2*H+j)=ox;*reinterpret_cast<int4*>(out+size_t(row)*2*H+H+j)=oy;}}else for(int j=threadIdx.x;j<H;j+=256){out[size_t(row)*2*H+j]=b(x[j]*za);out[size_t(row)*2*H+H+j]=b(y[j]*zc);}}
void launch_loop_pair_rmsnorm(const float* d,const float* m,bf16* o,int S,int ds,int T,int H,float e,cudaStream_t s){if(S*T>0)pair<<<S*T,256,0,s>>>(d,m,o,ds,T,H,e);}
__device__ float blendval(float d,float m,float g,float h){return __fadd_rn(__fmul_rn(1-tanhf(h),d),__fmul_rn(tanhf(g),m));}
__global__ void blend(const float* d,const float* m,const float* gf,const bf16* g,bf16* o,int ds,int gs,int T,int H,float eps){int row=blockIdx.x,s=row/T,t=row%T; auto x=d+(size_t(ds==1?0:s)*T+t)*H;auto y=m+size_t(row)*H;auto v=gf+size_t(row)*2*H;float ss=0;for(int j=threadIdx.x;j<H;j+=256){float z=blendval(x[j],y[j],v[j],v[H+j]);ss+=z*z;}float r=rsqrtf(sumblock(ss)/H+eps);for(int j=threadIdx.x;j<H;j+=256)o[size_t(row)*H+j]=b(blendval(x[j],y[j],v[j],v[H+j])*r*f(g[size_t(gs==1?0:s)*H+j]));}
__global__ void blend_vec(const float* d,const float* m,const float* gf,const bf16* g,bf16* o,int ds,int gs,int T,int H,float eps){
 int row=blockIdx.x,s=row/T,t=row%T;auto x=d+(size_t(ds==1?0:s)*T+t)*H;auto y=m+size_t(row)*H;auto v=gf+size_t(row)*2*H;float ss=0;
 for(int j=threadIdx.x*4;j<H;j+=1024){float4 a=*reinterpret_cast<const float4*>(x+j),b0=*reinterpret_cast<const float4*>(y+j),c=*reinterpret_cast<const float4*>(v+j),e=*reinterpret_cast<const float4*>(v+H+j);float z[4]={blendval(a.x,b0.x,c.x,e.x),blendval(a.y,b0.y,c.y,e.y),blendval(a.z,b0.z,c.z,e.z),blendval(a.w,b0.w,c.w,e.w)};for(int r=0;r<4;r++)ss+=z[r]*z[r];}
 float scale=rsqrtf(sumblock(ss)/H+eps);auto gamma=g+size_t(gs==1?0:s)*H;
 for(int j=threadIdx.x*8;j<H;j+=2048){int4 gp=*reinterpret_cast<const int4*>(gamma+j),op;const bf16* gg=reinterpret_cast<const bf16*>(&gp);bf16* dst=reinterpret_cast<bf16*>(&op);for(int r=0;r<8;r+=4){float4 a=*reinterpret_cast<const float4*>(x+j+r),b0=*reinterpret_cast<const float4*>(y+j+r),c=*reinterpret_cast<const float4*>(v+j+r),e=*reinterpret_cast<const float4*>(v+H+j+r);dst[r]=b(blendval(a.x,b0.x,c.x,e.x)*scale*f(gg[r]));dst[r+1]=b(blendval(a.y,b0.y,c.y,e.y)*scale*f(gg[r+1]));dst[r+2]=b(blendval(a.z,b0.z,c.z,e.z)*scale*f(gg[r+2]));dst[r+3]=b(blendval(a.w,b0.w,c.w,e.w)*scale*f(gg[r+3]));}*reinterpret_cast<int4*>(o+size_t(row)*H+j)=op;}
}
void launch_loop_blend_rmsnorm(const float* d,const float* m,const float* gf,const bf16* g,bf16* o,int S,int ds,int gs,int T,int H,float e,cudaStream_t s){if(S*T>0){if(H%8==0)blend_vec<<<S*T,256,0,s>>>(d,m,gf,g,o,ds,gs,T,H,e);else blend<<<S*T,256,0,s>>>(d,m,gf,g,o,ds,gs,T,H,e);}}
__device__ __forceinline__ float bank_value(const bf16* bank,const float* weights,int t,int s,int T,int H,int j){
    const float* w=weights+(size_t(s)*T+t)*2;
    return w[0]*f(bank[size_t(t)*H+j])+w[1]*f(bank[size_t(T+t)*H+j]);
}
__global__ void pair_bank(const float* d,const bf16* bank,const float* weights,bf16* out,int ds,int T,int H,float eps){
    int row=blockIdx.x,s=row/T,t=row%T;const float* x=d+(size_t(ds==1?0:s)*T+t)*H;float a=0,c=0;
    for(int v=threadIdx.x;v<H/4;v+=256){int j=v*4;float4 dx=*reinterpret_cast<const float4*>(x+j);float y0=bank_value(bank,weights,t,s,T,H,j),y1=bank_value(bank,weights,t,s,T,H,j+1),y2=bank_value(bank,weights,t,s,T,H,j+2),y3=bank_value(bank,weights,t,s,T,H,j+3);a+=dx.x*dx.x+dx.y*dx.y+dx.z*dx.z+dx.w*dx.w;c+=y0*y0+y1*y1+y2*y2+y3*y3;}
    sumblock2(a,c);float za=rsqrtf(a/H+eps),zc=rsqrtf(c/H+eps);
    for(int v=threadIdx.x;v<H/8;v+=256){int j=v*8;int4 ox,oy;bf16* px=reinterpret_cast<bf16*>(&ox);bf16* py=reinterpret_cast<bf16*>(&oy);for(int r=0;r<8;++r){px[r]=b(x[j+r]*za);py[r]=b(bank_value(bank,weights,t,s,T,H,j+r)*zc);}*reinterpret_cast<int4*>(out+size_t(row)*2*H+j)=ox;*reinterpret_cast<int4*>(out+size_t(row)*2*H+H+j)=oy;}
}
__global__ void blend_bank(const float* d,const bf16* bank,const float* weights,const float* gf,const bf16* g,bf16* o,int ds,int gs,int T,int H,float eps){
    int row=blockIdx.x,s=row/T,t=row%T;const float* x=d+(size_t(ds==1?0:s)*T+t)*H;const float* v=gf+size_t(row)*2*H;float ss=0;
    for(int j=threadIdx.x*4;j<H;j+=1024){for(int r=0;r<4;r++){float z=blendval(x[j+r],bank_value(bank,weights,t,s,T,H,j+r),v[j+r],v[H+j+r]);ss+=z*z;}}
    float scale=rsqrtf(sumblock(ss)/H+eps);const bf16* gamma=g+size_t(gs==1?0:s)*H;
    for(int j=threadIdx.x*8;j<H;j+=2048){int4 gp=*reinterpret_cast<const int4*>(gamma+j),op;const bf16* gg=reinterpret_cast<const bf16*>(&gp);bf16* dst=reinterpret_cast<bf16*>(&op);for(int r=0;r<8;r++)dst[r]=b(blendval(x[j+r],bank_value(bank,weights,t,s,T,H,j+r),v[j+r],v[H+j+r])*scale*f(gg[r]));*reinterpret_cast<int4*>(o+size_t(row)*H+j)=op;}
}
__global__ void pair_bank_cached(const float* d,const bf16* bank,const float* weights,bf16* out,int ds,int T,float eps){
 constexpr int H=2304; int row=blockIdx.x,s=row/T,t=row%T,tid=threadIdx.x,j=tid*8,lane=tid%32,warp=tid/32;
 const float* w=weights+size_t(row)*2; float w0=w[0],w1=w[1]; const float* x=d+(size_t(ds==1?0:s)*T+t)*H+j;
 float4 x0=*reinterpret_cast<const float4*>(x),x1=*reinterpret_cast<const float4*>(x+4); float xx[8]={x0.x,x0.y,x0.z,x0.w,x1.x,x1.y,x1.z,x1.w},yy[8],a=0,c=0;
 int4 b0=*reinterpret_cast<const int4*>(bank+size_t(t)*H+j),b1=*reinterpret_cast<const int4*>(bank+size_t(T+t)*H+j); const bf16* p=reinterpret_cast<const bf16*>(&b0);const bf16* q=reinterpret_cast<const bf16*>(&b1);
 #pragma unroll
 for(int r=0;r<8;r++){yy[r]=w0*f(p[r])+w1*f(q[r]);a+=xx[r]*xx[r];c+=yy[r]*yy[r];}
 __shared__ float sums[9][2];for(int d0=16;d0;d0>>=1){a+=__shfl_xor_sync(0xffffffffu,a,d0);c+=__shfl_xor_sync(0xffffffffu,c,d0);}if(!lane){sums[warp][0]=a;sums[warp][1]=c;}__syncthreads();
 a=lane<9?sums[lane][0]:0;c=lane<9?sums[lane][1]:0;for(int d0=16;d0;d0>>=1){a+=__shfl_xor_sync(0xffffffffu,a,d0);c+=__shfl_xor_sync(0xffffffffu,c,d0);}float za=rsqrtf(a/H+eps),zc=rsqrtf(c/H+eps);
 int4 ox,oy;bf16* px=reinterpret_cast<bf16*>(&ox);bf16* py=reinterpret_cast<bf16*>(&oy);for(int r=0;r<8;r++){px[r]=b(xx[r]*za);py[r]=b(yy[r]*zc);}*reinterpret_cast<int4*>(out+size_t(row)*2*H+j)=ox;*reinterpret_cast<int4*>(out+size_t(row)*2*H+H+j)=oy;
}
__global__ void blend_bank_cached(const float* d,const bf16* bank,const float* weights,const float* gf,const bf16* g,bf16* o,int ds,int gs,int T,float eps){
 constexpr int H=2304;int row=blockIdx.x,s=row/T,t=row%T,tid=threadIdx.x,j=tid*8,lane=tid%32,warp=tid/32;
 const float* w=weights+size_t(row)*2;float w0=w[0],w1=w[1];const float* x=d+(size_t(ds==1?0:s)*T+t)*H+j;const float* v=gf+size_t(row)*2*H+j;
 int4 b0=*reinterpret_cast<const int4*>(bank+size_t(t)*H+j),b1=*reinterpret_cast<const int4*>(bank+size_t(T+t)*H+j);const bf16* p=reinterpret_cast<const bf16*>(&b0);const bf16* q=reinterpret_cast<const bf16*>(&b1);float z[8],ss=0;
 #pragma unroll
 for(int k=0;k<2;k++){float4 a=*reinterpret_cast<const float4*>(x+4*k),c=*reinterpret_cast<const float4*>(v+4*k),e=*reinterpret_cast<const float4*>(v+H+4*k);float xx[4]={a.x,a.y,a.z,a.w},gg[4]={c.x,c.y,c.z,c.w},hh[4]={e.x,e.y,e.z,e.w};for(int r=0;r<4;r++){int i=4*k+r;z[i]=blendval(xx[r],w0*f(p[i])+w1*f(q[i]),gg[r],hh[r]);ss+=z[i]*z[i];}}
 __shared__ float sums[9];for(int d0=16;d0;d0>>=1)ss+=__shfl_xor_sync(0xffffffffu,ss,d0);if(!lane)sums[warp]=ss;__syncthreads();ss=lane<9?sums[lane]:0;for(int d0=16;d0;d0>>=1)ss+=__shfl_xor_sync(0xffffffffu,ss,d0);float scale=rsqrtf(ss/H+eps);
 int4 gp=*reinterpret_cast<const int4*>(g+size_t(gs==1?0:s)*H+j),op;const bf16* gg=reinterpret_cast<const bf16*>(&gp);bf16* dst=reinterpret_cast<bf16*>(&op);for(int r=0;r<8;r++)dst[r]=b(z[r]*scale*f(gg[r]));*reinterpret_cast<int4*>(o+size_t(row)*H+j)=op;
}
void launch_pair_bank(const float* d,const bf16* bank,const float* weights,bf16* o,int S,int ds,int T,int H,float eps,cudaStream_t stream){if(S>0&&T>0){if(H==2304)pair_bank_cached<<<S*T,288,0,stream>>>(d,bank,weights,o,ds,T,eps);else pair_bank<<<S*T,256,0,stream>>>(d,bank,weights,o,ds,T,H,eps);}}
void launch_blend_bank(const float* d,const bf16* bank,const float* weights,const float* gf,const bf16* g,bf16* o,int S,int ds,int gs,int T,int H,float eps,cudaStream_t stream){if(S>0&&T>0){if(H==2304)blend_bank_cached<<<S*T,288,0,stream>>>(d,bank,weights,gf,g,o,ds,gs,T,eps);else blend_bank<<<S*T,256,0,stream>>>(d,bank,weights,gf,g,o,ds,gs,T,H,eps);}}
__global__ void histwrite(const bf16* x,const int32_t* seq,const int32_t* pos,bf16* h,int T,int C,int stride){size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;if(C%8==0){size_t v=i;if(v<size_t(T)*C/8){int t=int(v*8/C),c=int(v*8%C);int4 pack=*reinterpret_cast<const int4*>(x+v*8);*reinterpret_cast<int4*>(h+(size_t(seq[t])*stride+pos[t]%stride)*C+c)=pack;}return;}if(i<size_t(T)*C){int t=i/C,c=i%C;h[(size_t(seq[t])*stride+pos[t]%stride)*C+c]=x[i];}}
__global__ void conv(const bf16* x,const bf16* w,const bf16* dyn,const bf16* hist,const int32_t* seq,const int32_t* pos,bf16* out,int T,int C,int heads,int stride,const bf16* add,const bf16* res){size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i>=size_t(T)*C)return;int t=i/C,c=i%C;float v=0;for(int l=0;l<4;l++){int p=pos[t]-l;if(p>=0){float xx=f(hist[(size_t(seq[t])*stride+p%stride)*C+c]);float ww=dyn?f(w[l*C+c])+f(dyn[size_t(t)*heads*4+(c/(C/heads))*4+l]):f(w[c*4+3-l]);v+=ww*xx;}}v=(v+f(x[i]))*(dyn?1.0f/3.0f:0.4472135955f);if(add)v+=f(add[i]);if(res)v+=f(res[i]);out[i]=b(v);}
void launch_sconv_static(const bf16* x,const bf16* w,bf16* h,const int32_t* seq,const int32_t* pos,bf16* o,int T,int C,int stride,const bf16* add,const bf16* res,cudaStream_t s){int blocks=(size_t(T)*C+255)/256;if(blocks){histwrite<<<blocks,256,0,s>>>(x,seq,pos,h,T,C,stride);conv<<<blocks,256,0,s>>>(x,w,nullptr,h,seq,pos,o,T,C,1,stride,add,res);}}
void launch_sconv_dynamic(const bf16* x,const bf16* w,const bf16* dyn,bf16* h,const int32_t* seq,const int32_t* pos,bf16* o,int T,int C,int heads,int stride,cudaStream_t s){int blocks=(size_t(T)*C+255)/256;if(blocks){histwrite<<<blocks,256,0,s>>>(x,seq,pos,h,T,C,stride);conv<<<blocks,256,0,s>>>(x,w,dyn,h,seq,pos,o,T,C,heads,stride,nullptr,nullptr);}}
__global__ void qr(const bf16* in,const bf16* qs,const bf16* rs,const int32_t* pos,bf16* q,bf16* r,bf16* gate,bf16* sink,int heads,bool global,bf16* ko,bf16* vo,int kh){int t=blockIdx.x,h=blockIdx.y,j=threadIdx.x;int qd=heads*128,rd=heads*16,base=(2*qd+rd+heads+15)&~15,stride=base+2*kh*128;auto row=in+size_t(t)*stride;if(ko && h<kh && j<128){ko[(size_t(t)*kh+h)*128+j]=row[base+h*128+j];vo[(size_t(t)*kh+h)*128+j]=row[base+kh*128+h*128+j];}float v=j<128?f(row[h*128+j])*f(qs[h*128+j]):0;float ss=sumblock(v*v);float fac=fminf(1.f,22.627416997969522f/(sqrtf(ss)+1e-6f));float tau=global?1.f+0.1f*logf(fmaxf((pos[t]+1.f)/8192.f,1.f)):1.f;if(j<128){float x=f(b(v*fac));q[(size_t(t)*heads+h)*128+j]=b(x*tau);if(gate)gate[(size_t(t)*heads+h)*128+j]=row[qd+rd+h*128+j];}v=j<16?f(row[qd+h*16+j])*f(rs[h*16+j]):0;ss=sumblock(v*v);fac=fminf(1.f,8.f/(sqrtf(ss)+1e-6f));if(j<16)r[(size_t(t)*heads+h)*16+j]=b(f(b(v*fac))*tau);if(j==0&&sink)sink[t*heads+h]=row[2*qd+rd+h];}
__global__ void qr_warp(const bf16* in,const bf16* qs,const bf16* rs,const int32_t* pos,bf16* q,bf16* r,bf16* gate,bf16* sink,int heads,bool global,bf16* ko,bf16* vo,int kh){
 int t=blockIdx.x,h=blockIdx.y,lane=threadIdx.x,j=lane*4,qd=heads*128,rd=heads*16,base=(2*qd+rd+heads+15)&~15,stride=base+2*kh*128;const bf16* row=in+size_t(t)*stride;
 uint2 ip=*reinterpret_cast<const uint2*>(row+h*128+j),sp=*reinterpret_cast<const uint2*>(qs+h*128+j);const bf16* a=reinterpret_cast<const bf16*>(&ip);const bf16* bq=reinterpret_cast<const bf16*>(&sp);float v[4],ss=0;for(int i=0;i<4;i++){v[i]=f(a[i])*f(bq[i]);ss+=v[i]*v[i];}for(int d0=16;d0;d0>>=1)ss+=__shfl_xor_sync(0xffffffffu,ss,d0);float fac=fminf(1.f,22.627416997969522f/(sqrtf(ss)+1e-6f));float tau=global?1.f+0.1f*logf(fmaxf((pos[t]+1.f)/8192.f,1.f)):1.f;
 uint2 op;bf16* o=reinterpret_cast<bf16*>(&op);for(int i=0;i<4;i++)o[i]=b(f(b(v[i]*fac))*tau);*reinterpret_cast<uint2*>(q+(size_t(t)*heads+h)*128+j)=op;if(gate)*reinterpret_cast<uint2*>(gate+(size_t(t)*heads+h)*128+j)=*reinterpret_cast<const uint2*>(row+qd+rd+h*128+j);
 if(ko && h<kh){*reinterpret_cast<uint2*>(ko+(size_t(t)*kh+h)*128+j)=*reinterpret_cast<const uint2*>(row+base+h*128+j);*reinterpret_cast<uint2*>(vo+(size_t(t)*kh+h)*128+j)=*reinterpret_cast<const uint2*>(row+base+kh*128+h*128+j);}
 float rv=lane<16?f(row[qd+h*16+lane])*f(rs[h*16+lane]):0;ss=rv*rv;for(int d0=8;d0;d0>>=1)ss+=__shfl_xor_sync(0xffffffffu,ss,d0);fac=fminf(1.f,8.f/(sqrtf(ss)+1e-6f));if(lane<16)r[(size_t(t)*heads+h)*16+lane]=b(f(b(rv*fac))*tau);if(!lane&&sink)sink[t*heads+h]=row[2*qd+rd+h];
}
void launch_q_r_clip_tau(const bf16* x,const bf16* qs,const bf16* rs,const int32_t* pos,bf16* q,bf16* r,bf16* gate,bf16* sink,int T,int heads,bool global,cudaStream_t s,bf16* ko,bf16* vo,int kh){if(T&&heads)qr_warp<<<dim3(T,heads),32,0,s>>>(x,qs,rs,pos,q,r,gate,sink,heads,global,ko,vo,kh);}
__global__ void kv(const bf16* k,const bf16* v,const int32_t* seq,const int32_t* pos,bf16* kc,bf16* vc,int heads,int stride,int cap){int t=blockIdx.x,h=blockIdx.y,j=threadIdx.x;size_t src=(size_t(t)*heads+h)*128+j;float a=j<128?f(k[src]):0, bval=j<128?f(v[src]):0;float ka=a*a,va=bval*bval;sumblock2(ka,va);if(j<128){int p=cap>0?pos[t]%cap:pos[t];size_t dst=((size_t(seq[t])*stride+p)*heads+h)*128+j;kc[dst]=b(a*fminf(1.f,22.627416997969522f/(sqrtf(ka)+1e-6f)));vc[dst]=b(bval*rsqrtf(va/128+1e-6f));}}
void launch_k_clip_v_norm_store_kv(const bf16* k,const bf16* v,const int32_t* seq,const int32_t* pos,bf16* kc,bf16* vc,int T,int heads,int stride,int cap,cudaStream_t s){if(T&&heads)kv<<<dim3(T,heads),128,0,s>>>(k,v,seq,pos,kc,vc,heads,stride,cap);}
__global__ void router(const float* logits,const float* bias,int32_t* ids,float* weights,float scale){int t=blockIdx.x,e=threadIdx.x,lane=e&31,warp=e>>5;float x=logits[t*128+e],score=1.f/(1.f+expf(-x))+bias[e],log_sig=fminf(x,0.f)-log1pf(expf(-fabsf(x)));bool active=true;__shared__ float scores[4],logs[8],mx;__shared__ int experts[4],winner;for(int k=0;k<8;k++){float bs=active?score:-INFINITY;int be=active?e:0x7fffffff;for(int d=16;d;d>>=1){float os=__shfl_xor_sync(0xffffffffu,bs,d);int oe=__shfl_xor_sync(0xffffffffu,be,d);if(os>bs||(os==bs&&oe<be)){bs=os;be=oe;}}if(!lane){scores[warp]=bs;experts[warp]=be;}__syncthreads();if(warp==0){bs=lane<4?scores[lane]:-INFINITY;be=lane<4?experts[lane]:0x7fffffff;for(int d=16;d;d>>=1){float os=__shfl_xor_sync(0xffffffffu,bs,d);int oe=__shfl_xor_sync(0xffffffffu,be,d);if(os>bs||(os==bs&&oe<be)){bs=os;be=oe;}}if(!lane){winner=be;ids[t*8+k]=be;}}__syncthreads();if(e==winner){logs[k]=log_sig;active=false;}__syncthreads();}if(!e){mx=-INFINITY;for(int k=0;k<8;k++)mx=fmaxf(mx,logs[k]);float den=0;for(int k=0;k<8;k++)den+=expf(logs[k]-mx);for(int k=0;k<8;k++)weights[t*8+k]=scale*expf(logs[k]-mx)/den;}}
__global__ void router_warp(const float* logits, const float* bias, int32_t* ids, float* weights, int T, float scale) {
    int lane = threadIdx.x & 31, t = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (t >= T) return;
    float4 lx = reinterpret_cast<const float4*>(logits + t * 128)[lane];
    float4 bx = reinterpret_cast<const float4*>(bias)[lane];
    float x[4] = {lx.x, lx.y, lx.z, lx.w};
    float b[4] = {bx.x, bx.y, bx.z, bx.w};
    float score[4];
    #pragma unroll
    for (int j=0;j<4;++j) score[j] = 1.f/(1.f+expf(-x[j]))+b[j];
    unsigned active=15u;
    float log_value=0.f;
    #pragma unroll
    for (int k=0;k<8;++k) {
        float best=-INFINITY; int be=0x7fffffff;
        #pragma unroll
        for(int j=0;j<4;++j) { int e=lane*4+j; if((active & (1u<<j)) && (score[j]>best || (score[j]==best && e<be))) {best=score[j];be=e;} }
        for(int d=16;d;d>>=1) {float os=__shfl_xor_sync(0xffffffffu,best,d);int oe=__shfl_xor_sync(0xffffffffu,be,d);if(os>best || (os==best && oe<be)){best=os;be=oe;}}
        if(lane==0) ids[t*8+k]=be;
        float selected = (be & 3)==0 ? lx.x : (be & 3)==1 ? lx.y : (be & 3)==2 ? lx.z : lx.w;
        selected=__shfl_sync(0xffffffffu,selected,be/4);
        if(lane==k) log_value=fminf(selected,0.f)-log1pf(expf(-fabsf(selected)));
        #pragma unroll
        for (int j=0;j<4;++j) if(lane*4+j==be) active &= ~(1u<<j);
    }
    float mx=-INFINITY;
    #pragma unroll
    for(int k=0;k<8;++k) mx=fmaxf(mx,__shfl_sync(0xffffffffu,log_value,k));
    float den=0.f;
    #pragma unroll
    for(int k=0;k<8;++k) den+=expf(__shfl_sync(0xffffffffu,log_value,k)-mx);
    if(lane<8) weights[t*8+lane]=scale*expf(log_value-mx)/den;
}
void launch_router_topk(const float* l,const float* bias,int32_t* ids,float* w,int T,float scale,cudaStream_t s){if(T){int threads=T<=128?32:128;router_warp<<<(T+threads/32-1)/(threads/32),threads,0,s>>>(l,bias,ids,w,T,scale);}}
__global__ void argmax(const bf16* x,float* vmax,int32_t* id,float* out,int V,int offset,int unpad,float cap){int t=blockIdx.x;__shared__ float vals[256];__shared__ int ids[256];float best=-INFINITY;int bi=-1;for(int v=threadIdx.x;v<(V+7)/8;v+=256){int j=v*8;int4 pack;if(j+7<V)pack=*reinterpret_cast<const int4*>(x+size_t(t)*V+j);const bf16* el=j+7<V?reinterpret_cast<const bf16*>(&pack):nullptr;for(int r=0;r<8&&j+r<V;r++){int ix=j+r;float raw=el?f(el[r]):f(x[size_t(t)*V+ix]);float y=(offset+ix<unpad)?cap*tanhf(raw/cap):-INFINITY;if(isnan(y))y=-INFINITY;if(out)out[size_t(t)*V+ix]=y;if(y>best||(y==best&&(bi<0||ix<bi))){best=y;bi=ix;}}}int i=threadIdx.x;vals[i]=best;ids[i]=bi;__syncthreads();for(int d=128;d;d>>=1){if(i<d&&(vals[i+d]>vals[i]||(vals[i+d]==vals[i]&&ids[i+d]>=0&&(ids[i]<0||ids[i+d]<ids[i])))){vals[i]=vals[i+d];ids[i]=ids[i+d];}__syncthreads();}if(!i){vmax[t]=vals[0];id[t]=ids[0]<0?-1:offset+ids[0];}}
__global__ void argmax_fast(const bf16* x,float* vmax,int32_t* id,int V,int offset,int unpad,float cap) {
    int t=blockIdx.x, lane=threadIdx.x;
    __shared__ float vals[512]; __shared__ int ids[512]; __shared__ int fallback;
    int valid_v = (int64_t(offset)+V>unpad) ? max(0,unpad-offset) : V;
    float best=-INFINITY; int bi=-1;
    for(int v=lane;v<V/8;v+=512) {
        int4 pack=reinterpret_cast<const int4*>(x+size_t(t)*V)[v];
        const bf16* el=reinterpret_cast<const bf16*>(&pack);
        #pragma unroll
        for(int r=0;r<8;++r) {int ix=v*8+r;float y=ix<valid_v?f(el[r]):-INFINITY;if(isnan(y))y=-INFINITY;if(y>best||(y==best&&(bi<0||ix<bi))){best=y;bi=ix;}}
    }
    vals[lane]=best; ids[lane]=bi; __syncthreads();
    for(int d=256;d;d>>=1){if(lane<d&&(vals[lane+d]>vals[lane]||(vals[lane+d]==vals[lane]&&ids[lane+d]>=0&&(ids[lane]<0||ids[lane+d]<ids[lane])))){vals[lane]=vals[lane+d];ids[lane]=ids[lane+d];}__syncthreads();}
    if(!lane) fallback=cap<=0.f || fabsf(vals[0])>=5.f*cap;
    __syncthreads();
    if(fallback) {
        best=-INFINITY;bi=-1;
        for(int v=lane;v<V/8;v+=512) {
            int4 pack=reinterpret_cast<const int4*>(x+size_t(t)*V)[v]; const bf16* el=reinterpret_cast<const bf16*>(&pack);
            #pragma unroll
            for(int r=0;r<8;++r){int ix=v*8+r;float y=ix<valid_v?cap*tanhf(f(el[r])/cap):-INFINITY;if(isnan(y))y=-INFINITY;if(y>best||(y==best&&(bi<0||ix<bi))){best=y;bi=ix;}}
        }
        vals[lane]=best;ids[lane]=bi;__syncthreads();
        for(int d=256;d;d>>=1){if(lane<d&&(vals[lane+d]>vals[lane]||(vals[lane+d]==vals[lane]&&ids[lane+d]>=0&&(ids[lane]<0||ids[lane+d]<ids[lane])))){vals[lane]=vals[lane+d];ids[lane]=ids[lane+d];}__syncthreads();}
    }
    if(!lane){vmax[t]=fallback?vals[0]:cap*tanhf(vals[0]/cap);id[t]=ids[0]<0?-1:offset+ids[0];}
}
void launch_logit_softcap_argmax(const bf16* x,float* v,int32_t* id,float* o,int T,int V,int offset,int unpad,float cap,cudaStream_t s){if(T){if(!o && V%8==0)argmax_fast<<<T,512,0,s>>>(x,v,id,V,offset,unpad,cap);else argmax<<<T,256,0,s>>>(x,v,id,o,V,offset,unpad,cap);}}
}

#include "sampling_math.hpp"
namespace i2m {
__device__ float sample_z(const bf16* logits, const SamplingRow& r, int v, int V, int off, int unpad, float cap) {
    if (off+v >= unpad || r.temp <= 0) return -INFINITY;
    float raw=__bfloat162float(logits[size_t(r.row)*V+v]);
    float ic=cap>0 ? 1.f/cap : 0.f, it=1.f/r.temp;
    float z=(cap>0 ? cap*tanhf(raw*ic) : raw)*it;
    return isfinite(z) ? z : -INFINITY;
}
__device__ void combine_lse(float &m, float &s, float n, float t) {
    if (t > 0) { float q=fmaxf(m,n); s=(s>0?s*__expf(m-q):0)+t*__expf(n-q); m=q; }
}
__global__ void sampling_lse(const bf16* x,const SamplingRow* rows,float* out,int V,int off,int unpad,float cap,int splits,const int32_t* active) {
    int row=blockIdx.x,t=threadIdx.x, split=blockIdx.y; if(active && !active[row]) return; SamplingRow r=rows[row];
    __shared__ float ms[16],ss[16]; float m=-INFINITY,sum=0,ic=cap>0?1.f/cap:0, it=1.f/r.temp;
    int width=V%8==0?8:1, units=V/width, begin=units*split/splits, end=units*(split+1)/splits;
    const bf16* ptr=x+size_t(r.row)*V;
    for(int v=begin+t;v<end;v+=blockDim.x) {
        int4 pack; const bf16* el; if(width==8){pack=reinterpret_cast<const int4*>(ptr)[v];el=reinterpret_cast<const bf16*>(&pack);}else el=ptr+v;
        float z[8],lm=-INFINITY;
        for(int k=0;k<width;++k){float raw=__bfloat162float(el[k]); float y=(cap>0?cap*tanhf(raw*ic):raw)*it; z[k]=(off+v*width+k<unpad && isfinite(y))?y:-INFINITY;lm=fmaxf(lm,z[k]);}
        if(isfinite(lm)){if(lm>m){sum=sum>0?sum*__expf(m-lm):0;m=lm;}for(int k=0;k<width;++k)if(isfinite(z[k]))sum+=__expf(z[k]-m);}
    }
    for(int d=16;d;d>>=1){float n=__shfl_xor_sync(0xffffffff,m,d),q=__shfl_xor_sync(0xffffffff,sum,d);combine_lse(m,sum,n,q);}
    if((t&31)==0){ms[t/32]=m;ss[t/32]=sum;}__syncthreads();
    if(t<32){m=t<16?ms[t]:-INFINITY;sum=t<16?ss[t]:0;for(int d=16;d;d>>=1){float n=__shfl_xor_sync(0xffffffff,m,d),q=__shfl_xor_sync(0xffffffff,sum,d);combine_lse(m,sum,n,q);}if(!t){out[2*(row*splits+split)]=m;out[2*(row*splits+split)+1]=sum;}}
}
__global__ void sampling_lse_finish(const float* in,float* out,int splits,const int32_t* active){int row=blockIdx.x,t=threadIdx.x;if(active && !active[row])return;float m=t<splits?in[2*(row*splits+t)]:-INFINITY,s=t<splits?in[2*(row*splits+t)+1]:0;for(int d=16;d;d>>=1){float n=__shfl_xor_sync(0xffffffff,m,d),q=__shfl_xor_sync(0xffffffff,s,d);combine_lse(m,s,n,q);}if(!t){out[2*row]=m;out[2*row+1]=s;}}
__global__ void sampling_probe(const bf16* x,const SamplingRow* rows,float* out,int V,int off,int unpad,float cap) {
    int row=blockIdx.x,t=threadIdx.x;SamplingRow r=rows[row];__shared__ float a[16],b[16],c[16];float gt=0,eq=0,le=0,ic=cap>0?1.f/cap:0,it=1.f/r.temp;int width=V%8==0?8:1;const bf16* ptr=x+size_t(r.row)*V;
    for(int v=t;v<V/width;v+=blockDim.x){int4 pack;const bf16* el;if(width==8){pack=reinterpret_cast<const int4*>(ptr)[v];el=reinterpret_cast<const bf16*>(&pack);}else el=ptr+v;for(int k=0;k<width;++k){int global=off+v*width+k;if(global>=unpad)continue;float raw=__bfloat162float(el[k]),z=(cap>0?cap*tanhf(raw*ic):raw)*it;if(!isfinite(z))continue;float p=__expf(z-r.lse);if(z>r.tau)gt+=p;else if(z==r.tau){eq+=p;if(global<=r.cut)le+=p;}}}
    for(int d=16;d;d>>=1){gt+=__shfl_xor_sync(0xffffffff,gt,d);eq+=__shfl_xor_sync(0xffffffff,eq,d);le+=__shfl_xor_sync(0xffffffff,le,d);}if(!(t&31)){a[t/32]=gt;b[t/32]=eq;c[t/32]=le;}__syncthreads();if(t<32){gt=t<16?a[t]:0;eq=t<16?b[t]:0;le=t<16?c[t]:0;for(int d=16;d;d>>=1){gt+=__shfl_xor_sync(0xffffffff,gt,d);eq+=__shfl_xor_sync(0xffffffff,eq,d);le+=__shfl_xor_sync(0xffffffff,le,d);}if(!t){out[3*row]=gt;out[3*row+1]=eq;out[3*row+2]=le;}}
}
__global__ void sampling_gather_z(const bf16* x,const SamplingRow* rows,const int* ids,float* out,int V,int off,int unpad,float cap,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=n)return;
    SamplingRow r=rows[i]; int v=ids[i]-off;
    out[i]=(v>=0 && v<V) ? sample_z(x,r,v,V,off,unpad,cap) : -INFINITY;
}
void launch_sampling_gather_z(const bf16*x,const SamplingRow*r,const int*ids,float*o,int n,int V,int off,int unpad,float cap,cudaStream_t s) { if(n) sampling_gather_z<<<(n+127)/128,128,0,s>>>(x,r,ids,o,V,off,unpad,cap,n); }
__global__ void sampling_gather(const bf16* x,const SamplingRow* rows,const int* ids,float* out,int V,int off,int unpad,float cap,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=n)return; SamplingRow r=rows[i];int v=ids[i]-off;float p=0;
    if(v>=0&&v<V){float z=sample_z(x,r,v,V,off,unpad,cap);if(isfinite(z)&&(z>r.tau||(z==r.tau&&ids[i]<=r.cut)))p=expf(z-r.lse)/r.mass;}
    out[i]=p;
}
__device__ void choose_sample(float &best,int &id,float other,int oi){if(oi>=0&&(id<0||other>best||(other==best&&oi<id))){best=other;id=oi;}}
__global__ void sampling_gumbel(const bf16* x,const SamplingRow* rows,float* val,int32_t* id,int V,int off,int unpad,float cap,int splits) {
 int row=blockIdx.x,t=threadIdx.x,split=blockIdx.y;SamplingRow r=rows[row];__shared__ float a[16];__shared__ int b[16];float best=-INFINITY;int bi=-1;float ic=cap>0?1.f/cap:0,it=1.f/r.temp;uint64_t base=r.seed^splitmix64(r.pos);bool top=isfinite(r.tau),excl=r.num_excluded>0;int width=V%8==0?8:1,units=V/width;const bf16* ptr=x+size_t(r.row)*V;
 for(int v=units*split/splits+t;v<units*(split+1)/splits;v+=blockDim.x){int4 pack;const bf16* el;if(width==8){pack=reinterpret_cast<const int4*>(ptr)[v];el=reinterpret_cast<const bf16*>(&pack);}else el=ptr+v;for(int k=0;k<width;++k){int global=off+v*width+k;if(global>=unpad)continue;float raw=__bfloat162float(el[k]),z=(cap>0?cap*tanhf(raw*ic):raw)*it;if(!isfinite(z)||(top&&!(z>r.tau||(z==r.tau&&global<=r.cut))))continue;bool skip=false;if(excl)for(int j=0;j<r.num_excluded;++j)if(global==r.excluded[j])skip=true;if(skip)continue;float u=rng_u01_f32_from_base(base,uint64_t(global)+1),score=z-__logf(-__logf(u));choose_sample(best,bi,score,global);}}
 for(int d=16;d;d>>=1){float q=__shfl_xor_sync(0xffffffff,best,d);int j=__shfl_xor_sync(0xffffffff,bi,d);choose_sample(best,bi,q,j);}if(!(t&31)){a[t/32]=best;b[t/32]=bi;}__syncthreads();if(t<32){best=t<16?a[t]:-INFINITY;bi=t<16?b[t]:-1;for(int d=16;d;d>>=1){float q=__shfl_xor_sync(0xffffffff,best,d);int j=__shfl_xor_sync(0xffffffff,bi,d);choose_sample(best,bi,q,j);}if(!t){val[row*splits+split]=best;id[row*splits+split]=bi;}}
}
__global__ void sampling_gumbel_finish(const float* a,const int32_t* b,float* val,int32_t* id,int splits){int row=blockIdx.x,t=threadIdx.x;float best=t<splits?a[row*splits+t]:-INFINITY;int bi=t<splits?b[row*splits+t]:-1;for(int d=16;d;d>>=1){float q=__shfl_xor_sync(0xffffffff,best,d);int j=__shfl_xor_sync(0xffffffff,bi,d);choose_sample(best,bi,q,j);}if(!t){val[row]=best;id[row]=bi;}}
static int sampling_splits(int n,int V){return V>=8192?(n<=16?8:n<=64?4:2):1;}
void launch_sampling_lse(const bf16*x,const SamplingRow*r,float*o,int n,int V,int off,int unpad,float cap,float* scratch,cudaStream_t s,const int32_t* active){if(n){int splits=sampling_splits(n,V);sampling_lse<<<dim3(n,splits),512,0,s>>>(x,r,splits>1?scratch:o,V,off,unpad,cap,splits,active);if(splits>1)sampling_lse_finish<<<n,32,0,s>>>(scratch,o,splits,active);}}
void launch_sampling_probe(const bf16*x,const SamplingRow*r,float*o,int n,int V,int off,int unpad,float cap,cudaStream_t s){if(n)sampling_probe<<<n,512,0,s>>>(x,r,o,V,off,unpad,cap);}
void launch_sampling_gather(const bf16*x,const SamplingRow*r,const int*ids,float*o,int n,int V,int off,int unpad,float cap,cudaStream_t s){if(n)sampling_gather<<<(n+127)/128,128,0,s>>>(x,r,ids,o,V,off,unpad,cap,n);}
void launch_sampling_gumbel(const bf16*x,const SamplingRow*r,float*v,int32_t*id,int n,int V,int off,int unpad,float cap,float* scratch,int32_t* ids,cudaStream_t s){if(n){int splits=sampling_splits(n,V);sampling_gumbel<<<dim3(n,splits),512,0,s>>>(x,r,splits>1?scratch:v,splits>1?ids:id,V,off,unpad,cap,splits);if(splits>1)sampling_gumbel_finish<<<n,32,0,s>>>(scratch,ids,v,id,splits);}}
}

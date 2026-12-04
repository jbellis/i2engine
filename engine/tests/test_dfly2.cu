#include "../src/dfly2.hpp"
#include "../src/kernels_core.cuh"
#include <cassert>
#include <cstdio>
#include <cmath>
#include <vector>
#include <tuple>
#include <string>
#include <fstream>
#include <stdexcept>
#include <algorithm>
#include "../src/cublas_helpers.cuh"
#include "../src/safetensors.hpp"
#include "../src/sampling_math.hpp"
#include "../src/fp4_fp8_ptx.cuh"
#include <cuda_fp8.h>

namespace i2m { void dfly2_test_w4_projection(const __nv_bfloat16*,const __nv_bfloat16*,float*,int,int,cudaStream_t); }
namespace i2m { void dfly2_test_fp8_linear(const __nv_bfloat16*,const __nv_bfloat16*,__nv_bfloat16*,int,int,int,cudaStream_t); }
namespace i2m { void dfly2_test_stage_b_mma(const __nv_bfloat16*,const __nv_bfloat16*,DFly2TargetKvView,const int32_t*,const int32_t*,int,int,int,float*,float2*,float*,float2*,cudaStream_t); }
namespace i2m { void dfly2_test_shortlist_fp8(const __nv_bfloat16*,const __nv_bfloat16*,const int32_t*,int,int,int,int,float*,float*,cudaStream_t); }
static void fp8_shortlist_lm_head_test() {
 constexpr int H=2304,N=64,K=64,B=2;uint32_t state=12345;
 auto rnd=[&](){state=state*1664525u+1013904223u;return float(int(state>>8)%20001-10000)/10000.f;};
 std::vector<__nv_bfloat16> weights(size_t(N)*H),x(size_t(B)*4*H);
 for(auto& v:weights)v=__float2bfloat16(rnd());for(auto& v:x)v=__float2bfloat16(rnd());
 std::vector<int32_t> ids(B*K);for(int i=0;i<B*K;++i)ids[i]=i%K;ids[7]=-1;
 __nv_bfloat16 *dw,*dx;int32_t* di;float *dr,*df;
 CUDA_CHECK(cudaMalloc(&dw,weights.size()*sizeof(*dw)));CUDA_CHECK(cudaMalloc(&dx,x.size()*sizeof(*dx)));CUDA_CHECK(cudaMalloc(&di,ids.size()*sizeof(*di)));CUDA_CHECK(cudaMalloc(&dr,B*4*K*sizeof(float)));CUDA_CHECK(cudaMalloc(&df,B*4*K*sizeof(float)));
 CUDA_CHECK(cudaMemcpy(dw,weights.data(),weights.size()*sizeof(*dw),cudaMemcpyHostToDevice));CUDA_CHECK(cudaMemcpy(dx,x.data(),x.size()*sizeof(*dx),cudaMemcpyHostToDevice));CUDA_CHECK(cudaMemcpy(di,ids.data(),ids.size()*sizeof(*di),cudaMemcpyHostToDevice));
 for(int w=1;w<=4;++w){
  i2m::dfly2_test_shortlist_fp8(dx,dw,di,B,w,K,N,dr,df,0);
  std::vector<float> a(B*w*K),b(B*w*K);CUDA_CHECK(cudaMemcpy(a.data(),dr,a.size()*sizeof(float),cudaMemcpyDeviceToHost));CUDA_CHECK(cudaMemcpy(b.data(),df,b.size()*sizeof(float),cudaMemcpyDeviceToHost));
  double dot=0,aa=0,bb=0;float err=0;
  for(int row=0;row<B*w;++row)for(int k=0;k<K;++k){int i=row*K+k;if(ids[(row/w)*K+k]<0){if(a[i]!=-INFINITY || b[i]!=-INFINITY)throw std::runtime_error("FP8 shortlist invalid id");continue;}dot+=double(a[i])*b[i];aa+=double(a[i])*a[i];bb+=double(b[i])*b[i];err=std::max(err,std::abs(a[i]-b[i]));}
  double cosine=dot/std::sqrt(aa*bb);std::printf("FP8 shortlist width=%d cosine=%.8f maxerr=%g\n",w,cosine,err);if(!(cosine>0.999 && err<3.f))throw std::runtime_error("FP8 shortlist parity failed");
 }
 CUDA_CHECK(cudaFree(dw));CUDA_CHECK(cudaFree(dx));CUDA_CHECK(cudaFree(di));CUDA_CHECK(cudaFree(dr));CUDA_CHECK(cudaFree(df));
}
static void stage_b_mma_test() {
    for(auto c : {std::tuple{0,2,64},std::tuple{0,2,1500},std::tuple{1,1,64},std::tuple{1,2,1025},std::tuple{1,2,4113},std::tuple{1,1,65536}}) {
        auto [layer,batch,len]=c; constexpr int splits=8, stride=32, heads=3, ring=1056;
        int items=batch*8*heads, pages=(len+31)/32;
        std::vector<__nv_bfloat16> q(size_t(items)*128),rel(size_t(items)*1024);
        uint32_t state=123; auto rnd=[&](){state=state*1664525u+1013904223u;return float(int(state>>16)%2001-1000)/1000.f;};
        for(auto& x:q) x=__float2bfloat16(rnd()); for(auto& x:rel) x=__float2bfloat16(rnd()*0.1f);
        size_t bytes=layer?size_t(batch)*pages*2*32*128:size_t(batch)*ring*128;
        std::vector<uint8_t> k(bytes),v(layer?0:bytes); for(auto& x:k)x=__nv_fp8_e4m3(rnd()).__x; for(auto& x:v)x=__nv_fp8_e4m3(rnd()).__x;
        std::vector<int32_t> table(size_t(batch)*pages),slots(batch),lens(batch,len);
        for(int b=0;b<batch;++b) {slots[b]=b;for(int j=0;j<pages;++j)table[size_t(b)*pages+j]=b*pages+j;}
        __nv_bfloat16 *dq,*dr;uint8_t *dk,*dv=nullptr;int32_t *dt,*ds,*dl;float *rp,*op;float2 *rm,*om;
        CUDA_CHECK(cudaMalloc(&dq,q.size()*sizeof(*dq)));CUDA_CHECK(cudaMalloc(&dr,rel.size()*sizeof(*dr)));CUDA_CHECK(cudaMalloc(&dk,k.size())); if(!layer) CUDA_CHECK(cudaMalloc(&dv,v.size()));
        CUDA_CHECK(cudaMalloc(&dt,table.size()*sizeof(*dt)));CUDA_CHECK(cudaMalloc(&ds,slots.size()*sizeof(*ds)));CUDA_CHECK(cudaMalloc(&dl,lens.size()*sizeof(*dl)));
        size_t count=size_t(items)*stride;CUDA_CHECK(cudaMalloc(&rp,count*128*sizeof(float)));CUDA_CHECK(cudaMalloc(&op,count*128*sizeof(float)));CUDA_CHECK(cudaMalloc(&rm,count*sizeof(float2)));CUDA_CHECK(cudaMalloc(&om,count*sizeof(float2)));
        CUDA_CHECK(cudaMemcpy(dq,q.data(),q.size()*sizeof(*dq),cudaMemcpyHostToDevice));CUDA_CHECK(cudaMemcpy(dr,rel.data(),rel.size()*sizeof(*dr),cudaMemcpyHostToDevice));CUDA_CHECK(cudaMemcpy(dk,k.data(),k.size(),cudaMemcpyHostToDevice));if(!layer)CUDA_CHECK(cudaMemcpy(dv,v.data(),v.size(),cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dt,table.data(),table.size()*sizeof(*dt),cudaMemcpyHostToDevice));CUDA_CHECK(cudaMemcpy(ds,slots.data(),slots.size()*sizeof(*ds),cudaMemcpyHostToDevice));CUDA_CHECK(cudaMemcpy(dl,lens.data(),lens.size()*sizeof(*dl),cudaMemcpyHostToDevice));
        i2m::DFly2TargetKvView view;view.l20_local_k=dk;view.l20_local_v=dv;view.local_kv_stride=ring;view.global_kv_pool=dk;view.global_kv_planes=2;view.l23_global_layer_idx=0;view.block_table=dt;view.max_blocks_per_seq=pages;
        i2m::dfly2_test_stage_b_mma(dq,dr,view,ds,dl,batch,layer,splits,rp,rm,op,om,0);
        std::vector<float> a(count*128),z(count*128);std::vector<float2> am(count),zm(count);
        CUDA_CHECK(cudaMemcpy(a.data(),rp,a.size()*sizeof(float),cudaMemcpyDeviceToHost));CUDA_CHECK(cudaMemcpy(z.data(),op,z.size()*sizeof(float),cudaMemcpyDeviceToHost));CUDA_CHECK(cudaMemcpy(am.data(),rm,count*sizeof(float2),cudaMemcpyDeviceToHost));CUDA_CHECK(cudaMemcpy(zm.data(),om,count*sizeof(float2),cudaMemcpyDeviceToHost));
        double dot=0,aa=0,zz=0;float err=0;
        for(int item=0;item<items;++item) {float ma=-INFINITY,mz=-INFINITY;for(int s=0;s<splits;++s){auto x=am[size_t(item)*stride+s],y=zm[size_t(item)*stride+s];if(!std::isfinite(x.y)||!std::isfinite(y.y)||x.y<0||y.y<0||(x.y==0 && x.x!=-INFINITY)||(y.y==0 && y.x!=-INFINITY))throw std::runtime_error("invalid attention ml");if(x.y>0){if(!std::isfinite(x.x)||!std::isfinite(x.y))throw std::runtime_error("reference ml nonfinite");ma=std::max(ma,x.x);}if(y.y>0){if(!std::isfinite(y.x)||!std::isfinite(y.y))throw std::runtime_error("mma ml nonfinite");mz=std::max(mz,y.x);}}
          float za=0,zb=0;for(int s=0;s<splits;++s){auto x=am[size_t(item)*stride+s],y=zm[size_t(item)*stride+s];if(!std::isfinite(x.y)||!std::isfinite(y.y)||x.y<0||y.y<0||(x.y==0 && x.x!=-INFINITY)||(y.y==0 && y.x!=-INFINITY))throw std::runtime_error("invalid attention ml");if(x.y>0)za+=x.y*std::exp(x.x-ma);if(y.y>0)zb+=y.y*std::exp(y.x-mz);}if(!(za>0&&zb>0))throw std::runtime_error("empty attention");
          for(int d=0;d<128;++d){float x=0,y=0;for(int s=0;s<splits;++s){size_t pi=size_t(item)*stride+s;if(am[pi].y>0)x+=a[pi*128+d]*std::exp(am[pi].x-ma);if(zm[pi].y>0)y+=z[pi*128+d]*std::exp(zm[pi].x-mz);}x/=za;y/=zb;dot+=double(x)*y;aa+=double(x)*x;zz+=double(y)*y;err=std::max(err,std::abs(x-y));}}
        double cosine=dot/std::sqrt(aa*zz);if(!(cosine>0.9999 && err<0.02f))throw std::runtime_error("stage B MMA parity failed");
        std::printf("stage B MMA layer=%d batch=%d len=%d cosine=%.8f maxerr=%g\n",layer,batch,len,cosine,err);
        cudaFree(dq);cudaFree(dr);cudaFree(dk);cudaFree(dv);cudaFree(dt);cudaFree(ds);cudaFree(dl);cudaFree(rp);cudaFree(op);cudaFree(rm);cudaFree(om);
    }
}
static void fp8_linear_test() {
    int device,major,minor;CUDA_CHECK(cudaGetDevice(&device));CUDA_CHECK(cudaDeviceGetAttribute(&major,cudaDevAttrComputeCapabilityMajor,device));CUDA_CHECK(cudaDeviceGetAttribute(&minor,cudaDevAttrComputeCapabilityMinor,device));
    for(auto shape : {std::pair{2304,2304},std::pair{8600,2304},std::pair{2304,2688}}) {
        int N=shape.first,K=shape.second; constexpr int maxM=48;
        std::vector<__nv_bfloat16> w(size_t(N)*K),a(size_t(maxM)*K);uint32_t state=12345;
        auto random_value=[&](){state=state*1664525u+1013904223u;return float(int(state>>8)%20001-10000)/10000.f;};
        for(auto& x:w)x=__float2bfloat16(random_value());for(auto& x:a)x=__float2bfloat16(random_value());
        __nv_bfloat16 *dw,*da,*dc;CUDA_CHECK(cudaMalloc(&dw,w.size()*sizeof(*dw)));CUDA_CHECK(cudaMalloc(&da,a.size()*sizeof(*da)));CUDA_CHECK(cudaMalloc(&dc,size_t(maxM)*N*sizeof(*dc)));
        CUDA_CHECK(cudaMemcpy(dw,w.data(),w.size()*sizeof(*dw),cudaMemcpyHostToDevice));CUDA_CHECK(cudaMemcpy(da,a.data(),a.size()*sizeof(*da),cudaMemcpyHostToDevice));
        for(int M:{1,2,4,8,9,16,24,48}) {
            if(M>8 && major*10+minor<89)continue;
            i2m::dfly2_test_fp8_linear(dw,da,dc,M,N,K,0);std::vector<__nv_bfloat16> got(size_t(M)*N);CUDA_CHECK(cudaMemcpy(got.data(),dc,got.size()*sizeof(*dc),cudaMemcpyDeviceToHost));
            double dot=0,aa=0,bb=0;
            for(int m=0;m<M;++m)for(int n=0;n<N;++n){float ref=0;for(int k=0;k<K;++k)ref+=__bfloat162float(a[size_t(m)*K+k])*__bfloat162float(w[size_t(n)*K+k]);float v=__bfloat162float(got[size_t(m)*N+n]);dot+=double(ref)*v;aa+=double(ref)*ref;bb+=double(v)*v;}
            double cosine=dot/std::sqrt(aa*bb);std::printf("FP8 M=%d N=%d K=%d cosine=%.8f\n",M,N,K,cosine);if(!(cosine>0.998))throw std::runtime_error("FP8 linear cosine below tolerance");
        }
        CUDA_CHECK(cudaFree(dw));CUDA_CHECK(cudaFree(da));CUDA_CHECK(cudaFree(dc));
    }
}
static void w4_projection_test() {
    constexpr int H=2304, V=31, B=9;
    std::vector<__nv_bfloat16> w(size_t(V)*H),x(size_t(B)*H);
    uint32_t state=12345;
    auto random_value=[&]() { state=state*1664525u+1013904223u; return (float(int(state>>8)%20001)-10000.f)/10000.f; };
    for(auto& v:w) v=__float2bfloat16(random_value());
    for(int i=0;i<H;++i) w[i]=__float2bfloat16(0.f);
    for(auto& v:x) v=__float2bfloat16(random_value());
    __nv_bfloat16 *dw,*dx; float* out;
    CUDA_CHECK(cudaMalloc(&dw,w.size()*sizeof(*dw))); CUDA_CHECK(cudaMalloc(&dx,x.size()*sizeof(*dx)));
    CUDA_CHECK(cudaMalloc(&out,size_t(B)*V*sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dw,w.data(),w.size()*sizeof(*dw),cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dx,x.data(),x.size()*sizeof(*dx),cudaMemcpyHostToDevice));
    for(int batch:{1,2,3,4,5,8,9}) {
        i2m::dfly2_test_w4_projection(dw,dx,out,V,batch,0);
        std::vector<float> got(size_t(batch)*V);
        CUDA_CHECK(cudaMemcpy(got.data(),out,got.size()*sizeof(float),cudaMemcpyDeviceToHost));
        double dot=0,aa=0,bb=0;
        for(int b=0;b<batch;++b) for(int n=0;n<V;++n) {
            float ref=0; for(int i=0;i<H;++i) ref+=__bfloat162float(x[size_t(b)*H+i])*__bfloat162float(w[size_t(n)*H+i]);
            float val=got[b*V+n]; if(!std::isfinite(val) || (n==0 && val!=0)) throw std::runtime_error("W4 zero row or nonfinite output");
            dot+=double(ref)*val; aa+=double(ref)*ref; bb+=double(val)*val;
        }
        double cosine=dot/std::sqrt(aa*bb);
        std::printf("W4 synthetic batch=%d cosine=%.8f\n",batch,cosine);
        if(!(cosine>0.995)) throw std::runtime_error("W4 synthetic cosine below tolerance");
    }
    CUDA_CHECK(cudaFree(dw)); CUDA_CHECK(cudaFree(dx)); CUDA_CHECK(cudaFree(out));
}

static void stochastic_test(float temperature, float top_p) {
    constexpr int B = 10000, G = 1, V = 4;
    const float values[V] = {-2.3f, -1.6f, -1.2f, -0.9f};
    std::vector<float> h_logits(B * 2 * V), h_q(B * 64, 0), h_temp(B, temperature), h_p(B, top_p);
    std::vector<int32_t> h_ids(B), h_topids(B * 64, -1), h_len(B), h_out(B * 2);
    std::vector<uint64_t> h_seed(B, 12345), h_step(B);
    for (int b = 0; b < B; ++b) {
        for (int j = 0; j < 2; ++j) for (int v = 0; v < V; ++v) h_logits[(b*2+j)*V+v] = values[v];
        h_ids[b] = i2m::rng_u01(91, b, 100) < 0.5 ? 0 : 1;
        h_topids[b*64] = 0; h_topids[b*64+1] = 1;
        h_q[b*64] = h_q[b*64+1] = 0.5f; h_step[b] = b;
        if (b == 0) h_temp[b] = 0; // mixed greedy and stochastic rows
    }
    float *logits, *q, *temp, *p; int32_t *ids, *topids, *len, *out; uint64_t *seed, *step;
    CUDA_CHECK(cudaMalloc(&logits, h_logits.size()*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&q, h_q.size()*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&temp, h_temp.size()*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&p, h_p.size()*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&ids, h_ids.size()*sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&topids, h_topids.size()*sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&len, h_len.size()*sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&out, h_out.size()*sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&seed, h_seed.size()*sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&step, h_step.size()*sizeof(uint64_t)));
    CUDA_CHECK(cudaMemcpy(logits,h_logits.data(),h_logits.size()*sizeof(float),cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(q,h_q.data(),h_q.size()*sizeof(float),cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(temp,h_temp.data(),h_temp.size()*sizeof(float),cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(p,h_p.data(),h_p.size()*sizeof(float),cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ids,h_ids.data(),h_ids.size()*sizeof(int32_t),cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(topids,h_topids.data(),h_topids.size()*sizeof(int32_t),cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(seed,h_seed.data(),h_seed.size()*sizeof(uint64_t),cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(step,h_step.data(),h_step.size()*sizeof(uint64_t),cudaMemcpyHostToDevice));
    i2m::dfly2_verify_linear_block(B,G,V,V,logits,nullptr,false,ids,topids,q,temp,p,seed,step,len,out,nullptr);
    CUDA_CHECK(cudaMemcpy(h_len.data(),len,h_len.size()*sizeof(int32_t),cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_out.data(),out,h_out.size()*sizeof(int32_t),cudaMemcpyDeviceToHost));
    assert(h_len[0] == 1 && h_out[0] == 3);
    int counts[V] = {};
    for (int b=1;b<B;++b) { assert(h_out[b*2]>=0 && h_out[b*2]<V); ++counts[h_out[b*2]]; }
    double weights[V], total=0, kept=0;
    for (int v=0;v<V;++v) { weights[v]=std::exp(double(values[v])/temperature); total+=weights[v]; }
    int first=V-1;
    for (;first>=0;--first) { kept+=weights[first]; if (kept >= top_p*total) break; }
    for (int v=0;v<V;++v) {
        double prob = v>=first ? weights[v]/kept : 0;
        double sigma = std::sqrt((B-1)*prob*(1-prob));
        if (std::abs(counts[v]-(B-1)*prob) > 4.5*sigma+1) {
            std::fprintf(stderr,"stochastic T=%g top_p=%g v=%d count=%d expected=%.3f z=%.3f\n",temperature,top_p,v,counts[v],(B-1)*prob,sigma ? (counts[v]-(B-1)*prob)/sigma : 0.0);
            std::abort();
        }
    }
    CUDA_CHECK(cudaFree(logits)); CUDA_CHECK(cudaFree(q)); CUDA_CHECK(cudaFree(temp)); CUDA_CHECK(cudaFree(p));
    CUDA_CHECK(cudaFree(ids)); CUDA_CHECK(cudaFree(topids)); CUDA_CHECK(cudaFree(len)); CUDA_CHECK(cudaFree(out));
    CUDA_CHECK(cudaFree(seed)); CUDA_CHECK(cudaFree(step));
}

static void residual_statistical_test(float temperature,float top_p,int qk) {
    constexpr int N=40000,V=8;
    std::vector<__nv_bfloat16> logits(V); float z[V]; double w[V],total=0,kept=0,p[V];
    for(int v=0;v<V;++v){logits[v]=__float2bfloat16(float(v-4)*0.3f);z[v]=__bfloat162float(logits[v])/temperature;w[v]=std::exp(double(z[v]));total+=w[v];}
    int first=V-1;for(;first>=0;--first){kept+=w[first];if(kept>=top_p*total || first==0)break;}
    for(int v=0;v<V;++v)p[v]=v>=first?w[v]/kept:0;
    std::vector<i2m::SamplingRow> rows(N);std::vector<int32_t> qids(size_t(N)*qk,-1);std::vector<float> qp(size_t(N)*qk,0);
    for(int i=0;i<N;++i){rows[i]={};rows[i].row=0;rows[i].temp=temperature;rows[i].lse=float(std::log(total));rows[i].tau=z[first];rows[i].cut=first;rows[i].mass=float(kept/total);rows[i].seed=91;rows[i].pos=i;qids[size_t(i)*qk]=0;qids[size_t(i)*qk+1]=7;qp[size_t(i)*qk]=0.5f;qp[size_t(i)*qk+1]=0.5f;}
    __nv_bfloat16 *dl; i2m::SamplingRow* dr; int32_t *dq,*di0,*di1;float *dp,*dv0,*dv1;
    CUDA_CHECK(cudaMalloc(&dl,V*sizeof(*dl)));CUDA_CHECK(cudaMalloc(&dr,N*sizeof(*dr)));CUDA_CHECK(cudaMalloc(&dq,qids.size()*sizeof(*dq)));CUDA_CHECK(cudaMalloc(&dp,qp.size()*sizeof(*dp)));
    CUDA_CHECK(cudaMalloc(&di0,N*sizeof(*di0)));CUDA_CHECK(cudaMalloc(&di1,N*sizeof(*di1)));CUDA_CHECK(cudaMalloc(&dv0,N*sizeof(*dv0)));CUDA_CHECK(cudaMalloc(&dv1,N*sizeof(*dv1)));
    CUDA_CHECK(cudaMemcpy(dl,logits.data(),V*sizeof(*dl),cudaMemcpyHostToDevice));CUDA_CHECK(cudaMemcpy(dr,rows.data(),N*sizeof(*dr),cudaMemcpyHostToDevice));CUDA_CHECK(cudaMemcpy(dq,qids.data(),qids.size()*sizeof(*dq),cudaMemcpyHostToDevice));CUDA_CHECK(cudaMemcpy(dp,qp.data(),qp.size()*sizeof(*dp),cudaMemcpyHostToDevice));
    std::vector<int32_t> a(N),b(N),whole(N);std::vector<float> va(N),vb(N);
    i2m::launch_sampling_residual_gumbel(dl,dr,dq,dp,qk,dv0,di0,N,V,0,V,0,nullptr,nullptr,nullptr);
    CUDA_CHECK(cudaMemcpy(whole.data(),di0,N*sizeof(*di0),cudaMemcpyDeviceToHost));
    for(int split=0;split<2;++split){
        i2m::launch_sampling_residual_gumbel(dl+split*4,dr,dq,dp,qk,split?dv1:dv0,split?di1:di0,N,4,split*4,V,0,nullptr,nullptr,nullptr);
    }
    CUDA_CHECK(cudaMemcpy(a.data(),di0,N*sizeof(*di0),cudaMemcpyDeviceToHost));CUDA_CHECK(cudaMemcpy(b.data(),di1,N*sizeof(*di1),cudaMemcpyDeviceToHost));CUDA_CHECK(cudaMemcpy(va.data(),dv0,N*sizeof(*dv0),cudaMemcpyDeviceToHost));CUDA_CHECK(cudaMemcpy(vb.data(),dv1,N*sizeof(*dv1),cudaMemcpyDeviceToHost));
    int counts[V]={};for(int i=0;i<N;++i){assert(whole[i]==(va[i]>=vb[i]?a[i]:b[i]));int draft=i2m::rng_u01(456,i,0)<0.5?0:7;bool accept=i2m::rng_u01(456,i,1)<std::min(1.0,p[draft]/0.5);int result=accept?draft:(va[i]>=vb[i]?a[i]:b[i]);assert(result>=0 && result<V);++counts[result];}
    for(int v=0;v<V;++v){double sigma=std::sqrt(N*p[v]*(1-p[v]));if(std::abs(counts[v]-N*p[v])>5*sigma+2){std::fprintf(stderr,"residual T=%g top_p=%g qk=%d token=%d count=%d expected=%g\n",temperature,top_p,qk,v,counts[v],N*p[v]);std::abort();}}
    CUDA_CHECK(cudaFree(dl));CUDA_CHECK(cudaFree(dr));CUDA_CHECK(cudaFree(dq));CUDA_CHECK(cudaFree(dp));CUDA_CHECK(cudaFree(di0));CUDA_CHECK(cudaFree(di1));CUDA_CHECK(cudaFree(dv0));CUDA_CHECK(cudaFree(dv1));
}

static void golden_test(const std::string&, const std::string&, const std::string&);
int main(int argc, char** argv) {
    fp8_shortlist_lm_head_test();
    stage_b_mma_test();
    fp8_linear_test();
    w4_projection_test();
    for(float t : {0.6f,1.0f}) for(float p : {0.9f,1.0f}) for(int qk : {16,64}) residual_statistical_test(t,p,qk);
    std::string golden, dfly, model;
    for (int i=1;i<argc;++i) {
        if (i+1>=argc) throw std::invalid_argument("missing option argument");
        std::string flag=argv[i++];
        if(flag=="--golden") golden=argv[i];
        else if(flag=="--dfly2-dir") dfly=argv[i];
        else if(flag=="--model-dir") model=argv[i];
        else throw std::invalid_argument("unknown option: "+flag);
    }
    if(argc>1 && (golden.empty() || dfly.empty() || model.empty())) throw std::invalid_argument("golden requires all three paths");
    constexpr int B = 2, G = 1, V = 4;
    float h_logits[B * (G + 1) * V] = {0, 5, 0, 0, 0, 0, 5, 0,
                                      5, 0, 0, 0, 0, 0, 0, 5};
    int32_t h_ids[B] = {1, 1};
    float h_temp[B] = {0, 0}, h_p[B] = {1, 1};
    uint64_t h_seed[B] = {1, 2}, h_step[B] = {0, 0};
    float *logits, *temp, *p, *q;
    int32_t *ids, *topids, *len, *out;
    uint64_t *seed, *step;
    CUDA_CHECK(cudaMalloc(&logits, sizeof(h_logits)));
    CUDA_CHECK(cudaMalloc(&temp, sizeof(h_temp))); CUDA_CHECK(cudaMalloc(&p, sizeof(h_p)));
    CUDA_CHECK(cudaMalloc(&ids, sizeof(h_ids))); CUDA_CHECK(cudaMalloc(&topids, B * G * 64 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&q, B * G * 64 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&seed, sizeof(h_seed))); CUDA_CHECK(cudaMalloc(&step, sizeof(h_step)));
    CUDA_CHECK(cudaMalloc(&len, B * sizeof(int32_t))); CUDA_CHECK(cudaMalloc(&out, B * (G + 1) * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(logits, h_logits, sizeof(h_logits), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ids, h_ids, sizeof(h_ids), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(temp, h_temp, sizeof(h_temp), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(p, h_p, sizeof(h_p), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(seed, h_seed, sizeof(h_seed), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(step, h_step, sizeof(h_step), cudaMemcpyHostToDevice));
    i2m::dfly2_verify_linear_block(B, G, V, V, logits, nullptr, false, ids, topids, q,
                                   temp, p, seed, step, len, out, nullptr);
    int32_t h_len[B], h_out[B * (G + 1)];
    CUDA_CHECK(cudaMemcpy(h_len, len, sizeof(h_len), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_out, out, sizeof(h_out), cudaMemcpyDeviceToHost));
    assert(h_len[0] == 2 && h_out[0] == 1 && h_out[1] == 2);
    assert(h_len[1] == 1 && h_out[2] == 0);
    CUDA_CHECK(cudaFree(logits)); CUDA_CHECK(cudaFree(temp)); CUDA_CHECK(cudaFree(p));
    CUDA_CHECK(cudaFree(ids)); CUDA_CHECK(cudaFree(topids)); CUDA_CHECK(cudaFree(q));
    CUDA_CHECK(cudaFree(seed)); CUDA_CHECK(cudaFree(step)); CUDA_CHECK(cudaFree(len)); CUDA_CHECK(cudaFree(out));
    stochastic_test(0.6f, 1.0f);
    stochastic_test(1.0f, 1.0f);
    stochastic_test(0.6f, 0.9f);
    stochastic_test(1.0f, 0.9f);
    std::puts("DFly2 verifier tests passed");
    if(!golden.empty()) golden_test(golden,dfly,model);
}

template<typename T> struct DeviceArray {
    T* p=nullptr;
    explicit DeviceArray(size_t n) { CUDA_CHECK(cudaMalloc(&p,n*sizeof(T))); }
    ~DeviceArray() { if(p) cudaFree(p); }
    DeviceArray(const DeviceArray&)=delete;
    DeviceArray& operator=(const DeviceArray&)=delete;
    void upload(const T* src,size_t n) { CUDA_CHECK(cudaMemcpy(p,src,n*sizeof(T),cudaMemcpyHostToDevice)); }
    void download(T* dst,size_t n) { CUDA_CHECK(cudaMemcpy(dst,p,n*sizeof(T),cudaMemcpyDeviceToHost)); }
};
template<typename T> static std::vector<T> read_vec(std::ifstream& f,size_t n) {
    std::vector<T> v(n); f.read(reinterpret_cast<char*>(v.data()),n*sizeof(T));
    if(!f) throw std::runtime_error("truncated golden fixture"); return v;
}
static uint32_t read_u32(std::ifstream& f) { return read_vec<uint32_t>(f,1)[0]; }
static bool compare_tap(const char* label,const std::vector<float>& got,const std::vector<float>& ref,double bf16_min_cos=0.994) {
    double dot=0,a=0,b=0,err=0;
    for(size_t i=0;i<got.size();++i) {
        if(!std::isfinite(got[i])) throw std::runtime_error(std::string(label)+" nonfinite");
        dot+=double(got[i])*ref[i]; a+=double(got[i])*got[i]; b+=double(ref[i])*ref[i];
        err=std::max(err,double(std::abs(got[i]-ref[i])));
    }
    double cosine=dot/std::sqrt(a*b);
    std::printf("%s cosine=%.9f max_abs_err=%.9g\n",label,cosine,err);
    int dev,major,minor;CUDA_CHECK(cudaGetDevice(&dev));CUDA_CHECK(cudaDeviceGetAttribute(&major,cudaDevAttrComputeCapabilityMajor,dev));CUDA_CHECK(cudaDeviceGetAttribute(&minor,cudaDevAttrComputeCapabilityMinor,dev));
    const char* env=std::getenv("I2M_DFLY2_FP8_WEIGHTS");bool fp8=major*10+minor>=89 && (!env || std::strcmp(env,"0")!=0);
    return cosine>(fp8?0.980:bf16_min_cos);
}
static void golden_test(const std::string& path,const std::string& directory,const std::string& model_dir) {
    constexpr int H=2304, K=1024, stride=1056, planes=16, vocab=200058;
    std::ifstream f(path,std::ios::binary);
    if(!f || read_u32(f)!=0x44464c32 || read_u32(f)!=1) throw std::runtime_error("bad golden header");
    uint32_t cases=read_u32(f);
    i2m::SafeTensorsFile model; model.open(model_dir+"/model-00001-of-00001.safetensors");
    const auto& ew=model.get("model.llm.embed.weight");
    const auto& nw=model.get("model.llm.embed_norm.weight");
    const auto& lw=model.get("model.llm.unembed.weight");
    if(ew.dtype!="BF16" || nw.dtype!="BF16" || lw.dtype!="BF16" || ew.shape!=std::vector<int64_t>{201024,H} || nw.shape!=std::vector<int64_t>{H} || lw.shape!=std::vector<int64_t>{201024,H}) throw std::runtime_error("bad target tensor shapes");
    DeviceArray<__nv_bfloat16> embed(ew.nbytes/2), norm(nw.nbytes/2), head(lw.nbytes/2);
    embed.upload(reinterpret_cast<const __nv_bfloat16*>(ew.ptr),ew.nbytes/2);
    norm.upload(reinterpret_cast<const __nv_bfloat16*>(nw.ptr),nw.nbytes/2);
    head.upload(reinterpret_cast<const __nv_bfloat16*>(lw.ptr),lw.nbytes/2);
    cudaStream_t stream; CUDA_CHECK(cudaStreamCreate(&stream));
    i2m::CublasCtx c; c.init(0,stream); c.enable_autotune=false;
    i2m::DFly2DraftEngine engine; engine.init(directory,0,1,0,2,stream);
    bool tested_tree1=false, tested_tree2=false;
    for(uint32_t ci=0;ci<cases;++ci) {
        int B=read_u32(f), len=read_u32(f);
        if(read_u32(f)!=H || read_u32(f)!=8 || read_u32(f)!=128 || read_u32(f)!=8 || B<1 || B>2 || len<0) throw std::runtime_error("bad golden dimensions");
        auto anchors=read_vec<int32_t>(f,B); auto prev=read_vec<__nv_bfloat16>(f,size_t(B)*H);
        int nblk=(len+31)/32, physical=B*nblk, maxslots=B+1;
        std::vector<int32_t> slots(B),lens(B,len),table(size_t(maxslots)*nblk,-1);
        for(int b=0;b<B;++b) { slots[b]=B-b; for(int j=0;j<nblk;++j) table[slots[b]*nblk+j]=physical-1-(b*nblk+j); }
        size_t ring_count=size_t(maxslots)*stride*K;
        std::vector<uint8_t> rings[4]; for(auto& r:rings) r.resize(ring_count);
        std::vector<uint8_t> pool(size_t(physical)*planes*32*K);
        for(int layer=0;layer<3;++layer) for(int iv=0;iv<2;++iv) {
            auto kv=read_vec<__nv_bfloat16>(f,size_t(B)*len*K);
            for(int b=0;b<B;++b) for(int j=0;j<len;++j) {
                const auto* src=kv.data()+(size_t(b)*len+j)*K;
                if(layer==1) {
                    int blk=table[slots[b]*nblk+j/32];
                    auto* dst=pool.data()+((size_t(blk)*planes+14+iv)*32+j%32)*K;
                    for(int d=0;d<K;++d) dst[d]=__nv_cvt_float_to_fp8(__bfloat162float(src[d])*(iv ? i2m::kTargetKvVScale : i2m::kTargetKvKScale), __NV_SATFINITE, __NV_E4M3);
                } else if(j>=len-stride) {
                    auto* dst=rings[(layer==0?0:2)+iv].data()+(size_t(slots[b])*stride+j%stride)*K;
                    for(int d=0;d<K;++d) dst[d]=__nv_cvt_float_to_fp8(__bfloat162float(src[d])*(iv ? i2m::kTargetKvVScale : i2m::kTargetKvKScale), __NV_SATFINITE, __NV_E4M3);
                }
            }
        }
        auto refa=read_vec<float>(f,size_t(B)*8*H), refb=read_vec<float>(f,size_t(B)*8*H), refc=read_vec<float>(f,size_t(B)*7*H);
        auto refids=read_vec<int32_t>(f,size_t(B)*7); auto reflog=read_vec<float>(f,size_t(B)*7);
        DeviceArray<__nv_bfloat16> dprev(prev.size());
        DeviceArray<uint8_t> r0(ring_count),r1(ring_count),r2(ring_count),r3(ring_count), dp(pool.size());
        DeviceArray<int32_t> danchors(B),dslots(B),dlens(B),dtable(table.size()),dids(size_t(B)*7),dtop(size_t(B)*7*64);
        DeviceArray<float> temps(B),dprobs(size_t(B)*7*64),ta(refa.size()),tb(refb.size()),tc(refc.size()),tl(reflog.size());
        DeviceArray<uint64_t> seeds(B),steps(B);
        dprev.upload(prev.data(),prev.size()); danchors.upload(anchors.data(),B); dslots.upload(slots.data(),B); dlens.upload(lens.data(),B); dtable.upload(table.data(),table.size());
        r0.upload(rings[0].data(),ring_count); r1.upload(rings[1].data(),ring_count); r2.upload(rings[2].data(),ring_count); r3.upload(rings[3].data(),ring_count); dp.upload(pool.data(),pool.size());
        CUDA_CHECK(cudaMemset(temps.p,0,B*sizeof(float))); CUDA_CHECK(cudaMemset(seeds.p,0,B*sizeof(uint64_t))); CUDA_CHECK(cudaMemset(steps.p,0,B*sizeof(uint64_t)));
        i2m::DFly2TargetKvView v; v.l20_local_k=r0.p; v.l20_local_v=r1.p; v.l22_local_k=r2.p; v.l22_local_v=r3.p;
        v.global_kv_planes=planes; v.global_kv_pool=dp.p; v.block_table=dtable.p; v.max_blocks_per_seq=nblk; v.l23_global_layer_idx=7;
        v.embed_w=embed.p; v.embed_norm_w=norm.p; v.lm_head_w=head.p; v.local_vocab=201024; v.unpadded_vocab=vocab;
        i2m::DFly2DebugTaps taps{ta.p,tb.p,tc.p,tl.p};
        engine.draft_block(B,7,danchors.p,dprev.p,dslots.p,dlens.p,v,temps.p,seeds.p,steps.p,dids.p,dtop.p,dprobs.p,c,stream,&taps);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<float> gota(refa.size()),gotb(refb.size()),gotc(refc.size()),gotlog(reflog.size()); std::vector<int32_t> gotids(refids.size());
        ta.download(gota.data(),gota.size()); tb.download(gotb.data(),gotb.size()); tc.download(gotc.data(),gotc.size()); tl.download(gotlog.data(),gotlog.size()); dids.download(gotids.data(),gotids.size());
        std::printf("golden case %u B=%d ctx=%d\n",ci,B,len);
        bool aok=compare_tap("stage A",gota,refa,0.999), bok=compare_tap("stage B",gotb,refb,0.994);
        bool cok=true;
        for(int b=0;b<B;++b) {
            bool diverged=false;
            for(int s=0;s<7;++s) {
                std::vector<float> gs(gotc.begin()+(b*7+s)*H,gotc.begin()+(b*7+s+1)*H);
                std::vector<float> rs(refc.begin()+(b*7+s)*H,refc.begin()+(b*7+s+1)*H);
                char lbl[48]; std::snprintf(lbl,sizeof(lbl),"  stage C b=%d s=%d%s",b,s+1,diverged?" (after tie flip)":"");
                bool ok=compare_tap(lbl,gs,rs);
                if(!diverged && !ok) cok=false;
                if(gotids[b*7+s]!=refids[b*7+s]) diverged=true;
            }
        }
        double err=0; int matches=0;
        for(size_t i=0;i<gotids.size();++i) { matches+=gotids[i]==refids[i]; err=std::max(err,double(std::abs(gotlog[i]-reflog[i]))); if(gotids[i]!=refids[i]) std::printf(" id[%zu] got=%d expected=%d got_logit=%.5f ref_logit=%.5f\n",i,gotids[i],refids[i],gotlog[i],reflog[i]); }
        std::printf("draft ids %d/%zu, top1 logit max_abs_err=%.9g\n",matches,gotids.size(),err);
        if(!aok || !bok || !cok) throw std::runtime_error("golden draft mismatch");
        if(ci+1==cases) {
            // Compare the same first-slot hidden state before autoregressive IDs can diverge.
            engine.draft_block(B,1,danchors.p,dprev.p,dslots.p,dlens.p,v,temps.p,seeds.p,steps.p,dids.p,dtop.p,dprobs.p,c,stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<float> baseline(size_t(B)*v.local_vocab), quantized(baseline.size());
            CUDA_CHECK(cudaMemcpy(baseline.data(),engine.c_logits_ptr(),baseline.size()*sizeof(float),cudaMemcpyDeviceToHost));
            std::vector<int32_t> baseline_ids(B), w4_ids(B);
            dids.download(baseline_ids.data(),B);
            engine.init_w4_lm_head(head.p,v.local_vocab,stream);
            engine.draft_block(B,1,danchors.p,dprev.p,dslots.p,dlens.p,v,temps.p,seeds.p,steps.p,dids.p,dtop.p,dprobs.p,c,stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaMemcpy(quantized.data(),engine.c_logits_ptr(),quantized.size()*sizeof(float),cudaMemcpyDeviceToHost));
            dids.download(w4_ids.data(),B);
            double dot=0,aa=0,bb=0;
            for(size_t i=0;i<baseline.size();++i) { dot+=double(baseline[i])*quantized[i]; aa+=double(baseline[i])*baseline[i]; bb+=double(quantized[i])*quantized[i]; }
            double cosine=dot/std::sqrt(aa*bb);
            int same=0; for(int i=0;i<B;++i) same+=baseline_ids[i]==w4_ids[i];
            std::printf("W4 logits cosine=%.9f draft IDs %d/%d\n",cosine,same,B);
            if(!(cosine>0.995)) throw std::runtime_error("W4 logit cosine below tolerance");
        }
        if(ci+1!=cases) engine.init_w4_lm_head(head.p,v.local_vocab,stream);
        const int tree_k=B==1?16:8;
        DeviceArray<int32_t> tree_tokens(size_t(B)*tree_k), tree_parent(size_t(B)*tree_k), tree_depth(size_t(B)*tree_k);
        engine.draft_tree(B,tree_k,danchors.p,dprev.p,dslots.p,dlens.p,v,tree_tokens.p,tree_parent.p,tree_depth.p,c,stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        cudaGraph_t graph=nullptr; cudaGraphExec_t exec=nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
        engine.draft_tree(B,tree_k,danchors.p,dprev.p,dslots.p,dlens.p,v,tree_tokens.p,tree_parent.p,tree_depth.p,c,stream);
        CUDA_CHECK(cudaStreamEndCapture(stream,&graph));
        CUDA_CHECK(cudaGraphInstantiate(&exec,graph,0));
        CUDA_CHECK(cudaGraphLaunch(exec,stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaGraphExecDestroy(exec)); CUDA_CHECK(cudaGraphDestroy(graph));
        std::vector<int32_t> toks(size_t(B)*tree_k), parents(toks.size()), depths(toks.size());
        tree_tokens.download(toks.data(),toks.size()); tree_parent.download(parents.data(),parents.size()); tree_depth.download(depths.data(),depths.size());
        int hist[8]={};
        for(int b=0;b<B;++b) {
            int off=b*tree_k;
            if(parents[off]!=-1 || depths[off]!=0 || toks[off]!=anchors[b]) throw std::runtime_error("invalid tree root");
            ++hist[0];
            for(int q=1;q<tree_k;++q) {
                int p=parents[off+q],d=depths[off+q],id=toks[off+q];
                if(p<0 || p>=q || d<1 || d>7 || d!=depths[off+p]+1 || id<0 || id>=vocab) throw std::runtime_error("invalid tree node");
                for(int j=1;j<q;++j) if(parents[off+j]==p && toks[off+j]==id) throw std::runtime_error("duplicate tree siblings");
                ++hist[d];
            }
        }
        std::printf("tree shortlist/graph replay invariants passed; B=%d K=%d depth histogram:",B,tree_k);for(int n:hist)std::printf(" %d",n);std::puts("");
        if(B==1)tested_tree1=true;else tested_tree2=true;
        if(ci+1!=cases) engine.init(directory,0,1,0,2,stream);
    }
    if(!tested_tree1 || !tested_tree2) throw std::runtime_error("golden fixture missing B=1 or B=2 tree case");
    CUDA_CHECK(cudaStreamSynchronize(stream)); c.destroy(0); CUDA_CHECK(cudaStreamDestroy(stream));
}

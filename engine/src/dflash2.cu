#include "dflash2.hpp"
#include "sampling_math.hpp"
#include <cmath>
#include <cstddef>

namespace i2m {
namespace {
using BF = __nv_bfloat16;
constexpr int K = kDFlash2TopK;
__device__ bool before(float a, int ai, float b, int bi) {
    return ai >= 0 && (bi < 0 || a > b || (a == b && ai < bi));
}
__global__ void top_kernel(const float* logits, int stride, int offset, int width,
                           int32_t* ids, float* vals) {
    __shared__ float sv[256][K];
    __shared__ int si[256][K];
    int t=threadIdx.x; float v[K]; int id[K];
    for(int k=0;k<K;k++){v[k]=-INFINITY;id[k]=-1;}
    for(int j=t;j<width;j+=256) {
        int global=offset+j; if(global<0 || global>=kDFlash2ValidVocab) continue;
        float x=logits[size_t(blockIdx.x)*stride+j];
        if(isnan(x) || !before(x,global,v[K-1],id[K-1])) continue;
        int k=K-1; while(k && before(x,global,v[k-1],id[k-1])) {v[k]=v[k-1];id[k]=id[k-1];--k;}
        v[k]=x;id[k]=global;
    }
    for(int k=0;k<K;k++){sv[t][k]=v[k];si[t][k]=id[k];} __syncthreads();
    for(int d=1;d<256;d*=2) {
        if(t%(2*d)==0) {
            int a=0,b=0;
            for(int k=0;k<K;k++) {
                bool take=b==K || (a<K && before(sv[t][a],si[t][a],sv[t+d][b],si[t+d][b]));
                v[k]=take?sv[t][a]:sv[t+d][b];id[k]=take?si[t][a++]:si[t+d][b++];
            }
            for(int k=0;k<K;k++){sv[t][k]=v[k];si[t][k]=id[k];}
        } __syncthreads();
    }
    if(t<K){ids[size_t(blockIdx.x)*K+t]=si[0][t];vals[size_t(blockIdx.x)*K+t]=sv[0][t];}
}
__global__ void merge_kernel(const int32_t* a,const float* av,const int32_t* b,const float* bv,int32_t* o,float* ov) {
    int p=blockIdx.x*K,i=0,j=0;
    for(int k=0;k<K;k++){bool take=j==K || (i<K && before(av[p+i],a[p+i],bv[p+j],b[p+j]));
        o[p+k]=take?a[p+i]:b[p+j];ov[p+k]=take?av[p+i++]:bv[p+j++];}
}
__global__ void selector_kernel(const BF* h,const BF* pred,const BF* succ,const int32_t* anchors,
    const int32_t* ids,const float* unary,const float* temp,const uint64_t* seeds,const uint64_t* steps,
    int32_t* tokens,int32_t* out_ids,float* probs) {
    int b=blockIdx.x, t=threadIdx.x; __shared__ float partial[16][256];
    __shared__ float scores[16]; __shared__ int previous;
    if(t==0) previous=anchors[b]; __syncthreads();
    for(int s=0;s<7;s++) {
        int row=b*7+s;
        for(int c=0;c<16;c++) {
            int id=ids[row*16+c];
            float v=0;
            if(id>=0 && id<kDFlash2ValidVocab && previous>=0 && previous<kDFlash2ValidVocab)
                v=__bfloat162float(pred[size_t(previous)*256+t])*__bfloat162float(h[size_t(row)*256+t])*__bfloat162float(succ[size_t(id)*256+t]);
            partial[c][t]=v;
        } __syncthreads();
        for(int d=128;d;d/=2){if(t<d)for(int c=0;c<16;c++)partial[c][t]+=partial[c][t+d];__syncthreads();}
        if(t<16) {int id=ids[row*16+t]; scores[t]=id>=0&&id<kDFlash2ValidVocab?30.f*tanhf((unary[row*16+t]+partial[t][0])/30.f):-INFINITY; out_ids[row*16+t]=id;}
        __syncthreads();
        if(t==0) {
            int best=-1;float maxv=-INFINITY;
            for(int c=0;c<16;c++){int id=ids[row*16+c];if(before(scores[c],id,maxv,best<0?-1:ids[row*16+best])){maxv=scores[c];best=c;}}
            int chosen=best;
            if(best>=0 && temp[b]>0.f) {
                float sum=0;for(int c=0;c<16;c++){float p=expf((scores[c]-maxv)/temp[b]);probs[row*16+c]=p;sum+=p;}
                double threshold=rng_u01(seeds[b],steps[b],s+1)*double(sum); float acc=0;
                for(int c=0;c<16;c++){acc+=probs[row*16+c];if(threshold<acc){chosen=c;break;}}
                for(int c=0;c<16;c++)probs[row*16+c]/=sum;
            } else for(int c=0;c<16;c++)probs[row*16+c]=(c==best)?1.f:0.f;
            previous=chosen<0?-1:ids[row*16+chosen];tokens[row]=previous;
        } __syncthreads();
    }
}
__global__ void conv_kernel(const BF* in,const BF* delta,const BF* base,int rows,int side,BF* out) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=rows*2304)return;
    int row=i/2304,ch=i%2304,g=ch/16,di=row*576+side*288+g,bi=side*4608+ch;
    float v=(__bfloat162float(base[bi])+__bfloat162float(delta[di]))*__bfloat162float(in[i]);
    if(row%8) v=__fadd_rn(v,__fmul_rn(__bfloat162float(base[bi+2304])+__bfloat162float(delta[di+144]),__bfloat162float(in[i-2304])));
    out[i]=__float2bfloat16_rn(v);
}
}
void dflash2_top16(const float* x,int rows,int stride,int offset,int width,int32_t* ids,float* vals,cudaStream_t s){if(rows>0&&width>=0&&width<=stride)top_kernel<<<rows,256,0,s>>>(x,stride,offset,width,ids,vals);}
void dflash2_merge_top16(const int32_t* a,const float* av,const int32_t* b,const float* bv,int rows,int32_t* o,float* ov,cudaStream_t s){if(rows>0)merge_kernel<<<rows,1,0,s>>>(a,av,b,bv,o,ov);}
void dflash2_selector_walk(const BF* h,const BF* p,const BF* q,const int32_t* a,const int32_t* ids,const float* u,const float* t,const uint64_t* seeds,const uint64_t* steps,int batch,int32_t* tokens,int32_t* out,float* probs,cudaStream_t s){if(batch>0)selector_kernel<<<batch,256,0,s>>>(h,p,q,a,ids,u,t,seeds,steps,tokens,out,probs);}
void dflash2_grouped_conv(const BF* in,const BF* d,const BF* b,int rows,int side,BF* out,cudaStream_t s){if(rows>0&&(side==0||side==1))conv_kernel<<<(rows*2304+255)/256,256,0,s>>>(in,d,b,rows,side,out);}
}

#include "cuda_utils.cuh"
#include "kernels_core.cuh"
#include "safetensors.hpp"
#include "comm.cuh"
#include <algorithm>
#include <vector>
#include <unordered_map>
#include <string>
#include <stdexcept>
#include <cassert>

namespace i2m {
namespace {
constexpr int H=2304, INTER=6912, HD=128, WINDOW=2048, CAP=2056, kCtxChunk=2048;
__global__ void df_set(int32_t* p,int slot,int32_t v){if(!threadIdx.x)p[slot]=v;}
__global__ void df_ids(const int32_t* anchors,int32_t* ids,int n){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)ids[i]=i%8?200056:anchors[i/8];}
__global__ void df_rms(const BF* x,const BF* w,BF* y,int width){
    __shared__ float s[256];int t=threadIdx.x;size_t p=size_t(blockIdx.x)*width;float sum=0;
    for(int i=t;i<width;i+=256){float v=__bfloat162float(x[p+i]);sum+=v*v;}s[t]=sum;__syncthreads();
    for(int d=128;d;d>>=1){if(t<d)s[t]+=s[t+d];__syncthreads();}
    float inv=rsqrtf(s[0]/width+1e-6f);for(int i=t;i<width;i+=256)y[p+i]=__float2bfloat16_rn(__bfloat162float(x[p+i])*inv*__bfloat162float(w[i]));
}
__global__ void df_rope(BF* x,const BF* w,const int32_t* lengths,int heads){
    int row=blockIdx.x/heads,head=blockIdx.x%heads,d=threadIdx.x;__shared__ float s[128];
    size_t off=(size_t(row)*heads+head)*128;float v=__bfloat162float(x[off+d]);s[d]=v*v;__syncthreads();
    for(int k=64;k;k>>=1){if(d<k)s[d]+=s[d+k];__syncthreads();}
    float z=__bfloat162float(__float2bfloat16_rn(v*rsqrtf(s[0]/128.f+1e-6f)*__bfloat162float(w[d])));__syncthreads();s[d]=z;__syncthreads();
    float angle=float(lengths[row/8]+row%8)*powf(10000.f,-float(2*(d%64))/128.f);float sn,cs;sincosf(angle,&sn,&cs);
    x[off+d]=__float2bfloat16_rn(z*cs+(d<64?-s[d+64]:s[d-64])*sn);
}
__global__ void df_scatter_flat(const BF* k,const BF* v,const BF* norm,BF* rk,BF* rv,const int32_t* slots,const int32_t* positions,int heads,int max_slots){
    int row=blockIdx.x/heads,head=blockIdx.x%heads,d=threadIdx.x;int slot=slots[row],pos=positions[row];if(slot<0 || slot>=max_slots || pos<0)return;
    size_t in=(size_t(row)*heads+head)*128;__shared__ float s[128];float z=__bfloat162float(k[in+d]);s[d]=z*z;__syncthreads();
    for(int q=64;q;q>>=1){if(d<q)s[d]+=s[d+q];__syncthreads();}
    z=__bfloat162float(__float2bfloat16_rn(z*rsqrtf(s[0]/128.f+1e-6f)*__bfloat162float(norm[d])));__syncthreads();s[d]=z;__syncthreads();
    float angle=float(pos)*powf(10000.f,-float(2*(d%64))/128.f);float sn,cs;sincosf(angle,&sn,&cs);
    size_t o=((size_t(slot)*CAP+pos%CAP)*heads+head)*128+d;rk[o]=__float2bfloat16_rn(z*cs+(d<64?-s[d+64]:s[d-64])*sn);rv[o]=v[in+d];
}
__global__ void df_gather_aux(const BF* aux,const int32_t* indices,BF* out,size_t count){
    size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i<count) out[i]=aux[size_t(indices[i/9216])*9216+i%9216];
}
__global__ void df_attn(const BF* q,const BF* bk,const BF* bv,const BF* rk,const BF* rv,const int32_t* slots,const int32_t* lens,const int32_t* mins,int qh,int kh,float* scratch){
    int split=blockIdx.x%16,item=blockIdx.x/16,row=item/qh,head=item%qh,t=threadIdx.x,b=row/8,j=row%8,h=head/4,L=lens[b];
    int first=max(mins[slots[b]],L+j-WINDOW+1);first=min(first,L);int total=L-first+8;
    int begin=total*split/16,end=total*(split+1)/16;float acc[4]={0,0,0,0},query[4];
    for(int a=0;a<4;a++)query[a]=__bfloat162float(q[(size_t(row)*qh+head)*128+t+32*a]);float mx=-INFINITY,den=0;
    for(int i=begin;i<end;i++){bool block=i>=L-first;int pos=block?i-(L-first):first+i;
        size_t off=block?(size_t(b*8+pos)*kh+h)*128:(size_t(slots[b])*CAP+pos%CAP)*kh*128+h*128;
        float dot=0;for(int a=0;a<4;a++)dot+=query[a]*__bfloat162float(block?bk[off+t+32*a]:rk[off+t+32*a]);
        for(int d=16;d;d>>=1)dot+=__shfl_down_sync(0xffffffff,dot,d);float score=__shfl_sync(0xffffffff,dot,0)*0.08838834764831845f;
        float next=fmaxf(mx,score),old=expf(mx-next),nw=expf(score-next);den=den*old+nw;
        for(int a=0;a<4;a++)acc[a]=acc[a]*old+nw*__bfloat162float(block?bv[off+t+32*a]:rv[off+t+32*a]);mx=next;
    }
    size_t o=(size_t(item)*16+split)*130;for(int a=0;a<4;a++)scratch[o+t+32*a]=acc[a];if(t==0){scratch[o+128]=mx;scratch[o+129]=den;}
}
__global__ void df_attn_merge(const float* p,BF* out){int item=blockIdx.x,d=threadIdx.x;float m=-INFINITY;for(int i=0;i<16;i++)m=fmaxf(m,p[(size_t(item)*16+i)*130+128]);float v=0,z=0;
    for(int i=0;i<16;i++){size_t o=(size_t(item)*16+i)*130;float lm=p[o+128],f=isfinite(lm)?expf(lm-m):0;v+=f*p[o+d];z+=f*p[o+129];}out[size_t(item)*128+d]=__float2bfloat16_rn(v/z);}
__global__ void df_add(BF* x,const BF* y,int n){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)x[i]=__float2bfloat16_rn(__bfloat162float(x[i])+__bfloat162float(y[i]));}
__global__ void df_swiglu(BF* x,const BF* y,int n){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n){float v=__bfloat162float(x[i]);float s=__bfloat162float(__float2bfloat16_rn(v/(1.f+expf(-v))));x[i]=__float2bfloat16_rn(s*__bfloat162float(y[i]));}}
__global__ void df_extract(const BF* x,BF* y,int count){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<count){int row=i/H;y[i]=x[(size_t(row/7)*8+row%7+1)*H+i%H];}}
__device__ void df_store(uint32_t* p,uint32_t x){asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p),"r"(x) : "memory");}
__device__ uint32_t df_load(const uint32_t* p){uint32_t x;asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(x) : "l"(p) : "memory");return x;}
__global__ void df_exchange(const int32_t* ids,const float* vals,int32_t* out,float* ov,int n,
 uint64_t* peer0,uint64_t* peer1,const uint64_t* local0,const uint64_t* local1,uint32_t* pf0,uint32_t* pf1,const uint32_t* lf0,const uint32_t* lf1,uint32_t* counter,bool sleep){
 constexpr int flag=DualGpuComm::kMaxChunks-1;__shared__ uint32_t seq;if(!threadIdx.x)seq=++counter[flag];__syncthreads();
 auto peer=seq&1?peer1:peer0;auto local=seq&1?local1:local0;auto pf=seq&1?pf1:pf0;auto lf=seq&1?lf1:lf0;
 for(int i=threadIdx.x;i<n*16;i+=blockDim.x)peer[i]=(uint64_t(__float_as_uint(vals[i]))<<32)|uint32_t(ids[i]);
 __threadfence_system();__syncthreads();if(!threadIdx.x){df_store(pf+flag,seq);while(df_load(lf+flag)<seq){if(sleep)__nanosleep(64);}}__syncthreads();
 for(int r=threadIdx.x;r<n;r+=blockDim.x){int a=0,b=0;for(int c=0;c<16;c++){uint64_t z=b<16?local[r*16+b]:0;float v=b<16?__uint_as_float(uint32_t(z>>32)):-INFINITY;int id=b<16?int(uint32_t(z)):-1;
 bool take=b==16||(a<16&&before(vals[r*16+a],ids[r*16+a],v,id));out[r*16+c]=take?ids[r*16+a]:id;ov[r*16+c]=take?vals[r*16+a++]:v;if(!take)b++;}}
 __syncthreads();if(!threadIdx.x){df_store(pf+flag-1,seq);while(df_load(lf+flag-1)<seq){if(sleep)__nanosleep(64);}}
}
}
struct DFlash2DraftEngine::Impl {
    int device=0,tp=1,rank=0,slots=0,batch=0,vocab_cap=201024,qh=32,kh=8,qwidth=4096,kvwidth=1024,iw=6912;
    cublasHandle_t blas=nullptr;std::vector<void*> allocs;std::unordered_map<std::string,BF*> weights;
    struct Layer { BF *in_norm, *post_norm, *att_conv, *att_delta, *mlp_conv, *mlp_delta,
        *q, *k, *v, *o, *qnorm, *knorm, *gate, *up, *down; } layer[5]{};
    BF *fc=nullptr,*hidden_norm=nullptr,*final_norm=nullptr,*selector=nullptr,*pred=nullptr,*succ=nullptr;
    void* workspace=nullptr;
    BF *rk[5]{},*rv[5]{};int32_t* mins=nullptr;
    BF *aux_chunk=nullptr,*context=nullptr,*norm=nullptr,*key=nullptr,*value=nullptr,*x=nullptr,*u=nullptr,*delta=nullptr,*q=nullptr,*attn=nullptr,*tmp=nullptr,*gate=nullptr,*up=nullptr,*hidden=nullptr,*proj=nullptr;
    int32_t *embed_ids=nullptr,*candidate_ids=nullptr,*merged_ids=nullptr;float *logits=nullptr,*partial=nullptr,*candidate_values=nullptr,*merged_values=nullptr;
    template<typename T> void alloc(T*& p,size_t count){CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&p),count*sizeof(T)));allocs.push_back(p);}
    BF* w(const std::string& name){return weights.at(name);}
    void stream(cudaStream_t s){CUBLAS_CHECK(cublasSetStream(blas,s));if(workspace)CUBLAS_CHECK(cublasSetWorkspace(blas,workspace,32u*1024u*1024u));}
    void gemm(int m,int n,int k,const BF* a,const BF* b,BF* out){float one=1.f,zero=0.f;CUBLAS_CHECK(cublasGemmEx(blas,CUBLAS_OP_T,CUBLAS_OP_N,n,m,k,&one,b,CUDA_R_16BF,k,a,CUDA_R_16BF,k,&zero,out,CUDA_R_16BF,n,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));}
    void gemm_f32(int m,int n,int k,const BF* a,const BF* b,float* out){float one=1.f,zero=0.f;CUBLAS_CHECK(cublasGemmEx(blas,CUBLAS_OP_T,CUBLAS_OP_N,n,m,k,&one,b,CUDA_R_16BF,k,a,CUDA_R_16BF,k,&zero,out,CUDA_R_32F,n,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));}
    ~Impl(){cudaSetDevice(device);if(blas)cublasDestroy(blas);for(void* p:allocs)cudaFree(p);}
};
DFlash2DraftEngine::DFlash2DraftEngine()=default;
DFlash2DraftEngine::~DFlash2DraftEngine()=default;
bool DFlash2DraftEngine::init(const std::string& dir,int device,int tp,int rank,int slots,int batch,cudaStream_t stream){
    impl_.reset();if((tp!=1&&tp!=2)||rank<0||rank>=tp||slots<=0||batch<=0||batch>slots)return false;
    auto p=std::make_unique<Impl>();p->device=device;p->tp=tp;p->rank=rank;p->slots=slots;p->batch=batch;p->vocab_cap=201024/tp;p->qh=32/tp;p->kh=8/tp;p->qwidth=4096/tp;p->kvwidth=1024/tp;p->iw=6912/tp;
    try {CUDA_CHECK(cudaSetDevice(device));CUBLAS_CHECK(cublasCreate(&p->blas));p->stream(stream);
        SafeTensorsFile file;file.open(dir+"/model.safetensors");
        struct Spec {std::string name;std::vector<int64_t> shape;int split;};std::vector<Spec> spec={
            {"candidate_selector.hidden_projection.weight",{256,H},0},{"candidate_selector.predecessor_codebook",{201024,256},0},{"candidate_selector.successor_codebook",{201024,256},0},
            {"fc.weight",{H,9216},0},{"hidden_norm.weight",{H},0},{"norm.weight",{H},0}};
        for(int l=0;l<5;l++){std::string pre="layers."+std::to_string(l)+".";
            for(auto n:{"attention_conv","mlp_conv"}){spec.push_back({pre+n+".base_kernel",{2,2,H},0});spec.push_back({pre+n+".kernel_projection.weight",{576,H},0});}
            for(auto n:{"input_layernorm.weight","post_attention_layernorm.weight"})spec.push_back({pre+n,{H},0});
            spec.push_back({pre+"mlp.down_proj.weight",{H,INTER},2});for(auto n:{"gate_proj","up_proj"})spec.push_back({pre+"mlp."+n+".weight",{INTER,H},1});
            for(auto n:{"q_norm","k_norm"})spec.push_back({pre+"self_attn."+n+".weight",{HD},0});
            spec.push_back({pre+"self_attn.q_proj.weight",{4096,H},1});spec.push_back({pre+"self_attn.k_proj.weight",{1024,H},1});spec.push_back({pre+"self_attn.v_proj.weight",{1024,H},1});spec.push_back({pre+"self_attn.o_proj.weight",{H,4096},2});
        }
        for(auto& s:spec){auto& t=file.get(s.name);size_t size=1;for(auto d:s.shape)size*=size_t(d);if(t.dtype!="BF16"||t.shape!=s.shape||t.nbytes!=size*2)return false;}
        for(auto& s:spec){auto& t=file.get(s.name);BF* d=nullptr;size_t count=t.nbytes/2;
            if(s.split==1){count/=tp;p->alloc(d,count);CUDA_CHECK(cudaMemcpy(d,t.ptr+rank*count*2,count*2,cudaMemcpyHostToDevice));}
            else if(s.split==2){size_t full=size_t(s.shape[1]),width=full/tp,rows=size_t(s.shape[0]);p->alloc(d,rows*width);CUDA_CHECK(cudaMemcpy2D(d,width*2,t.ptr+rank*width*2,full*2,width*2,rows,cudaMemcpyHostToDevice));}
            else {p->alloc(d,count);CUDA_CHECK(cudaMemcpy(d,t.ptr,t.nbytes,cudaMemcpyHostToDevice));}p->weights.emplace(s.name,d);
        }
        p->fc=p->w("fc.weight");p->hidden_norm=p->w("hidden_norm.weight");p->final_norm=p->w("norm.weight");
        p->selector=p->w("candidate_selector.hidden_projection.weight");p->pred=p->w("candidate_selector.predecessor_codebook");p->succ=p->w("candidate_selector.successor_codebook");
        for(int l=0;l<5;l++){std::string pre="layers."+std::to_string(l)+".";auto& a=p->layer[l];
            a.in_norm=p->w(pre+"input_layernorm.weight");a.post_norm=p->w(pre+"post_attention_layernorm.weight");
            a.att_conv=p->w(pre+"attention_conv.base_kernel");a.att_delta=p->w(pre+"attention_conv.kernel_projection.weight");
            a.mlp_conv=p->w(pre+"mlp_conv.base_kernel");a.mlp_delta=p->w(pre+"mlp_conv.kernel_projection.weight");
            a.q=p->w(pre+"self_attn.q_proj.weight");a.k=p->w(pre+"self_attn.k_proj.weight");a.v=p->w(pre+"self_attn.v_proj.weight");a.o=p->w(pre+"self_attn.o_proj.weight");
            a.qnorm=p->w(pre+"self_attn.q_norm.weight");a.knorm=p->w(pre+"self_attn.k_norm.weight");
            a.gate=p->w(pre+"mlp.gate_proj.weight");a.up=p->w(pre+"mlp.up_proj.weight");a.down=p->w(pre+"mlp.down_proj.weight");
        }
        unsigned char* ws=nullptr;p->alloc(ws,32u*1024u*1024u);p->workspace=ws;p->stream(stream);
        size_t ring=size_t(slots)*CAP*p->kvwidth;for(int l=0;l<5;l++){p->alloc(p->rk[l],ring);p->alloc(p->rv[l],ring);}p->alloc(p->mins,slots);CUDA_CHECK(cudaMemsetAsync(p->mins,0,size_t(slots)*sizeof(int32_t),stream));
        size_t n=std::max(size_t(batch)*8,size_t(kCtxChunk)),decode=size_t(batch)*8,proposals=size_t(batch)*7;
        p->alloc(p->aux_chunk,size_t(kCtxChunk)*9216);p->alloc(p->context,n*H);p->alloc(p->norm,n*H);p->alloc(p->key,n*p->kvwidth);p->alloc(p->value,n*p->kvwidth);
        p->alloc(p->x,decode*H);p->alloc(p->u,decode*H);p->alloc(p->delta,decode*576);p->alloc(p->q,decode*p->qwidth);p->alloc(p->attn,decode*p->qwidth);p->alloc(p->tmp,decode*H);p->alloc(p->gate,decode*p->iw);p->alloc(p->up,decode*p->iw);
        p->alloc(p->hidden,proposals*H);p->alloc(p->proj,proposals*256);p->alloc(p->embed_ids,decode);p->alloc(p->partial,decode*p->qh*16*130);
        p->alloc(p->logits,proposals*p->vocab_cap);p->alloc(p->candidate_ids,proposals*16);p->alloc(p->candidate_values,proposals*16);p->alloc(p->merged_ids,proposals*16);p->alloc(p->merged_values,proposals*16);
    }catch(const std::exception&){return false;}impl_=std::move(p);return true;
}
size_t DFlash2DraftEngine::snapshot_slot_bytes()const{return impl_?size_t(10)*CAP*impl_->kvwidth*sizeof(BF)+sizeof(int32_t):0;}
void DFlash2DraftEngine::set_slot_min_pos(int slot,int32_t pos,cudaStream_t s){if(impl_&&slot>=0&&slot<impl_->slots&&pos>=0)df_set<<<1,1,0,s>>>(impl_->mins,slot,pos);}
void DFlash2DraftEngine::reset_slot(int slot,cudaStream_t s){set_slot_min_pos(slot,0,s);}
void DFlash2DraftEngine::snapshot_slot(int slot,void* snapshot,cudaStream_t s,cudaMemcpyKind kind){if(!impl_||slot<0||slot>=impl_->slots||!snapshot)return;auto& p=*impl_;size_t bytes=size_t(CAP)*p.kvwidth*sizeof(BF);auto out=static_cast<char*>(snapshot);
    for(int l=0;l<5;l++){CUDA_CHECK(cudaMemcpyAsync(out+(2*l)*bytes,p.rk[l]+size_t(slot)*CAP*p.kvwidth,bytes,kind,s));CUDA_CHECK(cudaMemcpyAsync(out+(2*l+1)*bytes,p.rv[l]+size_t(slot)*CAP*p.kvwidth,bytes,kind,s));}CUDA_CHECK(cudaMemcpyAsync(out+10*bytes,p.mins+slot,sizeof(int32_t),kind,s));}
void DFlash2DraftEngine::restore_slot(int slot,const void* snapshot,cudaStream_t s,cudaMemcpyKind kind){if(!impl_||slot<0||slot>=impl_->slots||!snapshot)return;auto& p=*impl_;size_t bytes=size_t(CAP)*p.kvwidth*sizeof(BF);auto in=static_cast<const char*>(snapshot);
    for(int l=0;l<5;l++){CUDA_CHECK(cudaMemcpyAsync(p.rk[l]+size_t(slot)*CAP*p.kvwidth,in+2*l*bytes,bytes,kind,s));CUDA_CHECK(cudaMemcpyAsync(p.rv[l]+size_t(slot)*CAP*p.kvwidth,in+(2*l+1)*bytes,bytes,kind,s));}CUDA_CHECK(cudaMemcpyAsync(p.mins+slot,in+10*bytes,sizeof(int32_t),kind,s));}
void DFlash2DraftEngine::copy_slot(int dst,int src,cudaStream_t s){if(!impl_||dst<0||src<0||dst>=impl_->slots||src>=impl_->slots||src==dst)return;auto& p=*impl_;size_t n=size_t(CAP)*p.kvwidth,bytes=n*sizeof(BF);for(int l=0;l<5;l++){CUDA_CHECK(cudaMemcpyAsync(p.rk[l]+dst*n,p.rk[l]+src*n,bytes,cudaMemcpyDeviceToDevice,s));CUDA_CHECK(cudaMemcpyAsync(p.rv[l]+dst*n,p.rv[l]+src*n,bytes,cudaMemcpyDeviceToDevice,s));}CUDA_CHECK(cudaMemcpyAsync(p.mins+dst,p.mins+src,sizeof(int32_t),cudaMemcpyDeviceToDevice,s));}
void DFlash2DraftEngine::materialize_context(int num_tokens,const int32_t* seq_ids,const int32_t* positions,const BF* aux,cudaStream_t stream,const int32_t* aux_indices){
    if(!impl_||num_tokens<=0)return;auto& p=*impl_;p.stream(stream);
    for(int offset=0;offset<num_tokens;){
        int n=std::min(kCtxChunk,num_tokens-offset);const BF* input=aux+size_t(offset)*9216;
        if(aux_indices){size_t count=size_t(n)*9216;df_gather_aux<<<(count+255)/256,256,0,stream>>>(aux,aux_indices+offset,p.aux_chunk,count);input=p.aux_chunk;}
        p.gemm(n,H,9216,input,p.fc,p.context);df_rms<<<n,256,0,stream>>>(p.context,p.hidden_norm,p.norm,H);
        for(int l=0;l<5;l++){auto& a=p.layer[l];p.gemm(n,p.kvwidth,H,p.norm,a.k,p.key);p.gemm(n,p.kvwidth,H,p.norm,a.v,p.value);df_scatter_flat<<<n*p.kh,128,0,stream>>>(p.key,p.value,a.knorm,p.rk[l],p.rv[l],seq_ids+offset,positions+offset,p.kh,p.slots);}
        offset+=n;
    }
}
void DFlash2DraftEngine::draft_block(int batch,const int32_t* slots,const int32_t* anchors,const int32_t* lengths,const BF* embed,const BF* embed_norm,const BF* lm_head,int vocab_offset,int vocab_width,const float* temperatures,const uint64_t* seeds,const uint64_t* steps,int32_t* draft_ids,int32_t* top_ids,float* top_probs,DualGpuComm* comm,cudaStream_t stream){
    assert(!impl_ || vocab_width<=impl_->vocab_cap);
    if(!impl_||batch<=0||batch>impl_->batch||vocab_width>impl_->vocab_cap||vocab_offset<0||vocab_width<=0||vocab_width>201024||vocab_offset+vocab_width>201024||(impl_->tp==2&&(!comm||comm->ar_blocks>62||comm->max_bytes<size_t(batch)*8*H*sizeof(BF))))return;
    auto& p=*impl_;p.stream(stream);int n=batch*8,count=n*H,pr=batch*7;
    df_ids<<<(n+255)/256,256,0,stream>>>(anchors,p.embed_ids,n);launch_embed_rmsnorm(p.embed_ids,embed,embed_norm,p.x,n,H,1e-6f,stream);
    for(int l=0;l<5;l++){auto& a=p.layer[l];
        df_rms<<<n,256,0,stream>>>(p.x,a.in_norm,p.norm,H);
        p.gemm(n,576,H,p.norm,a.att_delta,p.delta);
        dflash2_grouped_conv(p.norm,p.delta,a.att_conv,n,0,p.u,stream);
        p.gemm(n,p.qwidth,H,p.u,a.q,p.q);
        p.gemm(n,p.kvwidth,H,p.u,a.k,p.key);
        p.gemm(n,p.kvwidth,H,p.u,a.v,p.value);
        df_rope<<<n*p.qh,128,0,stream>>>(p.q,a.qnorm,lengths,p.qh);
        df_rope<<<n*p.kh,128,0,stream>>>(p.key,a.knorm,lengths,p.kh);
        df_attn<<<n*p.qh*16,32,0,stream>>>(p.q,p.key,p.value,p.rk[l],p.rv[l],slots,lengths,p.mins,p.qh,p.kh,p.partial);
        df_attn_merge<<<n*p.qh,128,0,stream>>>(p.partial,p.attn);
        p.gemm(n,H,p.qwidth,p.attn,a.o,p.tmp);
        if(p.tp==2)launch_allreduce_bf16_2gpu(*comm,p.rank,p.tmp,p.tmp,count,stream);
        dflash2_grouped_conv(p.tmp,p.delta,a.att_conv,n,1,p.u,stream);df_add<<<(count+255)/256,256,0,stream>>>(p.x,p.u,count);
        df_rms<<<n,256,0,stream>>>(p.x,a.post_norm,p.norm,H);
        p.gemm(n,576,H,p.norm,a.mlp_delta,p.delta);
        dflash2_grouped_conv(p.norm,p.delta,a.mlp_conv,n,0,p.u,stream);
        p.gemm(n,p.iw,H,p.u,a.gate,p.gate);p.gemm(n,p.iw,H,p.u,a.up,p.up);
        df_swiglu<<<(n*p.iw+255)/256,256,0,stream>>>(p.gate,p.up,n*p.iw);p.gemm(n,H,p.iw,p.gate,a.down,p.tmp);
        if(p.tp==2)launch_allreduce_bf16_2gpu(*comm,p.rank,p.tmp,p.tmp,count,stream);
        dflash2_grouped_conv(p.tmp,p.delta,a.mlp_conv,n,1,p.u,stream);df_add<<<(count+255)/256,256,0,stream>>>(p.x,p.u,count);
    }
    df_rms<<<n,256,0,stream>>>(p.x,p.final_norm,p.norm,H);df_extract<<<(pr*H+255)/256,256,0,stream>>>(p.norm,p.hidden,pr*H);
    p.gemm_f32(pr,vocab_width,H,p.hidden,lm_head,p.logits);dflash2_top16(p.logits,pr,vocab_width,vocab_offset,vocab_width,p.candidate_ids,p.candidate_values,stream);
    const int32_t* ids=p.candidate_ids;const float* values=p.candidate_values;
    if(p.tp==2){int peer=1-p.rank;for(int row=0;row<pr;row+=256){int m=std::min(256,pr-row);df_exchange<<<1,128,0,stream>>>(p.candidate_ids+row*16,p.candidate_values+row*16,p.merged_ids+row*16,p.merged_values+row*16,m,
        comm->scalar_buf[peer][0],comm->scalar_buf[peer][1],comm->scalar_buf[p.rank][0],comm->scalar_buf[p.rank][1],comm->recv_flags[peer][0],comm->recv_flags[peer][1],comm->recv_flags[p.rank][0],comm->recv_flags[p.rank][1],comm->dev_seq_counter[p.rank],!comm->p2p_enabled);}ids=p.merged_ids;values=p.merged_values;}
    p.gemm(pr,256,H,p.hidden,p.selector,p.proj);
    dflash2_selector_walk(p.proj,p.pred,p.succ,anchors,ids,values,temperatures,seeds,steps,batch,draft_ids,top_ids,top_probs,stream);
}
}

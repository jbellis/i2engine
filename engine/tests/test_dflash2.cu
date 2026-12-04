#include "../src/dflash2.hpp"
#include "../src/cuda_utils.cuh"
#include "../src/safetensors.hpp"
#include <vector>
#include <string>
#include <stdexcept>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <algorithm>
using BF=__nv_bfloat16;
template<class T> struct Dev {
    T* p=nullptr; size_t n;
    explicit Dev(size_t count):n(count){CUDA_CHECK(cudaMalloc(&p,n*sizeof(T)));}
    ~Dev(){cudaFree(p);}
    void put(const T* v){CUDA_CHECK(cudaMemcpy(p,v,n*sizeof(T),cudaMemcpyHostToDevice));}
    std::vector<T> get(){std::vector<T> v(n);CUDA_CHECK(cudaMemcpy(v.data(),p,n*sizeof(T),cudaMemcpyDeviceToHost));return v;}
};
static void conv_test(){
    constexpr int R=10,H=2304;
    std::vector<BF> x(R*H),d(R*576),b(4*H);
    for(size_t i=0;i<x.size();i++)x[i]=__float2bfloat16(float(int(i%19)-9)/16);
    for(size_t i=0;i<d.size();i++)d[i]=__float2bfloat16(float(int(i%7)-3)/16);
    for(size_t i=0;i<b.size();i++)b[i]=__float2bfloat16(float(int(i%11)-5)/16);
    Dev<BF> dx(x.size()),dd(d.size()),db(b.size()),out(x.size());dx.put(x.data());dd.put(d.data());db.put(b.data());
    for(int side=0;side<2;side++) {i2m::dflash2_grouped_conv(dx.p,dd.p,db.p,R,side,out.p,nullptr);auto y=out.get();
        for(int r=0;r<R;r++)for(int c=0;c<H;c++){int di=r*576+side*288+c/16,bi=side*4608+c;float v=(float(b[bi])+float(d[di]))*float(x[r*H+c]);if(r%8)v+= (float(b[bi+H])+float(d[di+144]))*float(x[(r-1)*H+c]);assert(float(y[r*H+c])==float(__float2bfloat16(v)));}}
}
static void top_test(){
    constexpr int W=32;std::vector<float> x(W,1),y(W,1);x[2]=4;y[3]=5;y[31]=100;
    Dev<float> a(W),b(W),av(16),bv(16),ov(16);Dev<int32_t> ai(16),bi(16),oi(16);a.put(x.data());b.put(y.data());
    i2m::dflash2_top16(a.p,1,W,0,W,ai.p,av.p,nullptr);i2m::dflash2_top16(b.p,1,W,200040,W,bi.p,bv.p,nullptr);
    i2m::dflash2_merge_top16(ai.p,av.p,bi.p,bv.p,1,oi.p,ov.p,nullptr);auto ids=oi.get();assert(ids[0]==200043&&ids[1]==2);int prev=-1;for(int i=2;i<16;i++){assert(ids[i]<200058&&ids[i]>prev);prev=ids[i];}
    auto bid=bi.get();for(auto id:bid)assert(id<200058);
}
static void selector_test(){
    constexpr int V=4,R=7,K=16;std::vector<BF> h(R*256,__float2bfloat16(0)),pred(V*256,__float2bfloat16(0)),succ(V*256,__float2bfloat16(0));
    for(int r=0;r<R;r++)h[r*256]=__float2bfloat16(1);for(int v=0;v<V;v++){pred[v*256]=__float2bfloat16(1);succ[v*256]=__float2bfloat16(v*2);}
    std::vector<int32_t> ids(R*K,-1);std::vector<float> unary(R*K,0);for(int r=0;r<R;r++)for(int v=0;v<V;v++){ids[r*K+v]=v;unary[r*K+v]=float(40-v*4);}
    Dev<BF> dh(h.size()),dp(pred.size()),ds(succ.size());dh.put(h.data());dp.put(pred.data());ds.put(succ.data());Dev<int32_t> di(ids.size()),out(R),outids(R*K),anchor(1);di.put(ids.data());int32_t aa=0;anchor.put(&aa);
    Dev<float> du(unary.size()),temp(1),probs(R*K);du.put(unary.data());Dev<uint64_t> seed(1),step(1);uint64_t z=0;seed.put(&z);step.put(&z);
    for(float t:{0.f,1.f}){temp.put(&t);i2m::dflash2_selector_walk(dh.p,dp.p,ds.p,anchor.p,di.p,du.p,temp.p,seed.p,step.p,1,out.p,outids.p,probs.p,nullptr);auto pp=probs.get();auto tok=out.get();auto got=outids.get();assert(got==ids);for(int r=0;r<R;r++){if(t==0){assert(tok[r]==0&&pp[r*K]==1);}else{float sum=0,w[4];for(int v=0;v<V;v++){w[v]=std::exp(30*std::tanh((40.f-v*2)/30.f)-30*std::tanh(40.f/30.f));sum+=w[v];}for(int v=0;v<V;v++) if (!(std::abs(pp[r*K+v]-w[v]/sum)<2e-4f)) { std::fprintf(stderr,"selector mismatch row=%d candidate=%d token=%d got=%.9g expected=%.9g diff=%.9g\n",r,v,tok[r],pp[r*K+v],w[v]/sum,pp[r*K+v]-w[v]/sum); std::abort(); }}}}
}
static void real_test(const std::string& modeldir,const std::string& draftdir,const std::string& golden){
    constexpr int N=2049,H=2304,V=201024;cudaStream_t s;CUDA_CHECK(cudaStreamCreate(&s));
    i2m::DFlash2DraftEngine engine;if(!engine.init(draftdir,0,1,0,2,1,s))throw std::runtime_error("draft init failed");
    std::vector<BF> aux(size_t(N)*4*H);for(size_t i=0;i<aux.size();i++)aux[i]=__float2bfloat16(float(int(i%31)-15)/32);
    std::vector<int32_t> slots(N,0),pos(N),idx(N);for(int i=0;i<N;i++){pos[i]=i;idx[i]=i<2048?2047-i:i;}
    Dev<BF> da(aux.size());da.put(aux.data());Dev<int32_t> dslots(N),dpos(N),di(N);dslots.put(slots.data());dpos.put(pos.data());di.put(idx.data());
    engine.materialize_context(N,dslots.p,dpos.p,da.p,s);CUDA_CHECK(cudaStreamSynchronize(s));
    size_t bytes=engine.snapshot_slot_bytes();assert(bytes==size_t(10)*2056*1024*sizeof(BF)+sizeof(int32_t));
    std::vector<unsigned char> first(bytes),second(bytes);engine.snapshot_slot(0,first.data(),s,cudaMemcpyDeviceToHost);CUDA_CHECK(cudaStreamSynchronize(s));
    for(int i=0;i<N;i++)pos[i]=idx[i];dpos.put(pos.data());engine.materialize_context(N,dslots.p,dpos.p,da.p,s,di.p);CUDA_CHECK(cudaStreamSynchronize(s));
    engine.snapshot_slot(0,second.data(),s,cudaMemcpyDeviceToHost);CUDA_CHECK(cudaStreamSynchronize(s));
    // Unwritten ring entries have unspecified contents but are unchanged.
    assert(first==second);engine.restore_slot(1,first.data(),s,cudaMemcpyHostToDevice);engine.set_slot_min_pos(1,100,s);engine.reset_slot(1,s);engine.snapshot_slot(1,second.data(),s,cudaMemcpyDeviceToHost);CUDA_CHECK(cudaStreamSynchronize(s));assert(first==second);
    i2m::SafeTensorsFile file;file.open(modeldir+"/model-00001-of-00001.safetensors");
    auto& ew=file.get("model.llm.embed.weight");auto& nw=file.get("model.llm.embed_norm.weight");auto& lw=file.get("model.llm.unembed.weight");
    if(ew.dtype!="BF16"||nw.dtype!="BF16"||lw.dtype!="BF16"||ew.shape!=std::vector<int64_t>{V,H}||lw.shape!=std::vector<int64_t>{V,H}||nw.shape!=std::vector<int64_t>{H})throw std::runtime_error("bad target tensor shape");
    Dev<BF> embed(ew.nbytes/2),norm(nw.nbytes/2),head(lw.nbytes/2);embed.put(reinterpret_cast<const BF*>(ew.ptr));norm.put(reinterpret_cast<const BF*>(nw.ptr));head.put(reinterpret_cast<const BF*>(lw.ptr));
    Dev<int32_t> slot(1),anchor(1),len(1),out(7),top(7*16);Dev<float> temp(1),probs(7*16);Dev<uint64_t> seed(1),step(1);
    int32_t zero=0,length=N;float tz=0;uint64_t zz=0;slot.put(&zero);anchor.put(&zero);len.put(&length);temp.put(&tz);seed.put(&zz);step.put(&zz);
    engine.draft_block(1,slot.p,anchor.p,len.p,embed.p,norm.p,head.p,0,V,temp.p,seed.p,step.p,out.p,top.p,probs.p,nullptr,s);CUDA_CHECK(cudaStreamSynchronize(s));
    auto ids=out.get();for(auto id:ids)assert(id>=0&&id<i2m::kDFlash2ValidVocab);
    if(!golden.empty()){std::ifstream f(golden,std::ios::binary);int32_t ref[7];f.read(reinterpret_cast<char*>(ref),sizeof(ref));if(!f||!std::equal(ids.begin(),ids.end(),ref))throw std::runtime_error("golden draft IDs differ (expected seven raw int32 IDs)");}
    // Empty context exercises the bidirectional block-only attention path.
    len.put(&zero);engine.reset_slot(0,s);engine.draft_block(1,slot.p,anchor.p,len.p,embed.p,norm.p,head.p,0,V,temp.p,seed.p,step.p,out.p,top.p,probs.p,nullptr,s);CUDA_CHECK(cudaStreamSynchronize(s));for(auto id:out.get())assert(id>=0&&id<i2m::kDFlash2ValidVocab);
    CUDA_CHECK(cudaStreamDestroy(s));
}
int main(int argc,char** argv){std::string model,draft,golden;for(int i=1;i<argc;i++){std::string flag=argv[i];if(++i>=argc)throw std::invalid_argument("missing argument");if(flag=="--model-dir")model=argv[i];else if(flag=="--draft-dir")draft=argv[i];else if(flag=="--golden")golden=argv[i];else throw std::invalid_argument("unknown option: "+flag);}if(model.empty()!=draft.empty()||(!golden.empty()&&model.empty()))throw std::invalid_argument("--model-dir and --draft-dir required together");conv_test();top_test();selector_test();if(!model.empty())real_test(model,draft,golden);std::puts("DFlash2 tests passed");}

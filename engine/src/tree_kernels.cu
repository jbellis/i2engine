#include "tree_kernels.cuh"

namespace i2m {
__global__ void build_tree_meta_kernel(const int32_t* parent, uint32_t* mask,
                                               int16_t* lag, int tree_size, const int32_t* cu) {
    const int qi = threadIdx.x;
    const int offset = cu ? cu[blockIdx.x] : blockIdx.x * tree_size;
    const int len = cu ? cu[blockIdx.x + 1] - offset : tree_size;
    if (qi >= len) return;
    int cur = qi;
    uint32_t bits = 0;
    while (cur >= 0) {
        bits |= uint32_t(1) << cur;
        cur = parent[offset + cur];
    }
    mask[offset + qi] = bits;
    cur = qi;
    int hist_step = 0;
    for (int l = 0; l < 3; ++l) {
        if (cur >= 0 && parent[offset + cur] >= 0) {
            cur = parent[offset + cur];
            lag[(offset + qi) * 3 + l] = static_cast<int16_t>(cur);
        } else {
            cur = -1;
            lag[(offset + qi) * 3 + l] = static_cast<int16_t>(--hist_step);
        }
    }
}

void launch_build_tree_meta(const int32_t* parent, uint32_t* mask,
                                   int16_t* lag, int B, int tree_size,
                                   cudaStream_t stream, const int32_t* cu) {
    if (B <= 0 || tree_size <= 0 || tree_size > 32) return;
    build_tree_meta_kernel<<<B, 32, 0, stream>>>(parent, mask, lag, tree_size, cu);
}


__global__ void adaptive_select(const int32_t* toks,const int32_t* parents,const int32_t* depths,const float* scores,int32_t* out,int32_t* op,int32_t* od,int K,int cand_count) {
    __shared__ bool used[64]; __shared__ int map[64]; if(threadIdx.x)return;int b=blockIdx.x;for(int j=0;j<64;++j) used[j]=false;used[0]=true;map[0]=0;out[b*K]=toks[b*64];op[b*K]=-1;od[b*K]=0;
    for(int c=1;c<K;++c){int best=-1;for(int j=1;j<cand_count;++j){if(used[j])continue;int ix=b*64+j;if(best<0 || scores[ix]>scores[b*64+best] || (scores[ix]==scores[b*64+best] && (depths[ix]<depths[b*64+best] || (depths[ix]==depths[b*64+best] && (parents[ix]<parents[b*64+best] || (parents[ix]==parents[b*64+best] && toks[ix]<toks[b*64+best]))))))best=j;}
        used[best]=true;map[best]=c;int ix=b*64+best;out[b*K+c]=toks[ix];op[b*K+c]=map[parents[ix]];od[b*K+c]=depths[ix];}
}
void launch_adaptive_select(const int32_t* toks,const int32_t* parents,const int32_t* depths,const float* scores,int32_t* out,int32_t* op,int32_t* od,int B,int K,int cand_count,cudaStream_t stream) {if(B>0)adaptive_select<<<B,32,0,stream>>>(toks,parents,depths,scores,out,op,od,K,cand_count);}


} // namespace i2m

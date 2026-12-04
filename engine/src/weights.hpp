#pragma once
#include "cuda_utils.cuh"
#include <string>
#include <unordered_map>
#include <vector>
namespace i2m {
struct WeightTensor { void* data=nullptr; std::vector<int64_t> shape; std::string dtype; size_t nbytes=0; template<class T> T* as() const {return static_cast<T*>(data);} };
// Device allocations belong to the container; it must be destroyed on its
// original device. Keys are exact checkpoint names, plus documented derived keys.
struct WeightMap {
    std::unordered_map<std::string,WeightTensor> tensors;
    int device=0;
    WeightMap()=default; ~WeightMap();
    WeightMap(const WeightMap&)=delete; WeightMap& operator=(const WeightMap&)=delete;
    WeightMap(WeightMap&&) noexcept; WeightMap& operator=(WeightMap&&) noexcept;
    const WeightTensor& at(const std::string& name) const { return tensors.at(name); }
    void erase_free(const std::string& name) {
        auto it = tensors.find(name);
        if (it == tensors.end()) return;
        if (it->second.data) {
            CUDA_CHECK(cudaSetDevice(device));
            CUDA_CHECK(cudaFree(it->second.data));
            it->second.data = nullptr;
        }
        tensors.erase(it);
    }
};
struct MtpWeights : WeightMap {};
struct ModelWeights : WeightMap { int tp_size=1,tp_rank=0,local_vocab=0,vocab_offset=0; MtpWeights mtp; };
// Synchronizes stream before return, so mapped checkpoint and staging buffers
// can be closed. Derived keys: layer attention q_side_weight, expert
// w13_global_scale/w2_global_scale, message_queries, MTP fold_weight/fold_bias.
ModelWeights load_weights(const std::string& directory,int device,int tp_size,int tp_rank,cudaStream_t stream,bool load_mtp=true);
}

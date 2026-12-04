#include <unordered_map>
#include "server.hpp"

#include <cmath>
#include <filesystem>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <sstream>
#include <string>

namespace i2m {
namespace {
int parse_int(const std::string& s) {
    size_t n = 0;
    int value = std::stoi(s, &n);
    if (n != s.size()) throw std::runtime_error("invalid integer: " + s);
    return value;
}
float parse_float(const std::string& s) {
    size_t n = 0;
    float value = std::stof(s, &n);
    if (n != s.size() || !std::isfinite(value)) throw std::runtime_error("invalid number: " + s);
    return value;
}
}

std::string resolve_dfly2_model_dir(const std::string& model_dir) {
    namespace fs = std::filesystem;
    auto valid = [](const fs::path& p) {
        std::error_code ec;
        return fs::is_regular_file(p / "config.json", ec) && !ec && fs::is_regular_file(p / "model.safetensors", ec) && !ec;
    };
    if (const char* env = std::getenv("DFLY2_MODEL_DIR"); env && *env && valid(env)) return env;
    fs::path local = fs::path(model_dir) / "dfly2";
    if (valid(local)) return local.string();
    fs::path home;
    if (const char* hf = std::getenv("HF_HOME"); hf && *hf) home = hf;
    else if (const char* user = std::getenv("HOME"); user && *user) home = fs::path(user) / ".cache/huggingface";
    if (!home.empty()) {
        fs::path snapshots = home / "hub/models--shisuiki--Inkling-2-Mini-DFly2/snapshots";
        std::error_code ec; fs::directory_iterator it(snapshots, ec), end;
        fs::path latest; fs::file_time_type newest{}; bool found = false;
        for (; !ec && it != end; it.increment(ec)) {
            if (!valid(it->path())) continue;
            auto t = fs::last_write_time(it->path(), ec); if (ec) break;
            if (!found || t > newest) { latest = it->path(); newest = t; found = true; }
        }
        if (found) return latest.string();
    }
    throw std::runtime_error("DFly2 model not found; provide --draft-model-dir or set DFLY2_MODEL_DIR to a directory containing config.json and model.safetensors");
}

ServerConfig parse_server_args(int argc, char** argv) {
    ServerConfig c;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--serve") continue;
        if (arg == "--no-speculative") { c.speculative = "none"; continue; }
        if (i + 1 >= argc) throw std::runtime_error("missing value for " + arg);
        std::string value = argv[++i];
        if (arg == "--socket") c.socket = value;
        else if (arg == "--model") c.model = value;
        else if (arg == "--tp") c.tp = parse_int(value);
        else if (arg == "--devices") {
            c.devices.clear();
            size_t start = 0;
            for (;;) {
                size_t end = value.find(',', start);
                c.devices.push_back(parse_int(value.substr(start, end - start)));
                if (end == std::string::npos) break;
                start = end + 1;
            }
        } else if (arg == "--max-batch") c.max_batch = parse_int(value);
        else if (arg == "--max-context") c.max_context = parse_int(value);
        else if (arg == "--prefill-chunk") c.prefill_chunk = parse_int(value);
        else if (arg == "--gpu-mem-util") c.gpu_mem_util = parse_float(value);
        else if (arg == "--gpu-reserve-gb") {
            c.gpu_reserve_gb = parse_float(value);
            if (c.gpu_reserve_gb < 0 || double(c.gpu_reserve_gb) * 1073741824.0 >= double(std::numeric_limits<size_t>::max()))
                throw std::runtime_error("invalid gpu reserve");
        }
        else if (arg == "--cpu-kv-gb") c.cpu_kv_gb = parse_float(value);
        else if (arg == "--cpu-tail-slots") c.cpu_tail_slots = parse_int(value);
        else if (arg == "--disk-kv-dir") c.disk_kv_dir = value;
        else if (arg == "--disk-kv-gb") c.disk_kv_gb = parse_float(value);
        else if (arg == "--disk-tail-slots") c.disk_tail_slots = parse_int(value);
        else if (arg == "--speculative") c.speculative = value;
        else if (arg == "--draft-model-dir") c.draft_model_dir = value;
        else if (arg == "--gamma") c.gamma = parse_int(value);
        else if (arg == "--tree-size") c.tree_size = parse_int(value);
        else if (arg == "--tree-tau") c.tree_tau = parse_float(value);
        else throw std::runtime_error("unknown server argument: " + arg);
    }
    if (c.speculative != "dfly2" && c.speculative != "none") throw std::runtime_error("invalid speculative mode");
    if (c.speculative == "dfly2" && (c.gamma < 1 || c.gamma > 7)) throw std::runtime_error("invalid linear draft configuration");
    if (c.speculative == "none") c.tree_size = 1;
    if (c.socket.empty() || c.model.empty() || (c.tp != 1 && c.tp != 2) ||
        c.devices.size() != static_cast<size_t>(c.tp) || c.devices[0] < 0 ||
        (c.tp == 2 && (c.devices[1] < 0 || c.devices[0] == c.devices[1])) ||
        c.max_batch <= 0 || c.max_batch > std::numeric_limits<int>::max() / 16 ||
        c.max_context <= 0 || c.prefill_chunk <= 0 || c.gpu_mem_util <= 0 ||
        c.gpu_mem_util > 1 || c.cpu_kv_gb < 0 || c.cpu_tail_slots < 0 ||
        c.disk_kv_gb < 0 || c.disk_tail_slots < 0 ||
        double(c.disk_kv_gb)*1073741824.0 >= double(std::numeric_limits<size_t>::max()) ||
        ((c.disk_kv_gb > 0 || c.disk_tail_slots > 0) && c.disk_kv_dir.empty()) ||
        c.tree_size < 0 || c.tree_size > 8 || c.tree_tau <= 0)
        throw std::runtime_error("invalid server configuration");
    return c;
}
}

#include "server_ipc.hpp"
#include "kv_cache.hpp"
#include "disk_kv.hpp"
#include "model.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstring>
#include <deque>
#include <functional>
#include <iostream>
#include <memory>
#include <mutex>
#include <thread>

namespace i2m {
namespace {
std::atomic<bool> g_stop_requested{false};
void stop_signal(int) { g_stop_requested.store(true); }

class WorkerPool {
    std::vector<std::unique_ptr<Inkling2Worker>> workers_;
    std::vector<std::thread> threads_;
    std::mutex mu_;
    std::condition_variable start_, done_;
    std::function<void(int, Inkling2Worker&)> task_;
    unsigned generation_ = 0;
    int remaining_ = 0;
    bool stopping_ = false;
    int single_device_ = -1;
    bool single_thread_ = false;
    std::exception_ptr error_;
public:
    explicit WorkerPool(const std::vector<int>& devices) {
        for (size_t i = 0; i < devices.size(); ++i) workers_.push_back(std::make_unique<Inkling2Worker>());
        if (devices.size() == 1) {
            single_device_ = devices[0]; single_thread_ = true;
            cudaError_t err = cudaSetDevice(single_device_);
            if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
            return;
        }
        try {
            for (size_t i = 0; i < devices.size(); ++i) threads_.emplace_back([this, i, dev=devices[i]] {
                unsigned seen = 0;
                cudaError_t device_error = cudaSetDevice(dev);
                for (;;) {
                    std::unique_lock lock(mu_);
                    start_.wait(lock, [&] { return stopping_ || generation_ != seen; });
                    if (stopping_) return;
                    seen = generation_;
                    auto task = task_;
                    lock.unlock();
                    try {
                        if (device_error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(device_error));
                        task(static_cast<int>(i), *workers_[i]);
                    } catch (...) { std::lock_guard guard(mu_); if (!error_) error_ = std::current_exception(); }
                    lock.lock();
                    if (--remaining_ == 0) done_.notify_one();
                }
            });
        } catch (...) { shutdown(); throw; }
    }
    void shutdown() {
        { std::lock_guard lock(mu_); stopping_ = true; }
        start_.notify_all();
        for (auto& t : threads_) if (t.joinable()) t.join();
    }
    ~WorkerPool() { shutdown(); }
    template<class F> void run_all(F f) {
        if (single_thread_) { f(0, *workers_[0]); return; }
        std::unique_lock lock(mu_);
        task_ = f; remaining_ = static_cast<int>(workers_.size()); error_ = nullptr; ++generation_;
        start_.notify_all();
        done_.wait(lock, [&] { return remaining_ == 0; });
        if (error_) std::rethrow_exception(error_);
    }
    Inkling2Worker& first() { return *workers_[0]; }
};
class HostCopyPool {
    struct Copy { void* dst; const void* src; size_t bytes; };
    std::mutex mutex_, serial_; std::condition_variable start_, done_;
    std::vector<std::thread> threads_; std::vector<Copy> jobs_;
    unsigned generation_=0; int remaining_=0; bool stopping_=false;
public:
    HostCopyPool() {
        try { for(int i=0;i<4;++i) threads_.emplace_back([this,i] {
            unsigned seen=0; std::unique_lock lock(mutex_);
            for(;;) { start_.wait(lock,[&]{return stopping_||seen!=generation_;}); if(stopping_) return; seen=generation_;
                lock.unlock();
                for(const auto& job:jobs_) { size_t begin=job.bytes*static_cast<size_t>(i)/4, end=job.bytes*static_cast<size_t>(i+1)/4; std::memcpy(static_cast<char*>(job.dst)+begin,static_cast<const char*>(job.src)+begin,end-begin); }
                lock.lock(); if(--remaining_==0) done_.notify_one();
            }
        }); } catch(...) { {std::lock_guard lock(mutex_); stopping_=true;} start_.notify_all(); for(auto& t:threads_) t.join(); throw; }
    }
    ~HostCopyPool() { {std::lock_guard lock(mutex_); stopping_=true;} start_.notify_all(); for(auto& t:threads_) t.join(); }
    void copy_many(const std::vector<std::pair<void*,const void*>>& jobs,size_t bytes) {
        std::lock_guard serial(serial_); std::unique_lock lock(mutex_); jobs_.clear(); for(auto [dst,src]:jobs) jobs_.push_back({dst,src,bytes});
        remaining_=4; ++generation_; start_.notify_all(); done_.wait(lock,[&]{return remaining_==0;});
    }
    void copy_striped(void* dst,const void* src,size_t bytes) { copy_many({{dst,src}},bytes); }
};
class AsyncTailCopier {
    HostCopyPool& copy_pool_;
    std::mutex mutex_;
    std::condition_variable cv_work_, cv_done_;
    void* active_dst_ = nullptr;
    const void* active_src_ = nullptr;
    size_t active_bytes_ = 0;
    bool busy_ = false, stopping_ = false;
    std::thread thread_;
public:
    explicit AsyncTailCopier(HostCopyPool& pool) : copy_pool_(pool), thread_([this] {
        std::unique_lock lock(mutex_);
        for (;;) {
            cv_work_.wait(lock, [&] { return busy_ || stopping_; });
            if (stopping_) return;
            void* dst = active_dst_;
            const void* src = active_src_;
            size_t n = active_bytes_;
            lock.unlock();
            copy_pool_.copy_striped(dst, src, n);
            lock.lock();
            busy_ = false;
            active_dst_ = nullptr;
            cv_done_.notify_all();
        }
    }) {}
    void wait() {
        std::unique_lock lock(mutex_);
        cv_done_.wait(lock, [&] { return !busy_; });
    }
    void wait_if(const void* ptr) {
        std::unique_lock lock(mutex_);
        cv_done_.wait(lock, [&] { return !busy_ || active_dst_ != ptr; });
    }
    void enqueue(void* dst, const void* src, size_t n) {
        std::unique_lock lock(mutex_);
        cv_done_.wait(lock, [&] { return !busy_; });
        active_dst_ = dst; active_src_ = src; active_bytes_ = n; busy_ = true;
        cv_work_.notify_one();
    }
    void shutdown() {
        {
            std::unique_lock lock(mutex_);
            cv_done_.wait(lock, [&] { return !busy_; });
            stopping_ = true;
        }
        cv_work_.notify_one();
        if (thread_.joinable()) thread_.join();
    }
    ~AsyncTailCopier() { shutdown(); }
};
struct HostBlockPool {
    std::mutex mutex;
    size_t max_pinned_bytes = 2ULL << 30;
    size_t pinned_bytes = 0;
    size_t min_pin_size = 0;
    std::unordered_map<size_t, std::vector<void*>> free_pinned;
    std::unordered_map<size_t, std::vector<void*>> free_pageable;
    std::unordered_map<void*, std::pair<size_t, bool>> meta;
    std::unordered_map<size_t, size_t> allocated;
    std::unordered_map<size_t, size_t> max_retained;
    void set_max_retained(size_t n,size_t cap) { std::lock_guard lock(mutex); max_retained[n]=cap; }
    std::condition_variable prewarm_cv;
    std::thread prewarm_thread;
    bool prewarm_stop = false;
    size_t prewarm_size = 0, prewarm_target = 0, prewarm_max = 0;
    void start_prewarm(size_t elem_size, size_t target_free, size_t max_total_elems) {
        prewarm_size = elem_size; prewarm_target = target_free; prewarm_max = max_total_elems;
        prewarm_thread = std::thread([this] {
            std::unique_lock lock(mutex);
            bool refilling = false;
            while (!prewarm_stop) {
                prewarm_cv.wait(lock, [&] {
                    return prewarm_stop || ((refilling || free_pageable[prewarm_size].size() < prewarm_target / 2) && allocated[prewarm_size] < prewarm_max);
                });
                if (prewarm_stop) break;
                refilling = true;
                // Refill to the target, but account for allocations made by alloc() too.
                for (size_t batch = 0; batch < 16 && !prewarm_stop &&
                     free_pageable[prewarm_size].size() < prewarm_target && allocated[prewarm_size] < prewarm_max; ++batch) {
                    ++allocated[prewarm_size]; // Reserve the slot while touching outside the lock.
                    lock.unlock();
                    void* p = nullptr;
                    if (posix_memalign(&p, 4096, (prewarm_size + 4095) & ~size_t(4095))) p = nullptr;
                    if (p) for (size_t off = 0; off < prewarm_size; off += 4096) static_cast<volatile char*>(p)[off] = 0;
                    lock.lock();
                    if (!p) {
                        --allocated[prewarm_size];
                        // Retry only after the pool changes, avoiding a busy loop on allocation failure.
                        if (!prewarm_stop) prewarm_cv.wait(lock);
                        break;
                    }
                    try {
                        meta.emplace(p, std::make_pair(prewarm_size, false));
                        try { free_pageable[prewarm_size].push_back(p); }
                        catch (...) { meta.erase(p); throw; }
                    } catch (...) {
                        std::free(p); --allocated[prewarm_size];
                        prewarm_stop = true;
                        break;
                    }
                }
                if (free_pageable[prewarm_size].size() >= prewarm_target || allocated[prewarm_size] >= prewarm_max) refilling = false;
            }
        });
    }
    void stop_prewarm() {
        { std::lock_guard<std::mutex> lock(mutex); prewarm_stop = true; }
        prewarm_cv.notify_one();
        if (prewarm_thread.joinable()) prewarm_thread.join();
    }
    void* alloc(size_t n) {
        std::lock_guard<std::mutex> lock(mutex);
        auto& fp = free_pinned[n];
        if (!fp.empty()) { void* p = fp.back(); fp.pop_back(); return p; }
        auto& fg = free_pageable[n];
        if (!fg.empty()) { void* p = fg.back(); fg.pop_back(); if (n == prewarm_size && fg.size() < prewarm_target / 2) prewarm_cv.notify_one(); return p; }
        if (n >= min_pin_size && pinned_bytes + n <= max_pinned_bytes) {
            void* p = nullptr;
            if (cudaHostAlloc(&p, n, cudaHostAllocPortable) == cudaSuccess) {
                pinned_bytes += n;
                meta.emplace(p, std::make_pair(n, true));
                ++allocated[n];
                return p;
            }
            cudaGetLastError();
        }
        void* p = nullptr;
        if (posix_memalign(&p, 4096, (n + 4095) & ~size_t(4095))) p = nullptr;
        if (!p) throw std::bad_alloc();
        meta.emplace(p, std::make_pair(n, false));
        ++allocated[n];
        return p;
    }
    void release(void* p) {
        std::lock_guard<std::mutex> lock(mutex);
        auto [n, is_pinned] = meta.at(p);
        auto cap=max_retained.find(n);
        if(cap!=max_retained.end() && allocated[n]>cap->second) {
            if(is_pinned) { cudaFreeHost(p); pinned_bytes-=n; } else std::free(p);
            meta.erase(p); --allocated[n];
        } else (is_pinned ? free_pinned[n] : free_pageable[n]).push_back(p);
    }
    ~HostBlockPool() {
        stop_prewarm();
        for (auto& [p, info] : meta) {
            if (info.second) cudaFreeHost(p);
            else std::free(p);
        }
    }
};
struct ActiveRequest {
    uint64_t id = 0;
    uint64_t peek_epoch = 0;
    int peek_match = 0;
    std::vector<uint64_t> prompt_hashes;
    std::vector<int32_t> prompt_tokens, stop_token_ids, target_prefill_tokens, committed_tokens;
    int max_tokens = 0, slot = -1, cached_tokens = 0, prefill_pos = 0, cur_pos = 0, emitted_tokens = 0;
    SamplingParams sampling;
    bool prefill_done_sent = false, resuming_preempted_decode = false, in_decode = false;
    int32_t cur_token = 0;
};
bool is_stop(const ActiveRequest& r, int32_t token) {
    return std::find(r.stop_token_ids.begin(), r.stop_token_ids.end(), token) != r.stop_token_ids.end();
}
}

int run_server(const ServerConfig& config) {
    g_stop_requested = false;
    std::signal(SIGINT, stop_signal); std::signal(SIGTERM, stop_signal); std::signal(SIGPIPE, SIG_IGN);
    try {
        const SpecMode spec_mode = config.speculative == "dfly2" ? SpecMode::DFly2 : SpecMode::None;
        int dfly2_fixed_k = 0;
        float dfly2_serving_tau = config.tree_tau;
        if (spec_mode == SpecMode::DFly2) {
            if (const char* fixed = std::getenv("I2M_DFLY2_SERVE_FIXED_K"); fixed && *fixed) {
                dfly2_fixed_k = parse_int(fixed);
                if (dfly2_fixed_k < 0 || dfly2_fixed_k > 8) throw std::runtime_error("invalid I2M_DFLY2_SERVE_FIXED_K");
            }
            if (const char* override_tau = std::getenv("I2M_DFLY2_SERVE_TAU"); override_tau && *override_tau) {
                dfly2_serving_tau = parse_float(override_tau);
                if (dfly2_serving_tau <= 0.f) throw std::runtime_error("invalid I2M_DFLY2_SERVE_TAU");
            }
        }
        const std::string draft_dir = spec_mode == SpecMode::DFly2 && config.draft_model_dir.empty() ? resolve_dfly2_model_dir(config.model) : config.draft_model_dir;
        const int max_tok = std::max(config.prefill_chunk, config.max_batch * Inkling2Worker::kMaxTreeSize);
        DualGpuComm comm;
        struct CommGuard { DualGpuComm& c; bool active = false; ~CommGuard() { if (active) c.destroy(); } } comm_guard{comm};
        if (config.tp == 2) {
            comm.init(config.devices[0], config.devices[1], static_cast<size_t>(max_tok) * 2304 * sizeof(__nv_bfloat16));
            comm_guard.active = true;
        }
        WorkerPool pool(config.devices);
        int32_t* bt[2]{}; std::vector<cudaEvent_t> events[2]; std::vector<unsigned> generations(config.max_batch);
        cudaEvent_t prefill_ev[2]{}, decode_ev[2]{};
        struct Guard {
            WorkerPool& pool; int32_t** bt; std::vector<cudaEvent_t>* events; cudaEvent_t* prefill_ev; cudaEvent_t* decode_ev; char* tail_stage = nullptr; char* disk_stage[2]{}; char* part_stage = nullptr;
            ~Guard() {
                if (tail_stage) cudaFreeHost(tail_stage);
                for(auto p:disk_stage) if(p) cudaFreeHost(p);
                if(part_stage) cudaFreeHost(part_stage);
                try { pool.run_all([&](int r, Inkling2Worker& w) { if (!r) { for (int k = 0; k < 2; ++k) { if (prefill_ev[k]) cudaEventDestroy(prefill_ev[k]); if (decode_ev[k]) cudaEventDestroy(decode_ev[k]); } } for(auto e:events[r]) if(e) cudaEventDestroy(e); if (bt[r]) cudaFreeHost(bt[r]); w.destroy(); }); } catch (...) {}
            }
        } guard{pool, bt, events, prefill_ev, decode_ev};
        pool.run_all([&](int r, Inkling2Worker& w) { w.spec_mode = spec_mode; w.draft_model_dir = draft_dir; w.dfly2_gamma = config.gamma; w.init(config.model, config.devices[r], config.tp, r, config.tp == 2 ? &comm : nullptr, config.max_batch, config.max_context, max_tok, -1); w.cublas.enable_autotune = false; w.det_w2 = false; });
        size_t free_blocks[2]{};
        const size_t reserve_bytes = (config.gpu_reserve_gb >= 0.0f) ? static_cast<size_t>(double(config.gpu_reserve_gb) * 1024.0 * 1024.0 * 1024.0) : (3ULL << 30);
        pool.run_all([&](int r, Inkling2Worker& w) { free_blocks[r] = w.estimate_free_kv_blocks(config.gpu_mem_util, reserve_bytes); });
        size_t min_blocks = free_blocks[0];
        if (config.tp == 2) min_blocks = std::min(min_blocks, free_blocks[1]);
        if (min_blocks < 64 || min_blocks > static_cast<size_t>(std::numeric_limits<int>::max())) throw std::runtime_error("invalid available GPU KV block count");
        int blocks = static_cast<int>(min_blocks);
        pool.run_all([&](int, Inkling2Worker& w) { w.allocate_kv_pool(blocks); });
        const size_t block_bytes = pool.first().kv_block_bytes(), tail_bytes = pool.first().tail_snapshot_bytes();
        const int max_blocks = pool.first().max_blocks_per_seq, vocab = pool.first().cfg.unpadded_vocab_size;
        pool.run_all([&](int r, Inkling2Worker&) {
            CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&bt[r]), static_cast<size_t>(config.max_batch) * 4 * max_blocks * sizeof(int32_t), cudaHostAllocDefault));
        });
        pool.run_all([&](int r, Inkling2Worker&) { events[r].resize(static_cast<size_t>(config.max_batch)*4); for(auto& e:events[r]) CUDA_CHECK(cudaEventCreateWithFlags(&e,cudaEventDisableTiming)); if (!r) { for (int k = 0; k < 2; ++k) { CUDA_CHECK(cudaEventCreate(&prefill_ev[k])); CUDA_CHECK(cudaEventCreate(&decode_ev[k])); } } });
        CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&guard.tail_stage), tail_bytes * static_cast<size_t>(config.tp), cudaHostAllocPortable));
        HostBlockPool host_pool;
        host_pool.min_pin_size = tail_bytes * static_cast<size_t>(config.tp);
        host_pool.max_pinned_bytes = 0;
        HostCopyPool host_copy;
        AsyncTailCopier tail_copier(host_copy);
        size_t bbytes=block_bytes*static_cast<size_t>(config.tp), tbytes=tail_bytes*static_cast<size_t>(config.tp);
        size_t disk_blocks=static_cast<size_t>((double(config.disk_kv_gb)*1073741824.0)/double(bbytes));
        size_t raw_cpu_blocks=static_cast<size_t>((double(config.cpu_kv_gb)*1024*1024*1024)/double(bbytes));
        size_t raw_cpu_tails=static_cast<size_t>(config.cpu_tail_slots);
        size_t stage_blocks=(raw_cpu_blocks || disk_blocks)?64:0;
        if(disk_blocks || config.disk_tail_slots) stage_blocks+=1;
        size_t usable_cpu_blocks=raw_cpu_blocks>stage_blocks?raw_cpu_blocks-stage_blocks:0;
        size_t usable_cpu_tails=raw_cpu_tails>1?raw_cpu_tails-1:0;
        size_t inflight_blocks=0,inflight_tails=0;
        std::unique_ptr<DiskKvStore> disk_store;
        if(disk_blocks || config.disk_tail_slots) {
            if(disk_blocks) inflight_blocks=usable_cpu_blocks>=3?std::clamp<size_t>(usable_cpu_blocks/5,1,512):1;
            if(config.disk_tail_slots) inflight_tails=usable_cpu_tails>=3?std::clamp<size_t>(usable_cpu_tails/5,1,4):1;
            disk_store=std::make_unique<DiskKvStore>(config.disk_kv_dir,bbytes,disk_blocks,tbytes,config.disk_tail_slots,8,inflight_blocks,inflight_tails);
            CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&guard.part_stage),bbytes,cudaHostAllocPortable));
        }
        size_t block_write_reserve=disk_blocks?inflight_blocks+1:0;
        size_t tail_write_reserve=config.disk_tail_slots?inflight_tails+1:0;
        size_t cpu_blocks=usable_cpu_blocks>block_write_reserve?usable_cpu_blocks-block_write_reserve:0;
        size_t cpu_tails=usable_cpu_tails>tail_write_reserve?usable_cpu_tails-tail_write_reserve:0;
        if(cpu_blocks || disk_blocks) for(auto& p:guard.disk_stage) CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&p),32*bbytes,cudaHostAllocPortable));
        KvTransferOps ops;
        const bool prof_on = std::getenv("I2M_PROFILE") != nullptr;
        struct Prof {
            double prefill_ms=0, decode_ms=0, cpu_d2h_ms=0, cpu_h2d_ms=0, disk_blk_rd_ms=0, disk_tail_rd_ms=0, disk_wr_q_ms=0;
            double tail_d2h_ms=0, tail_h2d_ms=0, acquire_ms=0, save_cp_ms=0, commit_ms=0, peek_ms=0, idle_ms=0;
            uint64_t cpu_d2h_blks=0, cpu_h2d_blks=0, disk_rd_blks=0, tail_d2h_n=0, tail_h2d_n=0, disk_tail_rd_n=0;
            static double now_ms() { return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
        } prof;
        ops.alloc_host=[&](size_t n) { return host_pool.alloc(n); };
        ops.free_host=[&](void* p) { tail_copier.wait_if(p); host_pool.release(p); };
        ops.block_d2h = [&](int b, void* dst) { double t0=prof_on?Prof::now_ms():0; pool.run_all([&](int r, Inkling2Worker& w) { w.copy_kv_block_d2h(b,static_cast<char*>(dst)+r*block_bytes); CUDA_CHECK(cudaStreamSynchronize(w.stream)); }); if(prof_on){prof.cpu_d2h_ms+=Prof::now_ms()-t0; ++prof.cpu_d2h_blks;} };
        ops.block_h2d = [&](int b, const void* src) { double t0=prof_on?Prof::now_ms():0; pool.run_all([&](int r, Inkling2Worker& w) { w.copy_kv_block_h2d(b,static_cast<const char*>(src)+r*block_bytes); CUDA_CHECK(cudaStreamSynchronize(w.stream)); }); if(prof_on){prof.cpu_h2d_ms+=Prof::now_ms()-t0; ++prof.cpu_h2d_blks;} };
        ops.blocks_d2h_batch = [&](const auto& batch) {
            double t0=prof_on?Prof::now_ms():0; size_t prev_start=0,prev_n=0,prev_chunk=0;
            for(size_t start=0,chunk=0;start<batch.size();start+=32,++chunk) {
                size_t n=std::min<size_t>(32,batch.size()-start); char* stage=guard.disk_stage[chunk%2];
                pool.run_all([&](int r,Inkling2Worker& w){for(size_t j=0;j<n;++j) w.copy_kv_block_d2h(batch[start+j].first,stage+j*bbytes+r*block_bytes);});
                if(prev_n) { std::vector<std::pair<void*,const void*>> copies; for(size_t j=0;j<prev_n;++j) copies.emplace_back(batch[prev_start+j].second,guard.disk_stage[prev_chunk%2]+j*bbytes); host_copy.copy_many(copies,bbytes); }
                pool.run_all([&](int,Inkling2Worker& w){CUDA_CHECK(cudaStreamSynchronize(w.stream));});
                prev_start=start; prev_n=n; prev_chunk=chunk;
            }
            if(prev_n) { std::vector<std::pair<void*,const void*>> copies; for(size_t j=0;j<prev_n;++j) copies.emplace_back(batch[prev_start+j].second,guard.disk_stage[prev_chunk%2]+j*bbytes); host_copy.copy_many(copies,bbytes); }
            if(prof_on){prof.cpu_d2h_ms+=Prof::now_ms()-t0; prof.cpu_d2h_blks+=batch.size();}
        };
        ops.blocks_h2d_batch = [&](const auto& batch) {
            double t0=prof_on?Prof::now_ms():0; bool pending=false;
            for(size_t start=0,chunk=0;start<batch.size();start+=32,++chunk) {
                size_t n=std::min<size_t>(32,batch.size()-start); char* stage=guard.disk_stage[chunk%2];
                std::vector<std::pair<void*,const void*>> copies; for(size_t j=0;j<n;++j) copies.emplace_back(stage+j*bbytes,batch[start+j].second); host_copy.copy_many(copies,bbytes);
                if(pending) pool.run_all([&](int,Inkling2Worker& w){CUDA_CHECK(cudaStreamSynchronize(w.stream));});
                pool.run_all([&](int r,Inkling2Worker& w){for(size_t j=0;j<n;++j) w.copy_kv_block_h2d(batch[start+j].first,stage+j*bbytes+r*block_bytes);}); pending=true;
            }
            if(pending) pool.run_all([&](int,Inkling2Worker& w){CUDA_CHECK(cudaStreamSynchronize(w.stream));});
            if(prof_on){prof.cpu_h2d_ms+=Prof::now_ms()-t0; prof.cpu_h2d_blks+=batch.size();}
        };
        ops.block_partial_h2d = [&](int b, const void* src, int) { ops.block_h2d(b, src); };
        ops.block_d2d = [&](int d, int s) { pool.run_all([&](int, Inkling2Worker& w) { w.copy_kv_block_d2d(d,s); }); };
        ops.block_partial_d2d = [&](int d, int s, int n) { pool.run_all([&](int, Inkling2Worker& w) { w.copy_kv_block_partial_d2d(d,s,n); }); };
        ops.tail_d2h = [&](int s, void* dst) { double t0=prof_on?Prof::now_ms():0; tail_copier.wait(); pool.run_all([&](int r, Inkling2Worker& w) { w.snapshot_slot_tail_d2h(s,guard.tail_stage+static_cast<size_t>(r)*tail_bytes); CUDA_CHECK(cudaStreamSynchronize(w.stream)); }); tail_copier.enqueue(dst, guard.tail_stage, tail_bytes * static_cast<size_t>(config.tp)); if(prof_on){prof.tail_d2h_ms+=Prof::now_ms()-t0; ++prof.tail_d2h_n;} };
        ops.tail_h2d = [&](int s, const void* src) { double t0=prof_on?Prof::now_ms():0; tail_copier.wait(); host_copy.copy_striped(guard.tail_stage,src,tbytes); pool.run_all([&](int r, Inkling2Worker& w) { w.restore_slot_tail_h2d(s,guard.tail_stage+r*tail_bytes); CUDA_CHECK(cudaStreamSynchronize(w.stream)); }); if(prof_on){prof.tail_h2d_ms+=Prof::now_ms()-t0; ++prof.tail_h2d_n;} };
        ops.tail_d2d = [&](int d, int s) { pool.run_all([&](int, Inkling2Worker& w) { w.copy_slot_tail_d2d(d,s); }); };
        ops.reset_slot = [&](int s) { pool.run_all([&](int, Inkling2Worker& w) { w.reset_slot_state(s); }); };
        ops.set_block_table = [&](int s, const int32_t* p, int n) { unsigned generation=generations[s]++; size_t idx=static_cast<size_t>(s)*4+generation%4; pool.run_all([&](int r, Inkling2Worker& w) { if(generation>=4) CUDA_CHECK(cudaEventSynchronize(events[r][idx])); int32_t* dst=bt[r]+idx*max_blocks; if(n) std::copy_n(p,n,dst); w.set_slot_block_table(s,dst,n); CUDA_CHECK(cudaEventRecord(events[r][idx],w.stream)); }); };
        if(disk_store) {
            ops.disk_alloc_block=[&]{return disk_store->alloc_block_slot();};
            ops.disk_free_block=[&](int s){disk_store->free_block_slot(s);};
            ops.disk_write_block_async=[&](int s,void* p,std::function<void(void*)> release){double t0=prof_on?Prof::now_ms():0; disk_store->write_block_async(s,p,std::move(release)); if(!cpu_blocks) disk_store->wait_block(s); if(prof_on) prof.disk_wr_q_ms+=Prof::now_ms()-t0;};
            ops.disk_alloc_tail=[&]{return disk_store->alloc_tail_slot();};
            ops.disk_free_tail=[&](int s){disk_store->free_tail_slot(s);};
            ops.disk_write_tail_async=[&](int s,void* t,void* p,std::function<void(void*)> release){double t0=prof_on?Prof::now_ms():0; tail_copier.wait_if(t); disk_store->write_tail_async(s,t,p,std::move(release)); if(!cpu_tails) disk_store->wait_tail(s); if(prof_on) prof.disk_wr_q_ms+=Prof::now_ms()-t0;};
            ops.blocks_disk_to_gpu_batch=[&](const std::vector<std::pair<int,int>>& jobs) {
                double t0=prof_on?Prof::now_ms():0;
                bool pending=false;
                for(size_t start=0, chunk=0;start<jobs.size();start+=32,++chunk) {
                    size_t n=std::min<size_t>(32,jobs.size()-start); char* stage=guard.disk_stage[chunk%2];
                    std::vector<std::pair<int,void*>> reads; for(size_t j=0;j<n;++j) reads.emplace_back(jobs[start+j].second,stage+j*bbytes);
                    bool ok=disk_store->read_blocks_batch(reads);
                    if(pending) pool.run_all([&](int,Inkling2Worker& w){CUDA_CHECK(cudaStreamSynchronize(w.stream));});
                    if(!ok) return false;
                    pool.run_all([&](int r,Inkling2Worker& w){for(size_t j=0;j<n;++j) w.copy_kv_block_h2d(jobs[start+j].first,stage+j*bbytes+r*block_bytes);}); pending=true;
                }
                if(pending) pool.run_all([&](int,Inkling2Worker& w){CUDA_CHECK(cudaStreamSynchronize(w.stream));});
                if(prof_on){prof.disk_blk_rd_ms+=Prof::now_ms()-t0; prof.disk_rd_blks+=jobs.size();}
                return true;
            };
            ops.tail_disk_to_gpu=[&](int slot,int disk,int partial,int) {
                double t0=prof_on?Prof::now_ms():0;
                tail_copier.wait(); if(!disk_store->read_tail(disk,guard.tail_stage,partial>=0?guard.part_stage:nullptr)) return false;
                pool.run_all([&](int r,Inkling2Worker& w){w.restore_slot_tail_h2d(slot,guard.tail_stage+r*tail_bytes); if(partial>=0) w.copy_kv_block_h2d(partial,guard.part_stage+r*block_bytes); CUDA_CHECK(cudaStreamSynchronize(w.stream));});
                if(prof_on){prof.disk_tail_rd_ms+=Prof::now_ms()-t0; ++prof.disk_tail_rd_n;}
                return true;
            };
        }
        const int max_ctx = std::min(config.max_context, blocks * 32);
        KvCacheConfig kc; kc.tp_size=config.tp; kc.max_batch=config.max_batch; kc.max_context=max_ctx; kc.num_gpu_blocks=blocks; kc.kv_block_bytes=block_bytes; kc.tail_snapshot_bytes=tail_bytes;
        kc.max_cpu_blocks=cpu_blocks; kc.max_cpu_tail_slots=cpu_tails; kc.max_disk_blocks=disk_blocks; kc.max_disk_tail_slots=config.disk_tail_slots;
        size_t retain_blocks=cpu_blocks?usable_cpu_blocks:0, retain_tails=cpu_tails?usable_cpu_tails:0;
        if(bbytes==tbytes) host_pool.set_max_retained(bbytes,retain_blocks+retain_tails);
        else { host_pool.set_max_retained(bbytes,retain_blocks); host_pool.set_max_retained(tbytes,retain_tails); }
        if(kc.max_cpu_blocks) host_pool.start_prewarm(bbytes,64,kc.max_cpu_blocks);
        KvPrefixCacheManager kv(kc, ops);
        ServerIpc ipc;
        IpcReadyInfo ready; ready.model=config.model; ready.max_batch=config.max_batch; ready.max_context=max_ctx; ready.gpu_kv_blocks=blocks; ready.gpu_kv_tokens=int64_t(blocks)*32; ready.cpu_kv_blocks=kc.max_cpu_blocks;
        ipc.start(config.socket,ready);
        std::cerr << "Serving devices"; for (int d:config.devices) std::cerr << ' ' << d;
        std::cerr << "; KV=FP8";
        if(disk_store) std::cerr << "; Disk KV blocks=" << disk_blocks << " tails=" << config.disk_tail_slots;
        std::cerr << "; GPU KV blocks=" << blocks << " tokens=" << ready.gpu_kv_tokens << "; CPU blocks=" << kc.max_cpu_blocks << " tails=" << kc.max_cpu_tail_slots << "; batch=" << config.max_batch << " context=" << max_ctx << "; spec=" << config.speculative << "; socket=" << config.socket << '\n';
        using Req = std::shared_ptr<ActiveRequest>;
        std::deque<Req> waiting, preempted;
        std::vector<Req> active;
        uint64_t generated=0, steps=0, preemptions=0; int64_t accepted_total=0;
        double ema_prefill_work=0.0, ema_prefill_s=0.0, ema_decode_stream_toks=0.0, ema_decode_s=0.0;
        double pending_prefill_work=0.0; bool prefill_ev_pending=false;
        auto harvest_prefill_timing = [&] {
            if (!prefill_ev_pending) return;
            cudaSetDevice(config.devices[0]);
            cudaError_t st = cudaEventQuery(prefill_ev[1]);
            if (st == cudaErrorNotReady) return;
            if (st == cudaSuccess) {
                float ms = 0.0f;
                if (cudaEventElapsedTime(&ms, prefill_ev[0], prefill_ev[1]) == cudaSuccess && ms > 0.0f) {
                    double dt_s = double(ms) * 1e-3;
                    double decay = std::exp(-dt_s / 30.0);
                    ema_prefill_work = ema_prefill_work * decay + pending_prefill_work;
                    ema_prefill_s = ema_prefill_s * decay + dt_s;
                }
            }
            prefill_ev_pending = false;
        };
        int large_cold_skips = 0, head_skips = 0;
        bool shutdown=false;
        const int admit_watermark = std::max(64, (blocks * 92) / 100);
        auto projected_blocks = [&](const ActiveRequest& r) {
            int len = r.in_decode ? r.cur_pos : static_cast<int>(r.target_prefill_tokens.size());
            return (len + 256 + 31) / 32;
        };
        auto remove_active = [&](const Req& r) { active.erase(std::remove(active.begin(),active.end(),r),active.end()); };
        auto cancel = [&](const Req& r) { if (r->slot>=0) { kv.release_slot(r->slot,r->committed_tokens,0,false); r->slot=-1; } };
        auto done = [&](const Req& r, const char* reason) { ipc.send_done(r->id,reason,static_cast<int>(r->prompt_tokens.size()),r->cached_tokens,r->emitted_tokens,ema_decode_s>0.05?ema_decode_stream_toks/ema_decode_s:0.0); };
        auto commands = [&](bool idle) {
            std::vector<IpcCommand> cmds; if (idle) ipc.wait_for_commands(cmds,5); else ipc.drain_commands(cmds);
            for (auto& c:cmds) {
                if (c.type==IpcCommandType::Shutdown) { shutdown=true; break; }
                if (c.type==IpcCommandType::ClientDisconnected) { for (auto& r:active) cancel(r); active.clear(); waiting.clear(); preempted.clear(); continue; }
                if (c.type==IpcCommandType::Cancel) {
                    auto eraseq=[&](std::deque<Req>& q) { for (auto it=q.begin(); it!=q.end();) { if ((*it)->id==c.id) { done(*it,"cancelled"); it=q.erase(it); } else ++it; } };
                    eraseq(waiting); eraseq(preempted);
                    for (auto it=active.begin();it!=active.end();) { if ((*it)->id==c.id) { cancel(*it); done(*it,"cancelled"); it=active.erase(it); } else ++it; } continue;
                }
                if (c.type==IpcCommandType::Stats) {
                    auto s=kv.stats(); IpcStatsPayload p; for (auto& r:active) (r->in_decode?p.active_decode:p.active_prefill)++;
                    p.waiting=static_cast<int>(waiting.size()+preempted.size()); p.gpu_blocks_active=s.gpu_blocks_active; p.gpu_blocks_cached=s.gpu_blocks_cached; p.gpu_blocks_free=s.gpu_blocks_free; p.gpu_blocks_total=s.gpu_blocks_total; p.cpu_blocks_cached=s.cpu_blocks_cached; p.cpu_blocks_max=s.cpu_blocks_max; p.cpu_tails_cached=s.cpu_tails_cached; p.cpu_tails_max=s.cpu_tails_max; p.disk_blocks_cached=s.disk_blocks_cached; p.disk_blocks_max=s.disk_blocks_max; p.disk_tails_cached=s.disk_tails_cached; p.disk_tails_max=s.disk_tails_max; p.disk_block_restores=s.disk_block_restores; p.disk_tail_restores=s.disk_tail_restores; p.disk_evictions=s.disk_evictions; p.prefix_hits=s.prefix_hits; p.prefix_misses=s.prefix_misses; p.cpu_block_restores=s.cpu_block_restores; p.cpu_tail_restores=s.cpu_tail_restores; p.cached_tokens_total=s.total_matched_tokens; p.prompt_tokens_total=s.total_prompt_tokens; p.gen_tokens_total=generated; p.mean_accept_len=steps?double(accepted_total)/steps:1.0; ipc.send_stats(p); continue;
                }
                if (c.type!=IpcCommandType::Submit) continue;
                if (!c.parse_error.empty()) { ipc.send_error(c.id,c.parse_error); continue; }
                if (c.tokens.empty() || c.tokens.size()>=static_cast<size_t>(max_ctx) || c.max_tokens<1 || !std::isfinite(c.temperature) || c.temperature<0 || !std::isfinite(c.top_p) || c.top_p<=0 || c.top_p>1 || std::any_of(c.tokens.begin(),c.tokens.end(),[&](int32_t t){return t<0||t>=vocab;})) { ipc.send_error(c.id,"invalid request parameters"); continue; }
                auto r=std::make_shared<ActiveRequest>(); r->id=c.id; r->prompt_tokens=std::move(c.tokens); KvPrefixCacheManager::compute_prefix_hashes(r->prompt_tokens,r->prompt_hashes); r->max_tokens=c.max_tokens; r->sampling={c.temperature,c.top_p,c.seed}; r->stop_token_ids=std::move(c.stop_token_ids); waiting.push_back(r);
            }
        };
        auto capacity = [&](const Req& r, int required) {
            while (!kv.ensure_slot_capacity(r->slot,required)) {
                Req victim;
                for (auto& v:active) if (v!=r && (!victim || ((!v->in_decode && !v->resuming_preempted_decode) && (victim->in_decode || victim->resuming_preempted_decode)) || ((v->in_decode || v->resuming_preempted_decode)==(victim->in_decode || victim->resuming_preempted_decode) && v->id>victim->id))) victim=v;
                if (!victim) return false;
                kv.preempt_slot_to_cpu(victim->slot,victim->committed_tokens,static_cast<int>(victim->committed_tokens.size())); victim->slot=-1; remove_active(victim);
                ++preemptions;
                std::cerr << "[i2m_server] preempted req=" << victim->id << " total_preemptions=" << preemptions << '\n';
                if (victim->resuming_preempted_decode) victim->committed_tokens=victim->target_prefill_tokens;
                if (victim->in_decode || victim->resuming_preempted_decode) { victim->in_decode=false; victim->resuming_preempted_decode=true; preempted.push_back(victim); }
                else { victim->prefill_pos=0; victim->committed_tokens.clear(); waiting.push_front(victim); }
            }
            return true;
        };
        while (!shutdown && !g_stop_requested.load()) {
            double t_idle0 = prof_on && active.empty() && waiting.empty() && preempted.empty() ? Prof::now_ms() : 0;
            commands(active.empty() && waiting.empty() && preempted.empty());
            if (t_idle0 > 0) prof.idle_ms += Prof::now_ms() - t_idle0;
            if (shutdown || g_stop_requested.load()) break;
            int active_projected = 0;
            for (auto& a : active) active_projected += projected_blocks(*a);
            while (active.size()<static_cast<size_t>(config.max_batch) && (!preempted.empty() || !waiting.empty())) {
                bool resume=!preempted.empty(); auto& q=resume?preempted:waiting;
                size_t pick_idx = 0;
                bool picked_warm = false;
                if (!resume) {
                    auto fits = [&](const Req& cand) {
                        int cand_blocks = (static_cast<int>(cand->prompt_tokens.size()) + 256 + 31) / 32;
                        return active.empty() || active_projected + cand_blocks <= admit_watermark;
                    };
                    const int max_head_skips = std::max(24, config.max_batch * 2);
                    if (head_skips >= max_head_skips) {
                        if (!fits(q[0])) break;
                        pick_idx = 0;
                    } else {
                        size_t best_warm = q.size(), first_cold = q.size(), first_cold_fit = q.size();
                        int best_delta = std::numeric_limits<int>::max();
                        size_t scan = std::min<size_t>(q.size(), 96);
                        for (size_t i = 0; i < scan; ++i) {
                            if (q[i]->peek_epoch != kv.epoch()) {
                                double tp0 = prof_on ? Prof::now_ms() : 0;
                                q[i]->peek_match = kv.peek_match_length_hashed(q[i]->prompt_tokens,q[i]->prompt_hashes);
                                q[i]->peek_epoch = kv.epoch();
                                if (prof_on) prof.peek_ms += Prof::now_ms() - tp0;
                            }
                            int m = q[i]->peek_match;
                            if (m > 0) {
                                int delta = static_cast<int>(q[i]->prompt_tokens.size()) - m;
                                if (fits(q[i]) && delta < best_delta) { best_delta = delta; best_warm = i; }
                            } else {
                                if (first_cold == q.size()) first_cold = i;
                                if (first_cold_fit == q.size() && fits(q[i])) first_cold_fit = i;
                            }
                        }
                        if (best_warm < q.size()) { pick_idx = best_warm; picked_warm = true; }
                        else if (first_cold < q.size() && first_cold_fit == first_cold) pick_idx = first_cold;
                        else if (first_cold_fit < q.size() && large_cold_skips < 4) pick_idx = first_cold_fit;
                        else break;
                    }
                } else {
                    int cand_blocks = (q[0]->cur_pos + 256 + 31) / 32;
                    if (!active.empty() && active_projected + cand_blocks > admit_watermark) break;
                }
                Req r = q[pick_idx];
                std::vector<int32_t> lookup=resume?r->committed_tokens:r->prompt_tokens;
                if (resume) lookup.push_back(r->cur_token);
                int initial=std::min(static_cast<int>(resume?r->committed_tokens.size():r->prompt_tokens.size()),config.prefill_chunk);
                double ta0 = prof_on ? Prof::now_ms() : 0;
                auto a=resume ? kv.acquire_slot_for_prompt(lookup,initial) : kv.acquire_slot_for_prompt_hashed(lookup,r->prompt_hashes,initial);
                if (prof_on) prof.acquire_ms += Prof::now_ms() - ta0;
                if (!a.ok) { if (active.empty()) { ipc.send_error(r->id,"insufficient KV capacity"); q.erase(q.begin()+pick_idx); } break; }
                q.erase(q.begin()+pick_idx);
                if (!resume) {
                    if (pick_idx == 0) { head_skips = 0; large_cold_skips = 0; }
                    else {
                        ++head_skips;
                        if (!picked_warm) ++large_cold_skips;
                    }
                }
                r->slot=a.slot;
                if (resume) {
                    if (a.matched_tokens==r->cur_pos) { r->in_decode=true; r->resuming_preempted_decode=false; }
                    else { r->in_decode=false; r->resuming_preempted_decode=true; r->target_prefill_tokens=r->committed_tokens; r->prefill_pos=a.matched_tokens; r->committed_tokens.resize(a.matched_tokens); }
                } else { r->cached_tokens=a.matched_tokens; r->prefill_pos=a.matched_tokens; r->target_prefill_tokens=r->prompt_tokens; r->committed_tokens.assign(r->prompt_tokens.begin(),r->prompt_tokens.begin()+a.matched_tokens); }
                active.push_back(r);
                active_projected += projected_blocks(*r);
            }
            std::vector<Req> candidates;
            for (auto& r:active) if (!r->in_decode) candidates.push_back(r);
            auto rem = [](const Req& r) { return static_cast<int>(r->target_prefill_tokens.size()) - r->prefill_pos; };
            auto tier = [&](const Req& r) {
                if (r->cached_tokens > 0 && rem(r) <= config.prefill_chunk) return 0;
                if (r->prefill_pos > r->cached_tokens) return 1;
                if (rem(r) <= config.prefill_chunk) return 2;
                return 3;
            };
            std::sort(candidates.begin(),candidates.end(),[&](const Req& a,const Req& b) {
                int ta=tier(a), tb=tier(b);
                if (ta != tb) return ta < tb;
                return ta == 3 ? (a->id < b->id) : (rem(a) < rem(b));
            });
            std::vector<PrefillItem> items; std::vector<Req> packed; int budget=config.prefill_chunk;
            for (auto& r:candidates) {
                if (!budget || r->slot<0) continue;
                int rem=static_cast<int>(r->target_prefill_tokens.size())-r->prefill_pos, take=std::min(rem,budget);
                if (take<=0) continue;
                if (!capacity(r,r->prefill_pos+take)) { ipc.send_error(r->id,"insufficient KV capacity"); cancel(r); remove_active(r); continue; }
                // A prior packed request may have been preempted; remove it before submission.
                for (size_t i=0;i<packed.size();) { if (packed[i]->slot<0) { budget+=items[i].num_tokens; packed.erase(packed.begin()+i); items.erase(items.begin()+i); } else ++i; }
                items.push_back({r->slot,r->prefill_pos,r->target_prefill_tokens.data()+r->prefill_pos,take,take==rem,r->sampling}); packed.push_back(r); budget-=take;
            }
            for (size_t i=0;i<packed.size();) { if (packed[i]->slot<0) { packed.erase(packed.begin()+i); items.erase(items.begin()+i); } else ++i; }
            if (!items.empty()) {
                harvest_prefill_timing();
                bool record_pre = !prefill_ev_pending;
                std::vector<int32_t> first;
                double tpr0 = prof_on ? Prof::now_ms() : 0;
                pool.run_all([&](int rank, Inkling2Worker& w) {
                    if (!rank && record_pre) CUDA_CHECK(cudaEventRecord(prefill_ev[0], w.stream));
                    std::vector<int32_t> result; w.serving_prefill_chunk(items,result);
                    if (!rank) {
                        if (record_pre) CUDA_CHECK(cudaEventRecord(prefill_ev[1], w.stream));
                        first=std::move(result);
                    }
                });
                if (prof_on) prof.prefill_ms += Prof::now_ms() - tpr0;
                if (record_pre) {
                    pending_prefill_work = 0.0;
                    for (const auto& it : items) pending_prefill_work += double(it.num_tokens) * (1.0 + double(it.start_pos + it.num_tokens) / 524288.0);
                    prefill_ev_pending = true;
                }
                harvest_prefill_timing();
                for (size_t i=0;i<packed.size();++i) {
                    auto r=packed[i]; int take=items[i].num_tokens;
                    r->committed_tokens.insert(r->committed_tokens.end(),r->target_prefill_tokens.begin()+r->prefill_pos,r->target_prefill_tokens.begin()+r->prefill_pos+take); r->prefill_pos+=take;
                    double tc0 = prof_on ? Prof::now_ms() : 0;
                    kv.commit_full_blocks(r->slot,r->committed_tokens,r->prefill_pos);
                    if (prof_on) prof.commit_ms += Prof::now_ms() - tc0;
                    if (r->prefill_pos!=static_cast<int>(r->target_prefill_tokens.size())) continue;
                    if (r->resuming_preempted_decode) { r->resuming_preempted_decode=false; r->in_decode=true; continue; }
                    double ts0 = prof_on ? Prof::now_ms() : 0;
                    kv.save_prefill_checkpoint(r->slot,r->prompt_tokens);
                    if (prof_on) prof.save_cp_ms += Prof::now_ms() - ts0;
                    ipc.send_prefill_done(r->id,static_cast<int>(r->prompt_tokens.size()),r->cached_tokens,ema_prefill_s>0.05?ema_prefill_work/ema_prefill_s:0.0); r->prefill_done_sent=true;
                    int32_t tok=first[i]; ipc.send_tokens(r->id,{tok}); r->emitted_tokens=1; ++generated;
                    if (is_stop(*r,tok) || r->emitted_tokens>=r->max_tokens) { kv.release_slot(r->slot,r->committed_tokens,static_cast<int>(r->committed_tokens.size()),true); r->slot=-1; done(r,is_stop(*r,tok)?"stop":"length"); remove_active(r); }
                    else { r->in_decode=true; r->cur_token=tok; r->cur_pos=static_cast<int>(r->prompt_tokens.size()); }
                }
            }
            bool pending=std::any_of(active.begin(),active.end(),[](const Req& r){return !r->in_decode;}) || !waiting.empty() || !preempted.empty();
            int num_dec = 0;
            for (auto& r : active) if (r->in_decode) ++num_dec;
            int max_dec_steps = 1;
            if (pending && num_dec > 0) {
                if (num_dec >= std::max(6, config.max_batch / 2)) max_dec_steps = 6;
                else if (num_dec >= 4) max_dec_steps = 3;
            }
            for (int step=0;step<max_dec_steps && !shutdown && !g_stop_requested.load();++step) {
                if (step) { commands(false); if (shutdown) break; }
                std::vector<Req> dec; for (auto& r:active) if (r->in_decode) dec.push_back(r);
                if (dec.empty()) break;
                for (auto& r:dec) if (r->slot>=0 && r->cur_pos>=max_ctx) { kv.release_slot(r->slot,r->committed_tokens,static_cast<int>(r->committed_tokens.size()),true); r->slot=-1; done(r,"length"); remove_active(r); }
                int tree = 1;
                if (spec_mode == SpecMode::DFly2) {
                    int active_dec = 0;
                    for (auto& r : dec) if (r->slot >= 0 && r->in_decode) ++active_dec;
                    int dfly_k = dfly2_fixed_k > 0 ? dfly2_fixed_k
                               : config.tree_size > 0 ? config.tree_size
                               : (config.devices.size() > 1 ? (active_dec <= 2 ? 7 : 6)
                                                            : (active_dec <= 6 ? 8 : active_dec <= 16 ? 7 : 6));
                    tree = std::min(config.gamma + 1, dfly_k);
                }
                for (auto& r:dec) if (r->slot>=0) tree=std::min(tree,max_ctx-r->cur_pos);
                for (auto& r:dec) if (r->slot>=0 && !capacity(r,r->cur_pos+tree)) { ipc.send_error(r->id,"insufficient KV capacity"); cancel(r); remove_active(r); }
                std::vector<DecodeSlot> slots; std::vector<Req> live;
                for (auto& r:dec) if (r->slot>=0 && r->in_decode) { slots.push_back({r->slot,r->cur_token,r->cur_pos,r->sampling}); live.push_back(r); }
                if (slots.empty()) break;
                std::vector<std::vector<int32_t>> out; int64_t sum=0;
                float serving_tau = spec_mode == SpecMode::DFly2 ? dfly2_serving_tau : config.tree_tau;
                float dec_ms = 0.0f;
                double tdc0 = prof_on ? Prof::now_ms() : 0;
                pool.run_all([&](int rank, Inkling2Worker& w) {
                    if (!rank) CUDA_CHECK(cudaEventRecord(decode_ev[0], w.stream));
                    std::vector<std::vector<int32_t>> result; int64_t s=0; w.serving_decode_step(slots,tree,serving_tau,result,&s);
                    if (!rank) {
                        CUDA_CHECK(cudaEventRecord(decode_ev[1], w.stream));
                        CUDA_CHECK(cudaEventSynchronize(decode_ev[1]));
                        cudaEventElapsedTime(&dec_ms, decode_ev[0], decode_ev[1]);
                        out=std::move(result); sum=s;
                    }
                });
                if (prof_on) prof.decode_ms += Prof::now_ms() - tdc0;
                harvest_prefill_timing();
                if (dec_ms > 0.0f && sum > 0) {
                    double dt_s = double(dec_ms) * 1e-3;
                    double decay = std::exp(-dt_s / 30.0);
                    ema_decode_stream_toks = ema_decode_stream_toks * decay + double(sum) / double(slots.size());
                    ema_decode_s = ema_decode_s * decay + dt_s;
                }
                accepted_total+=sum; steps+=slots.size();
                for (size_t i=0;i<live.size();++i) {
                    auto r=live[i]; auto& acc=out[i]; if (acc.empty()) throw std::runtime_error("decode returned no tokens");
                    int old=r->cur_pos, a=static_cast<int>(acc.size()); r->committed_tokens.push_back(r->cur_token); r->committed_tokens.insert(r->committed_tokens.end(),acc.begin(),acc.end()-1); r->cur_pos+=a;
                    bool eos=false, length=false; int stop=-1; std::vector<int32_t> emit;
                    for (int j=0;j<a;++j) { emit.push_back(acc[j]); ++r->emitted_tokens; ++generated; if (is_stop(*r,acc[j])) { eos=true; stop=j; break; } if (r->emitted_tokens>=r->max_tokens) { length=true; stop=j; break; } }
                    ipc.send_tokens(r->id,emit);
                    if (eos||length) {
                        if (stop==a-1) kv.release_slot(r->slot,r->committed_tokens,static_cast<int>(r->committed_tokens.size()),true);
                        else { kv.commit_full_blocks(r->slot,r->committed_tokens,old+1+stop); kv.release_slot(r->slot,r->committed_tokens,0,false); }
                        r->slot=-1; done(r,eos?"stop":"length"); remove_active(r);
                    } else if (r->cur_pos >= max_ctx) {
                        kv.release_slot(r->slot,r->committed_tokens,static_cast<int>(r->committed_tokens.size()),true); r->slot=-1; done(r,"length"); remove_active(r);
                    } else { kv.commit_full_blocks(r->slot,r->committed_tokens,static_cast<int>(r->committed_tokens.size())); r->cur_token=acc.back(); }
                }
            }
        }
        for (auto& r:active) cancel(r);
        if (prof_on) {
            std::ostringstream oss; oss << "[i2m_prof] dev="; for (size_t i=0;i<config.devices.size();++i) oss << (i?",":"") << config.devices[i];
            oss << " prefill=" << int(prof.prefill_ms) << "ms decode=" << int(prof.decode_ms) << "ms idle=" << int(prof.idle_ms) << "ms"
                      << " | acquire=" << int(prof.acquire_ms) << "ms save_cp=" << int(prof.save_cp_ms) << "ms commit=" << int(prof.commit_ms) << "ms peek=" << int(prof.peek_ms) << "ms"
                      << " | cpu_d2h=" << int(prof.cpu_d2h_ms) << "ms(" << prof.cpu_d2h_blks << "b) cpu_h2d=" << int(prof.cpu_h2d_ms) << "ms(" << prof.cpu_h2d_blks << "b)"
                      << " tail_d2h=" << int(prof.tail_d2h_ms) << "ms(" << prof.tail_d2h_n << ") tail_h2d=" << int(prof.tail_h2d_ms) << "ms(" << prof.tail_h2d_n << ")"
                      << " | dsk_blk_rd=" << int(prof.disk_blk_rd_ms) << "ms(" << prof.disk_rd_blks << "b) dsk_tail_rd=" << int(prof.disk_tail_rd_ms) << "ms(" << prof.disk_tail_rd_n << ") dsk_wr_q=" << int(prof.disk_wr_q_ms) << "ms\n";
            std::cerr << oss.str() << std::flush;
        }
        ipc.stop();
        return 0;
    } catch (const std::exception& e) { std::cerr << "Server error: " << e.what() << '\n'; return 1; }
}
}

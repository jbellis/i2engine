#include "kv_cache.hpp"
#include <algorithm>
#include <cstring>
#include <cstdlib>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace i2m {
namespace {
uint64_t mix(uint64_t x) { x+=0x9e3779b97f4a7c15ULL; x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL; x=(x^(x>>27))*0x94d049bb133111ebULL; return x^(x>>31); }
uint64_t step(uint64_t h,int32_t t) { return mix(h ^ static_cast<uint32_t>(t)); }
}
size_t BlockKeyHash::operator()(const BlockKey& k) const noexcept { uint64_t h=mix(k.parent_hash); for(auto t:k.tokens) h=step(h,t); return static_cast<size_t>(h); }
struct KvPrefixCacheManager::Impl {
 struct HostBuf {
  void* ptr=nullptr; size_t size=0; KvTransferOps* op=nullptr;
  HostBuf()=default; HostBuf(const HostBuf&)=delete; HostBuf& operator=(const HostBuf&)=delete;
  HostBuf(HostBuf&& x) noexcept : ptr(x.ptr),size(x.size),op(x.op) { x.ptr=nullptr; }
  HostBuf& operator=(HostBuf&& x) noexcept { if(this!=&x) { clear(); ptr=x.ptr; size=x.size; op=x.op; x.ptr=nullptr; } return *this; }
  ~HostBuf() { clear(); }
  bool empty() const { return !ptr; } void* data() { return ptr; } const void* data() const { return ptr; }
  void clear() { if(ptr) { if(op->free_host) op->free_host(ptr); else std::free(ptr); ptr=nullptr; size=0; } }
  void resize(size_t n, KvTransferOps& ops) { clear(); op=&ops; ptr=op->alloc_host?op->alloc_host(n):std::malloc(n); if(!ptr) throw std::bad_alloc(); size=n; }
 };
 struct Node { BlockKey key; int gpu=-1,refs=0; HostBuf cpu; uint64_t used=0; int gp=-1,gn=-1,cp=-1,cn=-1; bool ing=false,inc=false; };
 struct Slot { int state=0, checkpoint=-1, committed_blocks=0; uint64_t committed_parent=0; std::vector<int32_t> blocks; std::vector<int> nodes; };
 struct Checkpoint { bool live=true; std::vector<int32_t> tokens; std::vector<int> nodes; int idle=-1,partial=-1; HostBuf tail,part; uint64_t hash=0,used=0; };
 KvCacheConfig c; KvTransferOps op; KvCacheStats counters; uint64_t tick=0; size_t cpu_blocks=0,cpu_tails=0;
 std::vector<Node> nodes; std::vector<int> free_nodes; std::unordered_map<BlockKey,int,BlockKeyHash> index;
 std::vector<Slot> slots; std::vector<int> owner; // -1 free, -2 active writable, -3 idle cached partial, otherwise node index
 std::vector<int> free_gpu_blocks; int gh=-1,gt=-1,ch=-1,ct=-1,gpu_evictable=0; bool gc_dirty=false;
 int protected_cp=-1; std::set<int> protected_nodes;
 std::vector<Checkpoint> checkpoints; std::vector<int> free_checkpoints; std::unordered_map<uint64_t,std::vector<int>> cpindex; std::map<int,int,std::greater<int>> lengths;
 Impl(KvCacheConfig cfg,KvTransferOps ops):c(cfg),op(std::move(ops)) {
  if(c.tp_size<=0||c.max_batch<=0||c.max_context<=0||c.block_size!=32||c.num_gpu_blocks<0||!c.kv_block_bytes||!c.tail_snapshot_bytes || c.kv_block_bytes>std::numeric_limits<size_t>::max()/static_cast<size_t>(c.tp_size)||c.tail_snapshot_bytes>std::numeric_limits<size_t>::max()/static_cast<size_t>(c.tp_size) || !op.block_d2h||!op.block_h2d||!op.block_partial_d2d||!op.block_partial_h2d||!op.tail_d2h||!op.tail_h2d||!op.reset_slot||!op.set_block_table) throw std::invalid_argument("invalid KV cache configuration or callbacks");
  slots.resize(c.max_batch); owner.assign(c.num_gpu_blocks,-1); for(int i=c.num_gpu_blocks-1;i>=0;--i) free_gpu_blocks.push_back(i);
 }
 ~Impl() { checkpoints.clear(); nodes.clear(); }
 void free_block(int b) { owner[b]=-1; free_gpu_blocks.push_back(b); }
 void gpu_remove(int id) { auto& n=nodes[id]; if(!n.ing) return; if(n.gp>=0) nodes[n.gp].gn=n.gn; else gh=n.gn; if(n.gn>=0) nodes[n.gn].gp=n.gp; else gt=n.gp; n.gp=n.gn=-1; n.ing=false; --gpu_evictable; }
 void gpu_push(int id) { auto& n=nodes[id]; if(n.ing) gpu_remove(id); n.gp=gt; n.gn=-1; if(gt>=0) nodes[gt].gn=id; else gh=id; gt=id; n.ing=true; ++gpu_evictable; }
 void cpu_remove(int id) { auto& n=nodes[id]; if(!n.inc) return; if(n.cp>=0) nodes[n.cp].cn=n.cn; else ch=n.cn; if(n.cn>=0) nodes[n.cn].cp=n.cp; else ct=n.cp; n.cp=n.cn=-1; n.inc=false; }
 void cpu_push(int id) { auto& n=nodes[id]; if(n.inc) cpu_remove(id); n.cp=ct; n.cn=-1; if(ct>=0) nodes[ct].cn=id; else ch=id; ct=id; n.inc=true; }
 void ref(int id) { auto& n=nodes[id]; if(n.refs++==0) gpu_remove(id); }
 size_t bbytes() const { return c.kv_block_bytes*static_cast<size_t>(c.tp_size); }
 size_t tbytes() const { return c.tail_snapshot_bytes*static_cast<size_t>(c.tp_size); }
 int blocks(int n) const { return n/32+(n%32!=0); }
 void table(int s) { auto& b=slots[s].blocks; op.set_block_table(s,b.data(),static_cast<int>(b.size())); }
 void drop(int id) {
  auto& q=checkpoints[id]; if(!q.live) return; q.live=false;
  if(q.idle>=0) { auto& s=slots[q.idle]; if(q.partial>=0) free_block(q.partial); s=Slot{}; }
  if(!q.tail.empty()) --cpu_tails;
  q.tail.clear(); q.part.clear(); q.tokens.clear(); q.nodes.clear();
 }
 void remove_cp(int id) {
  auto& q=checkpoints[id]; if(!q.live) return; int len=static_cast<int>(q.tokens.size()); uint64_t h=q.hash;
  drop(id); free_checkpoints.push_back(id); auto it=lengths.find(len); if(--it->second==0) lengths.erase(it);
  auto p=cpindex.find(h); auto& v=p->second; v.erase(std::remove(v.begin(),v.end(),id),v.end()); if(v.empty()) cpindex.erase(p);
 }
 void tail_room() {
  if(cpu_tails<c.max_cpu_tail_slots) return;
  int victim=-1; for(int i=0;i<(int)checkpoints.size();++i) if(i!=protected_cp&&checkpoints[i].live&&!checkpoints[i].tail.empty()&&(victim<0||checkpoints[i].used<checkpoints[victim].used)) victim=i;
  if(victim>=0) { remove_cp(victim); ++counters.cpu_evictions; }
 }
 void offload_idle(int id) {
  auto& q=checkpoints[id]; int s=q.idle;
  if(c.max_cpu_tail_slots==0) { remove_cp(id); return; }
  tail_room(); if(cpu_tails>=c.max_cpu_tail_slots) { remove_cp(id); return; } q.tail.resize(tbytes(),op); op.tail_d2h(s,q.tail.data()); ++cpu_tails;
  if(q.partial>=0) { q.part.resize(bbytes(),op); op.block_d2h(q.partial,q.part.data()); free_block(q.partial); q.partial=-1; }
  q.idle=-1; q.used=++tick; slots[s]=Slot{};
 }
 bool cpu_room() {
  if(cpu_blocks<c.max_cpu_blocks) return true;
  int victim=ch; while(victim>=0 && protected_nodes.count(victim)) victim=nodes[victim].cn;
  if(victim<0) return false;
  auto& n=nodes[victim]; cpu_remove(victim); n.cpu.clear(); --cpu_blocks; ++counters.cpu_evictions; if(n.gpu<0) gc_dirty=true; return true;
 }
 int available() const { return static_cast<int>(free_gpu_blocks.size())+gpu_evictable; }
 void alloc_batch(int count,std::vector<int>& out) {
  std::vector<std::pair<int,void*>> batch; std::vector<int> batch_nodes;
  auto flush=[&] { if(!batch.empty()) { if(op.blocks_d2h_batch) op.blocks_d2h_batch(batch); else for(auto [b,ptr]:batch) op.block_d2h(b,ptr); batch.clear(); } for(int n:batch_nodes) protected_nodes.erase(n); batch_nodes.clear(); };
  while(count-- > 0) {
   if(!free_gpu_blocks.empty()) { int b=free_gpu_blocks.back(); free_gpu_blocks.pop_back(); owner[b]=-2; out.push_back(b); continue; }
   int victim=gh; if(victim<0) throw std::logic_error("KV reservation invariant");
   gpu_remove(victim); auto& n=nodes[victim]; int b=n.gpu;
   bool room=false; if(c.max_cpu_blocks) { room=cpu_room(); if(!room && !batch.empty()) { flush(); room=cpu_room(); } }
   if(room) { n.cpu.resize(bbytes(),op); cpu_push(victim); ++cpu_blocks; batch.emplace_back(b,n.cpu.data()); protected_nodes.insert(victim); batch_nodes.push_back(victim); }
   n.gpu=-1; if(n.cpu.empty()) gc_dirty=true; owner[b]=-2; ++counters.gpu_evictions; out.push_back(b);
  }
  flush();
 }
 int alloc() { std::vector<int> v; alloc_batch(1,v); return v[0]; }
 void unref(int node) { auto& n=nodes[node]; --n.refs; n.used=++tick; if(!n.refs && n.gpu>=0) gpu_push(node); }
 bool valid_slot(int s) const { return s>=0&&s<(int)slots.size()&&slots[s].state==1; }
 bool alive(const Checkpoint& q) const { for(int n:q.nodes) if(nodes[n].gpu<0&&nodes[n].cpu.empty()) return false; return true; }
 int add_checkpoint(int slot,const std::vector<int32_t>& tokens,int len,bool idle) {
  std::vector<int32_t> prefix(tokens.begin(),tokens.begin()+len); uint64_t hash=0; for(int32_t t:prefix) hash=step(hash,t);
  auto it=cpindex.find(hash); if(it!=cpindex.end()) { auto ids=it->second; for(int id:ids) if(checkpoints[id].live&&checkpoints[id].tokens==prefix) remove_cp(id); }
  if(!idle) { if(!c.max_cpu_tail_slots) return -1; tail_room(); }
  Checkpoint q; q.tokens=std::move(prefix); q.hash=hash; q.used=++tick;
  auto& s=slots[slot]; q.nodes.assign(s.nodes.begin(),s.nodes.begin()+len/32);
  if(idle) { q.idle=slot; if(len%32) q.partial=s.blocks[len/32]; }
  else { q.tail.resize(tbytes(),op); op.tail_d2h(slot,q.tail.data()); ++cpu_tails; if(len%32) { q.part.resize(bbytes(),op); op.block_d2h(s.blocks[len/32],q.part.data()); } }
  int id; if(free_checkpoints.empty()) { id=static_cast<int>(checkpoints.size()); checkpoints.push_back(std::move(q)); } else { id=free_checkpoints.back(); free_checkpoints.pop_back(); checkpoints[id]=std::move(q); } cpindex[hash].push_back(id); ++lengths[len]; return id;
 }
 void gc() {
  // A block with a missing ancestor cannot belong to any intact checkpoint.
  std::vector<int> state(nodes.size(),0);
  for(int f:free_nodes) state[f]=3;
  auto intact=[&](int start) {
   std::vector<int> path; int n=start;
   while(n>=0 && state[n]==0) { path.push_back(n); auto parent=nodes[n].key.parent_hash; n=parent?static_cast<int>(parent-1):-1; }
   bool ok=n<0 || state[n]==1;
   while(!path.empty()) { int x=path.back(); path.pop_back(); ok=ok&&(nodes[x].gpu>=0||!nodes[x].cpu.empty()); state[x]=ok?1:2; }
  };
  for(int i=0;i<(int)nodes.size();++i) if(!state[i]) intact(i);
  for(int i=0;i<(int)nodes.size();++i) if(state[i]==2) {
   auto& n=nodes[i]; if(n.refs) throw std::logic_error("active block lost ancestor");
   if(n.gpu>=0) { gpu_remove(i); free_block(n.gpu); n.gpu=-1; }
   if(!n.cpu.empty()) { cpu_remove(i); n.cpu.clear(); --cpu_blocks; }
  }
  for(int i=0;i<(int)checkpoints.size();++i) if(checkpoints[i].live&&!alive(checkpoints[i])) remove_cp(i);
  for(int i=0;i<(int)nodes.size();++i) if(state[i]==2) { index.erase(nodes[i].key); nodes[i]=Node{}; free_nodes.push_back(i); }
 }
 void release(int slot,int keep_partial) {
  auto& s=slots[slot]; for(size_t i=0;i<s.blocks.size();++i) { if(i<s.nodes.size()&&s.nodes[i]>=0) unref(s.nodes[i]); else if(s.blocks[i]!=keep_partial) free_block(s.blocks[i]); }
  s.blocks.clear(); s.nodes.clear(); s.committed_blocks=0; s.committed_parent=0;
 }
};
KvPrefixCacheManager::KvPrefixCacheManager(KvCacheConfig c,KvTransferOps o):p_(std::make_unique<Impl>(c,std::move(o))) {}
KvPrefixCacheManager::~KvPrefixCacheManager()=default;
void KvPrefixCacheManager::compute_prefix_hashes(const std::vector<int32_t>& tokens,std::vector<uint64_t>& hashes) { hashes.assign(tokens.size()+1,0); for(size_t i=0;i<tokens.size();++i) hashes[i+1]=step(hashes[i],tokens[i]); }
AcquireResult KvPrefixCacheManager::acquire_slot_for_prompt(const std::vector<int32_t>& prompt,int initial) { std::vector<uint64_t> hashes; compute_prefix_hashes(prompt,hashes); return acquire_slot_for_prompt_hashed(prompt,hashes,initial); }
AcquireResult KvPrefixCacheManager::acquire_slot_for_prompt_hashed(const std::vector<int32_t>& prompt,const std::vector<uint64_t>& hashes,int initial) {
 auto& p=*p_; AcquireResult out; if(initial<0||initial>p.c.max_context||prompt.size()>static_cast<size_t>(p.c.max_context)) return out;
 int free=-1, idle=-1; for(int i=0;i<(int)p.slots.size();++i) { if(p.slots[i].state==0&&free<0) free=i; if(p.slots[i].state==2&&(idle<0||p.checkpoints[p.slots[i].checkpoint].used<p.checkpoints[p.slots[idle].checkpoint].used)) idle=i; }
 if(free<0&&idle<0) return out;
 if(hashes.size()!=prompt.size()+1) throw std::invalid_argument("invalid prefix hashes");
 int match=-1; std::vector<int> dead;
 for(auto [len,count]:p.lengths) { (void)count; if(len>=(int)prompt.size()) continue; auto it=p.cpindex.find(hashes[len]); if(it==p.cpindex.end()) continue;
  for(int id:it->second) { auto& q=p.checkpoints[id]; if(q.tokens.size()!=static_cast<size_t>(len)||!std::equal(q.tokens.begin(),q.tokens.end(),prompt.begin())) continue; if(!p.alive(q)) { dead.push_back(id); continue; } match=id; break; } if(match>=0) break;
 }
 for(int id:dead) p.remove_cp(id);
 int len=match<0?0:static_cast<int>(p.checkpoints[match].tokens.size()); int need=p.blocks(std::max(initial,len)); int missing=0, pinned=0;
 if(match>=0) for(int n:p.checkpoints[match].nodes) { if(p.nodes[n].gpu<0) ++missing; else if(p.nodes[n].refs==0) ++pinned; }
 int extra=need-len/32; int available=p.available()-pinned;
 for(auto& candidate:p.slots) if(candidate.state==2 && p.checkpoints[candidate.checkpoint].partial>=0) ++available;
 if(missing+extra>available) return out;
 p.protected_cp=match; if(match>=0) for(int n:p.checkpoints[match].nodes) if(p.nodes[n].gpu<0) p.protected_nodes.insert(n);
 int slot=match>=0&&p.checkpoints[match].idle>=0?p.checkpoints[match].idle:(free>=0?free:idle);
 if(p.slots[slot].state==2 && (match<0||p.slots[slot].checkpoint!=match)) p.offload_idle(p.slots[slot].checkpoint);
 // Reclaim partial blocks held by other idle slots before reserving blocks.
 int target=missing+extra;
 while(p.available()-pinned < target) {
  int victim=-1; for(int i=0;i<(int)p.slots.size();++i) if(i!=slot && p.slots[i].state==2 && p.checkpoints[p.slots[i].checkpoint].partial>=0 && (victim<0 || p.checkpoints[p.slots[i].checkpoint].used<p.checkpoints[p.slots[victim].checkpoint].used)) victim=i;
  if(victim<0) break;
  p.offload_idle(p.slots[victim].checkpoint);
 }
 auto& s=p.slots[slot]; s.state=1; s.checkpoint=-1; s.blocks.clear(); s.nodes.clear();
 if(match>=0) {
  auto& q=p.checkpoints[match]; for(int n:q.nodes) if(p.nodes[n].gpu>=0) p.ref(n);
  std::vector<int> reserved; p.alloc_batch(missing+extra-(q.idle>=0 && len%32 ? 1 : 0),reserved); size_t next=0;
  std::vector<std::pair<int,const void*>> batch;
  for(int n:q.nodes) { auto& node=p.nodes[n]; if(node.gpu<0) { int b=reserved[next++]; batch.emplace_back(b,node.cpu.data()); node.gpu=b; p.owner[b]=n; p.ref(n); ++p.counters.cpu_block_restores; } node.used=++p.tick; s.blocks.push_back(node.gpu); s.nodes.push_back(n); }
  if(!batch.empty()) { if(p.op.blocks_h2d_batch) p.op.blocks_h2d_batch(batch); else for(auto [b,ptr]:batch) p.op.block_h2d(b,ptr); for(int n:q.nodes) if(!p.nodes[n].cpu.empty()) { p.cpu_remove(n); p.nodes[n].cpu.clear(); --p.cpu_blocks; } }
  s.committed_blocks=static_cast<int>(q.nodes.size()); s.committed_parent=q.nodes.empty()?0:static_cast<uint64_t>(q.nodes.back())+1;
  if(len%32) { int b; if(q.idle>=0) { b=q.partial; q.partial=-1; p.owner[b]=-2; } else { b=reserved[next++]; p.op.block_partial_h2d(b,q.part.data(),len%32); } s.blocks.push_back(b); s.nodes.push_back(-1); }
  if(q.idle>=0) { if(q.partial>=0) p.free_block(q.partial); q.idle=-1; // the active slot consumes the checkpoint; keep a CPU copy only if budget permits
   if(p.c.max_cpu_tail_slots) { p.tail_room(); q.tail.resize(p.tbytes(),p.op); p.op.tail_d2h(slot,q.tail.data()); ++p.cpu_tails; if(len%32) { q.part.resize(p.bbytes(),p.op); p.op.block_d2h(s.blocks[len/32],q.part.data()); } } else p.remove_cp(match);
  } else { p.op.tail_h2d(slot,q.tail.data()); ++p.counters.cpu_tail_restores; }
  while(next<reserved.size()) { s.blocks.push_back(reserved[next++]); s.nodes.push_back(-1); }
  if(p.checkpoints[match].live) p.checkpoints[match].used=++p.tick;
 } else { p.op.reset_slot(slot); std::vector<int> reserved; p.alloc_batch(need,reserved); for(int b:reserved) { s.blocks.push_back(b); s.nodes.push_back(-1); } }
 while((int)s.blocks.size()<need) { s.blocks.push_back(p.alloc()); s.nodes.push_back(-1); }
 p.protected_cp=-1; p.protected_nodes.clear();
 p.table(slot); if(p.gc_dirty) { p.gc(); p.gc_dirty=false; } out.ok=true; out.slot=slot; out.matched_tokens=len; out.gpu_blocks=s.blocks;
 ++(len?p.counters.prefix_hits:p.counters.prefix_misses); p.counters.total_matched_tokens+=len; p.counters.total_prompt_tokens+=prompt.size(); return out;
}
int KvPrefixCacheManager::peek_match_length(const std::vector<int32_t>& prompt) const { std::vector<uint64_t> hashes; compute_prefix_hashes(prompt,hashes); return peek_match_length_hashed(prompt,hashes); }
int KvPrefixCacheManager::peek_match_length_hashed(const std::vector<int32_t>& prompt,const std::vector<uint64_t>& hashes) const {
 const auto& p=*p_; if(prompt.size()<=1 || p.lengths.empty()) return 0;
 if(hashes.size()!=prompt.size()+1) throw std::invalid_argument("invalid prefix hashes");
 for(auto [len,count]:p.lengths) { (void)count; if(len>=(int)prompt.size()) continue; auto it=p.cpindex.find(hashes[len]); if(it==p.cpindex.end()) continue;
  for(int id:it->second) { const auto& q=p.checkpoints[id]; if(q.live && q.tokens.size()==static_cast<size_t>(len) && p.alive(q) && std::equal(q.tokens.begin(),q.tokens.end(),prompt.begin())) return len; }
 }
 return 0;
}
bool KvPrefixCacheManager::ensure_slot_capacity(int slot,int required) {
 auto& p=*p_; if(!p.valid_slot(slot)||required<0||required>p.c.max_context) return false; auto& s=p.slots[slot]; int add=p.blocks(required)-static_cast<int>(s.blocks.size()); if(add<=0) return true; int reclaimable=0; for(auto& candidate:p.slots) if(candidate.state==2 && p.checkpoints[candidate.checkpoint].partial>=0) ++reclaimable;
 if(add>p.available()+reclaimable) return false;
 while(add>p.available()) { int victim=-1; for(int i=0;i<(int)p.slots.size();++i) if(p.slots[i].state==2 && p.checkpoints[p.slots[i].checkpoint].partial>=0 && (victim<0||p.checkpoints[p.slots[i].checkpoint].used<p.checkpoints[p.slots[victim].checkpoint].used)) victim=i; p.offload_idle(p.slots[victim].checkpoint); }
 std::vector<int> reserved; p.alloc_batch(add,reserved); for(int b:reserved) { s.blocks.push_back(b); s.nodes.push_back(-1); } p.table(slot); if(p.gc_dirty) { p.gc(); p.gc_dirty=false; } return true;
}
void KvPrefixCacheManager::commit_full_blocks(int slot,const std::vector<int32_t>& tokens,int len) {
 auto& p=*p_; if(!p.valid_slot(slot)||len<0||len>p.c.max_context||static_cast<size_t>(len)>tokens.size()||p.blocks(len)>(int)p.slots[slot].blocks.size()) throw std::invalid_argument("invalid KV commit");
 auto& s=p.slots[slot]; int target_blocks=len/32; if(target_blocks<=s.committed_blocks) return; uint64_t parent=s.committed_parent; bool changed=false;
 for(int i=s.committed_blocks;i<target_blocks;++i) { BlockKey key; key.parent_hash=parent; std::copy_n(tokens.begin()+i*32,32,key.tokens.begin()); auto it=p.index.find(key); int n;
  if(it==p.index.end()) { if(p.free_nodes.empty()) { n=static_cast<int>(p.nodes.size()); p.nodes.emplace_back(); p.nodes[n].key=key; p.nodes[n].used=++p.tick; } else { n=p.free_nodes.back(); p.free_nodes.pop_back(); p.nodes[n]=Impl::Node{}; p.nodes[n].key=key; p.nodes[n].used=++p.tick; } p.index.emplace(key,n); } else n=it->second;
  if(s.nodes[i]>=0 && s.nodes[i]!=n) throw std::invalid_argument("committed tokens changed");
  if(s.nodes[i]<0) { auto& node=p.nodes[n]; int old=s.blocks[i]; if(node.gpu>=0) { p.free_block(old); s.blocks[i]=node.gpu; changed=true; } else { node.gpu=old; p.owner[old]=n; if(!node.cpu.empty()) { p.cpu_remove(n); node.cpu.clear(); --p.cpu_blocks; } } p.ref(n); node.used=++p.tick; s.nodes[i]=n; }
  parent=static_cast<uint64_t>(n)+1;
 }
 s.committed_blocks=target_blocks; s.committed_parent=parent;
 if(changed) p.table(slot);
}
void KvPrefixCacheManager::save_prefill_checkpoint(int slot,const std::vector<int32_t>& tokens) { auto& p=*p_; if(tokens.size()<64||!p.c.max_cpu_tail_slots) return; commit_full_blocks(slot,tokens,static_cast<int>(tokens.size())); p.add_checkpoint(slot,tokens,static_cast<int>(tokens.size()),false); }
void KvPrefixCacheManager::release_slot(int slot,const std::vector<int32_t>& tokens,int len,bool save) {
 auto& p=*p_; if(!p.valid_slot(slot)) throw std::invalid_argument("invalid KV slot"); if(save&&len>=32) { commit_full_blocks(slot,tokens,len); int id=p.add_checkpoint(slot,tokens,len,true); int part=p.checkpoints[id].partial; p.release(slot,part); if(part>=0) p.owner[part]=-3; p.slots[slot].state=2; p.slots[slot].checkpoint=id; } else { p.release(slot,-1); p.slots[slot]=Impl::Slot{}; } if(p.gc_dirty) { p.gc(); p.gc_dirty=false; }
}
bool KvPrefixCacheManager::preempt_slot_to_cpu(int slot,const std::vector<int32_t>& tokens,int len) {
 auto& p=*p_; if(!p.valid_slot(slot)) return false; bool saved=false; if(len>=32&&p.c.max_cpu_tail_slots) { commit_full_blocks(slot,tokens,len); saved=p.add_checkpoint(slot,tokens,len,false)>=0; } p.release(slot,-1); p.slots[slot]=Impl::Slot{}; if(p.gc_dirty) { p.gc(); p.gc_dirty=false; } return saved;
}
KvCacheStats KvPrefixCacheManager::stats() const {
 auto& p=*p_; auto s=p.counters; s.gpu_blocks_total=p.c.num_gpu_blocks; s.block_metadata_entries=p.index.size(); s.cpu_blocks_cached=p.cpu_blocks; s.cpu_blocks_max=p.c.max_cpu_blocks; s.cpu_tails_cached=p.cpu_tails; s.cpu_tails_max=p.c.max_cpu_tail_slots;
 for(auto& slot:p.slots) { if(slot.state==0) ++s.free_slots; else if(slot.state==1) ++s.active_slots; else ++s.idle_cached_slots; }
 for(int o:p.owner) { if(o==-1) ++s.gpu_blocks_free; else if(o==-3) ++s.gpu_blocks_cached; else if(o==-2||p.nodes[o].refs>0) ++s.gpu_blocks_active; else ++s.gpu_blocks_cached; } return s;
}
}

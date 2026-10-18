// Cross-cache ownership includes in-flight admissions and prevents duplicate primary landings.
#include "core/arena.h"
#include "core/device.h"
#include "core/vram_budget.h"
#include "models/qwen4_exp/program/expert_residency.h"
#include "models/qwen4_exp/program/peer_experts.h"
#include "ops/offloaded_sparse_moe/cpu/w4a4_expert.h"
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

using namespace infernix;
using namespace infernix::models::qwen4_exp;

int main() {
    int devices=0;
    if (cudaGetDeviceCount(&devices)!=cudaSuccess || devices<2) { return 77; }
    cudaDeviceProp a{}, b{};
    CUDA_CHECK(cudaGetDeviceProperties(&a,0)); CUDA_CHECK(cudaGetDeviceProperties(&b,1));
    if(a.major!=12 || b.major!=8 || b.minor!=6) { return 77; }
    try {
        DeviceContext device(0);
        TextConfig config;
        config.num_hidden_layers=2; config.moe.experts=4; config.moe.top_k=1;
        constexpr auto stride=ops::offloaded_moe::kRecordBytes;
        PinnedHostBuffer banks(8*stride,true);
        std::memset(banks.data(),0,banks.size());
        const auto* base=static_cast<const std::uint8_t*>(banks.data());
        ExpertResidency primary(config,{base,base+4*stride},stride,1,0);
        auto vram=open_vram_budget_source(0);
        if(primary.resize(6,device.stream,*vram).frames!=6) { throw std::runtime_error("primary cache allocation failed"); }
        PeerExperts peer(1,2*stride,config,{base,base+4*stride},stride);
        primary.set_peer_ownership(peer.ownership());
        auto route=[&](int expert) {
            const std::int32_t ids[]={expert,expert};
            CUDA_CHECK(cudaMemcpyAsync(primary.route_log(),ids,sizeof(ids),cudaMemcpyHostToDevice,device.stream));
            primary.enqueue_route_download(device.stream,1);
            device.synchronize();
        };
        primary.before_round(device.stream);
        route(0);
        primary.after_round(device.stream,1,1);
        if(!primary.assigned(0) || !primary.assigned(4)) { throw std::runtime_error("primary did not assign routed experts"); }
        peer.after_round(primary.route_host(),primary.route_stride(),1,primary);
        if(peer.assigned_frames()!=0) { throw std::runtime_error("peer duplicated pending primary admissions"); }
        route(2);
        peer.after_round(primary.route_host(),primary.route_stride(),1,primary);
        if(!peer.ownership()[2] || !peer.ownership()[6]) {
            std::fprintf(stderr,"peer frames %zu assigned %zu; routes %d %d; primary assigned:",peer.frames(),peer.assigned_frames(),primary.route_host()[0],primary.route_host()[1]);
            for(int k=0;k<8;++k) { std::fprintf(stderr," %d/%d",primary.assigned(k),peer.ownership()[k]); }
            std::fprintf(stderr,"\n");
            throw std::runtime_error("peer did not assign complementary experts");
        }
        primary.before_round(device.stream,true);
        std::vector<std::int32_t> landed(2*ExpertResidency::kLandingSlots,-1);
        landed[0]=2; landed[ExpertResidency::kLandingSlots]=2;
        CUDA_CHECK(cudaMemcpyAsync(primary.landed_log(),landed.data(),landed.size()*sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice,device.stream));
        route(2);
        primary.after_round(device.stream,1,1);
        if(primary.assigned(2) || primary.assigned(6)) { throw std::runtime_error("primary stole secondary assignments"); }
        if(primary.stats().landed!=0) { throw std::runtime_error("primary adopted secondary-owned landings"); }
        { const ScopedDevice bind(1); CUDA_CHECK(cudaDeviceSynchronize()); }
        peer.before_round(device.stream,primary.host_table());
        peer.executor()->end_round();
        if(!peer.executor()->resident(0,2) || !peer.executor()->resident(1,2)) {
            throw std::runtime_error("completed peer copies were not published");
        }
        device.synchronize();
        std::puts("peer cache: pending admission exclusion, complementary ownership and publication passed");
        return 0;
    } catch(const std::exception& error) { std::fprintf(stderr,"FAIL: %s\n",error.what()); return 1; }
}

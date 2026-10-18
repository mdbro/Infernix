// Real two-device integration of the production expert channel: primary hits, peer hits and
// CPU misses in one call, graph replay, changing columns, and secondary eviction/publication.
#include "core/arena.h"
#include "core/device.h"
#include "infernix/ops/offloaded_sparse_moe.h"
#include "ops/offloaded_sparse_moe/cpu/miss_service.h"
#include "ops/offloaded_sparse_moe/cpu/peer_executor.h"
#include "ops/offloaded_moe_fixtures.h"
#include "ops/offloaded_moe_oracle.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <chrono>
#include <cmath>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>

using namespace infernix;
namespace moe = infernix::ops::offloaded_moe;
namespace fixture = infernix::test::offloaded_moe;

int main() {
    int count = 0, primary = -1, secondary = -1;
    if (cudaGetDeviceCount(&count) != cudaSuccess) { return 77; }
    for (int i = 0; i < count; ++i) {
        cudaDeviceProp p{};
        CUDA_CHECK(cudaGetDeviceProperties(&p, i));
        if (p.major == 12 && p.minor == 0) { primary = i; }
        if (p.major == 8 && p.minor == 6) { secondary = i; }
    }
    if (primary < 0 || secondary < 0) {
        std::puts("SKIP: requires an sm_120 primary and sm_86 secondary");
        return 77;
    }
    try {
        const ScopedDevice bind(primary);
        constexpr int experts = 4, topk = 3;
        std::mt19937 rng(171026);
        std::vector<fixture::Expert> weights;
        std::vector<moe::ExpertScales> scales;
        PinnedHostBuffer bank(experts * moe::kRecordBytes, true);
        for (int e = 0; e < experts; ++e) {
            weights.push_back(fixture::random_expert(rng, e == 1));
            scales.push_back(weights.back().scales);
            std::memcpy(static_cast<std::uint8_t*>(bank.data()) + e * moe::kRecordBytes,
                        weights.back().record.data(), moe::kRecordBytes);
        }
        DeviceBuffer primary_record(moe::kRecordBytes), primary_frames(experts*sizeof(int)),
                     peer_flags(experts*sizeof(int)), device_scales(experts*sizeof(moe::ExpertScales));
        primary_record.copy_from_host(bank.data(), moe::kRecordBytes);
        const int frames[] = {0,-1,-1,-1};
        primary_frames.copy_from_host(frames, sizeof(frames));
        device_scales.copy_from_host(scales.data(), device_scales.bytes);
        int peer_table[] = {-1,0,-1,-1};
        DeviceBuffer peer_record;
        {
            const ScopedDevice peer(secondary);
            peer_record = DeviceBuffer(moe::kRecordBytes);
            peer_record.copy_from_host(weights[1].record.data(), moe::kRecordBytes);
        }
        {
            moe::PeerExpertExecutor executor({secondary, experts, peer_table,
                static_cast<const std::uint8_t*>(peer_record.p), moe::kRecordBytes});
            moe::CpuMissService service({{static_cast<const std::uint8_t*>(bank.data()), moe::kRecordBytes, scales.data()}},
                {.workers=3, .max_jobs=4, .max_columns=8, .pcie_divisor=0,
                 .peer=&executor, .peer_frames=static_cast<const std::int32_t*>(peer_flags.p),
                 .experts_per_layer=experts});
            for (int columns : {1,5,8}) {
                DeviceBuffer x(columns*moe::kHidden*2), outputs(topk*columns*moe::kHidden*2),
                             ids(topk*columns*sizeof(int));
                std::vector<int> selected(topk*columns);
                for (int c=0;c<columns;++c) for(int k=0;k<topk;++k) { selected[c*topk+k]=(k+c)%topk; }
                ids.copy_from_host(selected.data(), ids.bytes);
                ops::MoeRouting routing{Tensor(ids.p,DType::I32,{topk,columns}), {}, {}};
                DeviceBuffer dispatch_memory(ops::moe_dispatch_bytes(experts, topk*columns));
                auto dispatch=ops::carve_moe_dispatch(dispatch_memory.p,experts,topk*columns);
                DeviceBuffer workspace(ops::moe_experts_workspace_bytes(experts,topk*columns,columns,moe::ExpertActivation::kA4));
                Tensor input(x.p,DType::BF16,{moe::kHidden,columns}), output(outputs.p,DType::BF16,{moe::kHidden,topk*columns});
                ops::MoeExpertSource source{.frame_base=static_cast<const std::uint8_t*>(primary_record.p),
                    .frames=static_cast<const std::int32_t*>(primary_frames.p),
                    .host_records=static_cast<const std::uint8_t*>(bank.data()), .record_stride=moe::kRecordBytes,
                    .scales=static_cast<const moe::ExpertScales*>(device_scales.p), .cpu=service.channel(0)};
                cudaStream_t stream=nullptr;
                CUDA_CHECK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
                cudaGraph_t graph=nullptr;
                cudaGraphExec_t executable=nullptr;
                CUDA_CHECK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
                ops::moe_dispatch(routing,experts,dispatch,nullptr,stream);
                ops::moe_experts(input,dispatch,source,topk,experts,workspace.p,output,stream);
                CUDA_CHECK(cudaStreamEndCapture(stream,&graph));
                CUDA_CHECK(cudaGraphInstantiate(&executable,graph,nullptr,nullptr,0));
                for (int repetition=0;repetition<5;++repetition) {
                    // Eviction/republication need no recapture; stopped/expired workers take the
                    // CPU fallback even when the peer frame table still advertises a cache hit.
                    peer_table[1]=repetition==1 ? -1 : 0;
                    peer_flags.copy_from_host(peer_table,sizeof(peer_table));
                    const auto values=fixture::random_activations(rng,columns);
                    x.copy_from_host(values.data(),x.bytes);
                    service.wake();
                    if (repetition != 3) { executor.begin_round(); }
                    if (repetition == 4) { std::this_thread::sleep_for(std::chrono::milliseconds(300)); }
                    CUDA_CHECK(cudaGraphLaunch(executable,stream));
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    executor.end_round();
                    std::vector<std::uint16_t> got(topk*columns*moe::kHidden);
                    outputs.copy_to_host(got.data(),outputs.bytes);
                    for(int e=0;e<topk;++e) {
                        const std::uint16_t* xp[8]; std::uint16_t* yp[8];
                        std::vector<std::uint16_t> expected(columns*moe::kHidden);
                        for(int c=0;c<columns;++c) { xp[c]=values.data()+c*moe::kHidden; yp[c]=expected.data()+c*moe::kHidden; }
                        moe::expert_forward(moe::best_cpu_isa(),weights[e].record.data(),weights[e].scales,columns,xp,yp);
                        const auto oracle = e == 1 && repetition == 0
                                                ? fixture::oracle::expert(weights[e], values, columns)
                                                : std::vector<std::uint16_t>{};
                        double error2 = 0, reference2 = 0, max_error = 0, max_reference = 0;
                        for(int c=0;c<columns;++c) for(int k=0;k<topk;++k) if(selected[c*topk+k]==e) {
                            if(!std::equal(yp[c],yp[c]+moe::kHidden,got.data()+(c*topk+k)*moe::kHidden)) {
                                throw std::runtime_error("mixed primary/peer/CPU expert output changed");
                            }
                            if (!oracle.empty()) for(int d=0;d<moe::kHidden;++d) {
                                const double reference=fixture::oracle::bf16(oracle[c*moe::kHidden+d]);
                                const double actual=fixture::oracle::bf16(got[(c*topk+k)*moe::kHidden+d]);
                                const double error=std::abs(actual-reference);
                                error2+=error*error; reference2+=reference*reference;
                                max_error=std::max(max_error,error); max_reference=std::max(max_reference,std::abs(reference));
                            }
                        }
                        if (!oracle.empty() && (!std::isfinite(error2) ||
                            std::sqrt(error2/std::max(reference2,1e-30))>.006 ||
                            max_error>.01*std::max(max_reference,1e-30))) {
                            throw std::runtime_error("production peer worker exceeds the independent FP64 oracle envelope");
                        }
                    }
                }
                CUDA_CHECK(cudaGraphExecDestroy(executable));
                CUDA_CHECK(cudaGraphDestroy(graph));
                CUDA_CHECK(cudaStreamDestroy(stream));
            }
            if(service.peer_experts()!=6) { throw std::runtime_error("peer jobs were not actually executed"); }
        }
        { const ScopedDevice peer(secondary); peer_record=DeviceBuffer{}; }
        std::puts("peer experts: mixed CPU/5090/3090, C=1,5,8, replay, eviction, worker expiry and CPU fallback: exact pass; FP64 oracle passed");
        return 0;
    } catch(const std::exception& e) { std::fprintf(stderr,"FAIL: %s\n",e.what()); return 1; }
}

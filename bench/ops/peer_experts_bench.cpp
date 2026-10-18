// Host-visible latency of the production mapped peer worker, beside the same CPU jobs.
// All points rotate over 675 MiB of records. Worker launch/join is outside per-layer timing;
// the Engine pays that once per forward round, not once per layer. This is not an Engine result.
#include "core/arena.h"
#include "core/device.h"
#include "ops/offloaded_sparse_moe/cpu/expert_team.h"
#include "ops/offloaded_sparse_moe/cpu/peer_executor.h"
#include "ops/offloaded_moe_fixtures.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <vector>

using namespace infernix;
namespace moe=infernix::ops::offloaded_moe;
namespace fixtures=infernix::test::offloaded_moe;
using Clock=std::chrono::steady_clock;

int main(int argc,char** argv) {
    if(argc>2 || (argc==2 && std::strcmp(argv[1],"--help")==0)) {
        std::puts("infernix_peer_experts_bench [CUDA_ORDINAL=1]"); return argc>2?1:0;
    }
    try {
        const int device=argc==2?std::stoi(argv[1]):1;
        const ScopedDevice bind(device);
        cudaDeviceProp props{}; CUDA_CHECK(cudaGetDeviceProperties(&props,device));
        std::printf("device=%s CPU workers=6, 256 rotating records, 3 x 128 samples; microseconds min/median/max\n",props.name);
        constexpr int records=256,max_jobs=10,max_columns=5;
        const auto golden=fixtures::golden_case(max_columns);
        std::vector<std::uint8_t> bank(records*moe::kRecordBytes);
        for(int i=0;i<records;++i) { std::memcpy(bank.data()+i*moe::kRecordBytes,golden.expert.record.data(),moe::kRecordBytes); }
        DeviceBuffer device_bank(bank.size()); device_bank.copy_from_host(bank.data(),bank.size());
        std::array<int,records> frames; std::iota(frames.begin(),frames.end(),0);
        PinnedHostBuffer x(max_columns*moe::kHidden*2,true), y(max_jobs*max_columns*moe::kHidden*2,true);
        std::memcpy(x.data(),golden.x.data(),x.size());
        moe::PeerExpertExecutor executor({device,records,frames.data(),static_cast<const std::uint8_t*>(device_bank.p),moe::kRecordBytes});
        std::array<int,max_columns> mapping; std::iota(mapping.begin(),mapping.end(),0);
        volatile std::uint32_t heartbeat=0; std::uint32_t beat=0;
        for(int columns:{1,5}) for(int count:{1,4,10}) {
            const std::size_t elements=columns*moe::kHidden;
            std::vector<std::uint16_t> reference(count*elements);
            std::vector<moe::CpuExpertJob> cpu(count);
            std::vector<moe::PeerExpertExecutor::Job> peer(count);
            const auto setup=[&](int iteration) {
                for(int j=0;j<count;++j) {
                    const int expert=(iteration*count*17+j)%records;
                    cpu[j].record=bank.data()+expert*moe::kRecordBytes;
                    cpu[j].scales=golden.expert.scales; cpu[j].ncols=columns;
                    for(int c=0;c<columns;++c) {
                        cpu[j].x[c]=static_cast<const std::uint16_t*>(x.data())+c*moe::kHidden;
                        cpu[j].y[c]=reference.data()+j*elements+c*moe::kHidden;
                    }
                    peer[j]={expert,golden.expert.scales,columns,mapping.data(),static_cast<std::uint16_t*>(y.data())+j*elements};
                }
            };
            std::array<double,3> host_times{},gpu_times{};
            {
                moe::CpuExpertTeam team({.workers=6,.max_jobs=max_jobs});
                for(int i=0;i<16;++i) { setup(i);team.run(cpu); }
                for(int batch=0;batch<3;++batch) {
                    const auto start=Clock::now();
                    for(int i=0;i<128;++i) { setup(batch*128+i);team.run(cpu); }
                    host_times[batch]=std::chrono::duration<double,std::micro>(Clock::now()-start).count()/128;
                }
                setup(0);team.run(cpu);
            }
            for(int batch=0;batch<3;++batch) {
                executor.begin_round();
                const auto run=[&](int iteration) {
                    setup(iteration);
                    if(!executor.submit(0,static_cast<const std::uint16_t*>(x.data()),peer) || !executor.finish(&heartbeat,beat)) {
                        throw std::runtime_error("worker expired inside a measured batch");
                    }
                };
                for(int i=0;i<16;++i) { run(i); }
                const auto start=Clock::now();
                for(int i=0;i<128;++i) { run(batch*128+i); }
                gpu_times[batch]=std::chrono::duration<double,std::micro>(Clock::now()-start).count()/128;
                run(0); executor.end_round();
            }
            if(std::memcmp(reference.data(),y.data(),reference.size()*2)!=0) { throw std::runtime_error("CPU/peer output mismatch"); }
            std::sort(host_times.begin(),host_times.end()); std::sort(gpu_times.begin(),gpu_times.end());
            std::printf("columns=%d jobs=%d CPU=%.2f/%.2f/%.2f peer=%.2f/%.2f/%.2f exact=pass\n",columns,count,
                        host_times[0],host_times[1],host_times[2],gpu_times[0],gpu_times[1],gpu_times[2]);
            std::fflush(stdout);
        }
        return 0;
    } catch(const std::exception& e) { std::fprintf(stderr,"FAIL: %s\n",e.what());return 1; }
}

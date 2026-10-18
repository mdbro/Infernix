#include "models/qwen4_exp/program/decode_stage.h"
#include "models/qwen4_exp/program/expert_cache/expert_cache.h"
#include "core/staged_device_transfer.h"
#include "infernix/ops/qsa.h"

#include <algorithm>
#include <numeric>
#include <stdexcept>

namespace infernix::models::qwen4_exp {
namespace {
using Region = StagedDeviceTransfer::Region;
int dim(std::uint32_t v) { return static_cast<int>(v); }
}

struct DecodeStage::Impl {
    DeviceContext device;
    DeviceContext& primary;
    Options options;
    const TextConfig& c;
    execution::Parameters parameters;
    execution::ForwardState source_state, state;
    execution::ForwardKV source_kv, kv;
    execution::ForwardExperts source_experts, experts;
    std::uint32_t gdn_first = 0, gdn_end = 0, qsa_first = 0, qsa_end = 0;
    std::vector<DeviceBuffer> buffers;
    std::unique_ptr<LinearAttentionStatePool> gdn;
    std::unique_ptr<WorkspaceArena> work;
    std::unique_ptr<execution::Forward> forward;
    GdnReplayRecords records;
    Tensor qsa_records, residual, ids, positions, rope, block_rope, slots, rows, columns, sequence, counts;
    DeviceBuffer frames, frame_table, route_log;
    std::vector<std::int32_t> host_frames;
    std::vector<std::uint8_t> owned;
    std::vector<std::uint32_t> free_frames, group;
    std::unique_ptr<expert_cache::LfruPolicy> policy;
    expert_cache::LfruPolicy::Step step;
    std::size_t frame_count = 0, stride = 0, bytes = 0;
    std::unique_ptr<StagedDeviceTransfer> ingress, egress, handoff, restore;
    PinnedHostBuffer host_table, host_counts;
    std::vector<std::optional<ops::GdnReplayFoldPlan>> folds;
    bool live = false, full_cache = false;

    Tensor allocate(DType dtype, std::initializer_list<int> shape) {
        Tensor t(nullptr, dtype, shape);
        buffers.emplace_back(t.bytes());
        t.data = buffers.back().p;
        bytes += t.bytes();
        return t;
    }

    Impl(const execution::Parameters& p, DeviceContext& origin, Options o,
          execution::ForwardState ps, execution::ForwardKV pk, execution::ForwardExperts pe)
        : device(o.device), primary(origin), options(o), c(p.model.config().text),
          parameters(p, origin.device, o.first, o.end), source_state(std::move(ps)),
          source_kv(std::move(pk)), source_experts(std::move(pe)),
          host_table(source_kv.block_tables.bytes(), true), host_counts(16, true) {
        if (c.num_hidden_layers != 48 || o.first < 4 || o.first >= o.end || o.end > 48 ||
            o.first % 4 || o.end % 4 || o.max_width < 1 || o.max_width > 8 ||
            source_state.gdn->slot_count() != 1 || source_experts.cpu.empty() ||
            !(o.storage == KvCacheStorage::Int8Group64 || o.storage == KvCacheStorage::BFloat16)) {
            throw std::invalid_argument("decode stage requires a Flash-Next four-layer range after PLE, "
                                        "one lane, width <= 8, host CPU service and bf16/int8 KV");
        }
        for (std::uint32_t l = 0; l < o.end; ++l) {
            const bool is_gdn = c.layer_types[l] == MixerKind::Gdn;
            if (l < o.first) { is_gdn ? ++gdn_first : ++qsa_first; }
            is_gdn ? ++gdn_end : ++qsa_end;
        }
        const int W = o.max_width, H = dim(c.residual_width()), Di = dim(c.qsa.index_head_dim);
        auto spec = source_state.gdn->spec();
        spec.layers = gdn_end - gdn_first;
        LayoutBuilder sb;
        const auto sl = plan_linear_attention_state_pool(sb, spec);
        buffers.emplace_back(sb.finish(256)); bytes += buffers.back().bytes;
        gdn = std::make_unique<LinearAttentionStatePool>(DeviceSpan{buffers.back().p, buffers.back().bytes}, sl);
        gdn->zero_all(device.stream);
        state.gdn = gdn.get(); state.first_gdn = gdn_first;
        state.qsa_tails.resize(c.attention_layers);
        const Tensor tails = allocate(DType::BF16, {Di, dim(c.qsa.compress_ratio - 1), 1, dim(qsa_end - qsa_first)});
        for (auto l = qsa_first; l < qsa_end; ++l) {
            state.qsa_tails[l] = tails.slice(3, dim(l - qsa_first), 1).view({Di, dim(c.qsa.compress_ratio - 1), 1});
        }
        kv.layers.resize(c.attention_layers);
        kv.block_tables = allocate(DType::I32, {source_kv.block_tables.ne[0], source_kv.block_tables.ne[1]});
        const auto plane = [&](const Tensor& src) {
            if (!src.data) { return Tensor{}; }
            if (!src.is_contiguous()) { throw std::invalid_argument("stage KV plane must be contiguous"); }
            return allocate(src.dtype, {src.ne[0], src.ne[1], src.ne[2], src.ne[3]});
        };
        for (auto l = qsa_first; l < qsa_end; ++l) {
            auto& dst = kv.layers[l];
            dst = source_kv.layers[l];
            if (dst.kv.window.present()) { throw std::invalid_argument("stage KV format has an unsupported window"); }
            dst.kv.k_pages = plane(dst.kv.k_pages); dst.kv.v_pages = plane(dst.kv.v_pages);
            dst.kv.k_scale_pages = plane(dst.kv.k_scale_pages);
            dst.kv.v_scale_pages = plane(dst.kv.v_scale_pages);
            dst.pooled_pages = plane(dst.pooled_pages);
        }
        const std::size_t handoff_bytes = bytes + kv.block_tables.bytes();
        if (W > 1) {
            LayoutBuilder rb;
            const auto rl = plan_gdn_replay_records(rb, {.layers = dim(spec.layers), .record_capacity = 1,
                .width = W, .conv_channels = spec.conv_channels, .qk_heads = dim(c.gdn.key_heads),
                .value_heads = spec.value_heads, .key_dim = spec.key_head_dim, .value_dim = spec.value_head_dim});
            buffers.emplace_back(rb.finish(256)); bytes += buffers.back().bytes;
            records = GdnReplayRecords({buffers.back().p, buffers.back().bytes}, rl);
            qsa_records = allocate(DType::BF16, {Di, W, 1, dim(c.attention_layers)});
            folds.resize(static_cast<std::size_t>(W) + 1);
        }
        residual = allocate(DType::BF16, {H, W});
        ids = allocate(DType::I32, {W}); positions = allocate(DType::I32, {W});
        rope = allocate(DType::I32, {W, 3}); block_rope = allocate(DType::I32, {3});
        slots = allocate(DType::I32, {1}); rows = allocate(DType::I32, {1}); columns = allocate(DType::I32, {W});
        sequence = allocate(DType::I32, {1}); counts = allocate(DType::I32, {1});
        const int max_jobs = std::min(dim(c.moe.experts), dim(c.moe.top_k) * W);
        const auto portable_scratch = ops::moe_experts_workspace_bytes(max_jobs, dim(c.moe.top_k) * W, W,
            ops::offloaded_moe::ExpertActivation::kA4, true);
        work = std::make_unique<WorkspaceArena>(execution::Forward::workspace_bytes(c, W, o.max_context, o.storage) +
                                               portable_scratch);
        bytes += work->capacity();
        stride = p.layers[o.first].moe.bank->planes.record_stride;
        std::size_t available = 0, total = 0;
        CUDA_CHECK(cudaMemGetInfo(&available, &total));
        available = available > (1ULL << 30) ? available - (1ULL << 30) : 0;
        const std::size_t keys = std::size_t(o.end - o.first) * c.moe.experts;
        const std::size_t desired = std::min(o.expert_bytes ? o.expert_bytes : available, keys * stride);
        if (desired > available || desired < stride) { throw std::invalid_argument("stage expert cache does not fit secondary VRAM"); }
        frame_count = desired / stride;
        full_cache = frame_count == keys;
        frames = DeviceBuffer(frame_count * stride); bytes += frames.bytes;
        host_frames.assign(c.num_hidden_layers * c.moe.experts, -1);
        owned.assign(host_frames.size(), 0);
        for (auto l = o.first; l < o.end; ++l) {
            for (std::uint32_t e = 0; e < c.moe.experts; ++e) {
                const auto key = l * c.moe.experts + e;
                owned[key] = 1;
                if (full_cache) {
                    const std::size_t frame = std::size_t(l - o.first) * c.moe.experts + e;
                    host_frames[key] = static_cast<int>(frame);
                    CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(frames.p) + frame * stride,
                        p.layers[l].moe.bank->planes.records + e * stride, stride, cudaMemcpyHostToDevice, device.stream));
                }
            }
        }
        if (!full_cache) {
            policy = std::make_unique<expert_cache::LfruPolicy>(host_frames.size(), frame_count, 8192);
            for (std::uint32_t f = 0; f < frame_count; ++f) { free_frames.push_back(f); }
        }
        frame_table = DeviceBuffer(host_frames.size() * sizeof(int)); bytes += frame_table.bytes;
        frame_table.copy_from_host(host_frames.data(), frame_table.bytes);
        route_log = DeviceBuffer(std::size_t(c.num_hidden_layers) * c.moe.top_k * W * sizeof(int));
        bytes += route_log.bytes;
        experts.frame_base = static_cast<const std::uint8_t*>(frames.p); experts.frame_stride = stride;
        experts.route_log = static_cast<int*>(route_log.p); experts.route_stride = c.moe.top_k * W;
        experts.frames.resize(c.num_hidden_layers); experts.cpu = source_experts.cpu;
        experts.error = source_experts.error;
        experts.portable_narrow = true;
        for (std::uint32_t l = 0; l < c.num_hidden_layers; ++l) {
            experts.frames[l] = static_cast<const int*>(frame_table.p) + l * c.moe.experts;
            experts.cpu[l].sequence = static_cast<std::uint32_t*>(sequence.data);
            experts.cpu[l].pcie_divisor = 0;
            experts.cpu[l].max_jobs = ops::offloaded_moe::kMaxCpuJobs;
        }
        forward = std::make_unique<execution::Forward>(parameters, device, *work, state, kv, experts, o.max_context);
        ingress = std::make_unique<StagedDeviceTransfer>(primary.device, o.device,
            residual.bytes() + 5 * ids.bytes() + 64 + kv.block_tables.bytes());
        egress = std::make_unique<StagedDeviceTransfer>(o.device, primary.device,
            residual.bytes() + 16 + route_log.bytes);
        handoff = std::make_unique<StagedDeviceTransfer>(primary.device, o.device, handoff_bytes);
        restore = std::make_unique<StagedDeviceTransfer>(o.device, primary.device, handoff_bytes);
        device.synchronize();
    }

    void copy_state(int frontier, bool reverse) {
        if (frontier < 0 || frontier > options.max_context) { throw std::out_of_range("stage handoff frontier"); }
        primary.synchronize();
        {
            const ScopedDevice bind(primary.device);
            CUDA_CHECK(cudaMemcpy(host_table.data(), source_kv.block_tables.data,
                                   source_kv.block_tables.bytes(), cudaMemcpyDeviceToHost));
        }
        std::vector<Region> regions;
        for (auto l = gdn_first; l < gdn_end; ++l) {
            const auto a = source_state.gdn->layer_view(l), b = state.gdn->layer_view(l - gdn_first);
            regions.push_back({a.conv.data, b.conv.data, a.conv.bytes()});
            regions.push_back({a.recurrent.data, b.recurrent.data, a.recurrent.bytes()});
        }
        const auto* table = static_cast<const int*>(host_table.data());
        const int pages = (frontier + kPagedKVPageSize - 1) / kPagedKVPageSize;
        const auto append = [&](const Tensor& a, const Tensor& b) {
            if (!a.data) { return; }
            for (int i = 0; i < pages; ++i) {
                const int page = table[i];
                if (page < 0 || page >= a.ne[3]) { throw std::logic_error("stage handoff references an unbound KV page"); }
                const auto src = a.slice(3, page, 1), dst = b.slice(3, page, 1);
                regions.push_back({src.data, dst.data, src.bytes()});
            }
        };
        for (auto l = qsa_first; l < qsa_end; ++l) {
            const auto& a = source_kv.layers[l]; const auto& b = kv.layers[l];
            append(a.kv.k_pages, b.kv.k_pages); append(a.kv.v_pages, b.kv.v_pages);
            append(a.kv.k_scale_pages, b.kv.k_scale_pages); append(a.kv.v_scale_pages, b.kv.v_scale_pages);
            append(a.pooled_pages, b.pooled_pages);
            regions.push_back({source_state.qsa_tails[l].data, state.qsa_tails[l].data, state.qsa_tails[l].bytes()});
        }
        if (reverse) {
            for (auto& r : regions) {
                const auto* old = r.source; r.source = r.destination; r.destination = const_cast<void*>(old);
            }
            restore->copy(regions, device.stream, primary.stream);
            primary.synchronize();
        } else {
            handoff->copy(regions, primary.stream, device.stream);
            device.synchronize();
        }
        live = !reverse;
    }

    void run(const execution::ForwardBatch& source, Tensor& primary_residual) {
        if (!live || source.batch != 1 || source.width > options.max_width || source.mtp_chunk || source.vision) {
            throw std::logic_error("decode stage received an unsupported or unprepared call");
        }
        const int W = source.width;
        execution::ForwardBatch b = source;
        b.ids = ids.view({options.max_width}).slice(0, 0, W);
        b.positions = positions.slice(0, 0, W);
        b.rope_positions = Tensor(rope.data, DType::I32, {W, 3});
        b.block_start_rope = Tensor(block_rope.data, DType::I32, {1, 3});
        b.slots = slots; b.table_rows = rows; b.logit_columns = columns.slice(0, 0, W);
        b.layer_waits = {}; b.ngram_gate = nullptr; b.residual_out = {};
        b.ngram_rows = {}; b.stream = false; b.split = false;
        Tensor r(residual.data, DType::BF16, {dim(c.residual_width()), W});
        const Region input[] = {
            {primary_residual.data, r.data, r.bytes()}, {source.ids.data, b.ids.data, b.ids.bytes()},
            {source.positions.data, b.positions.data, b.positions.bytes()},
            {source.rope_positions.data, b.rope_positions.data, b.rope_positions.bytes()},
            {source.block_start_rope.data, b.block_start_rope.data, b.block_start_rope.bytes()},
            {source.slots.data, slots.data, slots.bytes()}, {source.table_rows.data, rows.data, rows.bytes()},
            {source_experts.cpu[0].sequence, sequence.data, sizeof(std::uint32_t)},
            {source_kv.block_tables.data, kv.block_tables.data, kv.block_tables.bytes()}};
        ingress->copy(input, primary.stream, device.stream);
        execution::ForwardVerify verify;
        if (source.verify) {
            verify.gdn = records.narrowed(W); verify.first_gdn = gdn_first;
            verify.qsa_keys = Tensor(qsa_records.data, DType::BF16, {dim(c.qsa.index_head_dim), W, 1, dim(c.attention_layers)});
            b.verify = &verify;
        }
        {
            const ScopedDevice bind(device.device);
            forward->begin_call(b, nullptr);
            for (auto l = options.first; l < options.end; ++l) { forward->layer(l, b, r); }
        }
        std::vector<Region> output{{r.data, primary_residual.data, r.bytes()},
                                  {sequence.data, source_experts.cpu[0].sequence, sizeof(std::uint32_t)}};
        for (auto l = options.first; l < options.end; ++l) {
            output.push_back({experts.route_log + l * experts.route_stride,
                              source_experts.route_log + l * source_experts.route_stride,
                              std::size_t(c.moe.top_k) * W * sizeof(int)});
        }
        egress->copy(output, device.stream, primary.stream);
    }

    void commit(int W, std::span<const ops::GdnReplayFoldRow> fold_rows) {
        if (!live || W < 2 || fold_rows.size() != 1) { throw std::logic_error("stage commit geometry"); }
        const ScopedDevice bind(device.device);
        auto& plan = folds.at(W);
        if (!plan) { plan.emplace(records.narrowed(W), gdn->all_layers_view()); }
        plan->execute(fold_rows, device.stream);
        *static_cast<int*>(host_counts.data()) = fold_rows[0].commit_columns;
        upload_pinned(counts.data, host_counts.data(), sizeof(int), device.stream);
        const int Di = dim(c.qsa.index_head_dim), Q = dim(qsa_end - qsa_first);
        Tensor keys(qsa_records.data, DType::BF16, {Di, W, 1, dim(c.attention_layers)});
        Tensor tails(state.qsa_tails[qsa_first].data, DType::BF16, {Di, dim(c.qsa.compress_ratio - 1), 1, Q});
        ops::qsa_commit_tails(keys.slice(3, dim(qsa_first), Q), Tensor(positions.data, DType::I32, {W, 1}),
                              counts, tails, slots, execution::qsa_geometry(c), device.stream);
        egress->copy({}, device.stream, primary.stream);
    }

    void settle(const int* routes, std::size_t route_stride, int cols, std::span<const std::uint8_t> accepted) {
        if (full_cache) { return; }
        const ScopedDevice bind(device.device);
        for (auto l = options.first; l < options.end; ++l) {
            group.clear();
            for (int col = 0; col < cols; ++col) {
                if (!accepted.empty() && !accepted[col]) { continue; }
                for (std::uint32_t j = 0; j < c.moe.top_k; ++j) {
                    const int e = routes[l * route_stride + col * c.moe.top_k + j];
                    if (e >= 0 && e < dim(c.moe.experts)) { group.push_back(l * c.moe.experts + e); }
                }
            }
            std::sort(group.begin(), group.end()); group.erase(std::unique(group.begin(), group.end()), group.end());
            policy->step(group, step, 1);
            for (auto key : step.victims) {
                free_frames.push_back(static_cast<std::uint32_t>(host_frames[key])); host_frames[key] = -1;
            }
            for (auto key : step.admitted) {
                const auto frame = free_frames.back(); free_frames.pop_back();
                CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(frames.p) + frame * stride,
                    parameters.layers[l].moe.bank->planes.records + (key % c.moe.experts) * stride,
                    stride, cudaMemcpyHostToDevice, device.stream));
                host_frames[key] = static_cast<int>(frame);
            }
        }
        // Copy the host table before it may be changed again. This path is a partial-cache
        // comparison; full-cache stages never synchronize for placement.
        CUDA_CHECK(cudaMemcpyAsync(frame_table.p, host_frames.data(), frame_table.bytes, cudaMemcpyHostToDevice, device.stream));
        device.synchronize();
    }
};

DecodeStage::DecodeStage(const execution::Parameters& p, DeviceContext& primary, Options o,
                         execution::ForwardState state, execution::ForwardKV kv, execution::ForwardExperts experts)
    : device_(o.device) {
    const ScopedDevice bind(device_);
    impl_ = std::make_unique<Impl>(p, primary, o, std::move(state), std::move(kv), std::move(experts));
}
DecodeStage::~DecodeStage() {
    const ScopedDevice bind(device_);
    if (impl_) { impl_->device.synchronize(); impl_.reset(); }
}
void DecodeStage::prepare(int frontier) { if (!impl_->live) { impl_->copy_state(frontier, false); } }
void DecodeStage::restore_primary(int frontier) { if (impl_->live) { impl_->copy_state(frontier, true); } }
void DecodeStage::invalidate() noexcept { impl_->live = false; }
bool DecodeStage::active() const noexcept { return impl_->live; }
std::uint32_t DecodeStage::first() const noexcept { return impl_->options.first; }
std::uint32_t DecodeStage::end() const noexcept { return impl_->options.end; }
std::uint32_t DecodeStage::first_gdn() const noexcept { return impl_->gdn_first; }
std::uint32_t DecodeStage::end_gdn() const noexcept { return impl_->gdn_end; }
const std::uint8_t* DecodeStage::ownership() const noexcept { return impl_->owned.data(); }
std::size_t DecodeStage::device_bytes() const noexcept { return impl_->bytes; }
std::size_t DecodeStage::expert_frames() const noexcept { return impl_->frame_count; }
void DecodeStage::run(const execution::ForwardBatch& b, Tensor& r) { impl_->run(b, r); }
void DecodeStage::commit(int w, std::span<const ops::GdnReplayFoldRow> rows) { impl_->commit(w, rows); }
void DecodeStage::settle(const int* routes, std::size_t stride, int cols, std::span<const std::uint8_t> live) {
    impl_->settle(routes, stride, cols, live);
}
} // namespace infernix::models::qwen4_exp

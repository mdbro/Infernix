# Flash-Next on RTX 5090 and RTX 3090

Status refreshed 2026-10-18. This is an **experimental development checkpoint**, not a completed
multi-GPU release. Expert-only assistance has successful real-prompt measurements and numerical
evidence. Contiguous staging has not completed a real request. The latest stage edits were being
built when WSL crashed; the complete current source is not build- or runtime-qualified.

**Before another full-stage run, complete and verify Ampere kernel coverage, startup failure
handling without `abort()`, and effective process-local dump control.** These safeguards remain
unfinished. The documentation refresh does not implement them or authorize skipping them.

## Requirements and decision criteria

This work always uses **Qwen3.8-Flash-Next NVIDIA NVFP4 Dense8**, targeting lower single-request latency on the
local RTX 5090, RTX 3090 and Ryzen 9950X3D. The 3090 has a PCIe 4 x4 link and CUDA peer access is
unavailable in both directions. The primary Engine remains on the 5090.

Preserve the artifact, activation permissions, KV representation, all routed experts, QSA
selection, expert output rounding, combination order, sampling and speculative commit/rollback.
No new quantization, KV truncation or approximate routing is allowed. Expert placement must
produce identical BF16 expert outputs under the canonical narrow arithmetic. Qualify kernels
against the independent arithmetic oracle and compare real generated token sequences.

The deliverable covers an optimized Ampere expert implementation, explicit device/resource
ownership, Engine and product configuration, numerical and lifecycle tests, real-prompt
measurements, and comparison of expert assistance with contiguous layer staging. An unimplemented
or unmeasured candidate is not a demonstrated loser. No inference speedup follows from an Op
microbenchmark alone.

Baseline: the existing 5090 plus CPU implementation, with the same explicit artifact, prompts,
context limits, KV dtype, MTP configuration, concurrency one, output budget and sampling seed.
Use natural explanation, code-review and document-analysis prompts at short and longer contexts.
Record generated IDs, completion status, prompt and decode time, tokens per speculative round,
cache behavior and GPU memory. Measure repeated warm requests with prefix reuse disabled and
retain cold-start observations separately. Report per-workload results and their range; do not
hide a regression in an average. Accept a default only after correctness passes and representative
whole-inference measurements support it. Keep optional modes explicit when their benefit depends
on workload.

## Candidate execution designs

1. **Expert helper:** dense work, KV, GDN state, head and MTP remain on the 5090. A complementary
   expert cache on the 3090 serves selected primary-cache misses, concurrently with CPU misses.
   Return individual BF16 expert outputs through the existing mapped channel, preserving the
   primary combine. Optimize the shared canonical expert kernel first; it also serves staging.
2. **Contiguous decode stage:** give consecutive full layers stable 3090 ownership. Keep their
   active KV and FP32 GDN state there, reuse a stage-specific decode workspace, and cross the
   stage boundary only at entry and exit. Local expert hits run on the 3090; CPU misses do not
   move the main residual off it. Placement depends on total latency, including slower dense
   work and transfers, rather than a requirement for consecutive all-hit layers. Redistribute
   primary cache capacity to its remaining layers.

The helper partitions different expert jobs between CPU and 3090 and waits for all required
outputs; it does not race duplicate computations and take the first result. A 3090 hit reads
weights already in its VRAM. One expert record is 2,764,800 bytes (2.64 MiB); the logical BF16
input is 5 KiB per token and each expert output is 5 KiB. These payload sizes are not a measured
total of PCIe traffic. Multiple expert jobs share a submission, and the GPU writes results
directly into the existing mapped Host output channel. Cache refill still transfers full records.

An all-hit layer means that every expert selected for the current tokens is resident, not that
all 512 possible experts must fit. All-hit runs are useful opportunities, not a placement rule:
stage-local expert computation can overlap CPU misses while the main residual and state remain
on the 3090. The four-stream residual crossing a stage boundary is 20 KiB per token, or 100 KiB
for the five-token MTP verification window, plus metadata. This is distinct from an expert input.

Initially retain prefill, head and MTP on the 5090 and charge the stage-state handoff to prompt
latency. The existing whole-model Program allocation must not be replicated on the secondary.
Full staging needs Ampere implementations and qualification of every executed dense/state Op;
it is not enabled merely by compiling the expert kernel for sm_86.

The measured ~84–89 us activation hop includes host synchronization and is not a demonstrated
hardware floor. Evaluate graph/event ordering and mapped pinned transport. Avoid whole-stage
CPU/GPU races: they duplicate stateful work and require coherent winner-state publication.
Partition stateless expert jobs by expected completion time before considering hedged work.

Keep active GDN state resident (about 28 MiB for nine GDN layers). Workspace is reusable scratch,
not historical state to cache. Preserve the existing elastic KV allocation. Exact host-backed
KV block caching is conditional on useful expert capacity recovered versus transfer cost; retain
the full GPU selection index and fetch original selected KV blocks. It must cover the selected
union of the verification window, maintain append/rollback coherence, and never discard old
context. Speculative-window pipeline overlap is a later, separately qualified optimization.

## Prior evidence and references

The earlier reference expert kernel took approximately 200 us of compute on the 3090 and cannot
decide whether an optimized expert helper is competitive. The earlier transfer probe measured
roughly 6.4 GB/s host-to-3090 and 6.6 GB/s in reverse. These are isolated probes, not Engine results.

- [Strata peer experts](https://github.com/Niko1221/Strata/blob/main/include/strata/core/peer_experts.hpp):
  complementary experts, concurrent CPU service, mapped output and safe asynchronous refill.
- [Strata KV blocks](https://github.com/Niko1221/Strata/blob/main/include/strata/kernels/kv_stream.hpp):
  exact four-token block residency with host authority and GPU selection index.
- [NInfer layer stages](https://github.com/iamwavecut/ninfer-all/blob/master/docs/maintainer/pipeline-stages.md):
  explicit layer/state ownership and pinned stage links.
- [Strata multi-GPU](https://github.com/Niko1221/Strata/blob/main/docs/MULTI_GPU.md): stage placement
  and speculative-window overlap; published results are not measurements of this implementation.
- [SGLang Marlin FP4](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/quantization/marlin_utils_fp4.py):
  its non-native FP4 path uses FP16/BF16 activations, repacks weights and scales, and does not
  implement Infernix's canonical W4A4 boundaries. It provides useful implementation ideas, but
  replacing this artifact's arithmetic with that route would violate the comparison contract.

## Implementation and qualification status

The original implementation deliverable remains incomplete. The following status separates source
that exists from routes that have run successfully; the saved helper measurements predate later
stage changes to common kernels and CUDA compilation.

| Area | Implemented | Evidence and remaining limits |
|---|---|---|
| Canonical NVFP4 expert kernel | C++/CUDA for `sm_86` and `sm_120`, preserving stored W4A4 arithmetic and BF16 outputs | Independent FP64 oracle and scalar/codec checks passed on the earlier helper build. The later stage output-column mapping is unverified. |
| Expert-only helper | Mapped Host input/output, CPU and peer jobs in parallel, bounded persistent CUDA worker | Real prompts succeeded; earlier per-job CUDA responder launches timed out. Current combined source still needs rebuilding and regression checks. |
| Coordinated caches | Complementary LFRU placement, primary pending-admission exclusion, event-published asynchronous peer refill | Cache ownership/publication tests passed. This is not yet a placement policy based on predicted time saved. |
| Full-layer stage | Selected weight mirrors, resident FP32 GDN state and KV, shared decode workspace, transfer links, commit/restore integration | `[4,16)` allocated and loaded its experts, then failed during startup. No successful real request or helper-versus-stage timing exists. |
| Partial stage expert cache | LFRU residency and CPU service for misses | Source exists; blocking refill and exclusion of stage experts from the primary cache can hurt performance, including prefill. Not qualified end to end. |
| Public interfaces | Engine options and CLI/server/inference-benchmark flags | Helper option tests passed earlier. Stage option boundaries and all affected routes still need verification. No HTTP protocol feature is added. |
| Failure handling | Existing CUDA error path still calls `abort()` | Coverage preflight, orderly startup failure, and effective per-process dump suppression remain to be implemented and tested. |
| Host-backed selected KV | Design only | Conditional on measured useful expert capacity recovered; no new KV cache policy is implemented. |

The worker remains a CUDA kernel, launched before the primary graph can wait on the CPU responder.
It accepts jobs through a mapped mailbox for a bounded 250 ms window. Submission and completion
handling on the responder make no CUDA API calls; unavailable/expired worker submissions fall
back to the CPU. This resolved the observed responder timeouts, not every possible lifecycle
failure. System fences publish mapped output before completion. The exact driver-lock explanation
for the earlier timeout is a hypothesis, not a proven driver diagnosis.

The stage owns compact GDN state/replay records, selected QSA tails and KV planes, a page-table
mirror, a workspace reused across layers, routes and expert frames. Prefill, head and MTP stay
on the 5090. State handoff/restore and speculative commit are wired but unqualified as a complete
path. KV planes mirror the primary capacity for selected layers; the primary allocation is not
yet reduced accordingly. A complete memory ledger, workspace sizing review and state-lifecycle
tests are still required. The startup diagnostic excludes mirrored dense weights from its total.

## Artifact, configuration and measured scope

Use this exact shared-cache snapshot; do not select an artifact by glob order or substitute the
Uncensored conversion:

```text
/home/mdwbr/.cache/huggingface/hub/models--wallawalla47--Qwen3.8-Flash-Next-NVIDIA-NVFP4-Dense8-Infernix/snapshots/72967061a8a8d64f6d8110630c182572d6085831/Qwen3.8-Flash-Next-NVIDIA-NVFP4-Dense8-Infernix-00001-of-00003.infernix
```

The n-gram volume in the same snapshot is
`Qwen3.8-Flash-Next-NVIDIA-NVFP4-Infernix.ngram`. The internal model name omits `Dense8`; the
recorded artifact path establishes the selection. BF16 control/projection kernels are part of
this Dense8 route, so a BF16 kernel failure does not mean another model was used.

Measurements used CUDA 13.4 on WSL2, an RTX 5090 primary, RTX 3090 secondary and Ryzen 9950X3D.
The recorded driver was 617.42; WSL was 2.7.14.0 with kernel 6.18.33.2-2. These are historical
conditions, not a claim that any driver/kernel combination is safe. The baseline is the original
`bbc2771c` single-GPU-plus-CPU build. The measured helper was saved before subsequent stage edits.

Common server arguments, with the explicit artifact and n-gram paths above:

```text
--device 0 --kv-dtype int8 --max-context 32768 --prefill-chunk 4096
--max-concurrency 1 --spec mtp --draft-tokens 4 --lm-head-draft
--expert-state off --no-prefix-reuse --greedy --seed 123 --no-thinking
--port 18087 --log-level debug --request-log-jsonl <distinct-output-file>
```

| Option | Meaning in this branch |
|---|---|
| `--expert-device N` | Distinct secondary CUDA ordinal; omitted means disabled. Helper execution requires host-resident canonical W4A4 experts and an enabled CPU service. |
| `--expert-device-cache-mib N` | Secondary expert-frame budget; `0` selects available memory minus a 1 GiB reserve. Other state/workspace allocations are additional. The measured helper used `20480`. |
| `--layer-stage-begin N` | First stage layer, four-layer aligned and at least 4 (after PLE). |
| `--layer-stage-end N` | Exclusive aligned end, at most 48; both stage bounds default to zero for expert-only assistance. |

The helper run added `--expert-device 1 --expert-device-cache-mib 20480`. The failed stage attempt
also added `--layer-stage-begin 4 --layer-stage-end 16`. These are historical configurations, not
instructions to retry staging before the prerequisites below pass. Device ordinals depend on
`CUDA_VISIBLE_DEVICES`; exposing only the 5090 UUID does not expose a secondary ordinal 1.

Stage validation requires Flash-Next generation, one lane, text only, prefix reuse off, `int8` or
`bf16` KV and a call width at most eight. The full model comparison used only `int8` KV/MTP4.
Neither 262K context nor concurrency two is qualified for this addition. SSD-backed experts,
A16 expert arithmetic and scoring are outside this experiment's validated scope. No precision
reduction or model conversion is part of the addition.

## Measurements and numerical evidence

### Complete-answer HTTP comparison

The frozen [complete prompt set](../../profiles/bench/multigpu-20261017/prompts-complete.json)
contains explanation, code review, architecture review and longer document review. Each mode ran
three warming passes followed by three measured passes: 24 responses per mode, 48 total, all
ending with `stop` within a 768-token output budget. Prefix reuse was disabled. The client used
temperature zero and seed 123. The runs were sequential baseline/helper campaigns, not a randomized
interleaving; three measured samples per workload provide limited statistical evidence.

The table reports median decode milliseconds per generated token after the prefill-produced token:
`predicted_ms / (predicted_n - 1)`. Brackets give the full measured min/max, not confidence intervals.
Negative deltas mean less time. A different generated answer can still confound this normalization.

| Prompt | Input tokens | Baseline ms/token, median [range] | Helper ms/token, median [range] | Decode median delta | Prompt-time median delta |
|---|---:|---:|---:|---:|---:|
| Explanation | 61 | 6.546 [6.539, 6.557] | 6.313 [6.304, 6.322] | -3.55% | -36.52% |
| Code review | 3,893 | 6.868 [6.866, 6.924] | 6.479 [6.412, 6.539] | -5.67% | +0.03% |
| Architecture review | 5,260 | 6.429 [6.371, 6.676] | 5.966 [5.913, 6.075] | -7.19% | +0.53% |
| Long document review | 18,802 | 6.695 [6.656, 6.717] | 6.514 [6.498, 6.623] | -2.70% | +0.90% |

These are promising helper results, **not a completed quality-preserving speedup qualification**:

- Generated IDs matched for 20/24 paired requests, including 9/12 measured pairs. Baseline itself
  varied on explanation/architecture, and helper varied on code review. The cause is unresolved;
  deterministic seed/greedy settings did not make all outputs identical.
- All nine identical-output measured pairs improved normalized decode time, by 1.40–7.39%.
  This subset does not replace reporting the three mismatching measured pairs.
- Prompt-time deltas for individual measured pairs ranged from -38.34% to +2.41%. All three
  long-context prompt samples were slower (+0.70–0.99%). The large short-prompt improvement has
  not been attributed and must not be generalized to long prefill.
- The first cold explanation request took 2.365 s versus 2.241 s: **5.54% slower** wall time.
  Its decode and prompt phases were also slower. Cache warmup is a real cost.

The four mismatches below use zero-based request indices and first differing token positions:

| Request index | Prompt / pass | Baseline / helper output tokens | First differing position |
|---:|---|---:|---:|
| 1 | Code review, warming pass 0 | 230 / 311 | 30 |
| 12 | Explanation, measured pass 3 | 212 / 209 | 136 |
| 14 | Architecture review, measured pass 3 | 289 / 296 | 8 |
| 17 | Code review, measured pass 4 | 311 / 259 | 55 |

The baseline and coordinated helper retained 8,568 primary expert frames. The helper allocated
7,767 secondary frames (20 GiB budget), about 20,518 MiB including its reported workspace, and
reached 7,173 assigned secondary frames after the complete-answer campaign. This is a substantial
VRAM cost for a modest measured gain. The primary ledger still reported 22.06 GiB of expert frames,
456 MiB KV, 616 MiB workspace and 135 MiB state/I/O; total allocations and concurrency effects
must not be inferred solely from hit rate.

### Expert arithmetic and service measurements

The canonical expert tests independently decode packed inputs/scales, check scalar/codec cases,
and compare production outputs to an FP64 oracle at widths 1, 5 and 8. The saved Ampere run
reports 6,601,923 scalar inputs with zero mismatches and zero relative L2 error in those oracle
cases. Mixed CPU/5090/3090 execution, graph replay, eviction, worker fallback and cache
publication/ownership checks passed on their recorded builds.

A separate real-prompt audit enabled `INFERNIX_VERIFY_PEER_EXPERTS=1` and recomputed every completed
peer job on the CPU: **256,607 jobs, zero BF16 output mismatches**, across 12 complete responses.
That audit duplicates CPU work and is not performance evidence. CPU agreement supplements the
independent oracle; neither establishes full-model output equivalence for the mismatching runs.

The production service microbenchmark used six CPU workers, 256 rotating records (about 675 MiB,
larger than L2), 16 warmups and three sets of 128 samples. Values are median microseconds; brackets
are min/max across the three sets. `C` is token columns per expert and `J` is expert jobs per call.
Worker round launch/join are outside this timer, so these are not complete inference costs.

| C | J | CPU us [range] | 3090 us [range] |
|---:|---:|---:|---:|
| 1 | 1 | 55.74 [54.36, 55.98] | 49.77 [47.52, 50.57] |
| 1 | 4 | 209.06 [206.72, 214.71] | 62.60 [62.49, 63.26] |
| 1 | 10 | 427.44 [426.12, 427.57] | 116.34 [116.33, 116.69] |
| 5 | 1 | 76.88 [76.63, 78.26] | 83.45 [83.19, 83.58] |
| 5 | 4 | 276.84 [276.62, 276.88] | 132.98 [132.71, 133.04] |
| 5 | 10 | 619.94 [619.79, 621.71] | 271.37 [270.68, 271.50] |

All outputs matched exactly. The single-expert, five-column case was **8.55% slower** on the
helper. An optimized helper therefore remains worth comparing, but a cache hit alone does not
guarantee saved time. The old approximately 200 us reference kernel could not answer that question.

### Earlier attempts and stage qualification

- Per-job CUDA calls from the CPU responder caused approximately 7.5–8.5 s heartbeat timeouts.
  Warmup and eager execution attempts did not fix them. The eager attempt also changed primary
  capacity to 8,480 frames, making it an unsuitable matched performance comparison.
- The first persistent-worker helper, without coordinated caches, improved warm median decode
  only about 0.3–0.6% in the initial three-prompt set. Duplicate placement/refill limited usefulness.
- The coordinated helper's initial three-prompt test improved median decode by 1.79%, 6.59% and
  5.78%; all nine warm output sequences matched. One explanation repetition was **1.28% slower**.
  Code/architecture outputs hit a 256-token cap, motivating the subsequent complete-answer set;
  the earlier adverse sample remains part of the record.
- The event-ordered Host stage link passed eager/capture/replay tests with a 100 KiB payload.
  A reduction below the old synchronized 84–89 us measurement has not been measured.
- Ten of the first eleven stage Op test groups passed; BF16 failed with a missing CUDA symbol.
  A template registration correction passed a subsequent narrow BF16 test (exit zero, empty
  stdout), but full-stage startup then exposed an unported generic BF16 fallback.
- The full-stage attempt loaded 6,144 expert frames for layers `[4,16)` and reported 16,404 MiB
  for state/KV/scratch/frames, excluding dense mirrors. It aborted before any request completed.
- The latest edits add generic BF16 Ampere compilation and route stage experts through the fast
  shared kernel. Their build was interrupted; output mapping and this integrated route have not
  passed tests. Older helper or Op results do not qualify those edits or the changed 5090 paths.

## WSL failure and prerequisites for resuming stage runs

On 2026-10-17 at 06:34:18 local time, stage startup failed in `bf16_skinny.cuh:111` with
`cudaErrorSymbolNotFound`. The existing `cuda_check` implementation in `src/core/device.cu`
called `abort()`. WSL's piped crash collector then wrote a 67,991,502,848-byte process dump
(63.32 GiB). At approximately 06:37:29 the WSL kernel panicked in the GPU bridge completion path:
`dxgvmbuschannel_receive`, `complete`, and `Fatal exception in interrupt` appear in the
[saved panic trace](../../profiles/bench/multigpu-20261017/wsl-kernel-panic.txt).

The trace identifies the kernel failure path; a teardown/completion lifetime race is an inference,
not a proven root cause. The earlier investigation found no corresponding OOM kill or Windows
reboot. Preventing the application abort/dump does not establish that a WSL driver defect is fixed.
The missing coverage was an application-side failure that should have been caught before loading
the complete model.

The interrupted link left `build/apps/infernix-serve` at zero bytes, mode `0644`, which explains
the later shell `Permission denied`. It needs a successful rebuild; `chmod +x` cannot repair it.
This is the observed local build state, not a file stored in Git.

Required before the next full-stage run:

1. Exercise actual Dense8 stage operand shapes and fallback dispatch on Ampere, including generic
   BF16, symbol registration, the new output-column mapping, graphs and the affected 5090 routes.
   Compiling selected translation units or passing a narrow shape test is insufficient coverage.
2. Make startup capability/launch failures report an error and unwind without `abort()`, with
   orderly stream/worker/resource cleanup. Verify failure behavior with small allocations before
   trying another full-model load.
3. Implement and verify effective process-local dump control after executable startup. The
   attempted launcher `RLIMIT_CORE=0` is insufficient: Linux ignores that limit for
   [piped core collection](https://man7.org/linux/man-pages/man5/core.5.html).
   [PR_SET_DUMPABLE](https://man7.org/linux/man-pages/man2/PR_SET_DUMPABLE.2const.html) is a candidate
   to evaluate inside the executable; a setting only in a pre-exec launcher is not sufficient.
   Do not treat this unimplemented candidate as an already validated safeguard.
4. Complete a clean link and the affected numerical/lifecycle tests. Only then retry the bounded
   real-prompt stage comparison with the same Dense8 artifact, KV, context, MTP and cache budgets.

After those prerequisites, finish stage commit/rollback, forced-token, cancellation and Replay
coverage; quantify both GPU memory ledgers; optimize partial-cache refills and handoffs; and compare
stage sizes against the optimized helper. Investigate the full-model token differences before
claiming the user's unchanged-quality requirement is met. Add time-saved placement or exact
Host-backed KV only when measurements establish a benefit. No winning default has been selected.

## Code, evidence and reproduction map

| Location | Responsibility |
|---|---|
| [This document](multi-gpu.md) | Active design, requirements, status, results, failure diagnosis and remaining work |
| [Program](../../src/models/qwen4_exp/program/) | `peer_experts.*`, `expert_residency.*`, `decode_stage.*`, Program/prefill integration and state ownership |
| [Model execution](../../src/models/qwen4_exp/execution/) | Parameter mirrors and explicit primary/stage Forward composition |
| [Offloaded MoE](../../src/ops/offloaded_sparse_moe/) | CUDA narrow experts, CPU peer executor/miss service and unchanged-order combination |
| [Stage transfer](../../src/core/staged_device_transfer.cpp) and [Ampere sources](../../src/ops/ampere_sources.cmake) | Core pinned transport/event ordering and explicit portable compilation scope |
| [Engine options](../../include/infernix/types.h), [runtime](../../src/runtime/engine/), [CLI](../../apps/cli/), [serving](../../src/serve/), [inference benchmark](../../bench/inference/) | Public configuration, validation, option wiring and logging |
| [Op tests](../../tests/ops/), [cache tests](../../tests/models/qwen4_exp/test_peer_cache.cpp), [transfer tests](../../tests/core/test_staged_device_transfer.cpp) | Independent numerical, cache ownership and transport evidence |
| [Expert benchmark](../../bench/ops/peer_experts_bench.cpp) and [HTTP runner](../../tools/bench/run_flash_next_multi_gpu.py) | Service microbenchmark and public Engine real-prompt measurements |
| [2026-10-17 evidence](../../profiles/bench/multigpu-20261017/) | Versioned small text evidence, including unsuccessful attempts; large binaries remain local |

The evidence directory retains `baseline-complete-*` / `helper-complete-*` for the main comparison,
`helper-audit-*` for CPU recomputation, `peer-production-bench.txt` for service timing,
`worker-numerics-3090.txt` and `peer-*-test.txt` for checks, and `stage-oracles.json`,
`stage-oracle-*`, `stage-initial2-server.log`, `build-stage-portable.log` and the panic trace for
stage failures. Per-request generated IDs are in `*-requests.jsonl`; responses/timings are in
`*-real.jsonl`. Zero-byte test stdout must be read with its recorded exit status; an empty
failed-run result file is not a successful test.

After the safeguards and a qualified server are in place, replay the complete-answer workload:

```bash
python3.11 tools/bench/run_flash_next_multi_gpu.py \
  --url http://127.0.0.1:18087 \
  --prompts profiles/bench/multigpu-20261017/prompts-complete.json \
  --warmup-repetitions 3 --repetitions 3 \
  --output profiles/bench/<new-run>/responses.jsonl
```

The runner does not start a server and refuses to overwrite its output. Compare baseline/helper/
stage with separately named server request logs; retain warming samples and compare generated IDs.
Audit runs use `INFERNIX_VERIFY_PEER_EXPERTS=1` and must remain separate from timing runs.

The local saved executables `infernix-serve-baseline`, `infernix-serve-worker-original` and
`infernix-serve-coordinated` are not committed. They preserve earlier measured builds; rebuilding
the current branch does not reproduce those intermediate binaries exactly. Large process dumps
remain under `/mnt/c/Users/mdwbr/AppData/Local/Temp/wsl-crashes/`, and model artifacts stay in the
shared Hugging Face cache. The earlier temporary research checkout is gone; the external source
links above preserve its references. This checkpoint includes implementation and evidence for
continuing work, not a claim that the original implementation task is complete.

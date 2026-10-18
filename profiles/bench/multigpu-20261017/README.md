# Flash-Next multi-GPU evidence, 2026-10-17

The active plan, interpretation, limitations, code map and prerequisites for another run are in
[`docs/maintainer/multi-gpu.md`](../../../docs/maintainer/multi-gpu.md). This directory is a historical
evidence archive, not a separate current plan. All real-model runs used NVIDIA NVFP4 Dense8.

Small JSON/JSONL, text test output and build/server logs from this session are explicitly tracked,
although `profiles/` normally ignores new measurement output. Keep future runs in separate paths.
The files include unsuccessful attempts and interrupted builds; their presence does not imply a pass.
Captured logs retain terminal whitespace, and `build-stage-portable.log` retains the NUL bytes from
the interrupted write. The copied WSL panic trace uses LF line endings; the original remains local.

| Files | Evidence |
|---|---|
| `prompts.json`, `prompts-complete.json` | Frozen initial three-prompt and complete-answer four-prompt workloads |
| `baseline-complete-*`, `helper-complete-*` | Main comparison: three warming and three measured passes, 24 requests per mode |
| `baseline-real.jsonl`, `baseline-clean-*`, `helper-worker-*`, `helper-coordinated-*` | Earlier baseline, uncoordinated worker and complementary-cache comparisons |
| `helper-first-*`, `helper-warm-*`, `helper-eager-*` | Failed responder/launch attempts; no completed performance qualification |
| `helper-audit-*` | Every completed peer expert recomputed on the CPU; not timing evidence |
| `peer-production-bench.txt` | Production service microbenchmark, including the slower one-job/five-column case |
| `numerics-*`, `worker-numerics-3090.txt`, `peer-*-test.txt`, `primary-moe-test.txt`, `host-tests.txt` | Numerical, ownership, mixed-device and host test output from the saved builds |
| `stage-oracles.json`, `stage-oracle-*`, `stage-transfer-test.txt` | Incomplete stage qualification; the initial BF16 failure remains recorded |
| `stage-initial*`, `build-stage*`, `wsl-kernel-panic.txt` | Startup failures, interrupted compilation and WSL panic trace |
| Other `build-*.log` and `*-progress.txt` | Build and client progress context for those attempts |

`*-real.jsonl` contains responses, warming markers, wall times and HTTP timing fields.
`*-requests.jsonl` contains server arguments, artifact identity and generated token IDs on
`request_done` records. Empty output is not proof of success; consult the recorded exit status
and the development document. The initial fixed BF16 retest had empty stdout and a separately
observed exit zero; it did not establish complete fallback coverage.

Not committed: model weights, three saved `infernix-serve-*` executables (about 1.1 GiB total),
the local launch helper, or the 63.32 GiB process dump under Windows `Temp/wsl-crashes`.
The local helper's `RLIMIT_CORE=0` does not suppress WSL piped crash collection and must not be
reused as the required safeguard. The measured helper binaries predate later stage edits; this
branch has not reproduced those earlier results from its complete current source.

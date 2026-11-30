# Qwen3.8-Flash-Next on one CMP 170HX with Strata: the tuned runtime

The recipe for our production setup from 2026-11-07 to 2026-11-27: one CMP 170HX, before we flashed the cards as A100 and moved to vLLM with tensor parallel on two cards. It is round 3 of our kernel work, written down on 2026-11-20.

## Result

Single stream, warm server, 700 output tokens, 3 interleaved cycles. Speed is the decode tok/s Strata prints in its `done:` line; prefill and queue time are not included.

| Stage | Code tok/s | Prose tok/s | Notes |
|---|---|---|---|
| Stock Strata 0.1.54 (engine) | 129 | 102 | temp 0.6 |
| Round 1: `cmp-opt` kernels | ~180 | ~135 | temp 0.6 |
| Round 2: `r2-merge` kernels + draft tuning | 243 | 155 | temp 0 (temp 0.8: 230 / 148) |
| + `--kv-resident 20480` | +2..5 % | noise | cold read of 150K tokens: 9 % faster |
| **Round 3: `r3-graph` (live)** | **244** | **163** | temp 0; A/B vs round 2 on the same day: 236.7 → 243.8 code, 156.7 → 162.7 prose |

- Short code bursts (a quicksort, 600 tokens) reach 274–283 tok/s.
- At temp 0.8 the speed is about 5 % lower than at temp 0, because the drafts are argmax and are accepted less often.
- Overall: about 1.9x on code and 1.6x on prose over stock. Every dense, attention, shared-expert and HC layer stays at Q8_0 / BF16.

## Hardware

- **GPU:** 1x NVIDIA CMP 170HX (GA100, 74 SM unlocked, 64 GiB HBM2e, sm_80).
  - It is x16-modded, but the link runs at PCIe Gen2 x16, about 6 GB/s.
  - CUPTI does not work on this card, so nsys / ncu are unavailable.
- **Host:**
  - X99 board, Xeon E5-2697 v4 (one NUMA node);
  - about 110 GiB RAM;
  - the model is on an NVMe SSD.
- **What fits where:**
  - The model is 130.8 GiB, so the card cannot hold it whole.
  - The trunk plus an expert cache of about 17,500–18,000 slots stays in VRAM.
  - The remaining experts sit in RAM.
  - In single-stream decode, about 99 % of routed experts come from VRAM.

## Model

`Qwen3.8-Flash-Next-heretic-2` Q4_K_M GGUF, 5 shards, 130.8 GiB in total.

| Tensors | Quant |
|---|---|
| dense / attention / shared expert / HC / ssm_out / output | Q8_0 |
| expert gate / up | Q4_K |
| expert down | Q8_0 in 24 layers, Q5_0 in 24 layers |
| PLE / n-gram table | Q8_0, in shard 3 (54.4 GB) |

- Our kernels are written for exactly this quant mix: Q4_K gate/up with Q8_0 / Q5_0 down. Other quants (IQ4_XS, the Unsloth UD mixes with Q5_1 down) fall back to the stock kernels.
- **MTP drafter:**
  - built from the model's native MTP layer with Strata's `tools/mtp_pack.py`;
  - drafter experts are Q2_0, the default;
  - the draft head is restricted to Strata's Cyrillic-aware draft vocabulary.
- **Vision (optional):** the BF16 mmproj of the same model runs as a separate `strata-vision` reader on the GPU.

## Engine build

- **Base:** upstream Strata commit `870aedd9` (engine 0.1.54).
- **Our patch set:** 22 local commits, branch `r3-graph` at `dbb5ede2`, 29 files, about 5.6k added lines.
  - Every new path is behind an env flag and is off by default.
  - So the same binary runs as stock when the flags are unset.
  - The branch is not published. The table below describes each change in enough detail to rebuild it.

The build runs in the Strata dev container, CUDA, sm_80 only:

```sh
cmake -S . -B build-dev -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=ON \
  -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_Q6K_EXPERTS=ON -DSTRATA_MMQ_KQUANTS=ON \
  -DCMAKE_CUDA_ARCHITECTURES=80-real
cmake --build build-dev --target strata -j 36
```

The vision reader is built separately against the llama.cpp commit the engine pins (`3cf03257`).

### What the patch set adds

| Flag | Commit | What it does | Gain when added |
|---|---|---|---|
| `STRATA_GR_V4=2` | c80f8189 | Hyper-connection (HC) read on tensor cores, down + up | +6 % |
| `STRATA_EXP_GU_MMA=1` | d4dbe54a, 1d48c2f2 | Persistent Q4_K expert gate/up + SwiGLU + q8_1 kernel on int8 mma (groups ≤ 8 tokens) | +5 % |
| `STRATA_DENSE_MMA=1` | 40eebbc8 | Q8_0 dense projections on int8 `mma.m16n8k32`, GGUF layout | +9.5 % |
| `STRATA_EXP_DOWN_MMA=1` | 0ba1e3f5 | Grouped Q8_0 / Q5_0 expert down rows on a persistent int8 mma kernel | +7 % |
| `STRATA_GR_HC5=1` | 4e013dd2 | HC read in two bf16 mma kernels, exact 3-part activation split | ~+3 % |
| `STRATA_GR_HC6=1` | 9eda6b8c | HC read in three kernels; activations prepared once for all of K2 | round 2 |
| `STRATA_EXP_GU4=1` | cec48483, dbf387ef | gate/up + SwiGLU v3 with a loader warp | round 2 |
| `STRATA_EXP_DOWN2=1` | dbf387ef | Second-generation expert down kernel | round 2 |
| `STRATA_MTP_HEAD_MMA=1` | 23c2684c | MTP draft head (Q4_0 subset) on int8 mma, rows repacked at load | round 2 |
| `STRATA_MTP_SPLIT_ATTN=74` | 0c2b6fcf | Draft-layer attention split into up to N parts per KV head (N = SM count) | round 2 |
| `STRATA_SPEC_TAIL_P=0.7` | 5086e24a | The verify window grows past 4 tokens only for a draft at least 0.7 sure | round 2 |
| `STRATA_ROUTE_BELL=1` | 85af7aec | Top-10 routing and doorbell in one launch | round 2 |
| `STRATA_PLAN_V4=1` | 75a2dd0b | Expert plan copied 16 bytes per read, 256 threads | round 2 |
| `STRATA_PLAN_FAST=1` | 7b503c19 | Host-side GPU plan without the quadratic scans | round 2 |
| `STRATA_WAITB_SKIP=1` | 7377a738 | Skip reading flag B when the plan has no PCIe share | round 2 |
| `STRATA_DENSE_PACK=1` | 64f4a408 | Large Q8_0 projections repacked in place into the tensor-core layout | round 2 |
| `STRATA_NO_PCIE_PASS=1` | dbb5ede2 | `pcie_frac` 0; the empty PCIe expert pass leaves the window graph (−240 kernels on the critical path) | +2.0 % |
| `STRATA_FUSE_HITS=1` | dbb5ede2 | Opens the fused hit path on CUDA | with FUSE_WAIT: +2.8 % code / +4.4 % prose |
| `STRATA_FUSE_WAIT=2` | upstream | Fused wait, mode 2 (mode 1 is −6.8 % on this card) | (see above) |

- Round 2 was measured as one merge, about +27 % code and +16 % prose.
- Its gain came mostly from the draft settings (`--spec 5`, TAIL_P, `--mtp-hnorm stream`, `--mtp-q4 head`, the Cyrillic vocab, MTP_HEAD_MMA, SPLIT_ATTN).
- The kernel lanes added up and did not overlap.

Built in but **off** in production:

- `STRATA_EXP_IQ4_DOWN=1`: an IQ4_NL down kernel for IQ4_XS models.
- `STRATA_GRAPH_STATS=1`: prints window-graph stats and writes a DOT file; for analysis only.

## Run configuration

### Environment file

The first block switches on sm_86's default stack on sm_80; upstream ships no defaults for sm_80. It was worth prose 82.5 → 88.9 and code 98.7 → 121.3 tok/s, measured in the CLI.

```sh
# sm_86 default stack, forced on sm_80
STRATA_ADAPT_NOWAIT=1
STRATA_ADAPT_LAG=2
STRATA_CPU_IQ_ALL_EXACT1=1
STRATA_SIDE_MIXER=2
STRATA_ATTN_DAILY=1
STRATA_GR_UP75=1
STRATA_GU_SWIGLU=1
STRATA_QSA_ROWS=1
STRATA_B6_MMVQ_ROWS=1
STRATA_KQ256=1
# upstream paths that won on this card
STRATA_GR_V3=1
STRATA_QFUSE=1
STRATA_EXPERT_V2K=1
STRATA_KQ_SPLIT=1
# round 1 (cmp-opt)
STRATA_GR_V4=2
STRATA_EXP_GU_MMA=1
STRATA_DENSE_MMA=1
STRATA_EXP_DOWN_MMA=1
STRATA_GR_HC5=1
# time to first token: the CPU pool takes the rarely-routed missing experts during prefill of chunks up to 8K
STRATA_PREFILL_CPU_SHARE=auto
STRATA_PREFILL_CPU_SHARE_MAX=8192
# round 2 (r2-merge)
STRATA_EXP_GU4=1
STRATA_EXP_DOWN2=1
STRATA_MTP_HEAD_MMA=1
STRATA_MTP_SPLIT_ATTN=74
STRATA_GR_HC6=1
STRATA_SPEC_TAIL_P=0.7
STRATA_ROUTE_BELL=1
STRATA_PLAN_V4=1
STRATA_WAITB_SKIP=1
STRATA_PLAN_FAST=1
STRATA_DENSE_PACK=1
# round 3 (r3-graph)
STRATA_NO_PCIE_PASS=1
STRATA_FUSE_WAIT=2
STRATA_FUSE_HITS=1
```

The CPU-share block cut the time to first token on a fresh prompt:

| Fresh prompt | Before | After |
|---|---|---|
| 1.5K tokens | 5.1 s | 1.5 s |
| 3K tokens | 5.3 s | 2.1 s |
| 8K tokens | 6.1 s | 4.3 s |

Decode speed did not change. Prompts of 20K tokens and more were unchanged too, at about 8 s.

### Engine arguments

These go in the `args` of the server config (Strata `serve.server --engine strata --config <json>`):

```text
--pack <model>/pack
--native <model>/...Q4_K_M-00001-of-00005.gguf
--ple-gguf <model>/...Q4_K_M-00003-of-00005.gguf
--expert-profile /opt/strata/terminal/data/expert-profile.bin
--expert-cache auto
--prefill auto:32768
--spec 5
--spec-min-p 0.5
--mtp <drafters>/mtp-rt
--max-context 262144
--kv int8
--mtp-draft-vocab /opt/strata/terminal/data/draft_vocab_cyrillic.bin
--mtp-q4 head
--mtp-hnorm stream
--kv-resident 20480
--vision
--vram-reserve-mib 700
```

- `--kv-resident 20480` keeps only a 20K attention window in VRAM; the rest of the KV lives in pinned RAM.
  - It gives about 1,000 more expert slots.
  - It costs about 3.4 GB of host RAM.
  - 20480 is the minimum value; 32768 behaves the same if you want a margin.
- `--vram-reserve-mib 700` is needed with `--vision`.
  - The engine sizes its expert cache after the vision reader is loaded.
  - The reader peaks at 118–132 MiB above its idle use.
  - Without vision, the reserve can be dropped.
- Keep the server **without `--batch`**. Concurrent requests queue, which gives more total throughput on this card (see below).

### Sampling defaults

A `sampling` block in the server config fills in any field a request leaves out:

```json
"sampling": { "temperature": 0.8, "top_p": 0.95, "top_k": 20, "min_p": 0.05, "presence_penalty": 0 }
```

- The model card's instruct preset uses `presence_penalty 1.5`. It made Qwen mix Chinese into Russian answers.
- Merge order: model card < config block < `POST /settings` < the request.

### Container

```sh
docker run -d --name strata-qwen --gpus '"device=<CMP UUID>"' \
  --ulimit memlock=-1 --shm-size 2g \
  --env-file strata.cmpopt.env \
  -e LD_LIBRARY_PATH=/opt/strata/components/engine/0.1.54-linux-x86_64-cuda-cuda13 \
  -p <host>:18042:8080 -v <models>:/m -w /opt/strata/terminal \
  --entrypoint /opt/strata/terminal/python/bin/python strata:src \
  -m serve.server --engine strata --config /m/<model>/strata.cmpopt.json \
  --host 0.0.0.0 --port 8080 --no-api-key
```

- `"exe"` in the JSON points at the patched binary.
- `--ulimit memlock=-1` is required, because pinned RAM holds the experts and the resident KV.
- A cold start takes about 60 s.

## Where the time goes now

Profile of one T4 window (one stream + MTP), 19.4 ms, taken before round 3:

| Part | ms |
|---|---|
| Experts from VRAM | 4.0 |
| HC read (floor about 0.7) | ~2.85, before HC5 / HC6 |
| CPU pool waits (CLI only; mostly hidden on the server) | ~3.9 |
| Router | 1.4 |
| Shared expert (side stream, overlapped) | 1.4 |
| QKV | 1.6 |
| Output projection | 1.0 |
| MTP, outside the window | 1.9 |

- Round 3 measured how much the many small kernels cost:
  - one seam (the gap between two kernels in a graph) costs about 1.3 µs on this card;
  - the T=6 window graph has 1,887 nodes, with a critical path of 1,401 kernels (~25 per layer);
  - seams are about 13 % of the round.
- What is left on the main chain per layer:
  - HC6 `k1_down` + `k1b_reduce` (twice);
  - GDN conv + `step_norm`;
  - `sigmoid_scale` + combine.
- Each of those fusions takes about 100 kernels off the path, worth about +0.9 %.

## Concurrency

Two to four parallel requests were tested: same prompt x4, different prompts x2 and x4. All numbers are aggregate tok/s.

| Setup | same x4 | diff x2 | diff x4 |
|---|---|---|---|
| Queue, no `--batch` (production) | 219 | 183 | 177 |
| `--batch 2` + kv-resident | 155 | 140 | 123 |
| `--batch 4` + kv-resident | 182 | 127 | 139 |

- Batching never raised total throughput over the queue. It only removed the wait: the worst time to first token in diff x4 fell from 12.6 s to about 2.5 s, with each stream at 40–60 tok/s.
- **The cause is the model shape:** 48 layers x 512 experts, top-10.
  - With one stream plus MTP (6 tokens per step), a layer touches about 57 unique experts.
  - With `--batch 4` (24 tokens) it touches about 193.
  - So expert reads per token only drop from 9.5 to 8.0.
  - Sharing reads would need 64–256 tokens per step, which needs the whole model in VRAM.
- **Cost of a batch slot with kv-resident:**
  - 0.58 GiB of VRAM plus 1.55 GiB of pinned RAM at a 131K context;
  - 3.09 GiB of pinned RAM per 262K cells (int8 KV).
  - So host RAM, not VRAM, is the limit for more slots.

## Tried and rejected on this card

| Idea | Result |
|---|---|
| `STRATA_Q8_PACKED=1` | Slower, and costs 1.9 GB more |
| `STRATA_HC_Q8` | Re-quantizes the BF16 HC weights: lossy, not allowed |
| Dense packed layout (separate copy) | About 0.5 ms per round faster, but takes 2.8 GB of VRAM from the expert cache |
| Fusing the router and the shared expert | No gain |
| `--spec 6` | +1–2 % in the CLI, none on the server; we kept spec 5 |
| MTP drafter experts at Q4_0 / Q8_0 instead of Q2_0 | +1.7 % / +0.8 % in paired runs (code: noise). Acceptance rose, but ms per round rose as well. Threshold was 3–4 % |
| DFlash2 drafter | CLI only (the server path has none). Code 156.6 vs MTP 161.2; prose 95.6 vs 125.4 |
| `STRATA_FUSE_WAIT=1` | −6.8 % |
| `STRATA_VERIFY_DEVICE_PLAN=1` | −6.6 % |
| NUMA split (`STRATA_NUMA_SPLIT=test`) | +0.8 % / −0.2 %, noise. The board has one NUMA node, and the expert arena is not placed per node anyway |
| Unsloth UD-Q4_K_XL | The base model, not heretic-2. About +5 % expert slots and under 1 % speed. Q5_1 down falls back to the stock kernels |
| Upstream v0.2.9 (169 commits newer) | Merges cleanly, but no decode gain for us: its HC work is in the V3 path. Its auto `STRATA_GDN_TC=1` + `STRATA_GDN_CONVL2=2` speed up prompts 4–6 % with mixed precision; set them explicitly if you merge |

## How we measured

- **Use the warm server, not the CLI.**
  - In the CLI the CPU expert pool adds waits the server hides.
  - Interleave the arms over 3 cycles, and compare them per prompt (paired), not by medians.
  - Medians once showed a false +4 %.
- **Speed is the decode tok/s in Strata's `done:` line.** Tokens divided by total seconds includes prefill and queue time.
- **Do not check parity by comparing text.**
  - Output at temp 0 differs between runs of the same binary, because prefill routing has near-ties that depend on timing.
  - Use the per-kernel parity numbers from each kernel's test harness instead.
- **Profiling:** CUPTI is blocked, so profile with `STRATA_VERIFY_PROFILE=1 STRATA_SPEC_T_CYCLE=4`.
  - It serializes the forks, so it overstates the shared-expert and router times.
  - Use it only for relative shares.

## Open leads

- **Fuse more of the main chain:** the HC6 down/reduce pair, GDN conv + step_norm, sigmoid_scale + combine. About +0.9 % per 100 kernels removed.
- **IQ4_XS model** (116.7 GiB instead of 130.8; about 21.4K expert slots instead of 15.9K at a 131K context):
  - Single stream with the new down kernel: code 249.6 vs Q4_K_M's 236.4; prose 168.6 vs 156.0. Same day, same build.
  - Its real case is parallel load: `--batch 4` aggregate (diff x2 / same x4 / diff x4) 153 / 209 / 180 vs Q4_K_M's 127 / 182 / 139.
  - Not switched yet.
- **Reading HC from the GGUF's Q8_0** instead of the pack's BF16 copy, which is itself a rounded copy of that Q8_0. Estimated +2.5 %. Not built; all 363 tensors must be checked first.

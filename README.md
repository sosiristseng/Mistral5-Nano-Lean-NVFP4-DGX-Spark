# Mistral 5 Nano Lean on One DGX Spark: ~60% fewer tokens, ~100 tok/s single, ~222 tok/s at 4

> **Experimental Fork:** This repository is an experimental fork of [sojufx/Mistral5-Nano-Lean-NVFP4-DGX-Spark](https://github.com/sojufx/Mistral5-Nano-Lean-NVFP4-DGX-Spark) exploring a standalone, SGLang-free multi-stage vLLM Docker image on CUDA 13.2.1 runtime (**72.3 GB → 20.1 GB**) with a Docker Compose workflow and persistent JIT/compute caches. See **[`COMPOSE.md`](COMPOSE.md)** for full details, setup instructions, and benchmark results.

Mistral 5 Nano is a strong model that thinks for a long time before it answers. **Mistral 5 Nano Lean gives the same kind of answers with much less thinking**, so jobs finish sooner at the same tok/s. This is the recipe I run every day on one NVIDIA DGX Spark (GB10), with the full 1M-token context, vision, tool calling and 4 users.

Weights: [sojufx/NemoChonk-Nano-95B-A7B-Lean-NVFP4](https://huggingface.co/sojufx/NemoChonk-Nano-95B-A7B-Lean-NVFP4)

**The shorter thinking comes from [detectivevoke's Mistral-5-Nano-Concise](https://huggingface.co/detectivevoke/Mistral-5-Nano-Concise).** They did the training. I blended it in at 75% strength, put it into my NVFP4 build and made it fast on the Spark.

> **Update, 26 December 2026: please pull and run `./build.sh` again.** Writing is another 2–3% faster ([details](#faster-expert-router)). If you built this before 25 December, two bugs are fixed too: one slightly garbled prompts ([details](#prompt-reading)), and one made the drafter guess worse ([details](#drafter-fix)). Those fixes made it write about 3–5% faster and read prompts about 9% faster. The weights haven't changed, so there's nothing to download again.

## Less thinking

Same questions at temperature 0 with `reasoning_effort: high`, one run each on my Spark (original on 23 December 2026, Lean on 25 December):

| | Original | Lean | Tokens used |
| --- | ---: | ---: | ---: |
| HumanEval (164 coding tasks) | 159 right, 218,771 tokens | **160 right**, 79,339 tokens | **−64%** |
| GSM8K (60 maths questions) | 59 right, 16,027 tokens | 59 right, 6,706 tokens | **−58%** |
| Tool calls (64) | not run | 64 right, 2,054 tokens | |

**Don't be fooled by the tok/s number.** Lean writes at about the same tok/s as the original, but it needs about 60% fewer tokens to finish. In these tests that works out to **answers about 2.4 times sooner on maths and 2.8 times on coding** (writing time only, worked out from the token counts; reading the prompt takes the same time).

**Quality looks level with the original in these tests.** One extra coding task right is well within chance, so I wouldn't call it better. These Lean scores are from after the 25 December engine fix. Before it, Lean got 156 coding tasks right with 90,268 tokens. The original ran before the fix and might gain a little from it too. I haven't compared the two on harder tests. Raw results: [after the fix](results/thinking-20261225-fixed.jsonl), [before it, with the original](results/thinking-20261225.jsonl).

**Why 75% and not 100%?** At full strength it thinks even less, but it got careless on longer coding jobs. On my 9 multi-step coding jobs with hidden checks, two runs each:

| Strength | Jobs fully right | Tokens |
| --- | ---: | ---: |
| 100% | 16 / 18 | 191K |
| **75% (this release)** | **18 / 18** | 231K |

I haven't run the original model on those jobs.

## Speed

Decode tok/s on one DGX Spark, 512 output tokens, temperature 0:

| | Code | Prose |
| --- | ---: | ---: |
| One user | **98.9** | **99.4** |
| 4 users, total | **222.7** | **221.6** |

Averages of 6 runs on 26 December 2026 ([raw](results/bench-router-20261226.jsonl)). Single runs vary: 92–102 for one user and 213–230 for 4. My server was also running a retrained drafter that isn't in this recipe; when I tested it on its own, it didn't change the speed measurably. For one user, the first token arrives in about 0.16 s on a short prompt.

### Prompt reading

Cold prompts, one user, medians of 3:

| Prompt | First version | Now |
| --- | ---: | ---: |
| ~19K tokens | 4,679 tok/s | **5,088 tok/s** |
| ~35K tokens | 4,648 tok/s | **5,002 tok/s** |

The prompt changes left decode speed the same: 89.6 / 90.0 for one user and 205.5 / 200.1 for 4 users, medians of 3 ([raw](results/bench-prompt-reading-20261225.jsonl)).

- **The bug.** With `TOPK=adaptive`, some tokens use fewer than 10 experts. My patch pointed each unused slot at the token's top expert with weight zero, which should have added nothing. When I compared the outputs, it had changed up to about 4% of a prompt's tokens in some layers. Unused slots are now left out completely. In the layers I checked, the new output is as close or closer to my more exact decode kernel.
- **Quality.** I reran the same tests after the fix: coding went from 156 to 160 of 164, and maths and tool calls stayed the same. That's one run each, so part of it could be luck.
- **Faster router.** The fork doesn't recognise the Spark's chip here and picks a slow FP32 routine. Prompts now use the tensor cores.
- **Less rebuilding.** 14 of the 28 expert layers keep their prompt-ready weights in memory (`KEEP_ROWS=14`). This costs about 2M tokens of chat cache.

### Drafter fix

The built-in drafter guesses the next token and the main model checks it. In Mistral's vLLM fork, the drafter saves a value for its experts, and the next line overwrites it before it's used. The experts then work from the wrong numbers, and the drafter guesses worse. The main model still checks every guess, so this cost speed, not quality.

| Same evening, same Spark | Before (2 runs) | After (median of 3) |
| --- | ---: | ---: |
| Guesses that were right | 61.0% | **67.1%** |
| One user, code | 95.9, 90.0 | **95.8** |
| One user, prose | 90.5, 91.9 | **93.9** |
| 4 users, code | 203.6, 206.3 | **213.7** |
| 4 users, prose | 167.1, 203.0 | **213.9** |

Raw: [before](results/bench-before-drafter-fix-20261225.jsonl), [after](results/bench-drafter-fix-20261225.jsonl). I ran into this while building a training copy of the drafter, then found that **[gitbisector](https://github.com/gitbisector) had already found and fixed it in vLLM** ([#75718](https://github.com/vllm-project/vllm/pull/75718), merged 22 December). The fork this recipe builds from doesn't have the fix yet, so [`patches/drafter-shortcut.diff`](patches/drafter-shortcut.diff) adds it.

### Faster expert router

For every token, a small router picks the experts. The fork doesn't recognise the Spark's chip and used a slow FP32 routine for it. Prompts moved to a faster one on 25 December, and now written tokens use one too ([`patches/decode-router.diff`](patches/decode-router.diff)).

| Time per decode step | Before | After |
| --- | ---: | ---: |
| One user | 17.9 ms | **17.4 ms** |
| 4 users | 35.1 ms | **34.3 ms** |

I restarted the server for each version (before, after, before, after) and took 8 readings each time. For one user, all 16 new readings beat all 16 old ones. With 4 users the readings overlap, so treat that gain as approximate. This timing is a better guide than tok/s, which also moves with how well the drafter guesses. The tok/s averages went up by 3–5% ([before](results/bench-before-router-20261226.jsonl)), and part of that is probably luck.

The new routine rounds a little differently, so long answers can come out worded differently. I haven't rerun the quality tests since this change.

The next step of a ~16K-token agent chat, with about 1,200 new tokens, starts in about 0.45 s, because only the new part is read.

## Install

You need a DGX Spark with Docker and the NVIDIA runtime, about 70 GB for the weights and about 50 GB for the image.

```bash
git clone https://github.com/sojufx/Mistral5-Nano-Lean-NVFP4-DGX-Spark.git
cd Mistral5-Nano-Lean-NVFP4-DGX-Spark
hf download sojufx/NemoChonk-Nano-95B-A7B-Lean-NVFP4 --local-dir ~/models/NemoChonk-Nano-95B-A7B-Lean-NVFP4
./build.sh      # builds the image from public sources (~20-30 min)
./start.sh      # port 8000 on localhost, model name "nemochonk"
```

The first start takes about 5–10 minutes. Check it with `NANO_URL=http://127.0.0.1:8000 python3 eval/checks.py smoke`.

**Already running my [Mistral 5 Nano recipe](https://github.com/sojufx/Mistral5-NemoChonk-Nano-NVFP4-DGX-Spark)?** The engine is the same. You still need to run `./build.sh` here once, because the drafter's word list is new; most of it comes from Docker's cache.

I assembled this repo from the setup I run in production. I haven't yet built it from an empty machine, so please open an issue if a step fails.

## What's different from my first Mistral recipe

- **Lean weights.**
- **Long chats resume properly.** The engine now keeps resume points inside a chat, not only at the end of a prompt (`CHAT_CACHE=1`). The next agent step went from 0.56 s to 0.45 s. Changing the tools or the system prompt still means a full re-read.
- **A drafter word list that fits Lean.** Lean uses slightly different words, and the old 32K list missed 9% of them. The new one has 49,280. The main model still checks every word, so the output doesn't change.
- **More free memory.** `MEMORY` is 0.75 instead of 0.83. With `KEEP_ROWS=14`, that leaves about 2.7M tokens of chat cache (4.7M with `KEEP_ROWS=0`).

Everything else is the same engine: my sparse 4-bit expert kernel, an NVFP4 trunk, an 8-bit head with a 2-bit screen, and MTP depth 1. The [first recipe](https://github.com/sojufx/Mistral5-NemoChonk-Nano-NVFP4-DGX-Spark) explains each part, with speed and quality tables.

## Settings

| Variable | Default | |
| --- | --- | --- |
| `CHAT_CACHE` | `1` | resume points inside long chats, `0` = engine default |
| `MEMORY` | `0.75` | share of the Spark's memory for the engine |
| `KEEP_ROWS` | `14` | expert layers (0–28) kept ready for prompts; `0` = about 2M more tokens of chat cache, about 5% slower prompts |
| `CONTEXT` | `1048576` | longest prompt plus answer |
| `SEQS` | `4` | users at the same time |
| `DRAFT_VOCAB` | `1` | 49K-word drafter list, `0` = full vocabulary |
| `MTP` | `1` | words guessed ahead; 1 is fastest on the Spark |
| `TOPK` | `adaptive` | 6–10 experts per token, `full` = always 10 |
| `TRUNK` | `nvfp4` | `mixed` or `fp8` = closer to the original, slower |
| `PORT` / `NAME` / `MODEL_DIR` / `IMAGE` | | |

The rest are at the top of [`start.sh`](start.sh).

## Good to know

- `reasoning_effort` accepts `low`, `high` and `max`. Thinking can't be switched off completely.
- Mistral recommends `temperature 1.0`, `top_p 1.0`, `min_p 0.005`. My thinking and quality tests ran at temperature 0.
- If your agent sends old thinking back with each message, strip `reasoning` and `reasoning_content` first. It bloats the prompt and caused loops for me.
- It's a preview model on a young engine. The longest prompt I've tested is about 60K tokens.

## Credits

- **[detectivevoke](https://huggingface.co/detectivevoke/Mistral-5-Nano-Concise)** for the Concise training that makes Lean think less.
- **[Mistral AI](https://mistral.ai)**, with NVIDIA, for Mistral 5 Nano and the [vLLM fork](https://github.com/mistral/Mistral5-NemoChonk-Preview).
- **[0x666c6f](https://github.com/0x666c6f/Mistral5-NemoChonk-Preview)** for the GDP kernels, parser cache and adaptive expert count.
- **[gitbisector](https://github.com/gitbisector)** for finding the drafter bug first and [fixing it in vLLM](https://github.com/vllm-project/vllm/pull/75718).
- [vLLM](https://github.com/vllm-project/vllm), [FlashInfer](https://github.com/flashinfer-ai/flashinfer), [flash-linear-attention](https://github.com/fla-org/flash-linear-attention) and [Triton](https://github.com/triton-lang/triton).
- Claude, which I built and tested this with.

My patches and scripts are Apache-2.0 ([`LICENSE`](LICENSE)); third-party notices are in [`NOTICE`](NOTICE). The weights are under the Mistral 5 Ecosystem Open-Weight License. "Model as a Service" businesses, and companies with more than $1B in revenue, need a separate agreement with Mistral.

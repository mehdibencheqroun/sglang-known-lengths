# Known answer lengths and waiting time in SGLang 1.0.1

The same 1,000 requests, sent at the same times to the same server setup:

| | Answer lengths hidden | Answer lengths known | Known, repeated |
|---|---|---|---|
| What each request sends | `max_new_tokens` 8,192 | `max_new_tokens` = the answer's length, and `ignore_eos` | the same |
| p99 time to first token | **92.9 s** | **162.5 s** | **162.7 s** |
| Requests that waited over 10 s | 9.4% | 27.0% | 27.0% |
| Failed requests | 0 | 0 | 0 |

"Known" is what SGLang's own benchmark tool sends by default. "Hidden" is what a chat request without a limit looks like to the scheduler for its first 4,096 tokens.

## Reproduce it

You need one NVIDIA A40 (48 GB) and about an hour and a half. In a fresh Python 3.12 environment:

```bash
pip install "sglang[all]==1.0.1" aiohttp -c constraints.txt && pip install ./plugin
```

```bash
./run.sh
```

`run.sh` starts the server, does both runs and prints both p99 values. To run only one of them, and record what the scheduler does:

```bash
MODES=known TAILTRACE_OUT=trace.pkl ./run.sh && python why.py mine/known trace.pkl
```

To recompute our values from the raw timings, without a GPU:

```bash
python p99.py results/hidden results/known results/known_repeat
```

## Why the waits grow

SGLang 1.0.1 charges a running answer of known length in full, up to 4,096 tokens. With hidden lengths the charge is about a tenth of that.

[Pull request 56979](https://github.com/sgl-project/sglang/pull/56979), which is in 1.0.1, stopped using the full charge to decide whether the next request fits. It projects when each running answer will end. But right after a request gets in, `budget_state()` still checks the full charge, finds it over the free memory, and marks the batch as full until a running request finishes. So under load about one request gets in for each one that finishes, while memory stays free.

In the repeat, the queue closed for lack of memory 297 times, **every time right after letting a request in**. While it was closed, 38% of the memory was free or evictable (median), and SGLang's own projection, recomputed by `why.py`, always had room for the next request.

Half-processed prompts also blocked the queue (eight times for over 5 s, 240 s in total in the repeat), because the same full charge decides whether they may go on. [Issue 58954](https://github.com/sgl-project/sglang/issues/58954) reports the same parking; there it ends with another request aborted for lack of memory.

**This matters mostly for benchmarks.** `ignore_eos` is used mostly there, so it distorts benchmark results more than production traffic.

**How much each check adds is simulated, not measured.** Our simulation gives these p99 values for this run, with the full charge used:

| In both places, as in 1.0.1 | Only after an admission | Only for half-processed prompts | Nowhere |
|---|---|---|---|
| 157 to 160 s | 111 to 130 s | 170 to 173 s | 11 to 14 s |

Changing only the check after an admission makes the p99 worse, because more half-processed prompts wait. The last column is an ideal scheduler, so a best case.

That known lengths can distort waits isn't our idea: see [SGLang issue 52821](https://github.com/sgl-project/sglang/issues/52821) and [paged-inference-engine](https://github.com/rishigolechha75-ux/paged-inference-engine/blob/main/WALKTHROUGH.md). Both expected known lengths to hide waits. Here they made them longer.

## How it works

- **Traffic:** 80% chat, 20% long reasoning answers, random arrivals at 0.429 requests per second. Prompts are random token ids. Lengths come from two public datasets.
- **Ending the hidden answers:** the plugin stops each one at its planned length. The scheduler doesn't see that length. Both runs use the plugin.
- **What was run how:** the repeat used a fresh copy of this folder on a new rented A40, installed with the command above and run with `MODES=known TAILTRACE_OUT=trace.pkl ./run.sh`. No code has changed since. The first two runs used the same client and plugin with our own start script, the model in a local folder, and a trace of the scheduler.

## Limits

- One model (Qwen3-8B), one type of GPU, one traffic mix, one sequence of requests. The hidden run was done once, the known one twice.
- We picked this sequence because a simulation predicted long waits. It doesn't show how often they happen.
- The runs were done on separately rented A40 servers. At the same batch size and memory use, their decode steps took the same time (within 0.2%).
- On another GPU the load is different, so the waits will be too.

## Data

`lengths.json` holds only pairs of token counts (prompt, answer), counted with the Qwen3-8B tokenizer. This repository contains information from WildChat-1M, which is made available under the ODC Attribution License. Sources: [WildChat-1M](https://huggingface.co/datasets/allenai/WildChat-1M) (ODC-BY) and [OpenR1-Math-220k](https://huggingface.co/datasets/open-r1/OpenR1-Math-220k) (Apache 2.0).

## License

Apache 2.0 (`LICENSE`) for the code, this text and the timings. The code and this text were written with an AI assistant (Claude).

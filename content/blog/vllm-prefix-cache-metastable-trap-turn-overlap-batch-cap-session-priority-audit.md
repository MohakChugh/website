---
title: "The vLLM Prefix-Cache Trap: Two Knobs That Fail Alone and Work Together"
date: 2026-12-28
tags: ["llm-serving", "kv-cache", "metastable-failures", "vllm", "simulation"]
excerpt: "A December 2026 paper shows a 3-minute burst can leave vLLM without its prefix cache for over an hour, at a load it handled before. It leaves open why open-loop load tests miss the failure. I built a block-level simulator that reproduces the paper's results with one fitted capacity. In it, overlapping turns explain all of the open-loop recovery. Capping the batch rescues 0 of 40 runs, session-priority scheduling rescues 0 of 40, and the two together rescue 40 of 40."
---

# The vLLM Prefix-Cache Trap: Two Knobs That Fail Alone and Work Together

An LLM agent resends its whole conversation on every turn. Prefix caching makes that affordable, but in vLLM the cache has no memory of its own. A finished request's KV blocks stay reusable only until a running request needs the space.

*Short Prompts, Still Trapped* (Kalmamatov and Tolubaeva, arXiv 2612.37815v2, 24 Dec 2026) shows how badly that can go. The authors ran Qwen3-4B on one RTX 3090 at 2.0 req/s, then added three minutes of unrelated requests. The cache never came back in the 75 minutes they watched. Median time to first token (TTFT) went from 0.1 s to about three minutes. The load was only 1.11× the **all-miss capacity**, the rate the engine sustains when every turn misses.

Three questions the paper leaves open can be tested in simulation:

1. The failure appears when turns wait for replies, but not when they are sent on a fixed schedule. Is that because scheduled turns overlap the previous turn and reuse its in-use blocks?
2. Is the cold state held by lost reuse, or just by the backlog?
3. What happens when load drops to between 0.56× and 1× the all-miss capacity?

## The simulator

It's about 100 dense lines of C that model the pool as 6,041 blocks of 16 tokens. It has reference counts, an LRU free queue with tail-first release, first-come-first-served (FCFS) admission, chunked prefill with a 2,048-token budget, and preemption of the newest request. Sessions follow the paper: 8 turns, prompts of 2,176 to 3,968 tokens, 128 output tokens and a mean think time of 5 s. One engine step costs:

```c
double dt = 0.020 + 0.000149 * prefill_tokens + 0.0003 * decoding_requests;
```

I chose the prefill coefficient to match the measured all-miss capacity. The other two are plausible guesses, varied later. Everything below the first row is a prediction:

| | Paper | Simulator |
|---|---|---|
| All-miss capacity (fitted) | 1.80 req/s | 1.79 |
| Closed loop, cold after burst | 5 of 5 | 40 of 40 |
| Held (scheduled, but never before the reply) | 5 of 5 | 40 of 40 |
| Open loop (scheduled regardless) | 0 of 5 | 0 of 40 |
| Completions while cold | ~1.75 req/s | 1.74 |
| Preemptions, 3,000 s window | 151–182 | 152 (mean) |
| Late TTFT, held | 104–163 s | 133 s |
| Drain time after dropping to 1.0 req/s | 2,380–2,950 s | 1,710–3,050 s |

Two of the 40 no-burst controls went cold on their own, compared with none of the paper's 16.

## Overlap explains the open-loop recovery

Simply banning in-flight reuse under open release is a bad test. The paper's open schedule spaces turns by think time alone, so about 40% of turns overlap even when the engine is healthy. With the ban, my engine went cold before the burst arrived.

A cleaner test is to record each turn's release time from a healthy closed-loop run, then replay those timestamps with the burst added. Before the burst, nothing overlaps.

| Replay of recorded timestamps, plus burst | Cold | Recovered |
|---|---|---|
| Normal | 2 of 40 | 37 of 40 |
| In-flight reuse disabled | **40 of 40** | 0 of 40 |

The normal replay matches the no-burst control exactly: 2 cold, 37 recovered and 1 in between. **In this model, overlap accounts for all of the recovery.**

The mechanism is a feedback loop that flips sign. Under open release, a session's later turns keep arriving while the engine is behind. They queue near each other, get admitted near each other, and share blocks that are in use and so can't be evicted. The further behind the engine falls, the better its hit rate gets. Real agents can't do this, because they have to read a reply before writing the next prompt.

So **replaying production timestamps can hide this failure**, even with a real trace. Make each turn wait for its previous reply.

## Lost reuse holds the trap shut

I gave the closed-loop engine a perfect second tier, where evicted prefixes come back at zero cost. Same burst, same backlog: it recovered in 40 of 40 runs. A backlog alone isn't enough to sustain the cold state at this load.

Losing the cache once isn't enough either. Flushing every idle prefix at a single instant, with no burst, had no lasting effect. The trap needs the pool to stay full long enough for misses to feed on themselves. Left alone after that, all 40 runs were still cold after five hours.

## Small load cuts barely help

The backlog drains at roughly the all-miss capacity minus the new load, so recovery time blows up as the two approach each other. I cut the load after 75 minutes of cold running, with 20 seeds each:

| New load (× all-miss capacity) | Median time to empty the queue |
|---|---|
| 0.56 | 35 min |
| 0.78 | 90 min |
| 0.89 | 4.1 h |
| 0.95 | 15 of 20 never drained in 15 h |

This fits a hardware result the paper cites from related work on SGLang: at 0.95×, hits returned within 12 hours in 1 of 6 runs. If you shed load to escape, cut deep and restore it afterwards.

## The fix needs two knobs

An idle prefix survives for about as long as it takes new allocations to consume the free part of the pool:

```python
def idle_lifetime(pool, running, tokens_per_req, completions_per_s):
    free = pool - running * tokens_per_req
    return free / (completions_per_s * tokens_per_req)

idle_lifetime(96_656, 16, 3158, 1.55)   # 9.4 s
```

A follow-up turn hits only if its **think time plus queue wait** is shorter than that. So there are two ways to miss, and each has its own knob:

- `--max-num-seqs` caps the running batch, which leaves free space and lengthens the lifetime.
- `--scheduling-policy priority`, with each request's `priority` set to its session's start time, lets follow-up turns skip the backlog and shortens the wait.

| Recovered after the burst | FCFS | Oldest session first |
|---|---|---|
| No effective cap | 0 of 40 (lifetime 0.6 s, wait 133 s) | 0 of 40 (lifetime 0.6 s, wait 1.8 s) |
| Batch cap of 16 | 0 of 40 (lifetime 10 s, wait ~220 s) | **40 of 40** |

Each knob alone fixes one term and leaves the other fatal. Someone trying them one at a time would reject both. The cap alone even does harm: it lowers the all-miss capacity by 10%, from 1.79 to 1.61 req/s, so the backlog grows faster.

The pair also works as a rescue. Switched on 15 minutes after the burst ended, it recovered 38 of 40 cold engines, with a median of 20 minutes to clear the queue. Admitting the request with the longest resident prefix first did slightly better, at 40 of 40, but it can starve new sessions. Oldest-first can't, and it needs no engine changes.

The cap has a cliff. With oldest-first turned on mid-failure:

| Batch cap | Idle lifetime when cold | Recovered 25–35 min later |
|---|---|---|
| 10 | ~15 s | 29 of 40 |
| 16 | ~9 s | 38 of 40 |
| 22 | ~5 s | 6 of 40 |
| 26 | ~3 s | 0 of 40 |

In this workload the lifetime had to be about twice the mean think time. At one think time the rescue mostly fails. Too low a cap costs throughput instead.

## Where this stops working

**It's a simulation.** The paper reports that a cap of 16 already limits its healthy engine. Mine barely noticed it, so measure your own warm batch size first.

**The guessed step costs matter.** I re-ran the main cells with three other splits of step cost, each refitted to about the same capacity. The trap, the overlap result and the failure of each knob alone held in all of them. The combined fix, on from the start, recovered 35 to 40 of 40. As a rescue it was more fragile: with a 30 ms base step, oldest-first saved only 7 of 40. That engine is marginal anyway: 14 of its 40 controls went cold with no burst.

**Longer think times break it.** With a 10 s mean, 32 of 40 controls went cold unprovoked, and the pair recovered only 7 of 40. At that point there isn't enough GPU memory to hold idle sessions, and you need fewer sessions or a host-memory KV tier.

## What to take away

- Test with a burst, make turns wait for replies, and keep watching long after the burst ends.
- Alert on idle-prefix lifetime against think time. Hit rate only tells you after the cache is gone.
- Reserve pool space for idle sessions **and** let their next turn jump the queue. Either one alone looks like it does nothing.

---
title: "DualPipe, Audited: The Bubble Formula Holds Only When B−W ≥ max(F, W), and the Unpaired Chunks Cost More Than the Bubble"
date: 2026-12-15
tags: [pipeline-parallelism, distributed-training, moe, deepseek, reproducibility]
excerpt: "I transcribed DualPipe's and DualPipeV's step() schedules from DeepSeek's reference code into a discrete-event replay. At F = W = B/2 it reproduces the published bubble (PP/2−1)(F&B+B−3W) and the PP+1 activation peak exactly. Away from that point the formula holds only when the input-gradient backward is the longest chunk. Outside that regime it can be 2× too low, or even negative. More importantly, the bubble leaves out the 17–23 forward chunks per rank (at PP=16) that run with no backward partner and so expose their all-to-all. At a 1:1 compute-to-comm ratio and the minimum 32 micro-batches, that exposed comm takes 22.5% of the step against 13.9% for the bubble. The step reaches 95% efficiency only at about 350 micro-batches."
---

**DualPipe** is the pipeline schedule behind DeepSeek-V3 ([tech report §3.2.1, arXiv 2412.19437](https://arxiv.org/abs/2412.19437); [reference code](https://github.com/deepseek-ai/DualPipe)). It has two ideas. First, feed micro-batches from **both ends** of the pipeline, so rank `r` holds stage `r` of one direction and stage `PP−1−r` of the other. Second, pair a forward chunk of one micro-batch with a backward chunk of another, so each chunk's expert-parallel all-to-all hides behind the other's compute. The README sums it up in one table:

| Method | Bubble | Params/device | Activations/device |
|---|---|---|---|
| 1F1B | (PP−1)(F+B) | 1× | PP |
| ZB1P | (PP−1)(F+B−2W) | 1× | PP |
| DualPipe | (PP/2−1)(F&B+B−3W) | 2× | PP+1 |

`F`, `B` and `W` are forward, full-backward and weight-gradient chunk times; `F&B` is one overlapped forward+backward pair. I wanted to know when the formula is exact, and whether "bubble" is the right metric for a schedule built to hide communication. (Earlier posts cover the background: [zero-bubble PP](/blog/zero-bubble-pipeline-parallelism-splitting-backward-pass) and [the MoE dispatch DualPipe overlaps](/blog/ibgda-kernel-initiated-rdma-moe-expert-parallel-dispatch).)

## A literal replay of `step()`

The reference `DualPipe.step()` is eight loops: `nF0`, `nF0F1`, `nB1W1F1`, the main `nF0B1F1B0`, `nB1F1B0`, `nB1B0`, `nWB0` and `nW`. Every loop's trip count depends on `half_rank = min(r, PP−1−r)`. I copied the loops verbatim, including the middle-rank special case that deliberately skips overlapping the first pair, and the zero-bubble toggle inside `nB1B0` that depends on parity. Then I replayed them with one rule:

```python
# An op starts when the rank is free AND its data dependency has arrived.
# Forward of micro-batch k at stage s needs F(k, s-1); backward needs B(k, s+1),
# or its own F(k, s) at the loss stage. "Bz" = input-grad-only backward (B - W),
# whose weight grad is queued FIFO and drained later by a W op.
deps = [('F', p, st-1, k)] if isF and st > 0 else []
if not isF:
    deps = [('B', p, st+1, k)] if st < n_stages-1 else [('F', p, st, k)]
start = max([t_free[r]] + [done[d] + LAT for d in deps + pending_recvs])
end   = start + dur[kind]          # F, B, Bz=B-W, W, or FB for the pair
```

`pending_recvs` reproduces a quirk: `_commit_and_wait_comm()` blocks on *every* posted receive, so in `nB1W1F1` the `W` waits for an `F1` input it doesn't use. Removing the coupling changes nothing. As a control, the same engine on plain 1F1B reproduces `(PP−1)(F+B)` exactly for PP = 4, 8, 16.

## Check 1: the canonical point reproduces exactly

At `F = 1, B = 2, W = 1, F&B = F+B`, so that forward, input-grad and weight-grad chunks all cost the same, the replay matches the table everywhere I tried: PP ∈ {4, 8, 16}, m ∈ {2PP, 4PP, 8PP}, for both DualPipe and DualPipeV.

| PP (stages) | DualPipe bubble | formula | peak activations |
|---|---|---|---|
| 4 | 2.0 | 2.0 | 5 |
| 8 | 6.0 | 6.0 | 9 |
| 16 | 14.0 | 14.0 | 17 |

Every rank has the same bubble, and it doesn't depend on m. Peak activations are PP+1, as claimed. DualPipeV ("cut-in-half", with PP/2 devices holding PP stages) gives the same numbers, as expected: it is the same dependency graph folded in half.

## Check 2: the formula has a regime

Sweeping 40 random `(F, B−W, W, F&B)` points, the bubble's slope per extra rank pair equals `F&B + B − 3W` exactly inside one regime:

**B − W ≥ max(F, W)**, meaning the input-gradient backward is the longest of the three chunk types.

Inside that regime the formula is slightly pessimistic. The replay gives `formula − min(F, (PP/2−1)(B−W−F))`, so the formula overestimates by at most one forward chunk. That's why the canonical point (`B−W = F`) is exact.

Outside the regime the formula underestimates, sometimes badly:

| F | B | W | F&B | PP | replay | formula |
|---|---|---|---|---|---|---|
| 1 | 1.5 | 1 | 2.5 | 8 / 16 | 6 / 14 | 3 / 7 |
| 1 | 2.5 | 2 | 2.5 | 8 / 16 | 3.5 / 9.5 | **−3 / −7** |

The second row is a negative bubble: `−3W` assumes each deferred weight-gradient chunk fills a hole, but once `W` outgrows the holes, the excess lands on the critical path.

For a transformer layer the bad regime is unusual. Attention's core backward has no weight gradient, FlashAttention's backward costs about 2–2.5× its forward, and both recomputation and the EP backward dispatch/combine land in `B−W`. It can fail for weight-heavy stages such as an embedding or LM-head stage, which are exactly the uneven first and last stages pipelines tend to have.

When `F&B < F+B` the bubble also varies by rank. At `F&B = B = 2` it is `[1, 2, 3, 3, 3, 3, 2, 1]` across 8 ranks, and the formula gives the middle ranks' maximum.

## Check 3: the bubble misses the bigger cost

DualPipe pairs chunks only in the main loops (`nF0B1F1B0`, `nB1F1B0`). Every chunk in the warm-up and cool-down runs alone, so its all-to-all is exposed. Counting from the transcribed loops, each rank runs this many unpaired forward chunks (and as many unpaired backward chunks):

```
unpaired_F(r) = 3·(PP/2) − half_rank − 1      (+1 on the two middle ranks)
```

That count **doesn't depend on m**. At PP = 16 it is 23 on the edge ranks and 17 in the middle. At the reference implementation's minimum of `m = 2·PP = 32` micro-batches, that's 72% and 53% of all forward chunks. At m = 120 it is still 19% and 14%.

The table can't show this: an exposed all-to-all just makes `F` longer, which counts as busy time. So I separated them, giving each chunk compute `f = b_in = w = 1` and gave each `F` and each input-grad `B` an all-to-all of `c = ρ·f`. That makes `F = f+c`, `B = b_in+w+c`, `W = w`, and `F&B = max(f+b_in+w, 2c)`, a pair whose comm is fully hidden. DeepSeek reports a compute-to-communication ratio of about 1:1 for its cross-node EP, so take ρ = 1:

| m (PP=16) | efficiency | bubble | exposed comm | 1F1B (no overlap) | ZB1P (no overlap) |
|---|---|---|---|---|---|
| 32 | 63.6% | 13.9% | **22.5%** | 40.9% | 46.8% |
| 64 | 77.7% | 8.5% | 13.8% | 48.6% | 52.6% |
| 120 | 86.7% | 5.1% | 8.2% | 53.3% | 55.8% |
| 256 | 93.3% | 2.6% | 4.1% | 56.7% | 58.0% |

Efficiency here is useful compute ÷ step time. At every m, exposed communication costs about 1.6× as much as the bubble the table reports. This config sits on the regime boundary (`B−W = F = 2`), so the bubble column is the formula's own value, 21 time units. Reaching 95% takes m ≈ 350 micro-batches per pipeline. The baselines are much worse because they hide no communication at all. DualPipe's real advantage is the overlap, not the bubble. With no overlap at the canonical point (`F&B = F+B`), DualPipe beats ZB1P's bubble by exactly one `F`, whatever PP is: `2(PP/2−1)` against `PP−1`.

For DeepSeek-V3's published layout (2048 GPUs, PP = 16, so 128 pipeline replicas), the final batch of 15,360 sequences is 120 per replica: the m = 120 row, roughly 13% of the step lost even at perfect 1:1 overlap. At the start of the batch-size ramp, 3,072 sequences gives 24 per replica, below the `num_chunks >= 2·num_ranks` (32) the public reference code asserts. Their internal framework may chunk differently; the open-source version couldn't run that configuration as published.

## Check 4: the steady state has zero slack

Adding a point-to-point latency `LAT` to every send gives `dT/dLAT = 140` at PP=16, m=120: about one latency per scheduled chunk. Every pair in the main loop consumes what its neighbor produced in the previous slot, so no slack absorbs a hop. At `LAT = 0.1·f` efficiency drops from 86.7% to 83.9%. Real kernels can send a forward's activations before the paired backward finishes, so read 140 as an upper bound. Still, pipeline latency and jitter get paid per chunk, not once per step.

## What to take from it

- **The bubble formula is right where most transformers live**: exact or within one `F` whenever `B−W ≥ max(F, W)`. Check it per stage; embedding and LM-head stages can come out 2× low or negative.
- **Measure exposed communication, not just the bubble.** The `3·PP/2 − half_rank − 1` unpaired chunks per rank don't shrink with m, and at ρ = 1 they cost more than the bubble.
- **m is the real knob.** 64 → 256 micro-batches takes efficiency from 77.7% to 93.3%, paid for in global batch size, and the 2·PP floor rules out small batches.

All of this is ~190 lines of Python: both `step()` functions transcribed plus a dependency-driven event loop. It assumes non-blocking sends, uniform chunk durations and balanced stages. Real runs violate all three, each pushing toward the pessimistic side of these tables.

---
title: "Can a Higher Hit Ratio Hurt Throughput? Audited: The Drop Is Exactly 1 − S_head/S_delink, and One try_lock Removes It"
date: 2026-12-27
tags: [caching, queueing-theory, performance, concurrency, lru]
excerpt: "A CMU paper shows LRU cache throughput falling as the hit ratio rises, because hits queue for the list's delink operation. I re-solved its queueing model exactly. The worst-case drop has a closed form, 1 − S_head/S_delink = 15.7%, so the effect depends on a 0.11 µs gap between two service times. On a real mutex-guarded LRU I measured hits costing 4% more than misses and saw a plateau, not a decline. The production cache the prototype builds on uses try_lock on hits, which took my benchmark from 1.04 to 17.3 Mops/s at a 100% hit ratio. That fix has a cost the throughput plot hides: under load, promotions starve and LRU decays into FIFO."
---

Qiu, Yang and Harchol-Balter ask an uncomfortable question in [Can Increasing the Hit Ratio Hurt Cache Throughput?](https://arxiv.org/abs/2404.16219) (v4, November 2024). Their answer for LRU is yes. Past a critical hit ratio, more hits mean fewer requests per second.

The mechanism is sound. I wanted to know how large the drop is, what it depends on, and whether it survives in caches people deploy.

## The model

The setup is a closed system: 72 threads, each issuing a new request when its last one finishes. Lookup (0.51 µs) and disk (100 µs) run fully in parallel. List operations are serialized, so each is a queue:

- a **hit** visits delink (0.70 µs), then head update (0.59 µs)
- a **miss** visits disk, then tail update (under 0.59 µs), then head update

Standard bottleneck analysis bounds throughput by the smaller of two terms:

```python
def lru_bound(p, N=72, disk=100):
    think  = 0.51 + (1 - p) * disk
    demand = 0.70 * p + 0.59          # tail update taken as 0
    return min(N / (think + demand),
               1 / max(0.59, 0.70 * p))
```

As `p` grows, the first term rises because fewer requests wait on disk. The second is flat until `0.70p > 0.59`, then falls. That crossing, `p = 0.84`, is where hits start to hurt. FIFO and CLOCK do no list work on a hit, so their bounds only rise.

That is only a bound. With exponential service times, Mean Value Analysis solves the network exactly:

```python
def mva(D, Z, N):
    Q = np.zeros(len(D))
    for n in range(1, N + 1):
        R = D * (1 + Q)          # arrival theorem
        X = n / (Z + R.sum())
        Q = X * R
    return X
```

| Threads | Disk | Peak at `p` | Peak Mops/s | At `p = 1` | Loss |
|---|---|---|---|---|---|
| 16 | 100 µs | 0.98 | 1.42 | 1.41 | 0.6% |
| 72 | 500 µs | 0.94 | 1.51 | 1.43 | 5.1% |
| 72 | 100 µs | 0.75 | 1.69 | 1.43 | 15.2% |
| 72 | 5 µs | 0.45 | 1.70 | 1.43 | 15.7% |

As the paper says, more cores and faster disks move the peak left. The loss, though, stops growing at 15.7%.

## The drop is a ratio of two constants

Peak throughput is at most `1/S_head`. At `p = 1` it is `1/S_delink`. So:

```
max loss = 1 − S_head / S_delink = 1 − 0.59/0.70 = 15.7%
```

Neither thread count nor disk speed appears. They decide *whether* you reach the ceiling, not how high it is. If delink were as cheap as head update, throughput would level off: MVA gives 1.69 at the peak and 1.67 at `p = 1`.

So the finding splits in two:

1. **Hits stop helping** once a serialized operation on the hit path saturates. This is robust.
2. **Hits actively hurt** only if that operation costs more than the one it displaces. This rests on a 0.11 µs difference measured on one machine.

The same formula clarifies probabilistic LRU, where a hit skips promotion with probability `q`. The paper says only `q ≥ 1 − 1/N` behaves like FIFO. In the bound, the loss is `1 − p*` with `p* = S_head / ((1−q)·S_delink + q·S_head)`. Using the paper's `q = 0.5` constants throughout, that is 9% at `q = 0.5` and 2% at `q = 0.9`. The decline fades quickly. What needs an extreme `q` is absolute throughput: at `p = 1` the list stops being the bottleneck only when `1 − q < Z_lookup / (N · S_delink)`, about 1 in 110 here.

## One list usually means one lock

The model gives delink and head update separate queues. In many implementations, one mutex covers the whole list. Then a hit and a miss each make one visit to the same queue, and the condition is simpler: **throughput falls with hit ratio only if the hit's critical section is longer than the miss's.**

I tested that on an Apple M3 Pro with six threads, a million-node doubly linked list, Zipf-like accesses, a forced hit ratio and a 5 µs spin as the disk.

With the lock saturated, a `std::mutex` hit cost 973 ns and a miss 937 ns (medians of 25 runs, overlapping interquartile ranges). That 4% gap predicts a drop too small to see, and I didn't see one:

| Hit ratio | Blocking LRU | `try_lock` LRU |
|---|---|---|
| 0.40 | 1.04 | 1.23 |
| 0.60 | 1.13 | 1.68 |
| 0.80 | 1.07 | 2.57 |
| 0.90 | 1.09 | 3.92 |
| 0.98 | 1.03 | 8.43 |
| 1.00 | 1.04 | 17.27 |

*Mops/s, median of five runs. Blocking LRU's individual runs span 0.89–1.17.*

Going from 40% to 100% hits bought *nothing*. This is a different CPU with far fewer threads, so it doesn't contradict the paper's Xeon measurements. It shows the slope isn't universal.

## The one-line fix was already upstream

The paper's prototype builds on the cache in Meta's HHVM. This is [HHVM's own hit path](https://github.com/facebook/hhvm/blob/master/hphp/util/concurrent-lru-cache.h), abridged:

```cpp
// Acquire the lock, but don't block if it is already held
std::unique_lock<ListMutex> lock(m_listMutex, std::try_to_lock);
if (lock) {
  ListNode* node = hashAccessor->second.m_listNode;
  if (node->isInList()) {
    delink(node);
    pushFront(node);
  }
}
return true;
```

If the lock is busy, the promotion is skipped. The header comment says so: "some LRU update operations will be omitted." Its sharded wrapper defaults to one shard per hardware thread. The paper's Table 1 does list HHVM under probabilistic LRU, not LRU, so the declining curve belongs to a blocking variant, not to HHVM as shipped.

`try_lock` is probabilistic LRU with a self-tuning `q`: promote always when idle, rarely when contended.

## What try_lock costs you

Skipped promotions are lost recency information. I simulated 72 threads on one unsharded list, using the paper's constants merged into a single lock (hit 1.29 µs, miss 1.18 µs) with first-come-first-served handoff.

At `p = 1`, only 0.55% of hits promote. With a 5 µs disk and `p` between 0.4 and 0.99, the figure is **zero**. Misses still block, so a queue of evictions always holds the lock and `try_lock` never finds it free. The eviction traffic starves the promotions, and LRU becomes FIFO.

This depends on the lock. A mutex that lets newcomers barge in, like the one in my benchmark, still promoted 23–79% of hits. Sharding helps too.

Here is what promotion probability does to the hit ratio (Zipf 0.99, one million keys):

| Cache size | LRU | Promote 1.4% | FIFO | CLOCK |
|---|---|---|---|---|
| 50k | 70.3% | 67.2% | 67.0% | 71.2% |
| 100k | 76.6% | 73.7% | 73.5% | 77.4% |
| 400k | 90.3% | 88.2% | 88.0% | 90.6% |

At 100k entries, falling from LRU to FIFO means 13% more misses. CLOCK avoids the trade. A hit sets a bit without locking, and that bit survives contention. It also beats LRU on this static workload; real traces will vary.

## "Hurts throughput" is not "hurts latency"

In a closed loop, response time moves inversely with throughput, so the paper concludes latency also worsens. That holds when 72 threads always have another request ready. Most services see arrivals they don't control.

I put the same stations in an open model with Poisson arrivals and a 100 µs disk. At 1.2 Mops/s, 84% of LRU's 1.43 capacity at `p = 1`, mean latency falls from 20.6 µs at `p = 0.84` to 6.9 µs at `p = 1`. A perfect hit ratio stays optimal until about 92% of that capacity. With a 5 µs disk the threshold drops to 65%, because each miss avoided saves less.

So don't shrink a cache because of this result. At ordinary load you'd get worse latency and more backend traffic.

## What to take from it

- **Plot throughput against hit ratio at full thread count.** A flat line means a serialized hit path, and a bigger cache won't raise capacity.
- **Measure the hit and miss critical sections separately.** Their ratio tells you the sign and size of the slope before you run the sweep.
- **If you use `try_lock`, export the promotion rate.** Near zero, you are running FIFO under an LRU label.
- **Prefer hits that write no shared list state**, as in CLOCK, SIEVE or S3-FIFO.

The paper's central advice holds: hit ratio alone doesn't rank eviction policies. I'd restate the headline, though: the robust effect is that a lock on the hit path stops extra hits from helping. Whether they also hurt depends on which critical section is longer.

*Caveats: my model runs reuse service times the paper measured on a Xeon 8360Y. The single-lock constants are sums of theirs, not measurements. I dropped the 12-thread runs with a custom spinlock because thread preemption made them meaningless; `std::mutex` at 12 threads was flat as well.*

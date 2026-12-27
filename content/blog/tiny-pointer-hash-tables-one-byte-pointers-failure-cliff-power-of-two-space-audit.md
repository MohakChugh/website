---
title: "Tiny Pointer Hash Tables, Audited: One-Byte Pointers Hold at 95% Load, and the 105% Space Figure Needs the Right Key Count"
date: 2026-12-28
tags: [hash-tables, data-structures, performance, algorithms, memory]
excerpt: "Tiny Pointer Hash Tables replace 8-byte chain pointers with one byte and can use less memory than the raw data. I worked out how often a one-byte pointer allocation fails under churn: about 1 in 10^29 inserts at 95% load, but 1 in 140 at 98%. The 105.4% space figure comes from a table sized just under a power of two. One key past it, the authors' library drops from 101.6% to 95.5%, and a small sizing change gets that back at the cost of slower lookups."
---

Chained hash tables have a reputation for wasting memory. With 8-byte keys, 8-byte values and 8-byte pointers, half the table is pointers once you count the bucket array.

[Succinct and Fast Tiny Pointer Hash Tables](https://arxiv.org/abs/2607.28892) (VLDB 2026) shrinks those pointers to one byte. Its space-optimized version, Chained-TPHT, reports 105.4% space efficiency: the table is *smaller* than the keys and values stored in it.

I checked how often a one-byte pointer fails, and when the table really beats 100%.

## How one byte can be a pointer

A tiny pointer only means something to its owner. Memory is split into bins of 127 slots. The owner's ID hashes to two candidate bins, and the allocator picks the emptier one. The byte stores which bin was picked (1 bit) and the slot inside it (7 bits, with zero reserved for null).

```c
uint8_t tp_alloc(Table *t, uint64_t id) {
    uint32_t a = h0(id) % t->nbins, b = h1(id) % t->nbins;
    int second = t->used[b] < t->used[a];
    uint32_t bin = second ? b : a;
    if (t->used[bin] == 127) return 0;      // both bins full
    t->used[bin]++;
    return (second << 7) | pop_free(t, bin); // slot 1..127
}

Entry *tp_deref(Table *t, uint64_t id, uint8_t p) {
    uint32_t bin = (p >> 7 ? h1(id) : h0(id)) % t->nbins;
    return &t->slots[bin * 127 + (p & 127) - 1];
}
```

Following the pointer costs a hash but no extra memory access. In a chain, the ID is the *address of the pointer byte itself*, which is unique and always known during a walk.

This complicates deletes. You can't unlink a node from the middle of a chain, because its successor was placed using the address of the pointer you'd be removing. The authors' code instead copies the last node's key and value over the deleted one and frees the last node. So every delete walks the whole chain.

The second trick is quotienting. The bucket number encodes part of the key, so those bits aren't stored. With 2^24 buckets, each key shrinks from 8 bytes to 5.

Both tricks are needed. This is my arithmetic for 2^24 entries, with tiny-pointer slots 95% full and the other rows given perfectly full slots:

| chain pointer | full keys | quotiented keys |
|---|---|---|
| 64-bit pointer | 50% | 55% |
| 32-bit index | 67% | 76% |
| one-byte tiny pointer | 85% | **101.6%** |

## How often does allocation fail?

An insert fails if both bins are full. The paper measures a maximum load of 98.2% for insert-only use and 95% under alternating inserts and deletes. It also says the failure probability "is not simply a per-operation constant".

For a table that churns indefinitely, a per-operation rate is the number you want, and you can calculate it. Let x_i be the fraction of bins holding at least i entries. In steady state, with random deletes, the flow from i−1 to i entries equals the flow back:

```text
Λ · (x_{i-1}² − x_i²) = i · (x_i − x_{i+1})      x_0 = 1, x_128 = 0
P(insert fails) = x_127²
```

Here Λ sets the insert rate per bin. Solve it for a target load and you get a failure rate that doesn't depend on table size. I compared it with a simulation of random replacement, after a warm-up of eight full turnovers:

| load | predicted failures per insert | simulated |
|---|---|---|
| 95% | 4 × 10⁻³⁰ | none |
| 96% | 7 × 10⁻¹³ | none |
| 96.5% | 1.5 × 10⁻⁸ | 1.7 × 10⁻⁸ (only 4 events) |
| 97% | 9.3 × 10⁻⁶ | 9.6 × 10⁻⁶ |
| 97.5% | 5.6 × 10⁻⁴ | 5.6 × 10⁻⁴ |
| 98% | 7.2 × 10⁻³ | 7.3 × 10⁻³ |

This is a cliff. Three points of load cost 27 orders of magnitude. The 95% default in the authors' [standalone library](https://github.com/Xilinion/TPHT) is well chosen: you will never see a failure from random churn there. At 98%, close to the insert-only limit, 1 insert in 140 fails.

The same calculation shows what each pointer bit buys. For one failure per 10¹² inserts:

| pointer size | bin size | max load |
|---|---|---|
| 5 bits | 15 | 69% |
| 6 bits | 31 | 84% |
| 7 bits | 63 | 92% |
| 8 bits | 127 | 96% |

Random deletion might be too kind, so I tried other patterns. Oldest-first deletion at 97% gave 7.1 × 10⁻⁶, slightly better than random. Expiring 5%, 10%, 20% or 50% of entries at once and refilling produced no failures at 95% or 96%, in about 40M inserts each.

There is a theoretical warning here. The paper cites [Bansal and Kuszmaul](https://arxiv.org/abs/2205.06558), who prove that two-choice placement loses its guarantees under adversarial deletes, and that reusing the same IDs makes tight balance impossible in the worst case. Chained-TPHT does reuse IDs, since bucket addresses never change. Recycling keys from a fixed pool didn't hurt in my tests: with a pool 5% larger than the table, failures at 97% were about 100× *rarer*. That says nothing about attackers.

## Where 105.4% comes from

The paper's benchmark script uses a capacity of 16,777,215, one less than 2^24, and fills it to 99%. Both details matter.

**The fill level.** 99% is past the paper's own 98.2% limit. When I simulated that exact geometry, the first failure came at 98.1–98.3% load, and about 1,050 of the 16.6M inserts had failed by the end. The harness's fill loop ignores the return value of `Insert`, so I'd expect the real run to drop a similar number silently. That is only 0.006% of keys, so the figure isn't distorted, but it isn't a load you could run at. At 95% load, the same layout gives 101.2%.

**The key count.** The bucket array holds one byte per bucket and is rounded *up* to a power of two. Just below the power of two, that is one byte per key. Just above, it is two. Here is the authors' library, filled to its stated capacity:

| keys | space efficiency |
|---|---|
| 8,388,608 (2^23) | 95.2% |
| 12,000,000 | 99.1% |
| 16,777,216 (2^24) | **101.6%** |
| 16,777,217 | **95.5%** |
| 25,000,000 | 99.4% |
| 33,554,432 (2^25) | 101.6% |

One extra key costs six points. Up to 2^23 keys it can't reach 100% at all, because the stored key still needs 6 bytes. From there to 2^31, it beats 100% only when the key count is above about 80% of the next power of two.

## A small sizing fix

Rounding the bucket count *down* saves up to a byte per key and costs nothing in key size, provided the stored key still takes the same number of bytes:

```c
size_t up = pow2_ceil(n), down = up > n ? up / 2 : up;
buckets = key_bytes(down) == key_bytes(up) ? down : up;
```

I patched the library this way, and its own test suite still passes in the default build.

| keys | original | patched |
|---|---|---|
| 12,000,000 | 99.1% | 99.1% (rounds up, as before) |
| 16,777,217 | 95.5% | 101.6% |
| 25,000,000 | 99.4% | 103.7% |
| 33,554,431 | 101.6% | 104.9% |

Every size from 2^24 up now stays above 100%.

The price is longer chains. With α keys per bucket, a successful lookup visits 1 + α/2 nodes and a miss visits α. At 25M keys, α doubles from 0.75 to 1.49. On an M3 Pro, taking the best of four interleaved rounds, hits went from 178 to 226 ns and misses from 107 to 191 ns. The machine was busy and rounds varied by up to 1.9×, so trust the direction more than the ratio. If your lookups mostly miss, keep the original rounding.

## One formula to correct

The paper says a lookup finishes in a single probe with probability at least 1 − e^(−α) ≥ 63.2% when α ≤ 1. That expression is the fraction of *non-empty buckets*, and it falls *below* 63.2% as α shrinks. The fraction of keys that sit first in their chain is (1 − e^(−α))/α. The two agree only at α = 1. The correct version is better news: at α = 0.5, 79% of hits take one probe, not 39%.

## What I'd take from this

- **One-byte pointers work.** Keep the slot array at 95% and allocation failure is not a practical concern for non-adversarial workloads. Don't push past 96%.
- **Plan around powers of two.** If you're choosing Chained-TPHT for space, check your key count first, or change the rounding.
- **It's a space design.** The paper's other variant, Flattened-TPHT, is the fast one, at a reported 83.4% efficiency. I didn't test it.

The idea also travels beyond hash tables. [Crumple](https://arxiv.org/abs/2612.38019), posted this month, uses tiny pointers to shrink page table entries by 4×.

---
title: "Engram, Audited: Tokenizer Compression Reproduces to the Merge and the Hash Heads Are Truly Independent, but the Printed Gate Is Not the Shipped Gate and the 100B Offload Test Uses 0.1% of PCIe"
date: 2026-12-11
tags: [llm-architecture, hashing, sparsity, memory-offload, reproducibility]
excerpt: "DeepSeek's Engram adds hashed 2/3-gram embedding tables to an MoE transformer as a second sparsity axis. I rebuilt its tokenizer compression and hash from the reference code and ran them on 25.8M real tokens. The 23.43% vocabulary collapse reproduces exactly, down to the top-5 merge counts. The eight hash heads share a single 63-bit mix reduced modulo consecutive primes, and they still collide independently: 1 observed co-collision where 0.97 were expected. Collision load does not plateau, though. The share of trigram occurrences that hold a majority of their slot in at least one head falls 100% → 96% → 64% across 4× steps of corpus size, and the paper trains on 10,000× more text. The shipped gate is sigmoid(sign(s)·√|s|), not the printed σ(s). The printed form passes 10⁴× less gradient at cosine 0.3. And the 100B host-offload benchmark moves about 46 MB/s over a link that carries roughly 50 GB/s."
---

**Engram** (Cheng, Tian, et al., DeepSeek-AI and Peking University; [arXiv 2601.07372](https://arxiv.org/abs/2601.07372), v2) treats *conditional memory* as a sparsity axis alongside MoE's conditional compute. At a few layers it hashes the last two and three tokens into large embedding tables, gates the retrieved vectors against the hidden state, and adds them to the residual stream. With the parameter budget fixed, moving about 20–25% of the sparse parameters from routed experts into these tables beats pure MoE. Engram-27B improves on MoE-27B by +3.4 MMLU, +5.0 BBH, and +3.0 HumanEval. Because table indices depend only on token IDs, the tables can live in host memory, and the paper reports under 3% overhead for a 100B-parameter table.

I read the v2 PDF and the [reference code](https://github.com/deepseek-ai/Engram) (`engram_demo_v1.py`), and rebuilt the retrieval path with the real DeepSeek-V3 tokenizer on enwik8 (25.8M tokens). I can't train a 27B model, so the benchmarks stay untested. The retrieval path and the systems arithmetic can be checked.

## The hash, as shipped

```python
# per layer: 3 odd 63-bit multipliers; per (n, head): a distinct prime table size
mix = x[t] * m0 ^ x[t-1] * m1                 # 2-gram
mix3 = mix ^ x[t-2] * m2                      # 3-gram
slot[n][j] = mix_n % P[n][j]                  # j = 0..7, P = 16 consecutive primes
e_t = concat(E[n][j][slot[n][j]] for n in (2,3) for j in range(8))   # 16 × 80 = 1280 dims
```

`x` holds *compressed* token IDs. Table sizes are the next primes after the configured size: the appendix's "Engram Vocab Size 2,262,400" becomes primes 2,262,409, 2,262,413, and so on. The parameter count checks out: 2 layers × 2 orders × 8 heads × ~2.26M slots × 80 dims = **5.79B**, against the 5.7B claimed. The Engram-40B size of 7,239,680 gives 18.53B, against 18.5B.

## Tokenizer compression reproduces to the merge

Engram collapses token IDs with NFKC → NFD → strip accents → lowercase → collapse whitespace → strip. Applying the reference normalizer to the published tokenizer:

```
V = 128,815  →  V' = 98,627   reduction 23.44%   (paper: 23.43%)
top merges:  ' ' ← 163 IDs,  'a' ← 54,  'o' ← 40,  'e' ← 35,  'i' ← 30   (paper Table 6: identical)
```

On enwik8 the canonical keys hold 18.3% fewer bigram types, and 67.6% of bigram occurrences share their key with a raw bigram that differs in case, accent, or leading space. That pooling is intended. One side effect goes unmentioned: 118 whitespace IDs (2.66% of tokens) map to the single key `' '`, so a paragraph break, a space, and an eight-space indent look identical. The backbone still sees raw IDs, but the memory is blind to indentation depth in code.

## Eight heads, one mix, consecutive primes and still independent

I expected trouble here: every head reduces the *same* `mix`, modulo neighbouring primes. The product of eight ~2.26M primes is about 10⁵¹, far above 2⁶³. By the CRT, two n-grams therefore collide in all heads only if their mix values are exactly equal. On real text that never happened: 3,144,603 bigram types gave 3,144,603 distinct mixes, and 10,247,108 trigram types gave 10,247,108.

The remaining question is whether colliding in head 0 predicts colliding in head j. I counted type pairs that share a head-0 slot and checked how many also share a slot in head j:

| Order | Head-0 colliding pairs | Also collide in head 1 | Head 7 | Expected (pairs / p) |
|---|---|---|---|---|
| 2-gram | 2,188,486 | 1 | 0 | 0.97 |
| 3-gram | 23,201,364 | 16 | 9 | 10.25 |

That is what independent hashes produce. One multiply-XOR plus a mod per head is enough.

## The tables are much more crowded than the slot count suggests

Distinct n-grams on enwik8 grow with Heaps exponents of 0.71 (bigrams) and 0.87 (trigrams). Crudely extrapolated to 262B tokens, that is ~2×10⁹ and ~3×10¹⁰ types: roughly 900 and 14,000 per 2.26M-slot head.

I first assumed token mass would make this harmless, since frequent n-grams should keep their slots. The data disagree. Token-weighted share of trigram occurrences holding over half their slot's mass, on growing prefixes:

| Tokens | Trigram types | Majority in head 0 | Majority in ≥1 of 8 heads | ≥4 of 8 | All 8 |
|---|---|---|---|---|---|
| 1.6M | 0.92M | 82.6% | 100.0% | 95.8% | 44.8% |
| 6.4M | 3.12M | 63.3% | 96.1% | 62.2% | 38.8% |
| 25.6M | 10.19M | 48.8% | 63.9% | 49.4% | 36.1% |

For bigrams at 25.6M tokens, 88.3% of occurrences hold a majority of head 0.

These shares have not plateaued. Rare trigrams win a slot only by landing alone in it; 8 heads give them 8 chances, which run out once a head averages 4.5 types per slot. The stable column is "all 8 heads" (45% → 36%): frequent n-grams that dominate everywhere. At 262B tokens, Engram's trigram memory works as a clean lookup for something like the most frequent third of trigram occurrences. Beyond that it holds superposed averages that a linear projection has to untangle. Suppressing that collision noise is the gate's job.

## The printed gate is not the shipped gate

Eq. 4 defines `α = σ(RMSNorm(h)ᵀ RMSNorm(k) / √d)`. Unit-weight RMSNorm outputs have norm √d, so the argument equals `s = √d · cos(h, k)`, and √d = 50.6 at the paper's d = 2560. The reference code computes something else:

```python
gate = (normed_key * normed_query).sum(-1) / math.sqrt(d)
gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()   # not in the paper
gate = gate.sigmoid()
```

The difference is large:

| cos(h, k) | Eq. 4 gate | dα/dcos | Code gate | dα/dcos |
|---|---|---|---|---|
| 0.05 | 0.926 | 3.5 | 0.831 | 2.2 |
| 0.1 | 0.9937 | 0.32 | 0.905 | 0.97 |
| 0.2 | 0.99996 | 2.0e-3 | 0.960 | 0.31 |
| 0.3 | 1.0000 | 1.3e-5 | 0.980 | 0.13 |
| −0.3 | 2.6e-7 | — | 0.020 | — |

At initialization `s ~ N(0, 1)` and both forms train. But in 2560 dimensions a cosine of 0.2 is already strong alignment, and past it the printed gate is a hard switch with no gradient. The signed square root keeps it soft (and never fully closed: 0.0008 at cos = −1). Learnable RMSNorm weights could shrink `s` to compensate, but anyone reimplementing from the paper gets a different module from the one DeepSeek trained, and the paper never mentions the transform.

## The 100B offload test barely touches the bus

Table 4 places a 100B-parameter Engram layer in host DRAM. Throughput drops from 9,031.62 to 8,858.28 tok/s (−1.9%) on Dense-4B and from 6,315.52 to 6,140.02 (−2.8%) on Dense-8B, both on H800. Assume the reference configuration: 16 heads × 80 dims in bf16, or **2,560 bytes per token per layer**. Even if prompt tokens double the count, the traffic is about 18k tok/s × 2.56 KB ≈ **46 MB/s**. A PCIe Gen5 ×16 link sustains around 50 GB/s, so the test uses under 0.1% of the bus. The paper concedes traffic "scales with the number of activated slots"; a 1B table would move the same bytes. "100B" measures host capacity, not bandwidth.

What it exercises is latency. Bigram keys need `x_t`, which exists only after sampling, so the prefetch window is the compute before the Engram layer: one block at the layer-2 placement the ablation prefers. At decode batch 1, a Dense-4B block is bound by its weight reads: about 250 MB at 3.35 TB/s, or ~75 µs. A DRAM gather of 16 rows plus a small DMA fits inside that. A 4 KB random NVMe read at a typical ~80 µs does not. The paper's proposed SSD tier therefore depends on its cache hit rate. I measured that on enwik8 for one head table:

| Cache hottest slots | Bigram lookups served | Trigram lookups served |
|---|---|---|
| 1% | 53.6% | 27.6% |
| 10% | 79.9% | 50.3% |

With a tenth of every table in HBM, half of trigram lookups would still wait on the SSD, and the tail is what grows with corpus size. The DRAM result is credible; an SSD tier needs deeper placement or speculative prefetching of draft-token rows.

## What holds

- **Retrieval pipeline:** reproduces exactly (23.44% compression, top-5 merges, parameter counts).
- **Multi-head hashing:** sound; consecutive-prime moduli of one mix act as independent hashes on 13M real n-gram types.
- **Collision load:** grows with data; only about the frequent third of trigram mass keeps a clean slot in every head, so the gate does real work, and the printed gate is not the shipped one.
- **Offload:** DRAM holds up, but the test measures latency, not bandwidth; an SSD tier at layer 2 puts a 50%-miss trigram cache on the critical path.

Nothing here contradicts the U-shaped allocation law or the benchmark gains. A v3 should print the signed-sqrt gate and report slot load at training scale.

---
title: "When Should an Agent Clear Old Tool Results? Mostly When the Cache Is Already Cold"
date: 2026-12-29
tags: ["llm-agents", "prompt-caching", "online-algorithms", "cost-optimization", "simulation"]
excerpt: "Deleting stale tool results from an agent's context saves tokens but breaks the prompt cache. A December 2026 paper turns the timing into a rent-or-buy problem and lands within 7% of the best possible schedule. I reproduced it on 610 real coding sessions, then tested two things it leaves out. Cache expiry pushes its rule up to 33% off optimal until you add one check, and a 20-block lookback limit can turn a 6% saving into a 22% loss."
---

# When Should an Agent Clear Old Tool Results? Mostly When the Cache Is Already Cold

A coding agent re-sends its whole history on every call. Much of that history is dead weight, such as a file it read 30 steps ago or a test run it has since repeated. The obvious fix is to replace old tool results with a short stub.

The catch is prompt caching. Providers charge far less for tokens that follow an unchanged prefix. Editing something in the middle changes the prefix, so everything after the edit is billed at the full rate again.

*Mark Now, Sweep Later* (arXiv 2612.28038, December 2026) asks when an edit is worth it. I reproduced its main result on public traces, then tested two situations it doesn't cover.

## Rent or buy

The paper separates two decisions. **Marking** decides which results are dead, for example any result older than 10 calls. **Sweeping** decides when to actually remove them. Only sweeping breaks the cache, and it has a simple cost structure:

- **Rent:** a dead token left in place costs one cache read on every call.
- **Price:** a sweep re-bills every token you *keep* after the edit point, at the write rate instead of the read rate.

What matters is the ratio between those two rates. On Anthropic's current price list, a five-minute cache write costs 12.5, 25 or 50 times a cache read, depending on the model.

Suppose 20,000 tokens are dead, and 40,000 live tokens sit behind them. At 12.5×, sweeping costs an extra 11.5 × 40,000 = 460,000 read-equivalents and saves 20,000 per call. It pays off after 23 calls. At 50×, it takes 98.

You don't know how many calls remain, so this is the classic ski-rental problem. The paper's rule, LazySweep, gives the classic answer: **keep paying rent until the total matches the current price, then sweep.** It has nothing to tune.

## It reproduces

I rebuilt the billing model and the exact best-in-hindsight schedule, and checked the latter against brute force on 250 small random cases. Then I ran 610 public Codex sessions through it (20,230 calls). Results die 10 calls after they arrive, and the price ratio is 12.5×.

| Policy | Input cost vs. best possible | Paper |
|---|---|---|
| Sweep at every death | 2.33× | 2.28× |
| Never sweep | 1.26× | 1.21× |
| Sweep every 20 calls | 1.06× | 1.06× |
| LazySweep | 1.03× | 1.04× |

The main message holds: **clearing results as soon as they go stale costs far more than doing nothing.** LazySweep's input bill is 18% below never editing. At 50×, that shrinks to 2%, because cache reads are so cheap that dead tokens barely matter.

In the paper's live agent runs, solve rates stayed within 2 points of the alternatives, so waiting didn't noticeably hurt quality.

## Gap 1: caches expire

The paper assumes the cache lasts the whole session, and says so. That's fair for autonomous runs: in the Codex traces, 99% of calls start within 82 seconds of the previous one. But the default cache lifetime is five minutes, and people go to lunch.

When the cache has expired, the next call re-bills everything whatever you do. **Editing is free at that moment**, and keeping a dead token costs the full write rate. A rule that only knows the price sheet misses both facts.

I replayed the same sessions with a 5% chance of expiry before each call, about 1.6 per session. That rate is my assumption, since the traces contain no human pauses. Input cost above the best possible schedule:

| Policy | 12.5× | 25× | 50× |
|---|---|---|---|
| Never sweep | +43% | +39% | +37% |
| Sweep every 20 calls | +13% | +16% | +19% |
| LazySweep, as published | +10% | +16% | +23% |
| Sweep only after expiry | +7% | +3% | +1% |
| LazySweep + sweep after expiry | **+2%** | **+2%** | **+1%** |

At a 10% expiry rate and 50×, the published rule ends up about 33% above optimal. With the check, it stays within 1%.

Two things stand out. First, the fix isn't a new algorithm. It's the same rule with the true prices for that call: the sweep price is zero, so any rent is enough to trigger it. Second, at 25× and above, the simplest policy is nearly optimal: **never edit a warm cache, always edit a cold one.** You don't need to predict pauses either. Across every rate I tried, reacting to them stayed within 3% of a schedule that knew them in advance.

With no expiry at all, sweeping only when cold is the same as never sweeping, so long unattended runs still need the full rule.

## Gap 2: the cache may not find your prefix

The paper bills an edit as if everything before it still hits the cache. Engines like vLLM work roughly that way. Anthropic's API has an extra condition.

According to its documentation, a cache entry is written only at a breakpoint, and each breakpoint looks back at most 20 block positions for an earlier entry. With automatic caching, there is one breakpoint, at the end of the prompt.

An agent step adds at least two positions: the tool call and its result. A result that dies after 10 calls is therefore already 20 positions back, and the last usable entry sits just before it. **The lookback stops short, and the whole prompt is billed as new**, including the part you didn't touch.

I modeled those rules on the same traces at 12.5×. Costs here are relative to never editing, so below 1.00 is a saving:

| Policy | Ideal prefix match | One automatic breakpoint | With extra breakpoints |
|---|---|---|---|
| Sweep at every death | 1.85 | 3.38 | 1.89 |
| Sweep every 5 calls | 0.94 | **1.22** | 0.97 |
| Sweep every 20 calls | 0.85 | 0.90 | 0.86 |
| LazySweep | 0.82 | 0.87 | 0.83 |

With one breakpoint, *every* sweep missed the cache completely. Sweeping every five calls went from a 6% saving to a 22% loss.

The fix costs nothing. On a call that edits, add one explicit breakpoint on the block just before the first edit, and keep one at the end of the initial prompt. The API allows four. That recovers nearly all of the loss.

This is a model of the documented behavior, not a measurement of the live API. To check your own setup, look at `cache_read_input_tokens` on the first call after an edit. It should be close to the size of everything before the edit. If it's zero, you have this problem.

## The rule in code

This version includes the expiry check, and its costs match my simulator exactly on 150 sessions:

```python
from dataclasses import dataclass

@dataclass
class Segment:
    tokens: int            # full size
    stub: int = 10         # size after editing
    dead: bool = False     # set by your marking rule
    swept: bool = False
    rent: float = 0.0      # what keeping it has cost so far

def choose_cut(sent, read, write, cache_expired):
    """Index to start editing from, or None. Call before each request."""
    dead = [i for i, s in enumerate(sent) if s.dead and not s.swept]
    if not dead:
        return None
    if cache_expired:
        return dead[0]                        # all of it is re-billed anyway
    for s in (sent[i] for i in dead):
        s.rent += read * (s.tokens - s.stub)  # include the rent due now
    for cut in dead:                          # try the deepest edit first
        rent = sum(sent[i].rent for i in dead if i >= cut)
        kept = sum(s.stub if s.dead else s.tokens for s in sent[cut:])
        if rent >= (write - read) * kept:
            return cut
    return None
```

`sent` holds the segments from earlier requests, not the new ones. If you get an index back, stub every dead segment from there on and mark it swept. For `cache_expired`, compare the time since the previous request *started* with the cache lifetime.

## What I'd do

- **Stop clearing results at every step** if your provider discounts cache reads by 10× or more.
- **Sweep whenever the cache has expired.** It's one `if` statement, and at high discounts it captures most of the benefit.
- **For long unattended runs, use the rent rule**, or simply sweep every 20 calls or so. On these traces the fixed schedule was only about 3 points worse at 12.5×.
- **Set a breakpoint just before the edit**, and confirm the cache hit in your usage data.

This counts input cost only, and a context window that is filling up will force an edit whatever the prices say. Shared engines that evict caches under load favor sweeping sooner, which the paper covers. And on Claude models with preserved thinking, the docs warn that client-side edits can invalidate later thinking blocks, so check that first.

---
title: "One Kind of Log Line Can Make Your Parser Quadratic. Here's an Exact Fix for Drain3"
date: 2026-12-30
tags: ["log-parsing", "observability", "algorithms", "performance", "python"]
excerpt: "Drain groups log lines into templates, and it slows to a crawl when lines full of IDs slip past your masks. A December 2026 paper fixes this without changing the output, but not for Drain3's capped mode. I ported it to Drain3, found a second quadratic loop the fix doesn't touch, and made it work with eviction. On one real log, 404 million comparisons became 207 thousand."
---

# One Kind of Log Line Can Make Your Parser Quadratic. Here's an Exact Fix for Drain3

Log parsing turns lines like `Received block blk_601 of size 67108864` into templates like `Received block <*> of size <*>`. **Drain** is the standard fast algorithm for it, and **Drain3** is the Python version people run in production.

Drain is fast as long as it has few templates to compare each line with. When lines full of IDs slip past your masking rules, templates pile up and the cost becomes quadratic.

A new paper, "Pigeonhole Leaves" (arXiv 2612.43056, December 2026), fixes this without changing the output. It patches the benchmark version of Drain, and says that Drain3 with a template cap isn't supported yet. So I ported it to Drain3 0.9.11, cap included, and tested it on real logs.

## How the blow-up happens

Drain sends each line down a small tree, by word count and then by its first words. At the bottom is a **leaf**: a list of templates. Drain compares the line with every template in the leaf and picks the one with the most matching words.

If the share of matching words reaches a threshold (0.4 by default in Drain3), the line joins that template, and any words that differ become `<*>`. Otherwise the line becomes a new template.

So consider a kind of line where every variable is new each time. It never settles into one template if:

**fixed words < 0.4 × total words**

I checked this with generated lines of 3 to 10 words. At or above the limit, 400 lines gave one template. Below it, they gave 400.

One stray ID in a long sentence is therefore harmless. The danger is short lines that are mostly variables.

## Does it happen on real logs?

I ran Drain3 with default settings and no masks on the message text of the 14 Loghub-2.0 logs, up to 300,000 lines each. In 12 of them, no leaf went above 72 templates. The other two:

| Log | Largest leaf |
|---|---|
| OpenStack | 2,067 |
| HealthApp | 27,872 |

HealthApp comes from a health app on an Android phone, and this is the kind of line that causes it:

```text
setTodayTotalDetailSteps=1514038440000##7007##548365##8661##12361##27173954
```

There are no spaces, so Drain sees one word, and it's almost always new. One-word lines are only 14% of the log, but they create over 99% of its templates.

## The fix: look up the rare words

Take a 5-word line with a threshold of 0.7. A template needs at least 4 matching words, so it can miss only one. Pick **any two** words from the line, and a qualifying template must contain at least one of them.

You get to choose which two, so choose the rarest. Keep an index from (position, word) to templates, look up the two shortest lists, and compare only with those templates. If the line contains two new values, both lists are empty, and you know it's a new template without comparing anything.

In general, if a line has `k` words that aren't `<*>` and needs `T` matches, check its `k − T + 1` rarest words.

The index never misses a match, because templates only change by turning words into `<*>`. Any word in a template now was there when it was indexed.

## The second quadratic

Drain3 has another loop that the paper's fix doesn't touch. Whenever it creates a template, it rebuilds the leaf's whole list to drop evicted entries, even when there is no cap and nothing can be evicted:

```python
new_cluster_ids = []
for cluster_id in cur_node.cluster_ids:
    if cluster_id in self.id_to_cluster:
        new_cluster_ids.append(cluster_id)
```

On HealthApp, that checks and copies 388 million IDs. Instead, append, and clean up only when the list has doubled.

## Making it work with a cap

Drain3's `max_clusters` setting evicts the least recently used template once you reach a limit. The paper leaves this as future work, but in Drain3 it turns out to be easy:

- **An evicted template never returns.** Its ID is never reused, so an old index entry is just skipped.
- **Tie-breaking still works.** Ties go to the template with more `<*>`, then to the older one, and removing templates doesn't reorder the rest.
- **Comparing doesn't count as use.** Drain3 marks a template as used only when a line joins it, so skipping comparisons can't change what gets evicted.

Here is the whole thing:

```python
from drain3.drain import Drain

class Leaf(list):
    """A leaf's template IDs, plus an index of their words."""
    def __init__(self, ids=()):
        super().__init__(ids)
        self.index, self.done, self.limit = {}, 0, 64

class FastDrain(Drain):
    def fast_match(self, ids, tokens, sim_th, include_params):
        scan = super().fast_match
        if include_params or sim_th <= 0 or len(ids) <= 16:
            return scan(ids, tokens, sim_th, include_params)

        for cid in ids[ids.done:]:              # index new templates once
            cluster = self.id_to_cluster.get(cid)
            if cluster is not None:
                for key in enumerate(cluster.log_template_tokens):
                    if key[1] != self.param_str:
                        ids.index.setdefault(key, []).append(cid)
        ids.done = len(ids)

        n = len(tokens)
        real = [k for k in enumerate(tokens) if k[1] != self.param_str]
        need = next(t for t in range(n + 1) if t / n >= sim_th)
        pick = len(real) - need + 1
        if pick <= 0:
            return None
        lists = sorted((ids.index.get(k, ()) for k in real), key=len)[:pick]
        if sum(map(len, lists)) > len(ids) / 2:
            return scan(ids, tokens, sim_th, False)
        return scan(sorted(set().union(*lists)), tokens, sim_th, False)

    # In add_seq_to_prefix_tree, replace the "clean up stale clusters"
    # block with: self.add_to_leaf(cur_node, cluster.cluster_id)
    def add_to_leaf(self, node, cid):
        leaf = node.cluster_ids
        if not isinstance(leaf, Leaf):
            leaf = node.cluster_ids = Leaf(leaf)
        leaf.append(cid)
        if self.max_clusters and len(leaf) > leaf.limit:
            leaf = node.cluster_ids = Leaf(
                c for c in leaf if c in self.id_to_cluster)
            leaf.limit = max(64, 2 * len(leaf))
```

To test it, I ran exactly this code against stock Drain3 on 480 random setups, 330 of them with a cap. Every template ID, template and count matched, across 204,260 lines and 48,665 evictions. When I broke the code on purpose, by looking up one word too few, 385 setups caught it.

## Results

On all of HealthApp with no cap, stock Drain3 needs 404 million template comparisons. The new version makes 207 thousand.

These are CPU seconds, because the machine was busy with other work. The output was identical wherever stock finished:

| Log | Stock | New |
|---|---|---|
| HealthApp, first 50,000 lines | 20.0 | 0.4 |
| HealthApp, all 212,394 lines | stopped early | 1.6 |
| HealthApp, all lines, cap of 1,000 | 31.0 | 2.2 |
| OpenStack | 25.0 | 8.4 |
| OpenSSH, 100,000 raw lines with headers | 33.2 | 3.9 |

The second loop matters. With only the paper's index, the full HealthApp log still takes 25.1 seconds instead of 1.6.

When leaves are small, the extra check makes things slower: about 16% on BGL and 9% on Zookeeper. That's under a microsecond per line.

OpenStack improves less. The paper reports a similar limit: when values repeat, the lists grow with the leaf, so the cost is lower but still quadratic.

## A cap has a hidden cost

Setting `max_clusters` does bound the work. But the flood of junk templates pushes out your good ones. When a good template is evicted, its next line creates it again under a new ID.

HealthApp has 156 templates that aren't one-word lines. Here is how many times those get created:

| Cap | Times created |
|---|---|
| None | 156 |
| 10,000 | 169 |
| 1,000 | 578 |
| 300 | 1,201 |
| 100 | 6,445 |

All 156 would fit easily under a cap of 1,000, but the flood evicts them anyway. If you alert on "new template seen", over 400 of those alerts are false. My version is faster, but it has the same problem, because it copies Drain3 exactly.

## What to do

1. **Look at your largest leaf.** Walk the tree from `root_node` and find the longest `cluster_ids`. If it's in the thousands, you have this problem.
2. **Fix the mask first.** Replacing every run of digits with `<NUM>` took HealthApp from 28,028 templates to 166.
3. **Use the index as a safety net.** Someone will eventually ship a log line your masks don't cover.
4. **Don't rely on a cap alone** if anything downstream depends on template IDs staying the same.

Two gaps remain. Drain3's `match()` method, which looks up lines without learning, counts `<*>` as a match, so my code uses the ordinary scan there. I also haven't tested saving and restoring Drain3's state with the index in place.

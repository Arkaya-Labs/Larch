#!/usr/bin/env python3
"""Counts the tokens a DFlash2 tree check would keep against the chain check, from a
LARCH_DRAFT_TREE_LOG file (crates/larch-model/src/dflash.rs log_tree), one chat at a time.

Each line holds a proposal's position, anchor, the 64 tokens before it, its 7-token chain and its
best-first tree rows (token:parent, row 0 the anchor). The tokens the sequence went on to keep
come from later lines' windows. A check of a guess set keeps the longest path matching them;
it emits that many tokens plus one. Usage: tree_count.py LOG
"""
import sys


def parse(path):
    out = []
    for line in open(path):
        head, before, chain, rows = line.rstrip("\n").split("|")
        pos, anchor = map(int, head.split())
        nums = lambda s: [int(t) for t in s.split(",") if t]
        tree = [(anchor, 0)] + [tuple(map(int, r.split(":"))) for r in rows.split(",") if r]
        out.append((pos, anchor, nums(before), nums(chain), tree))
    return out


def segments(lines):
    """Splits where a position goes back (a new chat), and gives each its known tokens."""
    seg, known, last = [], {}, -1
    for l in lines:
        pos, anchor, before, _, _ = l
        if pos <= last and seg:
            yield seg, known
            seg, known = [], {}
        last = pos
        for i, t in enumerate(before):
            known[pos - len(before) + i] = t
        known[pos] = anchor
        seg.append(l)
    if seg:
        yield seg, known


def tree_kept(tree, truth, rows):
    at, kept = 0, 0
    for t in truth:
        child = next((r for r in range(1, min(rows, len(tree))) if tree[r][1] == at and tree[r][0] == t), None)
        if child is None:
            break
        at, kept = child, kept + 1
    return kept


def main():
    lines = parse(sys.argv[1])
    arms = {f"chain {k}": [] for k in (1, 2, 4, 7)}
    arms.update({f"tree {n - 1}": [] for n in (4, 8, 12, 16)})
    rounds = 0
    for seg, known in segments(lines):
        for pos, _, _, chain, tree in seg:
            truth = [known.get(pos + i) for i in range(1, 8)]
            if None in truth:
                continue
            rounds += 1
            for k in (1, 2, 4, 7):
                kept = 0
                for g, t in zip(chain[:k], truth):
                    if g != t:
                        break
                    kept += 1
                arms[f"chain {k}"].append(kept)
            for n in (4, 8, 12, 16):
                arms[f"tree {n - 1}"].append(tree_kept(tree, truth, n))
    print(f"{rounds} proposals with 7 known next tokens (of {len(lines)})")
    print("| guessed rows checked | tokens per check | kept per guessed row |")
    print("|---|---:|---:|")
    for name, kept in arms.items():
        rows = int(name.split()[1])
        mean = sum(kept) / max(len(kept), 1)
        print(f"| {name} | {mean + 1:.3f} | {mean / rows:.3f} |")


if __name__ == "__main__":
    main()

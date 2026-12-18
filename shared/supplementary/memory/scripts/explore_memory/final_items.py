#!/usr/bin/env python3
"""Final replay set (one interleaved pass, same 2-worker load): references + every selected configuration + retrieval-only.
Usage: final_items.py OUT.json REF_ITEMS.json SEL_ITEMS.json RETR_ITEMS.json   (fixed-seed shuffle, alternate workers)"""
import json, random, sys
items = []
for f in sys.argv[2:]:
    items += json.load(open(f))
keys = [it["key"] for it in items]
assert len(keys) == len(set(keys)), "duplicate keys"
items.sort(key=lambda it: it["key"])
random.Random(20261114).shuffle(items)
for i, it in enumerate(items):
    it["worker"] = i % 2
json.dump(items, open(sys.argv[1], "w"), indent=1)
print(len(items), "items")

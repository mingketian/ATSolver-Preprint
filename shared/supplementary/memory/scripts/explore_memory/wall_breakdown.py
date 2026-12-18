#!/usr/bin/env python3
"""Search-wall breakdown per experiment cell: input preparation (card, images, knowledge + experience retrieval),
model (provider latency), trusted worker (solves + setup + verification), rest (controller/process overhead)."""
import glob, json, statistics, sys
from collections import defaultdict
cells = defaultdict(list)
for f in sorted(glob.glob(sys.argv[1] + '/*/*/search.json')):
    r = json.load(open(f)); res = r['search']['result']
    lat = sum(p.get('provider_latency_sec') or 0 for p in res['run']['proposals'])
    work = sum(e.get('action_worker_wall_time_sec') or 0 for e in res['run']['executions'])
    ver = sum(e.get('verify_time_sec') or 0 for e in res['run']['executions'])
    S, prep = r['search_wall_time_sec'], r['input_preparation_time_sec']
    cells[(r['exp'], r['case'])].append({'S': S, 'prep': prep, 'model': lat, 'worker': work, 'verify': ver, 'rest': S - prep - lat - work})
print("| exp | target | n | search wall | input prep + retrieval | model latency | trusted worker (setup + solve + verify) | of which verify | rest |")
print("|---|---|---|---|---|---|---|---|---|")
for (e, c), xs in sorted(cells.items()):
    m = lambda k: statistics.median(x[k] for x in xs)
    print(f"| {e} | {c} | {len(xs)} | {m('S'):.0f} | {m('prep'):.1f} | {m('model'):.0f} | {m('worker'):.0f} | {m('verify'):.2f} | {m('rest'):.0f} |")

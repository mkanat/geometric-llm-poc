"""Count exact complete assistant-target duplication apart from unique wires."""
import hashlib
import json
import re
import sqlite3
import sys
from collections import Counter,defaultdict
from pathlib import Path

out=Path("tmp/sft10/review/prebuild")
selected=Path(sys.argv[1] if len(sys.argv)>1 else "tmp/sft10/preview/a01.sqlite").resolve()
conn=sqlite3.connect(selected.as_uri()+"?mode=ro&immutable=1",uri=True)
span=re.compile(b"\x01+")
global_targets=set()
by_group=defaultdict(set)
totals=Counter()
by_cell=defaultdict(Counter)
by_version=defaultdict(Counter)
# Ordering chosen only to attribute repeated targets; overall counts are order-independent.
for idx, version, source, domain, score, tokens, mask in conn.execute(
    "SELECT idx,version,source,domain,score,tokens,mask FROM selected ORDER BY idx"
):
    target=hashlib.sha256()
    n=0
    for match in span.finditer(mask):
        left,right=match.span()
        payload=tokens[2*left:2*right]
        target.update(len(payload).to_bytes(2,"little"))
        target.update(payload)
        n+=right-left
    assert n==score
    key=target.digest()
    group=f"{version}/{source}"
    def tally(counter,known):
        counter['rows']+=1
        counter['scores']+=score
        if key in known:
            counter['repeated_target_rows']+=1
            counter['repeated_target_scores']+=score
    tally(totals,global_targets)
    tally(by_version[version],global_targets)
    tally(by_cell[group],by_group[group])
    global_targets.add(key)
    by_group[group].add(key)
report={'totals':totals, 'exact_distinct_targets':len(global_targets),
        'by_version_attr_in_idx_order':by_version, 'within_cell':by_cell}
(out/("target-uniqueness.json" if selected.stem=="a01" else f"{selected.stem}-target-uniqueness.json")).write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
print(totals)
for c,m in sorted(by_cell.items(),key=lambda x:-x[1]['repeated_target_scores'])[:12]: print(c,m['repeated_target_scores'])

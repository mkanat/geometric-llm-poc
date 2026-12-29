"""Make a private temporary cache of the actual scheduled chat turns."""
import collections
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import sys

from tokenizers import Tokenizer

from tmp.sft10.source.packed import PackedRelease, RELEASES, TOKENIZER_SHA256, iter_packed_records

HOME = Path(__file__).resolve().parent
RELEASES["v10"] = PackedRelease(
    Path("tmp/sft10/release04/posttrain/data/pt_cd2_v10"),
    "459dd8b645ecaca7d5e8b0b3a2221c305f237021c3bcdf38d0431997407ad048",
    136320, 109730015, 1128534,
)
tok_file = Path("tmp/sft9/work/verified-corpus/tokenizer.json")
assert hashlib.sha256(tok_file.read_bytes()).hexdigest() == TOKENIZER_SHA256
tok = Tokenizer.from_file(str(tok_file))
C = re.compile(r"<\|im_start\|>(\w+)\n(.*?)<\|im_end\|>", re.S)
S = re.compile(rb"\x01+")
os.umask(0o077)

def run(build):
    out = HOME / f"{build}.db"
    assert not out.exists()
    tmp = out.with_suffix('.building')
    with sqlite3.connect(tmp) as db:
        db.executescript("""
        PRAGMA journal_mode=OFF;
        PRAGMA synchronous=OFF;
        DROP TABLE IF EXISTS x;
        CREATE TABLE x (step INTEGER, src TEXT, rid TEXT, turn INTEGER, turns INTEGER, scored INTEGER, p TEXT, a TEXT);
        """)
        sub = collections.Counter()
        acc = collections.Counter()
        allrows = 0
        for r in iter_packed_records(build, domains={'chat'}):
            ids = r.body_ids
            text = tok.decode(ids,skip_special_tokens=False)
            turns = C.findall(text)
            spans = list(S.finditer(r.action_mask))
            assert len(spans) == sum(t=='assistant' for t,v in turns), (r.row_id,len(spans),[k for k,v in turns])
            i = 0
            p = ''
            for role,val in turns:
                if role=='user':
                    p = val
                elif role=='assistant':
                    start,end = spans[i].span()
                    i += 1
                    assert ids[end-1]==2 and ids[start-1]==230 and p, (r.row_id,i)
                    db.execute('INSERT INTO x VALUES (?,?,?,?,?,?,?,?)', (r.window_index//32 + 1,r.source,r.row_id,i,len(spans),end-start,p,val))
                    sub[r.source] += 1
            allrows += 1
            acc[r.source] += r.scored_tokens
        db.commit()
    tmp.replace(out)
    summary = {'manifest':RELEASES[build].manifest_sha256,'rows':allrows,'turns':sub.total(),'scored':acc.total(),'turns_by_source':dict(sub),'scored_by_source':dict(acc)}
    (HOME / f'{build}-inventory.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n')
    print(build,allrows,sub.total(),acc.total(),sub.most_common(6),flush=True)

if __name__=="__main__":
    for name in sys.argv[1:]:
        run(name)

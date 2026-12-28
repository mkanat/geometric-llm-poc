"""Remove witnessed candidates and concentrated Python risks, freezing against refills."""
from __future__ import annotations
from collections import Counter
from pathlib import Path
import ast,hashlib,json,os,re,sqlite3,warnings,zlib
from tmp.sft10.fixlocal.records import Reader,Bundle
from tmp.sft10.code.screen import FENCE
os.umask(0o077)
BASE=Path(__file__).resolve().parent
view=BASE/"preview/a03.sqlite"
with view.open('rb') as handle:
    assert hashlib.file_digest(handle,'sha256').hexdigest()==json.loads((BASE/'blind/mix/receipt.json').read_text())['candidate']['sha256']
risks={int(i):(int(r),s) for i,r,n,s in (r.split('\t') for r in (BASE/'code/ranked_soft.tsv').read_text().splitlines())}
structures=re.compile(r'\b(?:trees?|forests?|nested|linked lists?|dfs|depth.first|descendants?|ancestors?|hierarch\w+)\b',re.I)
depth_limit=re.compile(r'\b(?:depth|height|levels?)\b.{0,40}\b(?:at most|limited to|no more than|up to)\s+(?:[1-9]\d?|100)\b',re.I)
large=re.compile(r'\b(?:10\s*(?:\^|\*\*)\s*(?:1[2-9]|2\d)|\d{13,})\b')
primes=re.compile(r'\b(?:primes?|factors?|divisors?)\b',re.I)
def classify(i,tok,mask):
    rank,reasons=risks.get(i,(0,''))
    if rank>=2:return 'combined_risk'
    if "casefold_possible_unicode" in reasons:return 'casefold'
    if "top_level_call_or_assertion" in reasons:return 'module_side_effects'
    messages=reader.read_payload(tok,mask)
    p=messages[-2]['content']
    a=messages[-1]['content']
    if large.search(p) and primes.search(p) and ('**0.5' in a or 'sqrt(' in a or 'while ' in a):return 'large_trial_division'
    if structures.search(p) and not depth_limit.search(p) and 'setrecursionlimit' not in a:
        match=FENCE.search(a)
        if not match:return None
        try:tree=ast.parse(match.group(1))
        except (SyntaxError,ValueError,RecursionError):return 'parse'
        for fun in ast.walk(tree):
            if isinstance(fun,ast.FunctionDef):
                if any(isinstance(x,ast.Call) and isinstance(x.func,ast.Name) and x.func.id==fun.name for x in ast.walk(fun)):return 'deep_recursion'
    return None
warnings.filterwarnings('ignore',category=SyntaxWarning)
reader=Reader(Bundle())
with sqlite3.connect(view.as_uri()+'?mode=ro&immutable=1',uri=True) as db:
    x=bytearray(32000000)
    for i, in db.execute("select idx from selected"):x[i]=1
    assert sum(x)==1149144
    (BASE/'blind/a03-ids.zlib').write_bytes(zlib.compress(x,level=6))
    by=Counter()
    with (BASE/'final-cut.tsv').open('w') as out:
        for i,s,tok,mask in db.execute("select idx,score,tokens,mask from selected where version='v8' and source='opencodeinstruct' order by idx"):
            reason=classify(i,tok,mask)
            if reason:
                by[reason]+=s
                out.write(f"{i}\t{reason}\n")
    print(by,'total',sum(by.values()))
    assert sum(by.values())<=5000000
    (BASE/'final-cut.json').write_text(json.dumps(by,indent=2,sort_keys=True)+'\n')

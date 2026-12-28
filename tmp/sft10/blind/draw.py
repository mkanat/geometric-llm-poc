"""Blind mixed-corpus samples, with hidden per-reader controls and replayable selection."""
from __future__ import annotations
from array import array
from bisect import bisect_right
from collections import Counter
import hashlib, json, os, random, sqlite3, sys
from pathlib import Path
from tmp.sft10.fixlocal.records import Reader,Bundle

os.umask(0o077)
BASE=Path(__file__).resolve().parent
HERE=BASE.parent
ROOT=HERE.parents[1]
SEED=6731071
REV=16
def lines(p):
    with p.open('rb') as f:
        for line in f:yield json.loads(line)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def emit(p,v):
    with p.open('x') as f:
        for a in v:f.write(json.dumps(a,ensure_ascii=False,separators=(',',':'))+'\n')
def reference(rng):
    lookup={r['ref']:r for name in ('sample','targeted') for r in lines(ROOT/f'tmp/sft9/reviews/r01/pre/reviews/{name}.jsonl')}
    pool={'pass':[],'fail':[]}
    for a in lines(ROOT/'tmp/sft9/model_check/mc03-labels.jsonl'):
        if a['bucket']!='agreed' or a['verdict'] not in pool:continue
        r=lookup[a['ref']]
        assert r['verdict']==a['verdict'] and r['row']['source']==a['source']
        pool[a['verdict']].append((dict(arm='check',ref=a['ref'],source=a['source'],reference=a['verdict'],kind='check'),r['row']['messages']))
    for p in pool.values():rng.shuffle(p)
    return pool
def draw(arm,path,rng,reader):
    conn=sqlite3.connect(path.as_uri()+'?mode=ro&immutable=1',uri=True)
    table='records' if arm=='incumbent' else 'selected'
    where="where idx between 1018876 and 1792292" if arm=='incumbent' else ''
    ids=array('q')
    cum=array('q')
    t=0
    for idx,s in conn.execute(f'select idx,score from {table} {where} order by idx'):
        t+=s
        ids.append(idx);cum.append(t)
    if arm=='incumbent':assert (len(ids),t)==(773417,100675063)
    else:assert t>=100000000
    out={'scored':[],'rows':[]}
    for kind,n in [('scored',REV*16),('rows',REV*4)]:
        for _ in range(n):
            ticket=rng.randrange(t if kind=='scored' else len(ids))
            offset=bisect_right(cum,ticket) if kind=='scored' else ticket
            row=conn.execute(f'select idx,source,domain,wire,tokens,mask,score,version from {table} where idx=?',(ids[offset],)).fetchone()
            idx,source,domain,wire,tokens,mask,score,version=row
            assert score==mask.count(1) and wire==hashlib.sha256(tokens+mask).digest()
            messages=reader.read_payload(tokens,mask)
            out[kind].append((dict(arm=arm,kind=kind,ticket=ticket,idx=idx,score=score,wire=wire.hex(),source=source,domain=domain,version=version),messages))
    conn.close()
    return out,{'rows':len(ids),'scored':t,'table':table,'where':where,'sha256':sha(path)}

def main(path,out):
    assert not out.exists()
    out.mkdir()
    rng=random.Random(SEED)
    archive=[]
    reader=Reader(Bundle())
    refs=reference(rng)
    result={'seed':SEED,'reviewers':REV,'plan':sha(BASE/'PLAN.md'),'guide':sha(BASE/'GUIDE.md'),'draw':sha(Path(__file__)),'forms':{}}
    a,result['incumbent']=draw('incumbent',HERE/'source/records.sqlite',rng,reader)
    b,result['candidate']=draw('candidate',path.resolve(),rng,reader)
    for k in range(1,REV+1):
        name=f'r{k:02d}'
        folder=out/name
        folder.mkdir()
        sample=[]
        for group in (a,b):
            sample.extend(group['scored'].pop() for _ in range(16))
            sample.extend(group['rows'].pop() for _ in range(4))
        for judgement in ('pass','fail'):
            sample.extend(refs[judgement].pop() for _ in range(2))
        rng.shuffle(sample)
        form=[]
        for n,(ref,example) in enumerate(sample,1):
            form.append({'n':n,'messages':example})
            archive.append(dict(reader=name,n=n,**ref))
        emit(folder/'items.jsonl',form)
        result['forms'][name]=sha(folder/'items.jsonl')
    assert all(not l for group in (a,b) for l in group.values())
    emit(out/'key.jsonl',archive)
    result['key']=sha(out/'key.jsonl')
    result['repeated_wires']=sum(c-1 for c in Counter(r['wire'] for r in archive if r['arm']!='check').values())
    (out/'receipt.json').write_text(json.dumps(result,sort_keys=True,indent=2)+'\n')
    print(result['incumbent'],result['candidate'],result['repeated_wires'])
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]))

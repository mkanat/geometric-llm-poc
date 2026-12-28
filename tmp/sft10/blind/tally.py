"""Score hidden forms exactly as drawn, with the key separate from the readers."""
from __future__ import annotations
from collections import Counter,defaultdict
import json,hashlib,os,sqlite3,sys
from pathlib import Path
os.umask(0o077)
BASE=Path(__file__).resolve().parent
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):
    return [json.loads(s) for s in p.read_text().splitlines()]
def score(c):
    n=sum(c.values())
    return dict(n=n,p=c['p'],f=c['f'],u=c['u'],fail_pct=round(100*c['f']/n,2),risk_pct=round(100*(c['f']+c['u'])/n,2))
def main(path,dbfile):
    receipt=json.loads((path/'receipt.json').read_bytes())
    assert receipt['plan']==sha(BASE/'PLAN.md') and receipt['guide']==sha(BASE/'GUIDE.md')
    assert receipt['draw']==sha(BASE/'draw.py') and receipt['key']==sha(path/'key.jsonl')
    assert sha(dbfile)==receipt['candidate']['sha256']
    key={(r['reader'],r['n']):r for r in read(path/'key.jsonl')}
    assert len(key)==704
    agg=defaultdict(Counter)
    bysrc=defaultdict(Counter)
    bydom=defaultdict(Counter)
    reader=defaultdict(Counter)
    flags=[]
    holds=set()
    votes={}
    for name,digest in receipt['forms'].items():
        d=path/name
        assert sha(d/'items.jsonl')==digest
        lines=(d/'votes.tsv').read_text().splitlines()
        votes[name]=sha(d/'votes.tsv')
        seen=set()
        for line in lines:
            at,v,category,evidence=line.split('\t')
            n=int(at)
            assert n not in seen and v in ('p','f','u') and len(evidence)>8 and category.strip(),(name,line)
            seen.add(n)
            r=key[name,n]
            control=r['kind']=='check'
            bucket=r['arm']+'/'+(r['reference'] if control else r['kind'])
            agg[bucket][v]+=1
            reader[name+'/'+bucket][v]+=1
            if not control:
                bysrc[r['arm']+'/'+r['version']+'/'+r['source']][v]+=1
                bydom[bucket+'/'+r['domain']][v]+=1
                if v!='p':holds.add(bytes.fromhex(r['wire']))
            if v!='p' or (control and r['reference']=='fail'):
                flags.append(dict(r,verdict=v,category=category,evidence=evidence))
        assert seen==set(range(1,45)),(name,seen)
    with sqlite3.connect(dbfile.resolve().as_uri()+'?mode=ro&immutable=1',uri=True) as db:
        drops={i:s for i,w,s in db.execute('select idx,wire,score from selected') if w in holds}
    assert {r['idx'] for r in flags if r['arm']=='candidate'}<=set(drops)
    dropfile=path.parent/'drops.tsv'
    dropfile.write_text(''.join(f'{i}\tblind_flag\n' for i in sorted(drops)))
    evidence=path/'flags.jsonl'
    evidence.write_text(''.join(json.dumps(r,sort_keys=True)+'\n' for r in flags))
    out={'receipt':sha(path/'receipt.json'),'votes':votes,'flags':sha(evidence),'drop_list':sha(dropfile),
         'candidate_excluded_rows':len(drops),'candidate_excluded_scores':sum(drops.values()),'script':sha(Path(__file__))}
    for k,g in [('rates',agg),('by_source',bysrc),('by_domain',bydom),('paired_reader',reader)]:
        out[k]={label:score(c) for label,c in sorted(g.items())}
    assert {k:v['n'] for k,v in out['rates'].items()}=={'check/pass':32,'check/fail':32,'candidate/scored':256,'candidate/rows':64,'incumbent/scored':256,'incumbent/rows':64}
    (path/'summary.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
    print(out['rates'])
    print('Exclusions',len(drops),sum(drops.values()))
    for k,c in sorted(bysrc.items(),key=lambda i:-i[1]['f']-i[1]['u']):
        if c['f']+c['u']>0:print(k,dict(c))
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]))

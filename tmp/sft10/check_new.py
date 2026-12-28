"""Freeze inert encoded additions with full-wire, mask, historical and split checks."""
from __future__ import annotations
import base64, hashlib, json, os, sqlite3, sys, time
from collections import Counter
from pathlib import Path
os.umask(0o077)
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(HERE/'local'))
from generate import preflight, builder, sha256_file
from tmp.sft10.holds.hold_index import HoldIndex,prompt_fingerprint
from tmp.sft10.fixlocal.records import Reader,Bundle,conversation
from aro.data.posttrain_data import matches_exclusion_fingerprints

SCHEMA="""(idx INTEGER PRIMARY KEY, version TEXT, row_id TEXT, domain TEXT, source TEXT, score INTEGER,
           wire BLOB, prompt BLOB, tokens BLOB, mask BLOB, user_sha BLOB)"""
CACHE=HERE/'cache'
CACHE.mkdir(mode=0o700,exist_ok=True)
def freeze(index,reader,guards,source_path,tag,start):
    sha=sha256_file(source_path)
    dest=CACHE/(tag+'-'+sha[:12]+'.sqlite')
    report=dest.with_suffix('.json')
    if report.is_file():
        meta=json.loads(report.read_bytes())
        assert dest.is_file() and sha256_file(dest)==meta['cache_sha'] and meta['start']==start
        print('already verified',tag,meta['kept_tokens'],flush=True);return
    assert __debug__ and not dest.exists()
    tmp=dest.with_suffix('.wip'+str(os.getpid()))
    assert not tmp.exists()
    _,firewall,public,exclusions=guards
    db=sqlite3.connect(tmp)
    db.execute('PRAGMA journal_mode=OFF')
    db.execute('PRAGMA synchronous=OFF')
    db.execute('CREATE TABLE added'+SCHEMA)
    n=kept=total=retained=0
    source_counts=Counter()
    drops=Counter()
    scores=Counter()
    clock=time.monotonic()
    print('scan',tag,source_path,flush=True)
    with source_path.open("rb") as rows:
        for n,line in enumerate(rows,1):
            row=json.loads(line)
            src=row['source']
            name=row['row_id']
            domain=row['domain']
            tokens=base64.b64decode(row['token_bytes'],validate=True)
            mask=base64.b64decode(row['action_mask'],validate=True)
            score=mask.count(1)
            assert 0<score<=len(mask)<=2047 and len(mask)*2==len(tokens) and mask[-1]==1
            assert n<1000000 and src and name and domain in {'chat','tools','grounded','code','math'}
            total+=score
            wire=hashlib.sha256(tokens+mask).digest()
            prompt=hashlib.sha256(tokens[:mask.index(1)*2]).digest()
            messages=reader.read_payload(tokens,mask)
            conv=conversation(messages)
            fp=prompt_fingerprint(messages)
            reasons=index.reasons(messages,wire=wire.hex(),prompt=fp)
            reason=None
            if reasons: reason=reasons[0]
            elif matches_exclusion_fingerprints(conv,fp,exclusions):reason='fingerprints'
            elif not builder.passes_v5_firewall_and_holdout(conv,firewall):reason='firewall_or_route'
            elif public.find_conversations_hit((conv,)) is not None:reason='public'
            if reason:
                drops[reason]+=1
                scores[reason]+=score
                continue
            db.execute('insert into added values(?,?,?,?,?,?,?,?,?,?,?)',
                    (start+n,tag,name,domain,src,score,wire,prompt,tokens,mask,bytes.fromhex(fp)))
            kept+=1
            retained+=score
            source_counts[src]+=score
            if n%20000==0:print(tag,n,retained,'s',round(time.monotonic()-clock),flush=True)
    db.commit()
    db.close()
    assert sha256_file(source_path)==sha
    tmp.rename(dest)
    meta={'path':str(source_path.relative_to(HERE)),'input_sha':sha,'cache_sha':sha256_file(dest),'start':start,
           'tag':tag,'rows':n,'kept':kept,'total_tokens':total,'kept_tokens':retained,'drop_counts':dict(drops),
           'dropped_tokens':dict(scores),'source_tokens':dict(source_counts),'checker_sha':sha256_file(Path(__file__))}
    assert retained+sum(scores.values())==total
    report.write_text(json.dumps(meta,indent=2,sort_keys=True)+'\n')
    print(tag,n,kept,retained,dict(scores),'elapsed',round(time.monotonic()-clock,2),flush=True)

if __name__=='__main__':
    index=HoldIndex.from_workspace(ROOT)
    reader=Reader(Bundle())
    guards=preflight()
    for part in sys.argv[1:]:
        block,tag,path=part.split(':')
        freeze(index,reader,guards,HERE/path,tag,int(block)*1000000)

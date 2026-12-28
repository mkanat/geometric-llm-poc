"""Build a deterministic one-pass selection. No candidate code is executed."""
from __future__ import annotations
import argparse, hashlib, json, sqlite3, os, sys, time, zlib
from collections import Counter
from pathlib import Path
from contextlib import closing
os.umask(0o077)
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]

def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()

def database(path):
    return sqlite3.connect(path.resolve().as_uri()+'?mode=ro&immutable=1',uri=True)

def rows_hist(version,hashes):
    assert version in ('v9','v8')
    with closing(database(HERE/'source/records.sqlite')) as db:
        bounds=(1,176870) if version=='v9' else (176871,1018875)
        for i,row in enumerate(db.execute('select * from records where idx between ? and ? order by idx',bounds),bounds[0]):
            assert row[0]==i and row[1]==version
            yield row+(hashes[(i-1)*32:i*32],)
        assert i==bounds[1]

def read_cached(meta):
    count=score=0
    path=HERE/'cache'/(meta['tag']+'-'+meta['input_sha'][:12]+'.sqlite')
    assert sha(path)==meta['cache_sha']
    assert sha(HERE/meta['path'])==meta['input_sha']
    with closing(database(path)) as db:
        for row in db.execute('select * from added order by idx'):
            count+=1;score+=row[5]
            assert row[1]==meta['tag'] and meta['start']<row[0]<meta['start']+1000000
            yield row
    assert (count,score)==(meta['kept'],meta['kept_tokens'])

def load_inputs(recipe,report):
    denied_wire=set()
    denied_idx={}
    srcfiles=report['inputs']
    for kind in ('quarantine','linked_span'):
        for version in ('v5','v8','v9'):
            key='holds/'+kind+'-'+version+'.jsonl'
            path=HERE/key
            srcfiles[key]=sha(path)
            with path.open('rb') as inp:
                for raw in inp:
                    row=json.loads(raw)
                    denied_wire.add(bytes.fromhex(row['wire']))
    for key in recipe['drop_lists']:
        path=HERE/key
        srcfiles[key]=sha(path)
        with path.open() as inp:
            for raw in inp:
                idx,why=raw.rstrip('\n').split('\t',1)
                denied_idx.setdefault(int(idx), 'body_cap' if key=='code/body_duplicates.tsv' else key.split('/')[0]+':'+why.split('\t')[0])
    return denied_wire,denied_idx

def walk(recipe,report):
    hashes=(HERE/'holds/prompt-sha256.bin').read_bytes()
    assert len(hashes)==32*1792503
    digest=hashlib.sha256(hashes).hexdigest()
    assert digest=='1290f94277cb09f9088139d61f274dcb75ea5cc8f91d1f58b47c025a11f8fc6c'
    report['inputs']['holds/prompt-sha256.bin']=digest
    report['inputs']['source/inventory.json']=sha(HERE/'source/inventory.json')
    report['source_identity']=json.loads((HERE/'source/inventory.json').read_bytes())['versions']
    for name in recipe['order']:
        if name in ('v9','v8'):
            yield from rows_hist(name,hashes)
            continue
        paths=sorted((HERE/'cache').glob(name+'-*.json'))
        assert len(paths)==1, (name,paths)
        meta=json.loads(paths[0].read_bytes())
        report['augmentation'][name]=meta
        report['inputs'][meta['path']]=meta['input_sha']
        yield from read_cached(meta)

def select(recipe_path,output,preview=False):
    assert __debug__
    t0=time.monotonic()
    recipe=json.loads(recipe_path.read_bytes())
    assert len(set(recipe['order']))==len(recipe['order']) and recipe['order'][0]=='v9'
    report={'version':'v10','inputs':{},'augmentation':{},'recipe':recipe,'script_sha256':sha(Path(__file__))}
    denied_wire,denied_idx=load_inputs(recipe,report)
    allowed=None
    if 'eligible' in recipe:
        keep=HERE/recipe['eligible']
        report['inputs'][recipe['eligible']]=sha(keep)
        allowed=zlib.decompress(keep.read_bytes())
        assert len(allowed)==32000000 and sum(allowed)==1149144 and max(allowed)==1
    # A later version must never reinstate rejected supervision, e.g., under a renamed row.
    with closing(database(HERE/'source/records.sqlite')) as src:
        version_idx={idx for idx in denied_idx if 0<idx<=1018875}
        for i,w in src.execute('select idx,wire from records where idx<=1018875 order by idx'):
            if i in version_idx and denied_idx[i]!='body_cap':denied_wire.add(w)
    seen_wire=set()
    seen_user=set()
    seen_start=set()
    seen_name=set()
    seen_seed=set()
    total=Counter()
    dropped=Counter()
    dropped_score=Counter()
    sources={}
    domains={}
    versions={}
    stream=hashlib.sha256()
    path=output.with_suffix('.sqlite')
    receipt=output.with_name(output.name+'-receipt.json')
    tmp=output.with_suffix('.part')
    if any(p.exists() for p in (path,receipt,tmp)):raise FileExistsError(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    levels=recipe['max_score']
    inclusion=recipe['fraction']
    tally=Counter()
    banned=set(recipe['excluded_sources'])
    def accumulate(out,key,score,positions):
        row=out.setdefault(key,{'rows':0,'score':0,'positions':0})
        row['rows']+=1;row['score']+=score;row['positions']+=positions
    with closing(sqlite3.connect(tmp)) as db:
        db.execute("PRAGMA journal_mode=OFF")
        db.execute("PRAGMA synchronous=OFF")
        db.execute('create table selected(idx INTEGER PRIMARY KEY, version TEXT, row_id TEXT, domain TEXT, source TEXT, score INTEGER, wire BLOB, prompt BLOB, tokens BLOB, mask BLOB)')
        batch=[]
        for row in walk(recipe,report):
            idx,version,name,domain,src,score,wire,prompt,tokens,mask,user=row
            key=version+'/'+src
            family=(src,name.removeprefix('v10fix:')) if src in {'local_tools','local_python_tool','local_grounded','local_math','local_math_prim','local_math_word','local_code','local_code_broad','local_code_contract'} else None
            why=None
            if allowed is not None and not allowed[idx]:why='outside_review_frame'
            elif idx in denied_idx:why=denied_idx[idx]
            elif wire in denied_wire:why='historical_or_auxiliary_hold'
            elif key in banned:why='source_risk:'+key
            elif score>levels.get(key,2047):why='long_targets:'+key
            elif key in inclusion and int.from_bytes(wire[:8],'little')>=int(inclusion[key]*(1<<64)):why='allocation:'+key
            elif wire in seen_wire:why='duplicate_wire:'+version
            elif version!='v9' and prompt in seen_start:why='duplicate_prompt:'+version
            elif family and family in seen_seed:why='same_group:'+version
            elif user in seen_user:why='duplicate_user:'+version
            if why is not None:
                dropped[why]+=1
                dropped_score[why]+=score
                continue
            if family:seen_seed.add(family)
            seen_wire.add(wire)
            seen_start.add(prompt)
            seen_user.add(user)
            assert len(user)==32
            rid=version+':'+name
            if rid in seen_name:raise ValueError('Repeated original local identity '+rid)
            seen_name.add(rid)
            total['rows']+=1;total['score']+=score;total['positions']+=len(mask)+1
            if src.startswith('local_'):total['generated_scores']+=score
            for target,k in ((sources,src),(versions,version),(domains,domain),(report.setdefault('components',{}),key)):
                accumulate(target,k,score,len(mask)+1)
            stream.update(wire)
            batch.append((idx,version,rid,domain,src,score,wire,prompt,tokens,mask))
            if len(batch)==10000:
                db.executemany('insert into selected values(?,?,?,?,?,?,?,?,?,?)',batch)
                batch.clear()
            if total['rows']%250000==0:print('selected',total['rows'],total['score'],round(time.monotonic()-t0,1),flush=True)
        if batch:db.executemany('insert into selected values(?,?,?,?,?,?,?,?,?,?)',batch)
        db.commit()
        assert db.execute("select count(*),sum(score),sum(length(mask)+1) from selected").fetchone()==(total["rows"],total["score"],total["positions"])
    if total['score']<100000000 and not preview:raise ValueError('Fewer than 100M supervised tokens')
    tmp.rename(path)
    report.update({'totals':dict(total),'sources':sources,'versions':versions,'domains':domains,
                   'drop_counts':dict(dropped),'dropped_score':dict(dropped_score),'input_order_wire_sha':stream.hexdigest(),
                   'selection_sqlite_sha256':sha(path),'selected_records':total['rows'],'selected_scored_tokens':total['score']})
    receipt.write_text(json.dumps(report,sort_keys=True,indent=2)+'\n')
    print('seconds',round(time.monotonic()-t0,1),'totals',total,'domains',domains,'sha',report['selection_sqlite_sha256'],flush=True)

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('recipe',type=Path)
    cli.add_argument('output',type=Path)
    cli.add_argument('--preview',action='store_true')
    args=cli.parse_args()
    select(args.recipe,args.output,args.preview)

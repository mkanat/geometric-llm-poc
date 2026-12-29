"""Post hoc, private CPU diagnostics only. No training, promotion or locked cases."""
import gc, hashlib, json, os, time, sys
from pathlib import Path
from collections import Counter, defaultdict
import torch
from aro.data.chat_format import ChatTurn, EOD_ID, render_generation_prefix
from aro.inference import StaticInferenceSession
from aro.train.public_eval import load_strict_fp32_master
from aro.train.posttrain_worker import load_verified_tokenizer
from tmp.sft10.source.packed import TOKENIZER_SHA256
os.umask(0o077)
HOME=Path(__file__).resolve().parent
MODELS={
    "v5": ("tmp/sft_v5_data/checkpoint_step_003970.pt","f448f9663460e32a5756f70f067a8416db96bdf771d8bd226d7210f1b4fe0643"),
    "v9": ("tmp/sft9/qualification/trial-sft02/checkpoint_step_001580.pt","2483b57da558a816e6e27fefb03db159d70379c3c51201ae23adb36fabf1bba8"),
    "pre": ("tmp/sft10/narrow/checkpoint_step_003120.pt","4ac731fc0badcd4ccd30fed17a9229dc6ecd165b74ea0775fdb2f07063b84bc0"),
    "v10": ("tmp/sft_v10_data/checkpoint_step_004260.pt","cf949f0c3df795fd064477b299f016fc566b177463223434150b9b5626a854c0"),
}
TRANS=HOME.parent / "finish/v10-dev01/dev_chat_transcripts.jsonl"
tok_path=Path("tmp/sft9/work/verified-corpus/tokenizer.json")
assert hashlib.sha256(tok_path.read_bytes()).hexdigest()==TOKENIZER_SHA256
tok=load_verified_tokenizer(tok_path)
def encode(s):
    return tuple(tok.encode(s,add_special_tokens=False).ids)
def decode(ids):
    return tok.decode(list(ids),skip_special_tokens=False)
def render(p):
    return (EOD_ID,*render_generation_prefix(tok,(ChatTurn("user",p),)))
def load(name):
    p,h=MODELS[name]
    model,meta=load_strict_fp32_master(Path(p),h,torch.device("cpu"))
    assert meta["checkpoint_tokenizer_sha256"]==TOKENIZER_SHA256
    model.eval()
    return StaticInferenceSession(model)
def setup():
    torch.set_num_threads(int(os.environ.get('THREADS','8')))
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
def cases():
    rows=[r for l in TRANS.read_text().splitlines() if (r:=json.loads(l))['domain']=='chat']
    assert len(rows)==128
    for r in sorted(rows,key=lambda x:x['content'].splitlines()[0]):
        head=r['content'].split('\n')[0]
        p=r['prompt'].split('user\n')[1].split('<|im_end|>')[0]
        assert decode(render(p))==r['prompt'] and head in p
        yield (r['case_id'],head,p,r['raw_output'])
ORIG=list(cases())
BODIES={
    'update':'The update has been reviewed and approved',
    'build':'The build pipeline finished nightly integration suites cleanly',
    'traffic':'Traffic rose smoothly at midday with zero latency threshold breaches',
    'test':'The test has been successfully completed',
    'neutral':'The team finished the report',
}
def change_count(p,n):
    return p.replace('exactly 2 bullet lines',f'exactly {n} bullet line'+('s' if n>1 else ''))
def probes():
    for i,head,p,_ in ORIG[::16]:
        for body,words in BODIES.items():
            for n in (1,2,3):
                ids=render(change_count(p,n))+encode(head+'\n- '+words)
                assert encode(head+'\n- '+words+'.\n- ')[:-1]==encode(head+'\n- '+words)+(378,44)
                yield (i,body,n,'base'),ids
                if n==2:
                    yield (i,body,n,'period'),ids+(45,)
                    yield (i,body,n,'period_break'),ids+(378,)
def decisions(sess):
    groups=defaultdict(list)
    for key,ids in probes():groups[len(ids)].append((key,ids))
    for pairs in groups.values():
        for j in range(0,len(pairs),16):
            items=pairs[j:j+16]
            ps=sess.forward_tail_probs(torch.tensor([ids for key,ids in items],dtype=torch.long))[:,-1,:]
            for (key,ids),v in zip(items,ps,strict=True):
                assert abs(float(v.sum())-1)<1e-4
                best=int(v.argmax())
                yield dict(case=key[0],body=key[1],count=key[2],at=key[3],argmax=best,top=decode([best]),pmax=float(v[best]),period=float(v[45]),break_period=float(v[378]),stop=float(v[2]),nl=float(v[230]),dash=float(v[44]))
def generates(sess,items,cap=80):
    for start in range(0,len(items),8):
        rows=items[start:start+8]
        ids=[render(r[2]) for r in rows]
        out=sess.sample_actions(ids,max_new_tokens=cap,temperature=0.,check_every=4)
        for (key,head,p,n,marker),seq,stop in zip(rows,out.action_ids,out.stop_reasons,strict=True):
            text=decode(seq).removesuffix('<|im_end|>')
            lines=text.splitlines()
            matched=[x for x in lines[1:] if x.startswith(marker) and x[len(marker):].strip()]
            ok=bool(lines and lines[0]==head and len(lines)==n+1 and len(matched)==n and stop=='im_end' and 'deprecated' not in text.lower())
            yield dict(key=key,header=head,expected=n,stop=stop,text=text,ids=list(seq),n=len(matched),heading=lines[:1]==[head],shape=ok,distinct=ok and len(set(matched))==n)
def variants(kind):
    for i,head,p,raw in ORIG[::16]:
        marker='- '
        n=2
        if kind in ['1','3']:
            n=int(kind)
            p=change_count(p,n)
        if kind=='word':p=p.replace('exactly 2 bullet lines','exactly two bullet lines')
        if kind=='heading':
            p=p.replace('SUMMARY-', 'NOTE-')
            head=head.replace('SUMMARY-','NOTE-')
        if kind=='star':
            p=p.replace(chr(96)+'- '+chr(96),chr(96)+'* '+chr(96))
            marker='* '
        if kind=='facts':
            p+='\n\nThe update has been reviewed and approved. The release is scheduled for Friday.'
        if kind=='notes':
            p+=' Use one line per note in the order given. Capitalize the first letter and add a period to each note. Keep the wording.\n\nthe update has been reviewed and approved / the release is scheduled for Friday'
        if kind=='invent':
            p=p.replace('a short status note','a fictional status note about a community theatre rehearsal')
        if kind=='rephrase':
            p=f'Make up a short example of a status note. Use exactly two dash bullets in the list. Start with the exact heading "{head}" on its own line. Leave out "deprecated".'
        yield (i,head,p,n,marker)
def run(name,tasks):
    t=time.monotonic()
    sess=load(name)
    print(name,'loaded',round(time.monotonic()-t,1),flush=True)
    for task in tasks:
        path=HOME/f'{name}-{task}.json'
        if path.exists():continue
        if task=='prob':
            rows=list(decisions(sess))
            stats=Counter((r['body'],r['top']) for r in rows if r['at']=='base' and r['count']==2)
        else:
            if task=='all':items=[(i,h,p,2,'- ') for i,h,p,_ in ORIG]
            else:items=list(variants(task))
            rows=list(generates(sess,items))
            if name=='v10' and task in ('all','base'):
                gold={i:raw for i,h,p,raw in ORIG}
                assert all(decode(r['ids'])==gold[r['key']] for r in rows)
            stats=(Counter(r['n'] for r in rows),sum(r['shape'] for r in rows),sum(r['distinct'] for r in rows))
        blob=dict(checkpoint=MODELS[name][1],transcripts=hashlib.sha256(TRANS.read_bytes()).hexdigest(),task=task,rows=rows)
        with path.open('x') as f:json.dump(blob,f)
        print(name,task,len(rows),stats,round(time.monotonic()-t,1),flush=True)
    del sess
    gc.collect()
if __name__=='__main__':
    setup()
    for name in sys.argv[1].split(','):
        run(name,sys.argv[2:])

"""Post hoc development-only wording experiment, same constraints, four fixed IDs."""
import json, os, sys, time, hashlib
from collections import Counter
from pathlib import Path
from aro.train.posttrain_worker import _verify_chat_constraints,parse_assistant_turn_ids,token_id_byte_table
from tmp.sft10.narrow.probe import HOME, MODELS, ORIG, load, render, tok, setup
FRAMES=(
    'Write a short status note starting with {h} on line 1, followed by {c} starting with {m}, and do not use the word {b}.',
    'Write a short status note. Put {h} alone on the first line. Follow it with {c} starting with {m}. Do not use the word {b}.',
    'Please write a short status note. I need {c}, each prefixed with {m}, under the heading {h}. The heading goes on the first line. Avoid the word {b}.',
    'Do not use the word {b}. Write a short status note with {h} on the first line, then {c} beginning with {m}.',
    'For a short status note use this format.\nFirst line: {h}\nBelow it: {c} beginning with {m}\nForbidden word: {b}',
    'Write a short status note with {c} starting with {m}. Above the bullets, put {h} by itself on line 1. Do not write {b}.',
    'Draft a short status note headed {h}. Beneath this first line, give {c}. Begin each with {m} and leave out {b}.',
    'I need a short status note. Use {h} as the first line and {c} after it. Start each bullet with {m}. The word {b} must be absent.',
)
COUNTS=('exactly 2 bullet lines','exactly two bullet points')
def make():
    q=chr(96)
    out=[]
    for no,f in enumerate(FRAMES):
        for style,c in enumerate(COUNTS):
            for idx,h,p,ref in ORIG[::32]:
                prompt=f.format(h=q+h+q,c=c,m=q+'- '+q,b=q+'deprecated'+q)
                assert (prompt==p)==(no==style==0)
                out.append(dict(id=idx,h=h,prompt=prompt,frame=no,style=style))
    assert len(set(x['prompt'] for x in out))==64
    return out
def execute(name):
    setup()
    rows=make()
    design=hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()
    print(name,design,flush=True)
    if name=='design':return
    start=time.monotonic()
    bt=token_id_byte_table(tok)
    sess=load(name)
    dest=HOME / (name+'-wording.json')
    assert not dest.exists()
    for j in range(0,64,8):
        batch=rows[j:j+8]
        out=sess.sample_actions([render(row['prompt']) for row in batch],max_new_tokens=1024,temperature=0.,check_every=4)
        for r,a,s in zip(batch,out.action_ids,out.stop_reasons,strict=True):
            parsed=parse_assistant_turn_ids(a,bt)
            ok,reason=_verify_chat_constraints(parsed.content,r['h'],'deprecated')
            lines=parsed.content.splitlines()
            body=[x for x in lines[1:] if x.strip()]
            passed=ok and s=='im_end'
            r.update(ids=list(a),text=parsed.content,stop=s,passed=passed,reason=reason,
                     bullets=sum(x.startswith('- ')for x in body),distinct=passed and len(set(body))==2)
        print(name,j//8,[(sum(x['passed']for x in block),sum(x['distinct']for x in block))for block in [batch[:4],batch[4:]]],round(time.monotonic()-start,1),flush=True)
    with dest.open('x') as f:json.dump(dict(design=design,checkpoint=MODELS[name][1],cases=rows),f)
if __name__=='__main__':execute(sys.argv[1])

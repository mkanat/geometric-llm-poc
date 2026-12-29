"""Local counterfactual checks of formatting cues and linked punctuation."""
from collections import Counter,defaultdict
from statistics import mean
import sys
import json
import time
import torch
from tmp.sft10.narrow.probe import HOME,MODELS,ORIG,BODIES,setup,load,render,encode,generates,decode
from tmp.sft10.narrow.variants import modified,PREFIX,SECOND
def items(kind):
    if kind in ('base','facts','slash','notes','heading','invent','rephrase','word','star','3','line1','first'):
        yield from modified(kind)
        return
    for i,h,p,_ in ORIG[::16]:
        marker='- '
        if kind in ('underscore','space','join','colon'):
            old=h
            h=old.replace('-',dict(underscore='_',space=' ',join='',colon=':')[kind])
            p=p.replace(old,h)
        elif kind in ('plus','dot'):
            marker='• ' if kind=='dot' else '+ '
            p=p.replace(chr(96)+'- '+chr(96),chr(96)+marker+chr(96))
        elif kind=='blank':p+='\n\n'
        elif kind=='one':p+='\n\n'+PREFIX+'.'
        elif kind=='onejoined':p+='\n\n'+PREFIX+' and the release is scheduled for Friday.'
        elif kind=='twoclauses':p+='\n\n'+PREFIX+'. '+SECOND+'.'
        elif kind=='content2':p+='\n\nThe library opens at noon. The reading room is closed.'
        elif kind=='fiction_only':p=p.replace('a short status note','a short fictional status note')
        elif kind=='topic':p=p.replace('a short status note','a short status note about a community theatre rehearsal')
        elif kind=='noid':
            p=p.replace(h,'SUMMARY')
            h='SUMMARY'
        elif kind=='note_only':p=p.replace('status note','update')
        elif kind=='innocent':p+='\n\nPlease be concise.'
        else:raise KeyError(kind)
        yield i,h,p,2,marker

def execute(name,kinds):
    start=time.monotonic()
    sess=load(name)
    if 'scores' in kinds:
        groups=defaultdict(list)
        for k in ('base','3','facts','one','onejoined','star','blank','underscore','line1','heading','word','invent','topic','fiction_only','rephrase','innocent','content2'):
            for i,h,p,n,marker in items(k):
                ids=render(p)+encode(h+'\n'+marker+BODIES['update'])
                groups[len(ids)].append((k,i,ids))
        obs=[]
        for group in groups.values():
            for j in range(0,len(group),16):
                rows=group[j:j+16]
                ps=sess.forward_tail_probs(torch.tensor([ids for k,i,ids in rows],dtype=torch.long))[:,-1,:]
                for (k,i,ids),v in zip(rows,ps,strict=True):
                    obs.append(dict(case=i,kind=k,period=float(v[45]),newline=float(v[378]),top=decode([int(v.argmax())])))
        with (HOME/f'{name}-cues.json').open('x') as f:json.dump(dict(checkpoint=MODELS[name][1],scores=obs),f)
        for k in sorted({r['kind'] for r in obs}):
            g=[r for r in obs if r['kind']==k]
            print(name,k,*[round(mean(r[key] for r in g),5) for key in ['period','newline']],dict(Counter(r['top']for r in g)),flush=True)
    for k in kinds:
        dest=HOME/f'{name}-{k}.json'
        if k=='scores' or dest.exists():continue
        rows=list(generates(sess,list(items(k))))
        with dest.open('x') as f:json.dump(dict(checkpoint=MODELS[name][1],task=k,rows=rows),f)
        print(name,k,sum(r['shape']for r in rows),sum(r['distinct']for r in rows),dict(Counter(r['n']for r in rows)),round(time.monotonic()-start,1),flush=True)
if __name__=='__main__':
    setup()
    execute(sys.argv[1],sys.argv[2:])

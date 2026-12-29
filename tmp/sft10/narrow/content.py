"""Paired changes to content, leaving the count, heading and fixed instruction unchanged."""
import gc
import json
import sys
import time
from collections import Counter
from tmp.sft10.narrow.probe import HOME, MODELS, ORIG, generates, load, setup
from tmp.sft10.finish.lists import EXAMPLES

def examples(kind):
    for (key,h,p,_),(topic,left,right) in zip(ORIG[::16],EXAMPLES,strict=True):
        suffix={
            'one_sentence': '\n\n'+left,
            'two_sentences':'\n\n'+left+' '+right,
            'two_notes':'\n\n'+left[:-1].lower()+' / '+right[0].lower()+right[1:-1],
            'topic_only':'\n\nTopic: '+topic.lower()+'.',
            'one_paragraph':'\n\n'+left[:-1]+', and '+right[0].lower()+right[1:],
            'context_only':'\n\nThis is a short note. It will go in the weekly bulletin.',
            'blank':'\n\n',
            'open_topic':''
        }[kind]
        if kind=='open_topic':
            p=p.replace('status note starting',f'status note about the {topic.lower()} starting')
        yield (key,h,p+suffix,2,'- ')

def execute(name,tasks):
    start=time.monotonic()
    sess=load(name)
    for kind in tasks:
        out=HOME/f'{name}-{kind}.json'
        if out.exists():continue
        rows=list(generates(sess,list(examples(kind))))
        for row,(_,a,b) in zip(rows,EXAMPLES,strict=True):
            row['exact']=row['shape'] and row['text'].splitlines()[1:]==['- '+a,'- '+b]
        data={'checkpoint':MODELS[name][1],'task':kind,'rows':rows}
        with out.open('x') as f:json.dump(data,f)
        print(name,kind,dict(Counter(x['n'] for x in rows)),{k:sum(x[k]for x in rows)for k in ['shape','distinct','exact']}, round(time.monotonic()-start,1),flush=True)
    del sess
    gc.collect()
if __name__=='__main__':
    setup()
    for name in sys.argv[1].split(','):
        execute(name,sys.argv[2:])

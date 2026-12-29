"""Ablate one source of information at a time. Private development diagnostics."""
from tmp.sft10.narrow.probe import *
from tmp.sft10.narrow.probe import variants as first_variants

PREFIX='The update has been reviewed and approved'
SECOND='The release is scheduled for Friday'
NOTES=PREFIX.lower()+' / '+SECOND[0].lower()+SECOND[1:]
DIR=' Use one line per note in the order given. Capitalize the first letter and add a period to each note. Keep the wording.'
def modified(kind):
    if kind in {'word','heading','star','invent','rephrase','notes','facts','1','3','base'}:
        yield from first_variants(kind)
        return
    for i,h,p,raw in ORIG[::16]:
        n=2
        if kind=='slash':p+='\n\n'+NOTES
        elif kind=='slash_one':p+='\n\n'+PREFIX.lower()
        elif kind=='words':p=p.replace('bullet lines','bullets')
        elif kind=='line1':p=p.replace(' on line 1','')
        elif kind=='no_forbid':p=p.split(', and do not use')[0]+'.'
        elif kind=='order':p=p.replace('starting with '+chr(96)+h+chr(96)+' on line 1, followed by ','with ')+f' Start with {h} on a separate line before the bullets.'
        elif kind=='fiction':p=p.replace('short status','short fictional status')
        elif kind=='lines':p+='\n\n'+PREFIX+'.\n'+SECOND+'.'
        elif kind=='4':n=4;p=change_count(p,n)
        elif kind=='5':n=5;p=change_count(p,n)
        elif kind=='first':p=p.replace('on line 1','on the first line')
        elif kind=='line2':p=p.replace('followed by','followed immediately on line 2 by')
        elif kind=='hint':p+=' There should be three lines in total.'
        elif kind=='notes1':n=1;p=change_count(p,1)+DIR+'\n\n'+PREFIX.lower()
        else:raise KeyError(kind)
        yield (i,h,p,n,'- ')
def execute(name,tasks):
    t=time.monotonic()
    sess=load(name)
    print(name,'loaded',round(time.monotonic()-t,1),flush=True)
    for task in tasks:
        path=HOME/f'{name}-{task}.json'
        if path.exists():continue
        items=list(modified(task))
        rows=list(generates(sess,items,cap=112))
        stats=(dict(Counter(r['n'] for r in rows)),sum(r['shape'] for r in rows),sum(r['distinct'] for r in rows))
        blob=dict(checkpoint=MODELS[name][1],transcripts=hashlib.sha256(TRANS.read_bytes()).hexdigest(),task=task,rows=rows)
        with path.open('x') as f:json.dump(blob,f)
        print(name,task,stats,round(time.monotonic()-t,1),flush=True)
    del sess
    gc.collect()
if __name__=='__main__':
    setup()
    for name in sys.argv[1].split(','):
        execute(name,sys.argv[2:])

"""Local development ranking diagnostic only, no generation."""
import torch,time,json,os
from pathlib import Path
from collections import defaultdict, Counter
from aro.train.posttrain_worker import build_eval_panel_and_tasks,load_verified_tokenizer
from aro.train.public_eval import load_strict_fp32_master
from aro.train.posttrain_admission import BASE_SHA
from aro.train.posttrain_eval import score_preference_case
os.umask(0o077)
D=Path(__file__).resolve().parent
tok_path=Path('tmp/sft9/work/verified-corpus/tokenizer.json')
tok=load_verified_tokenizer(tok_path)
p,t,w,f=build_eval_panel_and_tasks(tok,panel_id="aro_eval_dev_42",panel_kind="dev",cases_per_domain=128,seed=42,max_new_tokens=1024,model_max_seq_len=2048,tokenizer_path=tok_path,grounded_cases=128)
assert p.sha256().startswith('cd4375992a62')
cs=[c for c in p.cases if c.domain=='preference']
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
torch.set_float32_matmul_precision('highest')
dev=torch.device('cpu')
model,_=load_strict_fp32_master(Path('tmp/aro_717m_cd2_21b_cooled.pt'),BASE_SHA,dev)
from dataclasses import replace
model.cfg=replace(model.cfg,readout_gap_version=2)
model.eval()
print('loaded',model.cfg.readout_gap_version,flush=True)
with torch.inference_mode():
    start=time.monotonic()
    rows=[]
    for start_i in range(0,len(cs),8):
        batch=cs[start_i:start_i+8]
        seqs=[s for c in batch for s in [c.chosen_ids,c.rejected_ids]]
        width=max(map(len,seqs))
        ids=torch.tensor([s+(0,)*(width-len(s)) for s in seqs])
        nll=model.forward_token_nll(ids[:,:-1].contiguous(),ids[:,1:].contiguous())
        for i,c in enumerate(batch):
            vals=[-float(nll[j,len(c.prompt_ids)-1:len(seqs[j])-1].double().sum()) for j in (2*i,2*i+1)]
            ok=vals[0]/(len(c.chosen_ids)-len(c.prompt_ids))>vals[1]/(len(c.rejected_ids)-len(c.prompt_ids))
            if i==0:
                check=score_preference_case(model,c,dev)
                assert ok==check.passed and abs(vals[0]-check.chosen_sum)<0.005 and abs(vals[1]-check.rejected_sum)<0.005
            rows.append(dict(case_id=c.case_id,group_id=c.group_id,passed=ok,chosen_sum=vals[0],rejected_sum=vals[1]))
        print(len(rows),time.monotonic()-start,flush=True)
    (D/'base_rank_v2.json').write_text(json.dumps(dict(checkpoint=BASE_SHA,panel=p.sha256(),rows=rows),indent=2))
for label in ('base','v5','v10'):
    if label!='base':rows=[r for r in json.loads((D/f'cap2-{label}-d01/assessment.json').read_bytes())['report']['cases'] if r['domain']=='preference']
    g=defaultdict(list)
    for r in rows:g[(f[r['case_id']],r['group_id'])].append(r['passed'])
    assert len(g)==64 and all(len(x)==2 for x in g.values())
    print(label,sum(r['passed'] for r in rows),sum(all(x) for x in g.values()),{k:(sum(sum(x) for (a,_),x in g.items() if a==k),sum(all(x) for (a,_),x in g.items() if a==k)) for k in sorted(set(k for k,_ in g))})

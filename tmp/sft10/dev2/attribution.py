"""Compare base and SFT checkpoints on shared prompts only."""
from pathlib import Path
import json
from collections import Counter,defaultdict
from aro.train.posttrain_admission import BASE_SHA
from aro.data.scaling_corpus import load_verified_tokenizer
from aro.train.posttrain_worker import build_eval_panel_and_tasks
from aro.data.benchmark_registry import stable_json_sha256
D=Path(__file__).resolve().parent
def load(p):return json.loads(p.read_bytes())
tok_path=Path("tmp/sft9/work/verified-corpus/tokenizer.json")
tok=load_verified_tokenizer(tok_path)
panel,_,_,families=build_eval_panel_and_tasks(tok,panel_id="aro_eval_dev_42",panel_kind="dev",cases_per_domain=128,seed=42,max_new_tokens=1024,model_max_seq_len=2048,tokenizer_path=tok_path,grounded_cases=128)
assert panel.sha256().startswith('cd4375992a62')
old=load(D/"old-prompt-hashes.json")
base=load(Path('tmp/sft9/remote/posttrain/aro717-cd2-v9/attempts/trial-dev01/reports')/(BASE_SHA+'.json'))
assert base['checkpoint_sha256']==BASE_SHA and base['panel_sha256'].startswith('5bd79cb2faf2')
mapping={}
for c in panel.cases:
    h=stable_json_sha256([c.domain,c.prompt_ids,c.max_new_tokens,c.stop_token_ids,c.chosen_ids,c.rejected_ids,c.max_turns])
    if h in old:
        assert c.domain=='math'
        mapping[old[h]]=c.case_id
assert len(mapping)==33
summary={}
for label in ['base','v5','v10']:
    if label=='base':
        m=[r for r in base['cases'] if r['case_id'] in mapping]
        ranking=load(D/'base_rank_v2.json')
        assert ranking['checkpoint']==BASE_SHA and ranking['panel']==panel.sha256()
        rank=ranking['rows']
    else:
        report=load(D/f'cap2-{label}-d01/assessment.json')['report']
        m=[r for r in report['cases'] if r['case_id'] in mapping.values()]
        rank=[r for r in report['cases'] if r['domain']=='preference']
    assert len(m)==33 and len(rank)==128
    groups=defaultdict(list)
    for r in rank:groups[(families[r['case_id']],r['group_id'])].append(r['passed'])
    assert len(groups)==64 and all(len(x)==2 for x in groups.values())
    summary[label]=dict(math=Counter(r['failure_reason'] or 'pass' for r in m),rank=sum(r['passed'] for r in rank),both=sum(all(p) for p in groups.values()),by_family={k:[sum(sum(x) for (a,_),x in groups.items() if a==k),sum(all(x) for (a,_),x in groups.items() if a==k)] for k in sorted(set(k for k,_ in groups))})
    print(label,summary[label])
(D/'attribution.json').write_text(json.dumps(summary,indent=2)+'\n')

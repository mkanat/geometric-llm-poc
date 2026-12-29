"""Verify public data and prior development aggregates offline. No generation or locked evaluation."""
from pathlib import Path
import os, json, statistics
from aro.data.benchmark_registry import load_verified_posttrain_suite, stable_json_sha256
from aro.train.posttrain_public_eval import PUBLIC_GATE_EXPECTED_COUNTS, PUBLIC_GATE_TASK_SHAS, PUBLIC_EVAL_SCORER_VERSION, public_release_protocol, evaluate_public_release_gate
from aro.train.posttrain_retention import pinned_public_items
from aro.data.scaling_corpus import sha256_file

os.umask(0o077)
root=Path(__file__).resolve().parent
dev=root.parent/'finish/v10-dev01'
old=Path("tmp/sft9/remote")
db=Path('tmp/sft_v8_data')
c=json.load(open(dev/'comparison.json'))
protocol=json.load(open(dev/'protocol.json'))
inputs=json.load(open(dev/'evidence/posttrain/eval_cache/retention'/ (protocol['retention_inputs_sha256']+'.json')))
assert stable_json_sha256(inputs)==protocol['retention_inputs_sha256']
result={'retention':{},'public':{},'archive':{},'protocol':public_release_protocol(),'scorer':PUBLIC_EVAL_SCORER_VERSION}
for v in ('cooled_cd2','v4','v5','v9','v10'):
    key=c['retention'][v]
    sha=key['receipt_sha256']
    base=dev/'evidence' if v=='v10' else old
    obj=json.load(open(base/'posttrain/eval_cache/retention'/ (sha+'.json')))
    assert stable_json_sha256(obj)==sha
    assert obj['inputs_sha256']==protocol['retention_inputs_sha256']
    assert obj['checkpoint_sha256']==c['checkpoints'][v] and obj['panel_sha256']==c['panel_sha256']
    assert not obj['public']['truncated_by_deadline']
    metrics=obj['public']['metrics']
    acc={k:val.get('acc_norm',val.get('acc')) for k,val in metrics.items() if 'acc' in val}
    assert len(acc)==8 and all(metrics[k]['n_examples']==128 for k in acc)
    assert statistics.mean(acc.values())==key['public_multiple_choice_macro']
    assert metrics['wikitext103']['n_docs']==58
    result['retention'][v]=dict(checkpoint=obj['checkpoint_sha256'],receipt=sha,correct={k:int(128*q) for k,q in acc.items()},macro=statistics.mean(acc.values()),wiki=obj['public']['wikitext103_bpb'],raw=key['raw_bpb'])
    print(v,result['retention'][v]['correct'],sum(result['retention'][v]['correct'].values()),result['retention'][v]['macro'])
for k in metrics:
    rows=pinned_public_items(db/f'public_base_eval/{k}.json',k)
    assert list(inputs['public'][k])==[len(rows[:128]),stable_json_sha256(rows[:128])]
    result['public'][k]=dict(full=len(rows),dev=len(rows[:128]),digest=stable_json_sha256(rows))
for k,n in PUBLIC_GATE_EXPECTED_COUNTS.items():
    rows,digest=load_verified_posttrain_suite(db/'public_posttrain_eval',k)
    assert n==len(rows) and digest==PUBLIC_GATE_TASK_SHAS[k]
    result['public'][k]=dict(full=n,dev=0,digest=digest)
assert len(result['public'])==13
print('public sizes', {k:r['full'] for k,r in result['public'].items()})
rp=Path('results/public_evals/aro717_cd2_v5_sft_pt_public_v3/posttrain_report.json')
r=json.load(open(rp))
reasons=evaluate_public_release_gate(r,expected_checkpoint_sha256=c['checkpoints']['v5'])['reasons']
assert any('verification' in t or 'repeated code' in t for t in reasons)
assert any('scorer_version' in t for t in reasons)
result['archive']=dict(scorer=r['scorer_version'],elapsed_s=r['elapsed_s'],path=str(rp),artifact_sha=sha256_file(rp),gate_reasons=reasons)
(root/'public-inventory.json').write_text(json.dumps(result,sort_keys=True,indent=2)+'\n')

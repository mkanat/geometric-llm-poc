"""CPU development fixtures only. No model loading, inference or remote calls."""
from collections import Counter,defaultdict
from pathlib import Path
import json,os
from aro.data.chat_format import IM_END_ID, TOOL_CALL_CLOSE_ID, TOOL_CALL_OPEN_ID, ToolCall, canonical_json, encode_literal
from aro.data.posttrain_data import verify_build_with_sha,index_sft_users
from aro.data.scaling_corpus import load_verified_tokenizer,token_id_byte_table
from aro.train.posttrain_worker import build_eval_panel_and_tasks,_verify_eval_case
from aro.train.posttrain_rollouts import PythonToolState,step_python_tool_turn,step_tool_world_turn
from aro.train.posttrain_sandbox import SubprocessSandboxBackend
os.umask(0o077)
path=Path("tmp/sft9/work/verified-corpus/tokenizer.json")
tok=load_verified_tokenizer(path)
bt=token_id_byte_table(tok)
backend=SubprocessSandboxBackend()
def build(users=None):
    return build_eval_panel_and_tasks(tok,panel_id='aro_eval_dev_42',panel_kind='dev',cases_per_domain=128,grounded_cases=128,seed=42,max_new_tokens=1024,model_max_seq_len=2048,tokenizer_path=path,sft_users=users)
p,t,w,f=build()
info=dict(panel=p.sha256(), cases=len(p.cases))
for version,d in [('v5','tmp/sft_v5_data/pt_cd2_v5'),('v10','tmp/sft10/release04/posttrain/data/pt_cd2_v10')]:
    m,sha=verify_build_with_sha(Path(d),verify_masks=False)
    users=index_sft_users(Path(d),m,tok)
    check=build(users)[0]
    info[version]=dict(manifest=sha,turns=users.turn_count,hits=check.contamination_hits)
    print(version,info[version],flush=True)
    assert check.contamination_hits==0
def enc(text):
    return (*encode_literal(tok,text),IM_END_ID)
def call(i,name,args):
    raw=canonical_json(ToolCall(f'c{i}',name,args).to_wire_dict())
    return (TOOL_CALL_OPEN_ID,*encode_literal(tok,raw),TOOL_CALL_CLOSE_ID,IM_END_ID)
counts=Counter()
sizes=Counter()
outputs=Counter()
ranked=defaultdict(list)
for c in p.cases:
    dom=c.domain
    if dom=='preference':
        n=len(c.prompt_ids)
        a,b=c.chosen_ids[n:],c.rejected_ids[n:]
        assert a!=b and a[-1]==b[-1]==IM_END_ID
        ranked[c.group_id].append((a,b))
        continue
    task=t[c.case_id]
    pk=task.private_key
    world=w.get(c.case_id)
    size=len(c.prompt_ids)
    used=0
    if world:
        for i,(_,name,args) in enumerate(world.required_call_sequence()):
            ids=call(i,name,args)
            world,host,e=step_tool_world_turn(world,ids,bt,tok)
            assert host and not e
            used+=len(ids)
            size+=len(ids)+len(host)
        ans=dict(total_cost=world.expected_final_total,within_budget=world.within_budget,warehouse=world.backup_warehouse)
        good=json.dumps(ans)
        bad=json.dumps({**ans,'within_budget':not world.within_budget})
    elif dom=='python_tool':
        state=PythonToolState(str(pk['expected_answer']))
        ids=call(0,'run_python',{'code':pk['reference_code']})
        host,e=step_python_tool_turn(ids,bt,tok,backend=backend,state=state)
        assert host and not e and state.verified,(c.case_id,e)
        used+=len(ids)
        size+=len(ids)+len(host)
        good=r'\boxed{'+state.expected_answer+'}'
        assert step_python_tool_turn(enc(good),bt,tok,backend=backend,state=state)==(None,None)
        bad=r'\boxed{-99999999999}'
    else:
        good=task.reference_conversation.turns[-1].content
        if dom.startswith('code'):
            bad=chr(96)*3+'python\n'+pk['wrong_mutation']+'\n'+chr(96)*3
        elif dom.startswith('chat'):
            lines=good.splitlines()
            bad='\n'.join(lines[:-1]+[lines[-2]])
        elif dom=='grounding':
            bad=json.dumps({'answer':-1,'evidence_ids':pk['evidence_ids']})
        else:
            bad=r'\boxed{-99999999999}'
    size+=len(enc(good))
    used+=len(enc(good))
    assert size<=2048 and used<=1024,(dom,size,used)
    for text,ok in [(good,True),(bad,False)]:
        v=_verify_eval_case(c,enc(text),task_map=t,bt=bt,sandbox_backend=backend,world=world)
        assert v.passed==ok and v.valid_stop,(c.case_id,ok,v)
    counts[dom]+=1
    sizes[dom]=max(sizes[dom],size)
    outputs[dom]=max(outputs[dom],used)
assert len(ranked)==64 and all(len(rows)==2 and rows[0]==rows[1][::-1] for rows in ranked.values())
assert sum(counts.values())==1024
info.update(positive_and_negative=counts,max_sequence=sizes,max_action=outputs,reversed_rank_pairs=len(ranked))
print(info)
Path(__file__).with_name("validation-v2.json").write_text(json.dumps(info,indent=2,sort_keys=True)+'\n')

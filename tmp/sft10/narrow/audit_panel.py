"""Census of dev case coverage and simple invalid controls, without scoring a model."""
from pathlib import Path
import json,re,collections,hashlib,os
from collections import Counter,defaultdict
from aro.train.posttrain_worker import build_eval_panel_and_tasks, load_verified_tokenizer
from aro.data.posttrain_tasks import verify_compositional_chat
os.umask(0o077)
root=Path(__file__).resolve().parent
tok_path=Path('tmp/sft9/work/verified-corpus/tokenizer.json')
tok=load_verified_tokenizer(tok_path)
p,t,w,h=build_eval_panel_and_tasks(tok,panel_id="aro_eval_dev_42",panel_kind="dev",cases_per_domain=128,seed=42,max_new_tokens=1024,model_max_seq_len=2048,tokenizer_path=tok_path,grounded_cases=128,require_locked_corpus=True)
print('version',p.verifier_version,p.sha256())
def dec(ids):return tok.decode(list(ids),skip_special_tokens=False)
by=defaultdict(list)
for c in p.cases:by[c.domain].append(c)
result={}
for dom,rs in by.items():
 keys=[t[c.case_id].private_key for c in rs if c.case_id in t]
 def dist(k):return Counter(str(x[k]) for x in keys if k in x)
 prompts=[dec(c.prompt_ids)for c in rs]
 out={'cases':len(rs),'unique':len(set(prompts)),'digit_folded':len(set(re.sub(r'\d+','#',x)for x in prompts)),'groups':len({c.group_id for c in rs})}
 for k in ('family','category','variant','level','has_debug_turn','layout','answer_format'):
  if dist(k):out[k]=dict(dist(k))
 if keys:out['canonical']=len(dist('canonical_key'))
 if dom=='chat':
  if p.verifier_version=='v1':
   from aro.train.posttrain_worker import _verify_chat_constraints
   out['duplicates_pass']=sum(_verify_chat_constraints(h[c.case_id][0]+'\n- Same.\n- Same.',*h[c.case_id])[0] for c in rs)
 if dom=='chat_broad' and p.verifier_version=='v1':
  err=Counter()
  for c in rs:
   x=t[c.case_id]
   a=x.reference_conversation.turns[-1].content
   con=x.private_key['constraints']
   vals={k:v for k,v in re.findall('^- (\\w+): (.+)$',x.prompt_turns[0].content,re.M)}
   if con['list_kind']=='kv':
    bad=a.replace('Owner: ','Owner: Not ',1)
   else:
    bad=a.replace('Owner is ','Owner is not ',1)
   assert bad!=a
   err['negated_owner_pass']+=verify_compositional_chat(x,bad)[0]
   if x.private_key['family']=='dev_header_star_bullets' and con['list_count']<5:
    alt=a.replace('Owner is '+vals['Owner'],'Latency is '+vals['Latency'])
    err['valid_alternate_selection']+=1
    err['valid_alternate_rejected']+=int(not verify_compositional_chat(x,alt)[0])
  out['controls']=dict(err)
 if dom=='preference':
  branches=[(dec(c.chosen_ids[len(c.prompt_ids):]),dec(c.rejected_ids[len(c.prompt_ids):])) for c in rs]
  out['always_python']=sum(a.startswith(chr(96)*3+'python') and b.startswith(chr(96)*3+'python') for a,b in branches)
  out['matches_code_prompt']=sum(c.prompt_ids in {x.prompt_ids for x in by['code']} for c in rs)
 if dom=='tools':
  out['lengths']=dict(Counter(c.max_turns-1 for c in rs))
  out['absolutebudgetgap']=min(abs(x.budget_limit-x.expected_final_total)for x in w.values())
  out['quote_only']=sum(x.quote_only for x in w.values())
 if dom=='grounding':
  out['questions']=len(set(re.sub(r'for Project [^.]+','for Project X',x.split('\n\n')[-1])for x in prompts))
  out['groups_answer_change']=sum(len(set(str(t[c.case_id].private_key['answer']) for c in rs if c.group_id==group))>1 for group in {c.group_id for c in rs})
 print(dom,out)
 result[dom]=out
(root/f'panel-{p.verifier_version}.json').write_text(json.dumps(dict(panel=p.sha256(),domains=result),indent=2,sort_keys=True)+'\n')

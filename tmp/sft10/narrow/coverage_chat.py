"""Summarize the whole scheduled chat slice including all user turns."""
from collections import Counter
from pathlib import Path
import json, sqlite3, re, os, glob
from tokenizers import Tokenizer

D=Path(__file__).resolve().parent
os.umask(0o077)
HEAD=re.compile(r"(?:\[)?[A-Z]{2,}(?:-[A-Z]{1,})?-\d{4,7}\]?")
SIMPLE_HEAD=re.compile(r"[A-Z]+-\d{7}")
COUNT=re.compile(r"\bexactly ([1-5]) bullet lines?\b", re.I)
MARKER=re.compile(r"^(?:[-*+•] |[1-5]\. )")
DASH=chr(96)+'- '+chr(96)
NOTES='Use one line per note in the order given.'
V10_PHR=['The update has been reviewed and approved.','The update has been sent to all team members.']
def v5_lines():
    tok=Tokenizer.from_file('tmp/sft9/work/verified-corpus/tokenizer.json')
    rows=[r for p in glob.glob('tmp/sft9/finish/cpu-chat8/v5-*.json') for r in json.load(open(p))['rows']]
    return Counter(tuple(tok.decode(r['action_ids'],skip_special_tokens=False).removesuffix('<|im_end|>').split('\n')[1:]) for r in rows)
def audit(name):
    v5=v5_lines()
    lines=list(dict.fromkeys(l[2:] for body,n in v5.most_common() for l in body))
    db=sqlite3.connect('file:'+str(D/f'{name}.db')+'?mode=ro&immutable=1',uri=True)
    inventory=json.load(open(D/f'{name}-inventory.json'))
    c=Counter()
    by_source=Counter()
    by_count=Counter()
    flines=Counter()
    seen=Counter()
    for step,src,rid,turn,nturn,scored,p,a in db.execute('select * from x'):
        c['turns']+=1
        c['scored']+=scored
        c['rows']+=int(turn==1)
        for ix,phrase in enumerate(lines+V10_PHR):
            if phrase in a:flines['phrase_%s'%ix]+=1
        for ix,(body,_) in enumerate(v5.most_common()):
            if '\n'.join(body) in a:flines['body_%s'%ix]+=1
        one=nturn==1 and '\n' not in p
        has_notes=NOTES in p
        facts='Facts:' in p
        if has_notes:
            c['notes']+=1
            nc=p.rsplit('\n\n',1)[1].count(' / ')+1
            act=sum(bool(MARKER.match(line))for line in a.splitlines())
            c['notes_mismatch']+=int(nc!=act)
            by_count[str(nc)+'_notes']+=1
        if 'SUMMARY-' in p and 'deprecated' in p:
            c['shared_header_and_exclusion']+=1
        als=[v.strip()for v in a.splitlines() if v.strip()]
        head=len(als)>1 and not als[0].startswith('- ') and all(x.startswith('- ')for x in als[1:])
        ndash=len(als)-1 if head else 0
        header_id=bool(head and HEAD.fullmatch(als[0]) and als[0] in p)
        if ndash:
            by_count[f'{ndash}_dash_after_heading']+=1
        if header_id:
            by_count[f'{ndash}_dash_after_id']+=1
        if ndash==2 and als[1]!=als[2]:
            c['two_dash_distinct']+=1
            if one:c['two_dash_single_prompt']+=1
            if header_id:
                c['two_dash_id']+=1
                if one:c['two_dash_id_single_prompt']+=1
            if src in ('local_v10_fictional_format','local_v10_lists'):
                c['two_dash_replacement_sources']+=1
        if src in ('local_v10_fictional_format','local_v10_lists'):
            c['new_invent_rows']+=1
        m=COUNT.search(p)
        if m:
            k=int(m[1])
            by_count[f'{k}_bullet_lines_request']+=1
            if one:by_count[f'{k}_bullet_lines_request_single_prompt']+=1
            if k==2:
                c['exact_two']+=1
                by_source[src]+=1
                c['exact_two_notes']+=int(has_notes)
                c['exact_two_facts']+=int(facts)
                c['exact_two_single_prompt']+=int(one)
                c['exact_two_with_block']+=int(facts or has_notes)
                c['exact_two_first_turn']+=int(turn==1)
                if step<=3120:c['exact_two_thru3120']+=1
                if header_id and DASH in p and 'line 1' in p and ndash==2:
                    c['exact_two_dash_id_line1']+=1
                    c['exact_two_dash_id_line1_single_prompt']+=int(one)
                    c['exact_two_dash_id_line1_notes']+=int(has_notes)
                    c['exact_two_dash_id_line1_facts']+=int(facts)
                    if SIMPLE_HEAD.fullmatch(als[0]):
                        c['exact_two_dash_id_line1_seven_digits']+=1
                        c['exact_two_dash_id_line1_seven_digits_single_prompt']+=int(one)
        if 'bullet' in p.lower() and 'status note' in p.lower():
            c['status_plus_bullet']+=1
            if 'two dash bullet' in p.lower() or '2 dash bullet' in p.lower():
                c['status_plus_two_dash']+=1
        if src=='local_format_chat':
            c['format_src']+=1
            c['format_invent']+=int(rid.startswith('format_only_chat_train'))
            c['format_notes']+=int(has_notes)
        if 'the update has been' in a.lower():
            c['contains_update_has_been']+=1
        if 'approved.' in a.lower():
            c['contains_approved']+=1
    for key in ('rows','turns','scored'):assert inventory[key]==c[key]
    results=dict(coverage=dict(c),sources_exact_two=dict(by_source),counts=dict(by_count),
            phrase_hits=[flines['phrase_%s'%ix] for ix in range(len(lines)+len(V10_PHR))],
            body_hits=[flines['body_%s'%ix] for ix in range(len(v5))],
            v5_body_occurrences=[n for b,n in v5.most_common()])
    (D/f'{name}-coverage.json').write_text(json.dumps(results,sort_keys=True,indent=2)+'\n')
    return results
if __name__=='__main__':
    import sys
    for name in sys.argv[1:]:
        out=audit(name)
        print(name,out['coverage'],out['phrase_hits'],out['body_hits'],flush=True)

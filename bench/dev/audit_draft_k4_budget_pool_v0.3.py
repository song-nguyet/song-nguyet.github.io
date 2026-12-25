#!/usr/bin/env python3
"""Independent structural and repository-overlap audit for DRAFT-K4-BUDGET v0.3."""
from __future__ import annotations
import hashlib
import itertools
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def norm(s: str) -> str:
    return ' '.join(unicodedata.normalize('NFKC', s).casefold().split())


def words(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", norm(s))


def set_lists(text: str) -> list[list[str]]:
    found = re.findall(r"(?:inventory: |records |contains \[|found the codes )([A-H](?:, [A-H])*)", text)
    assert len(found) == 3
    return [x.split(', ') for x in found]


def assignment(text: str):
    clues = re.findall(r"([A-Z][a-z]+-\d{2}) (?:cannot receive|is not assigned badge) ([A-H])\.", text)
    q = re.search(r"(?:Which code does|What badge is assigned to) ([A-Z][a-z]+-\d{2})(?: receive)?\?", text)
    assert len(clues) == 8 and q
    people = list(dict.fromkeys([p for p,_ in clues] + [q.group(1)]))
    codes = sorted({c for _,c in clues})
    assert len(people) == 4 and len(codes) == 4
    legal=[]
    for perm in itertools.permutations(codes):
        m=dict(zip(people,perm))
        if all(m[p] != c for p,c in clues): legal.append(m)
    assert len(legal)==1 and all(p != q.group(1) for p,_ in clues)
    return clues,q.group(1),legal[0][q.group(1)],len(legal)


def eval_gate(a: int, op: str, b: int) -> int:
    return {'AND':a&b,'OR':a|b,'XOR':a^b}[op]


def circuit(text: str):
    m=re.search(r"Circuit rules: (.*?)\. Inputs: (.*?)\. Use ([A-H]) for output 0 and ([A-H]) for output 1\.",text)
    assert m
    rules=m.group(1).replace('M is ','M = ').replace('N is ','N = ').replace('the result is ','output = ')
    parts=[x.strip() for x in rules.split(';')]
    assert len(parts)==3
    values=dict(re.findall(r"\b([PQRS])(?: \([^)]*\))?=(\d)\b",m.group(2)))
    assert set(values)==set('PQRS')
    env={k:int(v) for k,v in values.items()}
    for line in parts[:2]:
        lhs,rhs=line.split('=',1)
        tok=re.findall(r"\b([PQRS]|AND|OR|XOR)\b",rhs.upper())
        assert len(tok)==3
        env[lhs.strip()]=eval_gate(env[tok[0]],tok[1],env[tok[2]])
    expr=re.findall(r"\b(?:M|N|AND|OR|XOR|NOT)\b",parts[2].split('=',1)[1].upper())
    if len(expr)==3: out=eval_gate(env[expr[0]],expr[1],env[expr[2]])
    elif len(expr)==4 and expr[1]=='AND' and expr[2]=='NOT': out=env[expr[0]] & (1-env[expr[3]])
    else: raise AssertionError((parts,expr))
    return rules,values,m.group(3),m.group(4),out


def route(text: str):
    labels=re.findall(r"\b(?:path|route) ([A-H])\b",text,re.I)
    costs=[int(a or b) for a,b in re.findall(r"\bcosts (\d+)\b|\((\d+)\)",text)]
    assert len(labels)==2 and len(costs)==4
    totals=[costs[0]+costs[1],costs[2]+costs[3]]
    assert totals[0]!=totals[1]
    winner=labels[0] if totals[0]<totals[1] else labels[1]
    return labels,costs,totals,winner


def get_text_leaves(x, out):
    if isinstance(x,str): out.append(x)
    elif isinstance(x,dict):
        for v in x.values(): get_text_leaves(v,out)
    elif isinstance(x,list):
        for v in x: get_text_leaves(v,out)


def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--hub',type=Path,default=Path(__file__).resolve().parents[2])
    parser.add_argument('--output',type=Path)
    parser.add_argument('--pool',type=Path)
    parser.add_argument('--generator',type=Path)
    args=parser.parse_args()
    hub=args.hub.resolve()
    pool_path=(args.pool or (hub/'bench/dev/causal_relay_draft_k4_budget_pool_v0.3.json')).resolve()
    generator=(args.generator or (hub/'bench/dev/build_causal_relay_draft_k4_budget_v0.3.py')).resolve()
    pool=json.loads(pool_path.read_text())
    tasks=pool['tasks']
    by_pair=defaultdict(list)
    for t in tasks: by_pair[t['pair_id']].append(t)
    result={
      'schema':'draft-k4-budget-pool-audit/0.2',
      'study_id':'DRAFT-K4-BUDGET','created_on':'2026-12-25',
      'audit_script_sha256':sha(Path(__file__).resolve()),
      'status':'development_only_structural_audit',
      'pool_sha256':sha(pool_path),'generator_sha256':sha(generator),
      'canonical_pool_sha256':pool['canonical_sha256'],
      'n_pairs':len(pool['pairs']),'n_prompts':len(tasks),
      'normalized_unique_prompts':len({norm(t['sender_prompt']) for t in tasks}),
      'pair_structure':{},'target_counts':{},'role_a_target_counts':{},'distractor_role_counts':{},'template_counts':{},
      'source_split_scan':{},
      'scope_limit':'Scans local bench/splits files only; does not assess model pretraining corpora or hidden external datasets.'
    }
    assert len(by_pair)==80 and all(len(v)==2 for v in by_pair.values())
    assert result['normalized_unique_prompts']==len(tasks)==160
    fam_counts=Counter(p['family'] for p in pool['pairs'])
    split_counts=Counter(p['split'] for p in pool['pairs'])
    templates=Counter((p['family'],p['split'],p['template_id']) for p in pool['pairs'])
    targets=Counter((t['family'],t['split'],t['target']) for t in tasks)
    result['family_pair_counts']=dict(fam_counts)
    result['split_pair_counts']=dict(split_counts)
    result['template_pair_counts']={f'{f}|{s}|{t}':n for (f,s,t),n in sorted(templates.items())}
    result['target_counts']={f'{f}|{s}|{c}':n for (f,s,c),n in sorted(targets.items())}
    role_a=Counter((t['family'],t['split'],t['target']) for t in tasks if t['pair_role']=='A')
    result['role_a_target_counts']={f'{f}|{s}|{c}':n for (f,s,c),n in sorted(role_a.items())}
    for family in pool['family_definitions']:
        for split,codebook,each in (("development_train","ABCD",8),("development_validation","EFGH",2)):
            assert all(targets[(family,split,code)]==each for code in codebook)
            assert all(role_a[(family,split,code)]==each//2 for code in codebook)
    circuits_pivots=Counter(); circuit_outputs=Counter(); circuit_pivots_by_template=Counter(); circuit_a_outputs_by_template=Counter(); route_margins=[]; route_margins_by_split=Counter(); distractor_roles=defaultdict(Counter)
    for pair_id, pair in by_pair.items():
        a,b=sorted(pair,key=lambda x:x['pair_role'])
        assert a['pair_role']=='A' and b['pair_role']=='B'
        assert a['family']==b['family'] and a['split']==b['split'] and a['template_id']==b['template_id']
        assert a['target']==b['alt_target'] and b['target']==a['alt_target']
        fam=a['family']
        if fam=='set_intersection':
            la,lb=set_lists(a['sender_prompt']),set_lists(b['sender_prompt'])
            assert la[:2]==lb[:2]
            assert la[2][1:]==lb[2][1:] and la[2][0]!=lb[2][0]
            assert set.intersection(*(set(x) for x in la))=={a['target']}
            assert set.intersection(*(set(x) for x in lb))=={b['target']}
            other={a['target'],a['alt_target']}
            c2=next(code for code in la[0] if code not in other)
            c3=next(code for code in la[1] if code not in other)
            distractor_roles[(fam,a['split'],'c2')][c2]+=1
            distractor_roles[(fam,a['split'],'c3')][c3]+=1
        elif fam=='injective_assignment':
            ca,qa,ans_a,n_a=assignment(a['sender_prompt'])
            cb,qb,ans_b,n_b=assignment(b['sender_prompt'])
            assert qa==qb and n_a==n_b==1 and ans_a==a['target'] and ans_b==b['target']
            mapping={a['target']:b['target'],a['alt_target']:b['alt_target']}
            labels=set(c for _,c in ca)
            for code in labels:
                mapping.setdefault(code,code)
            assert [(p,mapping[c]) for p,c in ca]==cb
            other={a['target'],a['alt_target']}
            people=list(dict.fromkeys(p for p,_ in ca))
            c2=next(code for person,code in ca if person==people[1] and code not in other)
            c3=next(code for person,code in ca if person==people[2] and code not in other)
            distractor_roles[(fam,a['split'],'c2')][c2]+=1
            distractor_roles[(fam,a['split'],'c3')][c3]+=1
        elif fam=='boolean_circuit':
            ra,ia,z_a,o_a,out_a=circuit(a['sender_prompt'])
            rb,ib,z_b,o_b,out_b=circuit(b['sender_prompt'])
            assert ra==rb and z_a==z_b and o_a==o_b
            changed=[v for v in 'PQRS' if ia[v]!=ib[v]]
            assert len(changed)==1 and out_a!=out_b
            assert (o_a if out_a else z_a)==a['target']
            assert (o_b if out_b else z_b)==b['target']
            circuits_pivots[changed[0]]+=1
            circuit_pivots_by_template[(a['template_id'],changed[0])]+=1
            circuit_a_outputs_by_template[(a['template_id'],str(out_a))]+=1
            circuit_outputs[str(out_a)]+=1; circuit_outputs[str(out_b)]+=1
        elif fam=='weighted_route_choice':
            la,ca,ta,wa=route(a['sender_prompt'])
            lb,cb,tb,wb=route(b['sender_prompt'])
            assert la==lb and ca[1:]==cb[1:] and ca[0]!=cb[0]
            assert wa==a['target'] and wb==b['target'] and wa!=wb
            margin_a,margin_b=abs(ta[0]-ta[1]),abs(tb[0]-tb[1])
            assert margin_a==margin_b and 2<=margin_a<=5
            route_margins.extend([margin_a,margin_b]); route_margins_by_split[(a['split'],margin_a)]+=2
        else: raise AssertionError(fam)
    result['pair_structure']={
      'pairs_checked':len(by_pair),'swapped_targets':len(by_pair),
      'set_intersection_one_membership_flip':sum(p['family']=='set_intersection' for p in pool['pairs']),
      'assignment_unique_solution_and_query_indirect':sum(p['family']=='injective_assignment' for p in pool['pairs']),
      'boolean_exactly_one_input_flip':sum(p['family']=='boolean_circuit' for p in pool['pairs']),
      'route_one_edge_flip_and_winner_reversal':sum(p['family']=='weighted_route_choice' for p in pool['pairs']),
    }
    result['distractor_role_counts']={f'{f}|{s}|{role}':dict(sorted(counts.items())) for (f,s,role),counts in sorted(distractor_roles.items())}
    result['boolean_pivotal_input_counts']=dict(sorted(circuits_pivots.items()))
    result['boolean_pivots_by_template']={f'{t}|{p}':n for (t,p),n in sorted(circuit_pivots_by_template.items())}
    result['boolean_pair_a_output_by_template']={f'{t}|{o}':n for (t,o),n in sorted(circuit_a_outputs_by_template.items())}
    result['boolean_pair_item_output_counts']=dict(sorted(circuit_outputs.items()))
    result['route_absolute_margin_counts']=dict(sorted(Counter(route_margins).items()))
    result['route_margins_by_split']={f'{s}|{m}':n for (s,m),n in sorted(route_margins_by_split.items())}

    split_dir=hub/'bench/splits'
    source_files=sorted(split_dir.glob('*.json'))
    src_strings=[]
    src_meta=[]
    for f in source_files:
        try: data=json.loads(f.read_text())
        except Exception: continue
        leaves=[]; get_text_leaves(data,leaves)
        src_meta.append({'file':str(f.relative_to(hub)),'sha256':sha(f),'string_leaves':len(leaves)})
        src_strings.extend((str(f.relative_to(hub)),s) for s in leaves)
    source_exact=defaultdict(list)
    for filename,text in src_strings:
        n=norm(text)
        if n: source_exact[n].append(filename)
    exact=[]; overlap=Counter(); examples=defaultdict(list)
    source_grams=defaultdict(set)
    for filename,text in src_strings:
        toks=words(text)
        for i in range(max(0,len(toks)-5)):
            g=' '.join(toks[i:i+6]); source_grams[g].add(filename)
    for task in tasks:
        n=norm(task['sender_prompt'])
        for fname in source_exact.get(n,[]): exact.append({'task_id':task['id'],'source_file':fname})
        toks=words(task['sender_prompt'])
        grams={' '.join(toks[i:i+6]) for i in range(max(0,len(toks)-5))}
        for gram in grams & source_grams.keys():
            overlap[gram]+=1
            if len(examples[gram])<3: examples[gram].append(task['id'])
    result['source_split_scan']={
      'files_scanned':len(src_meta),'source_string_leaves':len(src_strings),
      'source_files':src_meta,'exact_sender_prompt_matches':exact,
      'unique_shared_6grams':len(overlap),'task_6gram_overlap_occurrences':sum(overlap.values()),
      'shared_6gram_examples':[{'ngram':g,'pool_task_examples':examples[g],'source_files':sorted(source_grams[g])[:5]} for g,_ in overlap.most_common(20)],
      'method':'NFKC+casefold+collapsed whitespace; word tokens [a-z0-9]+; compare exact sender_prompt strings and six-token n-grams against every string leaf of each bench/splits/*.json.'
    }
    result['interpretation']={
      'confirmatory_eligible':False,
      'model_forward_pass_run':False,
      'power_analysis_run':False,
      'external_pretraining_contamination_assessed':False,
      'note':'This report is a structural/data-integrity audit. The prototype is small and exposed; it cannot estimate the DRAFT-K4-BUDGET primary effect or support generalization.'
    }
    assert not exact
    out=args.output or (hub/'bench/dev/draft_k4_budget_v0.3_deep_audit.json')
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({k:result[k] for k in ('pool_sha256','generator_sha256','n_pairs','n_prompts','normalized_unique_prompts','family_pair_counts','split_pair_counts','target_counts','role_a_target_counts','distractor_role_counts','pair_structure','boolean_pivotal_input_counts','boolean_pivots_by_template','boolean_pair_a_output_by_template','boolean_pair_item_output_counts','route_absolute_margin_counts','route_margins_by_split','source_split_scan')},indent=2,ensure_ascii=False))
    print('report',out)

if __name__=='__main__': main()

from pathlib import Path
import argparse
import json, hashlib
import numpy as np
import pandas as pd

parser = argparse.ArgumentParser(description='Recompute historical E5 statistics from an unpacked published record bundle.')
parser.add_argument('--bundle', type=Path, required=True)
P = parser.parse_args().bundle.resolve()
tables={str(f.relative_to(P)):pd.read_csv(f) for f in P.rglob('*.csv')}
objects={str(f.relative_to(P)):json.loads(f.read_text()) for f in P.rglob('*.json')}
lines={str(f.relative_to(P)):[json.loads(s) for s in f.read_text().splitlines() if s] for f in P.rglob('*.jsonl')}
r=tables['data/runs.csv']; t=tables['data/search_trajectories.csv']; m=tables['data/replay_measurements.csv']
o=tables['results/E5_oracle_times.csv'].set_index('matrix_id')['oracle_solve_time_sec']
A='G_knowledge'; B=A+'_compatible_probe'
assert len(r)==84 and r.task_id.nunique()==84 and len(t)==504 and len(m)==420
assert r.groupby(['matrix_id','condition']).size().eq(3).all()
assert t.groupby('task_id').size().eq(6).all() and m.groupby('task_id').size().eq(5).all()
assert m.accepted.all() and m.satisfied.all() and (m.true_relative_residual<=1e-8).all()
assert np.allclose(m.groupby('task_id').solve_time_sec.median().reindex(r.task_id),r.median_solve_time_sec)
assert np.allclose(m.groupby('task_id').deployment_time_sec.median().reindex(r.task_id),r.median_deployment_time_sec)
# The archived deployment field includes verification. Derive the paper's
# ordinary deployment from each replay before taking its five-replay median.
# Keep the archived fields unchanged and report the two definitions separately.
paper_deployment=m.preprocess_time_sec+m.setup_time_sec+m.solve_time_sec
verified_deployment=paper_deployment+m.verify_time_sec
assert np.allclose(m.deployment_time_sec,verified_deployment,rtol=1e-10,atol=1e-12)
r['median_paper_deployment_time_sec']=r.task_id.map(paper_deployment.groupby(m.task_id).median())
r['median_verified_deployment_time_sec']=r.median_deployment_time_sec
assert r.median_paper_deployment_time_sec.notna().all()
print('DEPLOYMENT_DEFINITIONS',{'paper':'preprocess + setup + solve','verified':'preprocess + setup + solve + verify (archived deployment field)'})
print('PARSED', {k:len(v) for k,v in tables.items()},'JSON',len(objects),'JSONL', {k:len(v) for k,v in lines.items()})
print('COUNT',r.groupby('condition')[['provider_call_count','trusted_execution_count','accepted_execution_count','provider_failure_count','provider_input_tokens','provider_output_tokens','provider_modeled_cost_usd']].sum().to_string())
fees=r.groupby('condition').provider_modeled_cost_usd.sum()
fee_increase=100*(fees[B]/fees[A]-1)
print('API_COST_CHANGE',{'without_experience_usd':float(fees[A]),'with_experience_usd':float(fees[B]),'increase_percent':float(fee_increase),'increase_percent_1dp':format(fee_increase,'.1f')})
print('FAILURES',t[~t.accepted].groupby(['condition','family','failure_label']).size().to_string())
t['hit']=t.accepted & (t.solve_time_sec<=t.matrix_id.map(o)*1.05)
for step in [1,2,3,4,5,6]:
    hits=t[t.proposal_index<step].groupby(['condition','task_id']).hit.any().groupby('condition').sum()
    print('HIT',step,hits.to_dict())
r['final_hit']=r.median_solve_time_sec<=r.matrix_id.map(o)*1.05
print('FINAL',r.groupby(['condition','family']).final_hit.agg(['sum','count']).to_string())
f=tables['results/E5_final_target_status.csv'].set_index('task_id')
assert (r.set_index('task_id').final_hit == f.final_retimed_target_reached.reindex(r.task_id)).all()
effects={}
for metric in ['median_solve_time_sec','median_setup_time_sec','median_preprocess_time_sec','median_paper_deployment_time_sec','median_verified_deployment_time_sec','search_numerical_time_sec','search_wall_time_sec','configuration_wall_time_sec','provider_latency_sec','provider_input_tokens']:
    wide=r.pivot(index=['matrix_id','repetition'],columns='condition',values=metric)
    ratio=(wide[B]/wide[A]).groupby('matrix_id').median()
    effects[metric]=ratio
    print('EFFECT',metric,'GM',np.exp(np.log(ratio).mean()),'counts',int((ratio<.95).sum()),int(ratio.between(.95,1.05).sum()),int((ratio>1.05).sum()),'group_medians',r.groupby(['condition','matrix_id'])[metric].median().groupby('condition').median().to_dict())
print('POINTS',pd.DataFrame(effects).to_string())
print('CHOICES',r.groupby(['condition','family','selected_solver','selected_preconditioner','selected_ilu_fill_level'],dropna=False).size().to_string())
print('VARIABILITY',tables['data/replay_variability.csv'].groupby('condition').accepted_solve_range_over_median.agg(['median','max']).to_string())
print('VERIFIED_DEPLOY_FORMULA_MAXERR',abs(m.deployment_time_sec-verified_deployment).max())
for p in P.glob('rhs/*.npy'):
    b=np.load(p); expected=np.random.default_rng(7).normal(size=b.size);expected*=np.sqrt(b.size)/np.linalg.norm(expected)
    print('RHS',p.name,b.shape,np.linalg.norm(b),np.max(abs(b-expected)))
corpus=objects['rag/E5_probe_corpus.json']; catalog=tables['rag/donor_card_catalog.csv'].set_index('card_id')
print('CORPUS',len(corpus['cards']),sum(len(c['executions']) for c in corpus['cards']),sum(e['accepted'] for c in corpus['cards'] for e in c['executions']))
assert set(catalog.workload_id).isdisjoint(r.matrix_id)
contexts={x['task_id']:x for x in lines['rag/initial_public_contexts.jsonl']}
audits=lines['rag/retrieval_audits.jsonl']; audit_idx={a['task_id']:a for a in audits}
diffcounts={}; selections=[]
for (matrix,rep),g in r.groupby(['matrix_id','repetition']):
    ca=contexts[g[g.condition==A].iloc[0].task_id]['initial_public_card']; cb=contexts[g[g.condition==B].iloc[0].task_id]['initial_public_card']
    for k in set(ca)|set(cb):
        if ca.get(k)!=cb.get(k):diffcounts[k]=diffcounts.get(k,0)+1
    ka=[c for c in ca['retrieval_context']['cards'] if c.get('kind')=='knowledge'];kb=[c for c in cb['retrieval_context']['cards'] if c.get('kind')=='knowledge'];assert ka==kb
for a in audits:
    e=a['audit']['experience']
    if a['condition']==B:
        assert e['card_count']==3 and e['shown_execution_rows']==18
        ids=e['selection']['selected_card_ids'];assert set(ids)<=set(catalog.index)
        selections.append({'matrix':a['matrix_id'],'rep':a['repetition'],'class':e['selection']['query_structure_class'],'donors':[catalog.loc[i,'workload_id'] for i in ids]})
print('PAIRED_CONTEXT_DIFFERENCES',diffcounts)
print('RETRIEVAL_SELECTIONS',json.dumps([x for x in selections if x['rep']==0],indent=2))
for matrix in effects['median_solve_time_sec'][effects['median_solve_time_sec']>1.05].index:
    print('COUNTEREXAMPLE',matrix)
    print(r[r.matrix_id==matrix][['condition','repetition','selected_solver','selected_preconditioner','selected_ilu_fill_level','median_solve_time_sec','median_setup_time_sec','median_deployment_time_sec','search_selected_solve_time_sec']].to_string(index=False))
    print(t[t.matrix_id==matrix][['condition','repetition','proposal_index','solver','preconditioner','ilu_fill_level','accepted','solve_time_sec','selected_final']].to_string(index=False))

import json,sys,glob
for d in sorted(glob.glob(sys.argv[1]+'/*/')):
    out=[]
    for l in open(d+'provider_audit.jsonl'):
        e=json.loads(l)
        if e['event']!='response': continue
        try:
            c=json.loads(e['normalized_content'])
        except Exception:
            out.append('MALFORMED'); continue
        if c.get('kind')!='action': out.append('STOP'); continue
        conf=c['action']['configuration']; s=conf['solver']; p=conf['preconditioner']
        lab=f"{s['method']}({s.get('krylov_dim','')})/{p['family']}/it{s['max_iter']}"
        if p['family']=='amg': lab+=f"/{p['amg']['relax_down']},θ{p['amg']['strong_threshold']},sw{p['amg']['num_sweeps']}"
        if p['family']=='ilu': lab+=f"/{p['ilu']['type']},k{p['ilu']['fill_level']}"
        out.append(lab)
    print(d.split('/')[-2], ' | '.join(out))

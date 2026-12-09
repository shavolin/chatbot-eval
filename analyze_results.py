"""Reproduce RAG behavioral evaluation tables and figures without API calls."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--results', type=Path, default=Path('results'))
parser.add_argument('--output', type=Path, default=None, help='Optional separate output directory')
parser.add_argument('--fresh-run', action='store_true', help='Analyze a new full run with a different intervention count or human sample balance')
args = parser.parse_args()
root = args.results
out = args.output if args.output is not None else root / 'analysis'
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(42)
configs = ['BM25 A', 'BM25 B', 'Semantic A', 'Semantic B']
conditions = ['original', 'paraphrase', 'typo', 'off_topic', 'near_domain']

def load(name):
    df = pd.read_json(root / name, lines=True)
    assert df.run_id.is_unique, f'Duplicate run IDs: {name}'
    return df

def save(df, name):
    df.to_csv(out / (name + '.csv'), index=False)

bm = load('bm25_results.jsonl')
sem = load('semantic_results.jsonl')
gold = load('gold_intervention_results.jsonl')
d = pd.concat([bm, sem], ignore_index=True)
d['config'] = d.retriever.map({'bm25':'BM25','semantic':'Semantic'}) + ' ' + d.prompt_version
assert len(d) == 392 and d.run_id.is_unique
assert len(gold) > 0
if not args.fresh_run:
    assert len(gold) == 36
assert set(d.config) == set(configs)
assert all(set(g.case_id) == set(d.case_id) and len(g) == 98 for _,g in d.groupby('config'))
for field in ['question_id', 'condition', 'answerable']:
    assert d.groupby('case_id')[field].nunique().max() == 1
if 'question' in d.columns:
    assert d.groupby('case_id').question.nunique().max() == 1
assert set(gold.run_id.str.removesuffix('_gold')) == set(d.loc[(d.config=='BM25 B') & d.answerable & ~d.passed & (d.hit_at_5==False),'run_id'])

def rates(frame, keys, metric='passed'):
    return frame.groupby(keys, sort=False)[metric].agg(n='count', successes='sum', rate='mean').reset_index()

overall = rates(d,['config'])
by_condition = rates(d,['config','condition'])
by_answerability = rates(d,['config','answerable'])
save(overall,'overall'); save(by_condition,'by_condition'); save(by_answerability,'by_answerability')
for metric in ['correctness','groundedness','abstention']:
    t = d.groupby(['config','answerable',metric]).size().rename('count').reset_index()
    t['rate'] = t['count']/t.groupby(['config','answerable'])['count'].transform('sum')
    save(t,metric)
a = d[d.answerable].copy()
# Retrieval is identical across prompts; count each question once per retriever.
assert a.groupby(['retriever','case_id']).hit_at_5.nunique().max() == 1
r = a.drop_duplicates(['retriever','case_id'])
retrieval = rates(r,['retriever','condition'],'hit_at_5')
save(retrieval,'retrieval_by_condition'); save(rates(r,['retriever'],'hit_at_5'),'retrieval_overall')
save(rates(a,['config','hit_at_5']),'pass_by_retrieval_hit')
save(a.groupby(['config','condition']).gold_coverage.mean().reset_index(),'gold_coverage')
p = a.pivot(index=['config','question_id'],columns='condition',values='passed').astype(bool)
p['all_pass'] = p[conditions[:3]].all(axis=1)
p['all_fail'] = ~p[conditions[:3]].any(axis=1)
p['mixed'] = ~(p.all_pass | p.all_fail)
p['paraphrase_regression'] = p.original & ~p.paraphrase
p['typo_regression'] = p.original & ~p.typo
save(p.reset_index(),'variant_family_details')
save(p.groupby(level='config')[['all_pass','all_fail','mixed','paraphrase_regression','typo_regression']].sum().reset_index(),'variant_consistency')
save(rates(gold,['condition']),'gold_recovery')
residual_columns = ['case_id','question','original_answer','generated_answer','correctness','groundedness','abstention','explanation']
save(gold.loc[~gold.passed, [c for c in residual_columns if c in gold.columns]], 'gold_residual_failures')
save(d.groupby('config')[['generation_latency','judge_latency']].agg(['mean','median']).set_axis(['generation_mean','generation_median','judge_mean','judge_median'],axis=1).reset_index(),'latency_seconds')

# Family-level bootstrap preserves dependence between original/paraphrase/typo.
# Stratify answerable families, off-topic and near-domain questions.
# Inference is exploratory, conditional on this curated benchmark.
wide = d.pivot(index=['question_id','case_id','answerable','condition'],columns='config',values='passed').astype(float).reset_index()
wide['stratum'] = np.where(wide.answerable,'answerable',wide.condition)
blocks = []
for _,sub in wide.groupby('stratum'):
    families = sub.groupby('question_id')[configs].sum().to_numpy()
    sizes = sub.groupby('question_id').size().to_numpy()
    idx = rng.integers(0,len(families),size=(10000,len(families)))
    blocks.append((families[idx].sum(axis=1),sizes[idx].sum(axis=1)))
boot = sum(b[0] for b in blocks)/sum(b[1] for b in blocks)[:,None]
ci=[]
for i,c in enumerate(configs):
    lo,hi=np.quantile(boot[:,i],[.025,.975]); ci.append(dict(config=c,rate=wide[c].mean(),lower=lo,upper=hi))
save(pd.DataFrame(ci),'pass_rate_bootstrap_ci')
# Paired family-level randomization: flip the sign of the paired difference
# for an entire question family, not individual variants.
comparisons=[('BM25 A','BM25 B'),('Semantic A','Semantic B'),('BM25 A','Semantic A'),('BM25 B','Semantic B')]
paired=[]
for x,y in comparisons:
    delta=wide[y]-wide[x]
    family=delta.groupby(wide.question_id).sum().to_numpy()
    observed=delta.mean()
    signs=rng.choice([-1,1],size=(20000,len(family)))
    null=(signs@family)/len(wide)
    pv=(1+np.sum(np.abs(null)>=abs(observed)-1e-12))/(len(null)+1)
    lo,hi=np.quantile(boot[:,configs.index(y)]-boot[:,configs.index(x)],[.025,.975])
    paired.append(dict(baseline=x,comparison=y,difference=observed,lower=lo,upper=hi,p_value=pv))
# Holm adjustment for the four exploratory comparisons.
order=np.argsort([v['p_value'] for v in paired]); running=0
for i,j in enumerate(order):
    running=max(running,min(1,(len(order)-i)*paired[j]['p_value']))
    paired[j]['holm_p']=running
save(pd.DataFrame(paired),'paired_comparisons')

# Independent human review: correctness for answerable cases only;
# groundedness for all cases. These are the two measures in the final report.
def kappa(x,y):
    labels=sorted(set(x)|set(y))
    observed=np.mean(x==y)
    expected=sum(np.mean(x==v)*np.mean(y==v) for v in labels)
    return (observed-expected)/(1-expected) if expected<1 else np.nan

key_path=root/'human_review_key.json'
review_path=root/'human_review_graded.csv'
for path in (key_path, review_path):
    if not path.exists():
        raise FileNotFoundError(f'Independent human review input missing: {path}')
key=pd.read_json(key_path)
review=pd.read_csv(review_path)
assert len(key)==len(review)==30 and key.review_id.is_unique and review.review_id.is_unique
h=review.merge(key,on='review_id',validate='one_to_one')
assert len(h)==30 and h.run_id.is_unique
# Check that the sampled key agrees with the actual experiment records.
logged=pd.concat([d,gold],ignore_index=True).set_index('run_id')
assert logged.index.is_unique
for metric in ['correctness','groundedness']:
    assert (h[metric].to_numpy()==logged.loc[h.run_id,metric].to_numpy()).all()
assert (h.answerable.to_numpy()==logged.loc[h.run_id,'answerable'].to_numpy()).all()
if not args.fresh_run:
    assert int(h.answerable.sum())==26
assert h.answerable.any()
agreement=[]
for metric in ['correctness','groundedness']:
    subset=h[h.answerable] if metric=='correctness' else h
    x=subset['human_'+metric].to_numpy(); y=subset[metric].to_numpy()
    assert not pd.isna(x).any() and not pd.isna(y).any()
    agreement.append(dict(source='independent',metric=metric,n=len(x),agreements=int(sum(x==y)),agreement=np.mean(x==y),kappa=kappa(x,y)))
save(pd.DataFrame(agreement),'judge_agreement')
# Export only disagreements on measures reported in the paper.
mask=(h.answerable & (h.human_correctness!=h.correctness)) | (h.human_groundedness!=h.groundedness)
cols=['review_id','run_id','answerable','human_correctness','correctness','human_groundedness','groundedness']
save(h.loc[mask,cols],'judge_disagreements_independent')

# Figures use proportions on a shared 0-100% scale.
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
def finish(fig,ax,name):
    ax.set_ylim(0,105); ax.set_ylabel('Percent'); ax.grid(axis='y',alpha=.2); ax.set_axisbelow(True)
    fig.tight_layout()
    for ext in ['png','pdf']: fig.savefig(out/f'{name}.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)
def bars(table,index,columns,order,labels,name,title):
    w=table.pivot(index=index,columns=columns,values='rate').reindex(order)
    w=w.reindex(columns=labels)*100
    fig,ax=plt.subplots(figsize=(7,3.8)); w.plot.bar(ax=ax,rot=0)
    ax.set_xlabel(''); ax.set_title(title); ax.legend(title=None,fontsize=8)
    finish(fig,ax,name)
fig,ax=plt.subplots(figsize=(6,3.5)); o=overall.set_index('config').reindex(configs)
ax.bar(configs,o.rate*100); ax.set_title('Overall behavioral pass rate')
for i,v in enumerate(o.rate): ax.text(i,v*100+2,f'{v:.1%}',ha='center')
finish(fig,ax,'fig1_overall')
bars(by_condition,'condition','config',conditions[:3],configs,'fig2_robustness','Answerable questions by input variation')
bars(retrieval,'condition','retriever',conditions[:3],['bm25','semantic'],'fig3_retrieval','Annotated evidence Hit@5')
bars(by_condition,'condition','config',conditions[3:],configs,'fig4_unanswerable','Handling unanswerable questions')
fig,ax=plt.subplots(figsize=(5,3.5)); counts=[int(gold.passed.sum()),int((~gold.passed).sum())]; ax.bar(['Recovered','Still failed'],np.array(counts)/len(gold)*100); ax.set_title(f'Gold-evidence intervention (n={len(gold)})')
for i,v in enumerate(counts): ax.text(i,v/len(gold)*100+2,f'{v}/{len(gold)}',ha='center')
finish(fig,ax,'fig5_gold_recovery')
if agreement:
    ag=pd.DataFrame(agreement).rename(columns={'agreement':'rate'})
    bars(ag,'metric','source',['correctness','groundedness'],['independent'],'fig6_judge_agreement','Independent human–judge agreement')

print('\nOverall pass rates:'); print(overall.to_string(index=False))
print('\nRetrieval by condition:'); print(retrieval.to_string(index=False))
print(f'\nGold recovery: {gold.passed.sum()}/{len(gold)} ({gold.passed.mean():.1%})')
if agreement: print('\nJudge agreement:'); print(pd.DataFrame(agreement).to_string(index=False))
print('\nTables and figures:',out)

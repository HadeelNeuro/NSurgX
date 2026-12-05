"""NSurgX 1.1 research helpers. No patient data or network calls."""
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm


def numeric(s):
    return pd.to_numeric(s, errors='coerce').replace([np.inf,-np.inf],np.nan)


def token(v):
    if pd.isna(v): return ''
    if isinstance(v,(float,np.floating)) and np.isfinite(v) and v.is_integer(): return str(int(v))
    return str(v).strip()


def dictionary(raw, cols):
    if not {'code','label','type'}.issubset(raw.columns):
        raise ValueError('Dictionary needs code, label, type columns.')
    result={}
    for _,r in raw.fillna('').iterrows():
        c=str(r['code']).strip(); label=str(r['label']).strip(); kind=str(r['type']).strip().lower()
        if not c: continue
        if c not in cols: raise ValueError(f'Unknown dictionary code: {c}')
        if c in result: raise ValueError(f'Duplicate dictionary code: {c}')
        if kind not in ('','continuous','categorical','identifier','exclude'): raise ValueError(f'Invalid type for {c}')
        missing=[x.strip() for x in str(r.get('missing_codes','')).split('|') if x.strip()]
        years=[x.strip() for x in str(r.get('applicable_years','')).split('|') if x.strip()]
        if years and any(not y.isdigit() or len(y)!=4 for y in years): raise ValueError(f'{c}: use years such as 2013|2014')
        result[c]={'label':label or c,'type':kind,'missing':missing,'years':years}
    return result


def prepare(df, mapping, year=None):
    d=df.copy(); rows=[]
    for c in d.columns:
        m=mapping.get(c,{}); s=d[c]; original=s.isna(); coded=pd.Series(False,index=d.index); outside=pd.Series(False,index=d.index); unknown=pd.Series(False,index=d.index)
        if m.get('missing'): coded=s.map(token).isin(m['missing']) & ~original
        if m.get('years'):
            if not year: raise ValueError('Select a year column before applying applicability rules.')
            yt=df[year].map(token); unknown=yt.eq(''); outside=~yt.isin(m['years']) & ~unknown
        conflict=int((outside & ~original & ~coded).sum())
        d[c]=s.mask(coded | outside | unknown)
        eligible=~(outside|unknown); remaining=d[c].isna() & eligible
        rows.append({'Code':c,'Label':m.get('label',c),'Type':m.get('type','') or 'Unconfirmed','Rows':len(d),'Original blank':int(original.sum()),'Coded missing (eligible)':int((coded&eligible).sum()),'Outside declared years':int(outside.sum()),'Unknown applicability':int(unknown.sum()),'Observed outside declared years':conflict,'Eligible rows':int(eligible.sum()),'Missing among eligible':int(remaining.sum()),'Missing % eligible':100*remaining.sum()/eligible.sum() if eligible.sum() else np.nan,'Available for analysis':int(d[c].notna().sum())})
    return d,pd.DataFrame(rows)


def checkbox_decode(raw_series, prepared_series, eligible):
    """Only interpret original blanks as No under an explicitly verified rule."""
    original=raw_series.map(token)
    current=prepared_series.map(token).str.casefold()
    blank=original.eq('')
    out=pd.Series(pd.NA,index=raw_series.index,dtype='string')
    out.loc[eligible & current.eq('on')]='Yes'
    out.loc[eligible & blank]='No'
    return out.astype(object).where(out.notna(),np.nan)


def previous_surgery_groups(a,b):
    out=pd.Series(pd.NA,index=a.index,dtype='string')
    for x,y,name in [('No','No','No previous surgery'),('Yes','No','Same area only'),('No','Yes','Different area only'),('Yes','Yes','Both areas')]:
        out.loc[(a.eq(x)&b.eq(y)).fillna(False)]=name
    return out.astype(object).where(out.notna(),np.nan)


def cohort_filter(df,col,op,values):
    s=df[col]
    if op=='Include selected': mask=s.isin(values)
    elif op=='Exclude selected': mask=s.notna() & ~s.isin(values)
    elif op=='Numeric range': mask=numeric(s).between(*values)
    elif op=='Nonmissing': mask=s.notna()
    elif op=='Missing': mask=s.isna()
    else: raise ValueError('Unknown filter')
    return df.loc[mask].copy()


def table1(df, group, selected, continuous, categorical, label):
    if group:
        d=df.loc[df[group].isin(selected)].copy()
        groups=[(f'Group {i+1}: {v}',d.loc[d[group]==v]) for i,v in enumerate(selected)]
    else: d=df; groups=[]
    if d.empty: raise ValueError('No eligible rows for Table 1.')
    allsets=[('Overall',d)]+groups
    headers={name:f'{name} (N={len(part)})' for name,part in allsets}
    rows=[]
    def row(c,level,vals,test='',p=np.nan):
        rows.append({'Variable':label(c),'Level / summary':level,**{headers[k]:v for k,v in vals.items()},'Test':test,'p':p})
    for c in continuous:
        samples={k:numeric(part[c]).dropna() for k,part in allsets}
        vals={k:f'{x.median():.2f} [{x.quantile(.25):.2f}, {x.quantile(.75):.2f}]' if len(x) else 'NA' for k,x in samples.items()}
        p=np.nan; test=''
        gs=[samples[k] for k,_ in groups]
        if len(gs)>=2 and all(len(x) for x in gs):
            try:
                if len(gs)==2: p=stats.mannwhitneyu(*gs,alternative='two-sided').pvalue; test='Mann–Whitney U'
                else: p=stats.kruskal(*gs).pvalue; test='Kruskal–Wallis'
            except ValueError: test='Not estimable'
        row(c,'Median [Q1, Q3]',vals,test,p)
        row(c,'Missing / invalid, n',{k:str(len(part)-len(samples[k])) for k,part in allsets})
    for c in categorical:
        lv=list(pd.unique(d[c].dropna()))
        if len(lv)>50: raise ValueError(f'{label(c)} has >50 levels; exclude identifiers or recode first.')
        test=''; p=np.nan
        if groups and len(lv)>=2:
            tab=np.array([[int((part[c]==v).sum()) for v in lv] for _,part in groups])
            if (tab.sum(axis=1)>0).all():
                _,p,_,expected=stats.chi2_contingency(tab,correction=False)
                if (expected<5).any():
                    if tab.shape==(2,2): p=stats.fisher_exact(tab)[1]; test='Fisher exact'
                    else: p=np.nan; test='Sparse table; not tested'
                else: test='Pearson chi-square'
            else: test='Not estimable'
        for i,v in enumerate(lv):
            vals={}
            for k,part in allsets:
                n=int(part[c].notna().sum()); count=int((part[c]==v).sum()); vals[k]=f'{count} ({100*count/n:.1f}%)' if n else 'NA'
            row(c,str(v),vals,test if i==0 else '',p if i==0 else np.nan)
        row(c,'Missing / excluded, n',{k:str(part[c].isna().sum()) for k,part in allsets})
    return pd.DataFrame(rows)


def regression(df,outcome,event,negative,continuous,categorical,refs,label):
    if event==negative: raise ValueError('Select different outcome levels.')
    pred=continuous+categorical
    if len(pred)>30: raise ValueError('Select at most 30 predictors in this public research preview.')
    if not pred or len(set(pred))!=len(pred) or outcome in pred: raise ValueError('Choose distinct predictors and outcome.')
    d=df.loc[df[outcome].isin([event,negative]),[outcome]+pred].copy()
    for c in continuous: d[c]=numeric(d[c])
    d=d.dropna(); y=(d[outcome]==event).astype(int)
    x=pd.DataFrame(index=d.index); terms={}
    for c in continuous:
        name=f'x{len(terms)}'; x[name]=d[c].astype(float); terms[name]=label(c)+' (per unit)'
    for c in categorical:
        lv=list(pd.unique(d[c])); ref=refs[c]
        if ref not in lv or len(lv)<2: raise ValueError(f'{label(c)}: reference or other levels absent in complete cases.')
        if len(lv)>30: raise ValueError(f'{label(c)}: too many levels; recode first.')
        for v in lv:
            if v==ref: continue
            name=f'x{len(terms)}'; x[name]=(d[c]==v).astype(float); terms[name]=f'{label(c)}: {v} vs {ref}'
    x=sm.add_constant(x,has_constant='add')
    if y.nunique()!=2 or len(d)<=x.shape[1] or np.linalg.matrix_rank(x.to_numpy())<x.shape[1]: raise ValueError('Insufficient complete cases, outcome variation or independent predictors.')
    import warnings
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always'); fit=sm.Logit(y,x).fit(disp=False,maxiter=100)
    if not fit.mle_retvals.get('converged',False) or any('separation' in str(w.message).lower() for w in caught): raise ValueError('Model failed to converge or separation detected.')
    ci=fit.conf_int(); names=list(terms)
    with np.errstate(over='ignore',under='ignore'):
        t=pd.DataFrame({'Term':[terms[n] for n in names],'Adjusted OR':np.exp(fit.params.loc[names].to_numpy()),'95% CI lower':np.exp(ci.loc[names].iloc[:,0].to_numpy()),'95% CI upper':np.exp(ci.loc[names].iloc[:,1].to_numpy()),'p':fit.pvalues.loc[names].to_numpy()})
    if not np.isfinite(t.iloc[:,1:].to_numpy()).all() or (t.iloc[:,1:4]<=0).any().any(): raise ValueError('Unstable estimates.')
    meta={'Cohort N':len(df),'Outcome eligible':int(df[outcome].isin([event,negative]).sum()),'Complete cases':len(d),'Excluded':len(df)-len(d),'Events':int(y.sum()),'Non-events':int((1-y).sum()),'Model degrees of freedom':len(names)}
    return t,meta,[str(w.message) for w in caught]


def calculate_bmi(weight, height, weight_unit, height_unit):
    w=numeric(weight)*{'kg':1.,'lb':0.45359237}[weight_unit]
    h=numeric(height)*{'m':1.,'cm':.01,'in':.0254}[height_unit]
    result=(w/h.pow(2)).where((w>0)&(h>0))
    return result.replace([np.inf,-np.inf],np.nan)


def table_effect_sizes(df, group, selected, continuous, categorical, label, table):
    """Signed standardized differences: first minus second, not a significance test."""
    t=table.copy(); t['SMD (first − second)']=np.nan
    if not group or len(selected)!=2: return t
    a,b=[df.loc[df[group]==v] for v in selected]
    def smd(x,y):
        if len(x)<2 or len(y)<2: return np.nan
        s=np.sqrt((x.var(ddof=1)+y.var(ddof=1))/2)
        return (x.mean()-y.mean())/s if s>0 else np.nan
    for c in continuous:
        mask=(t.Variable==label(c)) & (t['Level / summary']=='Median [Q1, Q3]')
        t.loc[mask,'SMD (first − second)']=smd(numeric(a[c]).dropna(),numeric(b[c]).dropna())
    for c in categorical:
        for v in pd.unique(pd.concat([a[c],b[c]]).dropna()):
            mask=(t.Variable==label(c)) & (t['Level / summary']==str(v))
            x=a[c].dropna().eq(v).astype(float); y=b[c].dropna().eq(v).astype(float)
            if len(x) and len(y):
                p,q=x.mean(),y.mean(); s=np.sqrt((p*(1-p)+q*(1-q))/2)
                if s>0: t.loc[mask,'SMD (first − second)']=(p-q)/s
    return t


def imputed_regression(df,outcome,event,negative,continuous,categorical,refs,label,m=20,cycles=10,seed=2026):
    """Experimental chained predictive mean matching for continuous predictors only.
    Outcome and categorical predictors must be observed. Fit separately, pool log odds.
    User must establish missingness is nonstructural and MAR is plausible.
    """
    import warnings
    pred=continuous+categorical
    if len(pred)>30: raise ValueError('Select at most 30 predictors in this public research preview.')
    if not continuous or len(set(pred))!=len(pred) or outcome in pred or event==negative: raise ValueError('Select distinct predictors, including a continuous predictor.')
    if not 5<=m<=50 or not 2<=cycles<=30: raise ValueError('Invalid imputation settings.')
    d=df.loc[df[outcome].isin([event,negative]),[outcome]+pred].copy()
    for c in continuous: d[c]=numeric(d[c])
    d=d.dropna(subset=[outcome]+categorical)
    if len(d)<30: raise ValueError('Too few records with observed outcome and categorical covariates.')
    y=d[outcome].eq(event).astype(float).to_numpy()
    if len(np.unique(y))!=2: raise ValueError('Both outcome levels required.')
    a=d[continuous].to_numpy(dtype=float); missing=~np.isfinite(a)
    if not missing.any(): raise ValueError('No missing continuous predictors in eligible records; use complete-case analysis.')
    cat_cols=[]; terms=[label(c)+' (per unit)' for c in continuous]
    for c in categorical:
        levels=list(pd.unique(d[c])); ref=refs[c]
        if ref not in levels or not 2<=len(levels)<=30: raise ValueError(f'{label(c)}: invalid reference or number of levels.')
        for v in levels:
            if v!=ref:
                cat_cols.append(d[c].eq(v).astype(float).to_numpy()); terms.append(f'{label(c)}: {v} vs {ref}')
    fixed=np.column_stack([y]+cat_cols); cats=fixed[:,1:]
    centers=np.nanmean(a,axis=0); scales=np.nanstd(a,axis=0)
    if not np.isfinite(scales).all() or (scales<=0).any(): raise ValueError('Continuous predictors must have observed variation.')
    z=(a-centers)/scales; rng=np.random.default_rng(seed); betas=[]; variances=[]; warn=[]
    if (len(d)-missing.sum(axis=0)<max(20,len(terms)+5)).any(): raise ValueError('Too few observed donors for one or more predictors.')
    for i in range(m):
        work=z.copy()
        for j in range(work.shape[1]):
            miss=missing[:,j]; work[miss,j]=rng.choice(z[~miss,j],size=int(miss.sum()),replace=True)
        for _ in range(cycles):
            for j in range(work.shape[1]):
                miss=missing[:,j]
                if not miss.any(): continue
                x=np.column_stack([np.ones(len(d)),np.delete(work,j,axis=1),fixed]); xo=x[~miss]; yo=z[~miss,j]
                if np.linalg.matrix_rank(xo)<xo.shape[1] or len(yo)<=xo.shape[1]+2: raise ValueError('Imputation predictor matrix is singular or has too few donors.')
                bh=np.linalg.lstsq(xo,yo,rcond=None)[0]; residual=yo-xo@bh; dof=len(yo)-xo.shape[1]; rss=residual@residual
                if rss<=1e-12: raise ValueError('Imputation model has negligible residual variance.')
                draw=rng.multivariate_normal(bh,(rss/rng.chisquare(dof))*np.linalg.inv(xo.T@xo))
                # Type-1 predictive mean matching: observed fitted values vs drawn missing predictions.
                scores=xo@bh; targets=x[miss]@draw; order=np.argsort(scores); ss=scores[order]; loc=np.searchsorted(ss,targets)
                k=min(5,len(ss)); offsets=np.arange(-k,k+1); candidates=np.clip(loc[:,None]+offsets,0,len(ss)-1)
                # Unique candidates at boundaries by using a contiguous valid window.
                start=np.clip(loc-k,0,max(0,len(ss)-(2*k+1))); candidates=start[:,None]+np.arange(min(2*k+1,len(ss)))
                nearest=np.argsort(np.abs(ss[candidates]-targets[:,None]),axis=1)[:,:k]
                pick=candidates[np.arange(len(targets)),nearest[np.arange(len(targets)),rng.integers(0,k,len(targets))]]
                work[miss,j]=yo[order[pick]]
        x=np.column_stack([np.ones(len(d)),work*scales+centers,cats]);
        if len(d)<=x.shape[1] or np.linalg.matrix_rank(x)<x.shape[1]: raise ValueError('Imputed model matrix is singular.')
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always'); fit=sm.Logit(y,x).fit(disp=False,maxiter=100)
        if not fit.mle_retvals.get('converged',False) or any('separation' in str(w.message).lower() for w in caught): raise ValueError('An imputed model did not converge or has separation; no pooled result produced.')
        warn.extend(str(w.message) for w in caught)
        betas.append(np.asarray(fit.params)[1:]); variances.append(np.diag(np.asarray(fit.cov_params()))[1:])
    q=np.asarray(betas); u=np.asarray(variances); mean=q.mean(axis=0); within=u.mean(axis=0); between=q.var(axis=0,ddof=1); total=within+(1+1/m)*between
    if (u<=0).any() or not np.isfinite(u).all() or (total<=0).any() or not np.isfinite(total).all(): raise ValueError('Invalid pooled variance.')
    # Barnard–Rubin small-sample degrees of freedom.
    lam=(1+1/m)*between/total; dfcom=len(d)-len(terms)-1
    old=np.divide(m-1,lam**2,out=np.full_like(lam,np.inf),where=lam>0)
    obs=(dfcom+1)/(dfcom+3)*dfcom*(1-lam); dof=1/(1/old+1/obs)
    se=np.sqrt(total); crit=stats.t.ppf(.975,dof)
    with np.errstate(over='ignore',under='ignore'):
        t=pd.DataFrame({'Term':terms,'Adjusted OR':np.exp(mean),'95% CI lower':np.exp(mean-crit*se),'95% CI upper':np.exp(mean+crit*se),'p':2*stats.t.sf(abs(mean/se),dof),'Missing information fraction (lambda)':lam})
    if not np.isfinite(t.iloc[:,1:].to_numpy()).all() or (t.iloc[:,1:4]<=0).any().any(): raise ValueError('Unstable pooled estimates.')
    meta={'Cohort N':len(df),'Outcome eligible':int(df[outcome].isin([event,negative]).sum()),'Analysis N':len(d),'Excluded':len(df)-len(d),'Events':int(y.sum()),'Non-events':int((1-y).sum()),'Model degrees of freedom':len(terms),'Imputations':m,'Cycles':cycles,'Seed':seed,'Originally complete continuous rows':int((~missing.any(axis=1)).sum())}
    audit=pd.DataFrame({'Variable':[label(c) for c in continuous],'Imputed per dataset':missing.sum(axis=0),'Observed donors':(~missing).sum(axis=0)})
    return t,meta,list(dict.fromkeys(warn)),audit


def manuscript_p(value):
    """Format p without reporting a rounded zero or a missing value as evidence."""
    try: p=float(value)
    except (TypeError,ValueError): return 'not estimable'
    if not np.isfinite(p) or not 0<=p<=1: return 'not estimable'
    return '< 0.001' if p<.001 else f'= {p:.3f}'


def manuscript_number(value):
    try: x=float(value)
    except (ValueError,TypeError): return 'not available'
    if not np.isfinite(x): return 'not available'
    return f'{x:.3g}' if abs(x)<.01 and x!=0 else f'{x:.2f}'


def manuscript_draft(context, tables, flow, notes, synthetic=False, study=None):
    """Deterministic, offline reporting. No claim about design or inference beyond supplied outputs."""
    from importlib.metadata import version
    study=study or {}; mode=context['mode']; n=int(flow.iloc[-1]['Rows']); imported=int(flow.iloc[0]['Rows'])
    methods=[]; results=[]; limitations=[]; legends=[]
    if synthetic:
        methods.append('This demonstration used a simulated dataset; it did not include real patient observations.')
    else:
        for field, prefix in [('design','Study design (author-supplied)'),('source','Data source and setting (author-supplied)'),('period','Study period (author-supplied)')]:
            if study.get(field,'').strip(): methods.append(f"{prefix}: {study[field].strip()}.")
    if len(flow)>1:
        methods.append('Cohort eligibility was applied sequentially using the following recorded filters: '+'; '.join(str(v) for v in flow['Step'].iloc[1:])+'.')
    else: methods.append('No additional cohort filters were applied in this analysis run.')
    results.append(f'The imported dataset comprised {imported:,} rows; {n:,} remained after the configured cohort filters.')
    if len(flow)>1:
        results.extend(f"At filter step {i}, {int(r['Removed at step']):,} rows were removed and {int(r['Rows']):,} remained." for i,(_,r) in enumerate(flow.iloc[1:].iterrows(),1))
    if mode=='Table 1 / group comparison':
        t=tables['Table 1']; group=context.get('group'); levels=context.get('levels',[])
        methods.append('Continuous variables were summarized using medians and first and third quartiles. Categorical variables were summarized as counts and percentages using nonmissing denominators. Missing or invalid values were reported separately.')
        if group:
            methods.append(f"Groups were defined by {group}; included levels were {', '.join(map(str,levels))}. Records with missing or unselected group values were excluded from grouped summaries. Continuous distributions were compared using {'the two-sided Mann–Whitney U test' if len(levels)==2 else 'the Kruskal–Wallis test'}. Categorical comparisons used Pearson chi-square or Fisher exact tests for sparse 2 × 2 tables; other sparse tables were not tested. Reported p-values were unadjusted and exploratory.")
            if 'SMD' in t.columns or any('standardized' in str(c).lower() or 'smd' in str(c).lower() for c in t.columns): methods.append('Signed standardized mean differences were calculated for two-group comparisons (first group minus second).')
        else: methods.append('No between-group hypothesis tests were performed.')
        headers=[c for c in t.columns if str(c).startswith(('Overall (N=','Group '))]
        if headers: results.append('Table 1 summary denominators: '+ '; '.join(headers)+'.')
        for variable, part in t.groupby('Variable',sort=False):
            sentences=[]
            for _,r in part.iterrows():
                level=str(r['Level / summary'])
                if level.startswith('Missing') and all(str(r[h])=='0' for h in headers): continue
                if group:
                    values='; '.join(f"{levels[i]}: {r[h]}" for i,h in enumerate(headers[1:]))
                    sentences.append(f"{level} was {values} (overall {r[headers[0]]})")
                else: sentences.append(f"{level} was {r[headers[0]]}")
            tested=part.loc[part['p'].notna()] if 'p' in part else part.iloc[:0]
            ptext=f" The between-group comparison yielded p {manuscript_p(tested.iloc[0]['p'])} ({tested.iloc[0]['Test']})." if len(tested) else ''
            if sentences: results.append(f"For {variable}, "+'; '.join(sentences)+'.'+ptext)
        legends.append('Table 1. Characteristics of the analysis cohort'+(f' by {group}.' if group else '.')+' Continuous variables are median [Q1, Q3]; categorical variables are n (% of nonmissing records). Missing or excluded counts are shown separately. Tests, where available, are unadjusted.')
        limitations.extend(['The summaries use available observations for each variable; denominators may differ.','The group comparisons assume independent rows. Rank tests assess distributions and do not necessarily test equality of medians. No multiplicity correction was applied.' if group else 'The overall-only table is descriptive and cannot establish between-group differences.'])
    elif mode=='Logistic regression':
        t=tables['Logistic regression']; meta=tables['Model sample'].iloc[0]; mi=context['method'].startswith('Multiple'); analysis_n=int(meta['Analysis N'] if mi else meta['Complete cases']); events=int(meta['Events']); non=int(meta['Non-events']); eligible=int(meta['Outcome eligible']); df_model=int(meta['Model degrees of freedom'])
        methods.append(f"Multivariable binary logistic regression modeled {context['outcome']} (event: {context['event']}; non-event: {context['negative']}). Other outcome levels were excluded.")
        if context['continuous']: methods.append('Continuous predictors were entered linearly on the log-odds scale: '+', '.join(context['continuous'])+'. Odds ratios are per recorded unit.')
        if context['references']: methods.append('Categorical predictors and reference levels were '+ '; '.join(f'{k}: {v}' for k,v in context['references'].items())+'.')
        if mi:
            methods.append(f"Missing continuous predictors were addressed using experimental chained predictive mean matching with {int(meta['Imputations'])} imputations and {int(meta['Cycles'])} iterations per imputation (seed {int(meta['Seed'])}); up to five nearest observed donors and posterior normal regression draws were used. Observed outcome and categorical covariates were included in imputation; records lacking these were excluded. Logistic models were fitted separately and log-odds estimates pooled using Rubin's rules with Barnard–Rubin t inference. Adjusted odds ratios (aORs), 95% confidence intervals (CIs), and two-sided p-values are reported.")
            if 'Complete-case sensitivity' in tables: methods.append('A complete-case model was fitted as a sensitivity analysis.')
            limitations.append('Imputation is experimental and limited to continuous predictors. Missing-at-random and eligibility assumptions require verification; no automatic imputation convergence diagnostics are provided.')
        else:
            methods.append('Complete-case maximum-likelihood logistic regression excluded records with missing or invalid selected predictors. Adjusted odds ratios (aORs), Wald 95% confidence intervals (CIs), and two-sided p-values were calculated.')
        results.append(f'Of {n:,} cohort rows, {eligible:,} had one of the selected outcome levels. The model included {analysis_n:,} rows ({events:,} events, {non:,} non-events); {n-analysis_n:,} cohort rows were excluded. The model contained {df_model} predictor degrees of freedom.')
        def terms(frame):
            return [f"{r['Term']}: aOR {manuscript_number(r['Adjusted OR'])} (95% CI {manuscript_number(r['95% CI lower'])}–{manuscript_number(r['95% CI upper'])}; p {manuscript_p(r['p'])})." for _,r in frame.iterrows()]
        results.extend(terms(t))
        if mi and 'Imputation audit' in tables:
            results.append('Missing continuous values imputed per dataset: '+'; '.join(f"{r['Variable']}: {int(r['Imputed per dataset'])}" for _,r in tables['Imputation audit'].iterrows())+'.')
        if mi and 'Complete-case sensitivity' in tables:
            cm=tables['Complete-case sample'].iloc[0]; results.append(f"Complete-case sensitivity analysis included {int(cm['Complete cases']):,} rows and {int(cm['Events']):,} events.")
            results.extend(terms(tables['Complete-case sensitivity']))
        legends.append('Table 2. Multivariable logistic regression of '+context['outcome']+'. Values are adjusted odds ratios with 95% confidence intervals and two-sided p-values. Reference levels and model sample are specified in the methods and results.')
        if context.get('figure'): legends.append('Figure 1. Forest plot of adjusted odds ratios and 95% confidence intervals. The dashed vertical line represents an odds ratio of 1; the horizontal axis is logarithmic.')
        limitations.extend(['The model assumes independent rows and linear log odds for continuous predictors; clustering, nonlinearity, confounding and model fit require assessment. Associations are not proof of causation.','No external validation or penalized regression was performed.'])
        if min(events,non)<10*df_model: limitations.append(f'Only {min(events,non)} observations were in the smaller outcome class for {df_model} predictor degrees of freedom; model estimates may be unstable. This is a heuristic warning, not a formal adequacy test.')
        limitations.extend(str(w) for w in context.get('warnings',[]) if str(w).strip())
    elif mode=='Machine learning studio':
        meta=tables['Prediction sample'].iloc[0]; m=tables['Held-out metrics'].set_index('Metric')['Value']; cv=tables['Training CV']
        methods.append(f"A prespecified {context['model'].lower()} model was fitted to predict {context['outcome']} (event: {context['event']}; non-event: {context['negative']}). Predictors were {', '.join(context['predictors'])}. Records with other or missing outcome levels or missing/invalid predictors were excluded. A stratified random split reserved {context['test_fraction']:.0%} for held-out testing (seed {context['seed']}); {context['folds']}-fold stratified cross-validation was restricted to the training set. Continuous scaling and categorical one-hot encoding were fitted within each training fold. The final model was fitted on the training set; the probability threshold was prespecified at {context['threshold']:.2f}. No hyperparameter tuning was performed.")
        results.append(f"Of {int(meta['Cohort N']):,} cohort rows, {int(meta['Complete cases']):,} were included in modeling; {int(meta['Excluded N']):,} were excluded. The training set contained {int(meta['Training N']):,} observations ({int(meta['Training events']):,} events), and the held-out set contained {int(meta['Test N']):,} observations ({int(meta['Test events']):,} events).")
        results.append(f"Mean training cross-validation ROC AUC was {cv['ROC AUC'].mean():.3f} (SD {cv['ROC AUC'].std():.3f}). On held-out data, ROC AUC was {m['ROC AUC']:.3f}, average precision was {m['Average precision']:.3f}, and the Brier score was {m['Brier score']:.3f}. At the prespecified threshold, sensitivity was {m['Sensitivity']:.1%}, specificity was {m['Specificity']:.1%}, and accuracy was {m['Accuracy']:.1%}.")
        legends.append('Figure 1. Receiver operating characteristic curve evaluated on the held-out test set. The diagonal denotes chance discrimination.')
        limitations.extend(context['warnings']); limitations.append('Performance metrics are point estimates without confidence intervals; calibration and clinical utility require further evaluation.')
        methods.append(f"Prediction software: scikit-learn {version('scikit-learn')}.")
    else: raise ValueError('Choose a supported analysis to generate manuscript text.')
    # Keep original processing decisions, not a reconstructed or fabricated protocol.
    methods.append('Additional recorded processing decisions and analysis specifications are provided in the audit notes.')
    methods.append(f"Software: NSurgX v1.0 (research prototype), pandas {version('pandas')}, SciPy {version('scipy')}, statsmodels {version('statsmodels')}.")
    limitations.extend(['Collection-year coverage, conditional eligibility, missing codes and variable definitions require author verification.','Results require independent statistical verification before publication.'])
    if synthetic: limitations.append('All observations are simulated; these results must not be presented as clinical evidence.')
    return {'Methods':methods,'Results':results,'Statistical limitations':list(dict.fromkeys(limitations)),'Table and figure legends':legends,'Analysis audit notes':list(notes)}


def manuscript_word(title, sections, tables, checklist, figure=None, synthetic=False):
    import io
    from docx import Document
    from docx.shared import Inches,Pt
    doc=Document(); doc.styles['Normal'].font.size=Pt(10)
    doc.add_heading(title or 'NSurgX | Statistical report',0)
    doc.add_paragraph('SIMULATED DATA — DEMONSTRATION ONLY' if synthetic else 'DRAFT — Author review and independent statistical verification required.')
    for heading,paragraphs in sections.items():
        doc.add_heading(heading,level=1)
        for para in paragraphs: doc.add_paragraph(str(para))
    doc.add_heading('Reporting review (selected STROBE/SAMPL topics)',level=1)
    for item in checklist: doc.add_paragraph(item)
    for name in ('Cohort flow','Table 1','Logistic regression','Model sample','Imputation audit','Complete-case sensitivity','Complete-case sample'):
        if name not in tables: continue
        frame=tables[name]; doc.add_heading(name,level=1)
        if len(frame)>200 or len(frame.columns)>10:
            doc.add_paragraph('Large table omitted from Word; use the Excel export for complete results.'); continue
        tab=doc.add_table(rows=1,cols=len(frame.columns)); tab.style='Table Grid'
        for cell,col in zip(tab.rows[0].cells,frame.columns): cell.text=str(col)
        for vals in frame.itertuples(index=False,name=None):
            for cell,v in zip(tab.add_row().cells,vals): cell.text='—' if pd.isna(v) else f'{v:.6g}' if isinstance(v,(float,np.floating)) else str(v)
    if figure: doc.add_heading('Analysis figure',level=1); doc.add_picture(io.BytesIO(figure),width=Inches(5.8))
    buf=io.BytesIO(); doc.save(buf); return buf.getvalue()


def prediction_analysis(df, outcome, event, negative, continuous, categorical, model_name='Logistic regression', test_size=.3, folds=5, seed=2026, threshold=.5):
    """Single prespecified binary prediction model; complete cases; training-only CV."""
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import StandardScaler, OneHotEncoder
    from sklearn.pipeline import Pipeline
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
    from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
    from sklearn.metrics import (roc_auc_score, average_precision_score, accuracy_score, confusion_matrix,
                                 brier_score_loss, roc_curve, precision_recall_curve)
    from sklearn.calibration import calibration_curve
    from sklearn.inspection import permutation_importance
    from threadpoolctl import threadpool_limits
    features=list(continuous)+list(categorical)
    if not features or len(set(features))!=len(features) or outcome in features or event==negative:
        raise ValueError('Choose distinct predictors and two different outcome levels; do not include the outcome.')
    if not 0<threshold<1 or not .15<=test_size<=.5 or not 3<=folds<=10: raise ValueError('Invalid validation settings.')
    eligible=df[outcome].isin([event,negative]); x=df.loc[eligible,features].copy(); y=df.loc[eligible,outcome].eq(event).astype(int)
    for c in continuous: x[c]=numeric(x[c])
    for c in categorical:
        x[c]=x[c].map(lambda v: token(v) if pd.notna(v) else np.nan)
        x[c]=x[c].replace('',np.nan)
        if x[c].nunique()>30: raise ValueError(f'{c}: too many categories; remove identifiers or recode before modeling.')
    keep=x.notna().all(axis=1); x=x.loc[keep]; y=y.loc[keep]
    if len(y)<40 or y.nunique()!=2 or y.value_counts().min()<10: raise ValueError('At least 40 complete rows and 10 observations in each class are required for this exploratory workflow.')
    xt,xh,yt,yh=train_test_split(x,y,test_size=test_size,random_state=seed,stratify=y)
    if yt.value_counts().min()<folds or yh.value_counts().min()<3: raise ValueError('Too few events or non-events for the selected split/folds. Choose fewer folds or a larger eligible cohort.')
    steps=[]
    if continuous: steps.append(('numeric',StandardScaler(),list(continuous)))
    if categorical: steps.append(('categorical',OneHotEncoder(handle_unknown='ignore',sparse_output=False),list(categorical)))
    models={'Logistic regression':LogisticRegression(max_iter=2000,random_state=seed),
            'Random forest':RandomForestClassifier(n_estimators=200,min_samples_leaf=5,random_state=seed,n_jobs=1),
            'Gradient boosting':GradientBoostingClassifier(n_estimators=100,max_depth=2,random_state=seed)}
    if model_name not in models: raise ValueError('Unknown model.')
    pipe=Pipeline([('preprocess',ColumnTransformer(steps)),('model',models[model_name])])
    cv=StratifiedKFold(n_splits=folds,shuffle=True,random_state=seed)
    with threadpool_limits(limits=1):
        scores=cross_validate(pipe,xt,yt,cv=cv,scoring={'ROC AUC':'roc_auc','Average precision':'average_precision','Brier score':'neg_brier_score'},error_score='raise')
        pipe.fit(xt,yt); probs=pipe.predict_proba(xh)[:,1]
        perm=permutation_importance(pipe,xh,yh,scoring='roc_auc',n_repeats=10,random_state=seed,n_jobs=1)
    pred=(probs>=threshold).astype(int); tn,fp,fn,tp=confusion_matrix(yh,pred,labels=[0,1]).ravel()
    cvtab=pd.DataFrame({'Fold':np.arange(1,folds+1),'ROC AUC':scores['test_ROC AUC'],'Average precision':scores['test_Average precision'],'Brier score':-scores['test_Brier score']})
    metrics=pd.DataFrame([('ROC AUC',roc_auc_score(yh,probs)),('Average precision',average_precision_score(yh,probs)),('Accuracy',accuracy_score(yh,pred)),('Sensitivity',tp/(tp+fn)),('Specificity',tn/(tn+fp)),('Positive predictive value',tp/(tp+fp) if tp+fp else np.nan),('Negative predictive value',tn/(tn+fn) if tn+fn else np.nan),('Brier score',brier_score_loss(yh,probs))],columns=['Metric','Value'])
    sample=pd.DataFrame([{'Cohort N':len(df),'Outcome eligible':int(eligible.sum()),'Complete cases':len(x),'Training N':len(xt),'Training events':int(yt.sum()),'Test N':len(xh),'Test events':int(yh.sum()),'Excluded N':len(df)-len(x)}])
    confusion=pd.DataFrame({'Observed':['Non-event','Event'],'Predicted non-event':[tn,fn],'Predicted event':[fp,tp]})
    importance=pd.DataFrame({'Variable':features,'Mean AUC decrease':perm.importances_mean,'SD across repeats':perm.importances_std}).sort_values('Mean AUC decrease',ascending=False)
    fpr,tpr,_=roc_curve(yh,probs); precision,recall,_=precision_recall_curve(yh,probs)
    obs,mean=calibration_curve(yh,probs,n_bins=min(5,max(2,len(yh)//10)),strategy='quantile')
    warnings=['Internal random-split validation only; no external, temporal or group-wise validation. Repeated testing or choosing models by these test scores invalidates the held-out assessment.','Complete-case analysis may introduce selection bias. No clinical decision use; confirm predictor timing and eligibility independently.','Permutation importance is exploratory, not causal, and may be unstable or misleading with correlated predictors. Do not use test importance for feature selection.']
    if min(int(yh.sum()),int((1-yh).sum()))<30: warnings.append('Small held-out outcome class; performance and calibration estimates are imprecise.')
    if min(int(yt.sum()),int((1-yt).sum()))<10*len(features): warnings.append('Few training events/non-events relative to selected predictors; risk of overfitting (heuristic).')
    return {'metrics':metrics,'sample':sample,'cv':cvtab,'confusion':confusion,'importance':importance,'roc':(fpr,tpr),'pr':(recall,precision),'calibration':(mean,obs),'warnings':warnings,'settings':{'model':model_name,'folds':folds,'seed':seed,'threshold':threshold,'test_fraction':test_size}}


def prediction_workspace(st,d,confirmed,mapping,label,source,plt,io):
    st.caption('Exploratory binary outcome prediction • one prespecified model • complete cases • server-side computation')
    st.info('Choose predictors known before the prediction time. Do not use IDs, future complications, post-outcome variables, or risk scores derived from the outcome. This workflow assumes independent rows; repeated patients or clustered records need a different split.')
    outcomes=[c for c in confirmed if mapping[c]['type']=='categorical' and 2<=d[c].nunique()<=30]
    if not outcomes: st.info('Confirm a categorical outcome first.'); st.stop()
    outcome=st.selectbox('Prediction outcome',outcomes,index=outcomes.index('revision') if 'revision' in outcomes else 0,format_func=label)
    levels=list(pd.unique(d[outcome].dropna())); event=st.selectbox('Event to predict',levels,index=next((i for i,v in enumerate(levels) if token(v)=='1'),0),format_func=str)
    negative=st.selectbox('Non-event',[v for v in levels if v!=event],format_func=str)
    options=[c for c in confirmed if c!=outcome and c.casefold() not in ('id','patient_id','case_id','simulated_risk_score','event_observed','follow_up_days')]
    cont_opts=[c for c in options if mapping[c]['type']=='continuous']; cat_opts=[c for c in options if mapping[c]['type']=='categorical' and 2<=d[c].nunique()<=30]
    cont=st.multiselect('Continuous predictors',cont_opts,default=['age_months'] if source=='Synthetic example' and 'age_months' in cont_opts else [],format_func=label)
    cat=st.multiselect('Categorical predictors',cat_opts,default=[c for c in ['sex','prior_shunt','infection'] if c in cat_opts] if source=='Synthetic example' else [],format_func=label)
    model=st.selectbox('Prespecified prediction model',['Logistic regression','Random forest','Gradient boosting'])
    test=st.slider('Held-out test fraction (%)',20,50,30,5)/100; folds=st.slider('Training cross-validation folds',3,10,5); seed=int(st.number_input('Random seed',0,2147483647,2026,1)); threshold=st.slider('Prespecified probability threshold',.05,.95,.50,.05)
    st.caption('Cross-validation uses the training set only. Scaling and one-hot encoding are fitted inside each fold. No hyperparameter tuning or missing-value imputation. Test data are not used to fit the model.')
    if not (cont or cat): st.info('Select predictors.'); st.stop()
    if not st.checkbox('I verified the outcome coding, predictor availability before the prediction time, eligibility and independent records; this is an exploratory model.'): st.stop()
    if not st.checkbox('Run the prespecified model'): st.stop()
    with st.spinner('Training and evaluating…'):
        r=prediction_analysis(d,outcome,event,negative,cont,cat,model,test,folds,seed,threshold)
    sample=r['sample']; metrics=r['metrics']; cv=r['cv']; importance=r['importance'].copy(); importance['Variable']=importance['Variable'].map(label)
    st.subheader('Held-out test performance'); st.dataframe(sample,hide_index=True,width='stretch'); st.dataframe(metrics,hide_index=True,width='stretch')
    st.subheader('Training-only cross-validation'); st.dataframe(cv,hide_index=True,width='stretch'); st.caption(f"Mean training CV ROC AUC: {cv['ROC AUC'].mean():.3f} (SD {cv['ROC AUC'].std():.3f})")
    st.subheader('Confusion matrix'); st.dataframe(r['confusion'],hide_index=True,width='stretch')
    for w in r['warnings']: st.warning(w)
    figures={}
    for name,pair,xlab,ylab in [('ROC curve',r['roc'],'False-positive rate','Sensitivity'),('Precision-recall curve',r['pr'],'Recall','Precision'),('Calibration curve',r['calibration'],'Mean predicted probability','Observed event fraction')]:
        fig,ax=plt.subplots(figsize=(6,4)); ax.plot(*pair,marker='o' if name=='Calibration curve' else None)
        if name!='Precision-recall curve': ax.plot([0,1],[0,1],'--',color='gray')
        else: ax.axhline(float(sample.iloc[0]['Test events']/sample.iloc[0]['Test N']),ls='--',color='gray')
        ax.set(xlabel=xlab,ylabel=ylab,xlim=(0,1),ylim=(0,1),title=name); fig.tight_layout(); st.pyplot(fig); b=io.BytesIO(); fig.savefig(b,format='png',dpi=180,bbox_inches='tight'); figures[name]=b.getvalue(); plt.close(fig)
        st.download_button('Download '+name,figures[name],name.lower().replace(' ','_')+'.png','image/png')
    st.subheader('Exploratory permutation feature importance'); st.dataframe(importance,hide_index=True,width='stretch')
    top=importance.head(20).iloc[::-1]; fig,ax=plt.subplots(figsize=(8,max(2.5,len(top)*.35+1))); ax.barh(top['Variable'],top['Mean AUC decrease'],xerr=top['SD across repeats']); ax.axvline(0,color='gray'); ax.set_xlabel('Held-out ROC AUC decrease (mean ± SD over permutations)'); fig.tight_layout(); st.pyplot(fig); b=io.BytesIO(); fig.savefig(b,format='png',dpi=180,bbox_inches='tight'); plt.close(fig); st.download_button('Download feature importance',b.getvalue(),'feature_importance.png','image/png')
    context={'mode':'Machine learning studio','outcome':label(outcome),'event':str(event),'negative':str(negative),'predictors':[label(c) for c in cont+cat],'warnings':r['warnings'],**r['settings']}
    tables={'Prediction sample':sample,'Held-out metrics':metrics,'Training CV':cv,'Confusion matrix':r['confusion'],'Permutation importance':importance,'Prediction settings':pd.DataFrame([{'Setting':k,'Value':str(v)} for k,v in context.items() if k!='warnings'])}
    return context,tables,figures['ROC curve'],r['warnings']


def design_power(kind, effect, n1, n2, alpha=.05):
    """Two-sided independent group power; effect is standardized d or Cohen h."""
    from statsmodels.stats.power import TTestIndPower, NormalIndPower
    if kind not in ('means','proportions') or not 0 < alpha < 1 or not np.isfinite(effect) or effect < 0 or min(n1,n2)<2:
        raise ValueError('Invalid test, effect, alpha or sample size.')
    model=TTestIndPower() if kind=='means' else NormalIndPower()
    return float(model.power(effect_size=effect,nobs1=n1,alpha=alpha,ratio=n2/n1,alternative='two-sided'))


def design_sample(kind,effect,target=.8,alpha=.05,ratio=1.,loss=0.):
    from math import ceil
    from statsmodels.stats.power import TTestIndPower, NormalIndPower
    if kind not in ('means','proportions') or not np.isfinite(effect) or effect<=0 or not 0<alpha<target<1 or not .1<=ratio<=10 or not 0<=loss<1:
        raise ValueError('Enter a positive effect, valid alpha/power, allocation ratio and loss rate.')
    model=TTestIndPower() if kind=='means' else NormalIndPower()
    n=model.solve_power(effect_size=effect,nobs1=None,alpha=alpha,power=target,ratio=ratio,alternative='two-sided')
    if not np.isfinite(n) or n>1e7: raise ValueError('Required sample exceeds the calculator range.')
    n1=max(2,ceil(n)); n2=max(2,ceil(n1*ratio))
    if design_power(kind,effect,n1,n2,alpha)<target-1e-10: raise ValueError('Power solver did not reach target; revise assumptions.')
    return {'n1':n1,'n2':n2,'recruit1':ceil(n1/(1-loss)),'recruit2':ceil(n2/(1-loss)),'power':design_power(kind,effect,n1,n2,alpha)}


def design_mde(kind,n1,n2,target=.8,alpha=.05):
    from scipy.optimize import brentq
    if not 0<alpha<target<1: raise ValueError('Target power must exceed alpha.')
    hi=np.pi if kind=='proportions' else 100.
    if design_power(kind,hi,n1,n2,alpha)<target: raise ValueError('Target power cannot be reached within the effect range.')
    return float(brentq(lambda e:design_power(kind,e,n1,n2,alpha)-target,0,hi))


def diagnostic_design(sensitivity,specificity,prevalence,precision_se,precision_sp,confidence=.95,loss=0.):
    from math import ceil
    if not all(0<x<1 for x in (sensitivity,specificity,prevalence,precision_se,precision_sp,confidence)) or not 0<=loss<1:
        raise ValueError('All proportions must be between zero and one; loss can be zero.')
    z=stats.norm.ppf((1+confidence)/2)
    disease=ceil(z*z*sensitivity*(1-sensitivity)/precision_se**2)
    nondisease=ceil(z*z*specificity*(1-specificity)/precision_sp**2)
    total=max(ceil(disease/prevalence),ceil(nondisease/(1-prevalence)))
    warnings=[]
    if min(disease*sensitivity,disease*(1-sensitivity),nondisease*specificity,nondisease*(1-specificity))<10: warnings.append('Small expected cell counts: normal confidence-interval approximation may be inaccurate; use exact or Wilson-based planning.')
    return {'disease':disease,'nondisease':nondisease,'total':total,'recruit':ceil(total/(1-loss)),'warnings':warnings}


def research_design_workspace(st,plt,io):
    from statsmodels.stats.proportion import proportion_effectsize
    from docx import Document
    from math import ceil
    st.header('Research Design & Sample Size Studio')
    st.caption('Prospective planning; no dataset needed. Use externally justified clinically meaningful effects, not effects selected from the same completed study.')
    st.info('Independent observations only. No paired, clustered, time-to-event, noninferiority, multivariable prediction-model development or adaptive trial sample-size methods in this release.')
    design=st.radio('Study design / primary endpoint',['Two independent means','Two independent proportions','Diagnostic sensitivity and specificity'],key='rd_design')
    justification=st.text_area('Source of assumptions / primary endpoint (optional; author supplied)',key='rd_source')
    loss=st.number_input('Anticipated dropout or unusable observations (%)',min_value=0.,max_value=90.,value=10.,step=1.,key='rd_loss')/100
    fig=None; report=[]; warnings=[]; results=[]
    try:
        if design=='Diagnostic sensitivity and specificity':
            se=st.number_input('Expected sensitivity (%)',1.,99.,90.,step=1.,key='rd_se')/100
            sp=st.number_input('Expected specificity (%)',1.,99.,90.,step=1.,key='rd_sp')/100
            prev=st.number_input('Expected prevalence (%)',.1,99.9,20.,step=1.,key='rd_prev')/100
            dse=st.number_input('Sensitivity CI half-width (percentage points)',.1,50.,5.,step=.5,key='rd_dse')/100
            dsp=st.number_input('Specificity CI half-width (percentage points)',.1,50.,5.,step=.5,key='rd_dsp')/100
            conf=st.number_input('Marginal confidence level (%)',80.,99.9,95.,step=1.,key='rd_conf')/100
            r=diagnostic_design(se,sp,prev,dse,dsp,conf,loss)
            a,b,c=st.columns(3); a.metric('Analyzable total (planned)',f"{r['total']:,}"); b.metric('Recruitment target',f"{r['recruit']:,}"); c.metric('Minimum diseased cases',f"{r['disease']:,}")
            results=[('Required diseased cases',r['disease']),('Required non-diseased cases',r['nondisease']),('Analyzable total (prevalence-based)',r['total']),('Recruitment target',r['recruit'])]
            report.append(f'A diagnostic accuracy study was planned to estimate sensitivity and specificity using the normal-approximation precision method described by Buderer (1996), with anticipated sensitivity {se:.1%}, specificity {sp:.1%}, disease prevalence {prev:.1%}, and marginal {conf:.1%} confidence interval half-widths of {dse:.1%} and {dsp:.1%}, respectively. At least {r["disease"]:,} diseased and {r["nondisease"]:,} non-diseased analyzable participants were required. Under the expected prevalence, the planned analyzable sample was {r["total"]:,}; allowing {loss:.1%} unusable observations, the recruitment target was {r["recruit"]:,}.')
            warnings=r['warnings']+['Prevalence-based recruitment provides expected class counts, not a guarantee. Monitor actual class counts; marginal confidence levels are not simultaneous coverage. This is precision planning, not a hypothesis-test power calculation.']
            st.markdown('[Buderer (1996) — methodological reference](https://pubmed.ncbi.nlm.nih.gov/8870764/)')
        else:
            kind='means' if design=='Two independent means' else 'proportions'
            operation=st.radio('Calculate',['Required sample size','Power for fixed sample','Minimum detectable effect'],key='rd_operation')
            alpha=st.number_input('Two-sided significance level (%)',.1,20.,5.,step=.5,key='rd_alpha')/100
            target=st.number_input('Target power (%)',50.,99.9,80.,step=1.,key='rd_power')/100 if operation!='Power for fixed sample' else .8
            if kind=='means':
                sd=st.number_input('Expected common standard deviation',min_value=.000001,value=10.,key='rd_sd')
                delta=st.number_input('Clinically meaningful absolute mean difference',min_value=.000001,value=5.,key='rd_delta') if operation!='Minimum detectable effect' else 0.
                effect=delta/sd
                assumptions=f'common SD {sd:g}' + (f', absolute mean difference {delta:g} (Cohen d={effect:.4g})' if operation!='Minimum detectable effect' else '')
                method='two-sided pooled-variance independent-samples t-test (noncentral t power)'
            else:
                p1=st.number_input('Group 1 expected event rate (%)',.1,99.9,20.,step=1.,key='rd_p1')/100
                p2=st.number_input('Group 2 expected event rate (%)',.1,99.9,35.,step=1.,key='rd_p2')/100 if operation!='Minimum detectable effect' else p1
                effect=abs(proportion_effectsize(p1,p2))
                assumptions=f'group 1 event rate {p1:.1%}' + (f', group 2 event rate {p2:.1%} (Cohen h={effect:.4g})' if operation!='Minimum detectable effect' else '')
                method='two-sided independent-proportions normal approximation using Cohen h (arcsine transformation)'
                warnings.append('Approximate power; sparse expected counts or rates near 0/1 may require an exact or simulation-based method.')
            if operation=='Required sample size':
                ratio=st.number_input('Allocation ratio: group 2 / group 1',.1,10.,1.,step=.1,key='rd_ratio')
                r=design_sample(kind,effect,target,alpha,ratio,loss); n1,n2=r['n1'],r['n2']; achieved=r['power']
                a,b,c=st.columns(3); a.metric('Analyzable total',f'{n1+n2:,}'); b.metric('Recruitment target',f"{r['recruit1']+r['recruit2']:,}"); c.metric('Power after rounding',f'{achieved:.1%}')
                results=[('Analyzable group 1',n1),('Analyzable group 2',n2),('Recruit group 1',r['recruit1']),('Recruit group 2',r['recruit2']),('Achieved planned power',f'{achieved:.2%}')]
                report.append(f'Sample size was calculated using a {method}, assuming {assumptions}, alpha {alpha:.3g}, target power {target:.1%} and group 2:group 1 allocation ratio {ratio:g}. After rounding, {n1:,} and {n2:,} analyzable participants were required (total {n1+n2:,}; planned power {achieved:.1%}). Allowing {loss:.1%} loss per group, the recruitment targets were {r["recruit1"]:,} and {r["recruit2"]:,} (total {r["recruit1"]+r["recruit2"]:,}).')
            else:
                n1=int(st.number_input('Analyzable group 1 size',2,10000000,100,key='rd_n1')); n2=int(st.number_input('Analyzable group 2 size',2,10000000,100,key='rd_n2'))
                st.caption('Fixed sample sizes are analyzable counts; dropout is not applied again. Recruitment targets below account for loss.')
                results=[('Analyzable group 1',n1),('Analyzable group 2',n2),('Recruit group 1',ceil(n1/(1-loss))),('Recruit group 2',ceil(n2/(1-loss)))]
                if operation=='Power for fixed sample':
                    achieved=design_power(kind,effect,n1,n2,alpha); st.metric('Prospective power',f'{achieved:.1%}'); results.append(('Prospective power',f'{achieved:.2%}'))
                    report.append(f'For a fixed analyzable sample of {n1:,} and {n2:,}, prospective power was {achieved:.1%} using a {method}, alpha {alpha:.3g}, and {assumptions}.')
                    warnings.append('Do not interpret post hoc power calculated from an observed effect as evidence for or against a hypothesis.')
                else:
                    effect=design_mde(kind,n1,n2,target,alpha); achieved=design_power(kind,effect,n1,n2,alpha)
                    if kind=='means':
                        delta=effect*sd; st.metric('Minimum detectable absolute mean difference',f'{delta:.4g}'); results.append(('Minimum detectable mean difference',delta)); detail=f'absolute mean difference {delta:.4g} (Cohen d={effect:.4g})'
                    else:
                        theta=np.arcsin(np.sqrt(p1)); levels=[np.sin(v)**2 if 0<=v<=np.pi/2 else None for v in (theta-effect/2,theta+effect/2)]
                        if all(v is None for v in levels): raise ValueError('Target power unattainable at this baseline event rate and sample size.')
                        for label,v in zip(('Lower detectable group 2 rate','Higher detectable group 2 rate'),levels):
                            text=f'{v:.2%}' if v is not None else 'Not attainable'; st.metric(label,text); results.append((label,text))
                        detail=f'Cohen h={effect:.4g}; '+', '.join(f'{label}: {val}' for label,val in results[-2:])
                    report.append(f'With {n1:,} and {n2:,} analyzable participants, the minimum detectable effect for {target:.1%} power at two-sided alpha {alpha:.3g} was {detail}, using a {method} and {assumptions}.')
            if kind=='proportions' and operation!='Minimum detectable effect' and min(n1*p1,n1*(1-p1),n2*p2,n2*(1-p2))<10: warnings.append('Expected cell counts below 10: normal approximation may be unreliable.')
            ratio=n2/n1; xs=np.unique(np.maximum(2,np.round(np.linspace(max(2,n1*.15),n1*2,70)).astype(int)))
            ys=[design_power(kind,effect,int(x),max(2,ceil(x*ratio)),alpha) for x in xs]
            fig,ax=plt.subplots(figsize=(7,3.6)); ax.plot([int(x)+max(2,ceil(x*ratio)) for x in xs],ys); ax.scatter([n1+n2],[achieved],label='Selected design'); ax.axhline(target if operation!='Power for fixed sample' else achieved,ls='--',color='gray'); ax.set(xlabel='Total analyzable sample (approximately fixed allocation)',ylabel='Power',ylim=(0,1.02)); ax.legend(); fig.tight_layout(); st.pyplot(fig)
            buf=io.BytesIO(); fig.savefig(buf,format='png',dpi=180); st.download_button('Download power curve',buf.getvalue(),'power_curve.png','image/png'); plt.close(fig); fig=None
            warnings.append('Assumes independent groups and the specified model, with no multiplicity, clustering or adjustment for covariates. Confirm design and effect assumptions with a statistician.')
            st.markdown('[Statsmodels power documentation](https://www.statsmodels.org/stable/stats.html#power-and-sample-size-calculations)')
        st.dataframe(pd.DataFrame(results,columns=['Planning output','Value']).astype(str),hide_index=True,width='stretch')
        for w in warnings: st.warning(w)
        if justification.strip(): report.append('Author-supplied assumptions: '+justification.strip())
        st.subheader('Sample size / power justification — editable draft')
        import hashlib
        key='rd_report_'+hashlib.sha256(repr(report).encode()).hexdigest()[:16]
        paragraph=st.text_area('Protocol paragraph',value='\n\n'.join(report),height=220,key=key)
        plain='NSurgX v1.0 — planning report\n\n'+paragraph+'\n\nAssumptions and limitations\n'+'\n'.join(warnings)
        st.download_button('Download protocol justification (.txt)',plain.encode(),'nsurgx_sample_size.txt','text/plain')
        doc=Document(); doc.add_heading('NSurgX | Research design report',0); doc.add_paragraph('Planning estimate — independent review required.'); doc.add_heading('Protocol justification',1)
        for p in paragraph.split('\n\n'): doc.add_paragraph(p)
        doc.add_heading('Calculation outputs',1); table=doc.add_table(rows=1,cols=2); table.style='Table Grid'; table.rows[0].cells[0].text='Measure'; table.rows[0].cells[1].text='Value'
        for name,val in results:
            cells=table.add_row().cells; cells[0].text=str(name); cells[1].text=str(val)
        doc.add_heading('Assumptions and limitations',1)
        for w in warnings: doc.add_paragraph(w)
        out=io.BytesIO(); doc.save(out); st.download_button('Download research design Word report',out.getvalue(),'nsurgx_sample_size.docx','application/vnd.openxmlformats-officedocument.wordprocessingml.document')
    except (ValueError,ArithmeticError,RuntimeError) as exc: st.error(str(exc))
    finally:
        if fig is not None: plt.close(fig)


def propensity_match(df, exposure, treated, control, continuous, categorical, caliper_multiplier=.2, seed=2026):
    """Outcome-blind, 1:1 greedy nearest-neighbor matching without replacement."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from scipy.special import expit
    cov=list(continuous)+list(categorical)
    if not cov or len(set(cov))!=len(cov) or exposure in cov or treated==control:
        raise ValueError('Select distinct exposure levels and at least one distinct baseline covariate.')
    if not .01<=caliper_multiplier<=2: raise ValueError('Caliper multiplier must be between 0.01 and 2.')
    eligible=df[exposure].isin([treated,control]); d=df.loc[eligible,[exposure]+cov].copy().reset_index(drop=True)
    position_col='__position__'
    while position_col in d.columns: position_col+='_'
    d[position_col]=np.flatnonzero(eligible.to_numpy())
    for c in continuous: d[c]=numeric(d[c])
    for c in categorical: d[c]=d[c].map(lambda v: token(v) if pd.notna(v) else np.nan).replace('',np.nan)
    d=d.dropna(subset=cov).reset_index(drop=True)
    t=d[exposure].eq(treated).to_numpy(); nt=int(t.sum()); nc=int((~t).sum())
    if min(nt,nc)<5: raise ValueError('At least five complete baseline records per exposure group are required.')
    features=[]; names=[]; design=[]
    for c in continuous:
        a=d[c].to_numpy(dtype=float)
        if np.std(a)>0:
            design.append(StandardScaler().fit_transform(a.reshape(-1,1))[:,0]); features.append(a); names.append(c)
    for c in categorical:
        levels=sorted(d[c].unique())
        if len(levels)>30: raise ValueError(f'{c}: more than 30 levels; review coding or collapse categories before matching.')
        for i,v in enumerate(levels):
            a=d[c].eq(v).to_numpy(dtype=float)
            if 0<a.mean()<1:
                features.append(a); names.append(f'{c}: {v}')
                if i: design.append(a)
    if not design: raise ValueError('All covariates are constant in the eligible cohort.')
    if len(design)>100: raise ValueError('Too many expanded covariate columns (limit 100).')
    X=np.column_stack(design)
    model=LogisticRegression(C=1.,solver='lbfgs',max_iter=2000).fit(X,t)
    if model.n_iter_.max()>=2000: raise ValueError('Propensity model did not converge.')
    logits=model.decision_function(X); scores=expit(logits)
    sd=float(np.std(logits,ddof=1)); width=caliper_multiplier*sd
    if not np.isfinite(width) or sd<=1e-12: raise ValueError('Propensity scores have no meaningful variation.')
    ti=np.flatnonzero(t); ci=np.flatnonzero(~t); rng=np.random.default_rng(seed)
    # Random treated order, deterministic seed; ties resolved by original row order.
    available=ci.copy(); pairs=[]
    for i in rng.permutation(ti):
        if not len(available): break
        distances=np.abs(logits[available]-logits[i]); k=int(np.argmin(distances))
        if distances[k]<=width+1e-12:
            pairs.append((int(i),int(available[k]))); available=np.delete(available,k)
    if not pairs: raise ValueError('No pairs within the selected caliper. Review overlap and cohort definition.')
    pairs=np.asarray(pairs,dtype=int); a,b=pairs.T
    balance=[]
    for name,v in zip(names,features):
        x,y=v[t],v[~t]; denom=np.sqrt((x.var(ddof=1)+y.var(ddof=1))/2)
        def smd(delta): return delta/denom if denom>0 else (0. if delta==0 else np.nan)
        balance.append({'Covariate':name,'Exposed before':x.mean(),'Comparator before':y.mean(),'Exposed after':v[a].mean(),'Comparator after':v[b].mean(),'SMD before':smd(x.mean()-y.mean()),'SMD after':smd(v[a].mean()-v[b].mean())})
    bal=pd.DataFrame(balance)
    meta={'Imported cohort':len(df),'Exposure eligible':int(eligible.sum()),'Missing/invalid baseline excluded':int(eligible.sum())-len(d),'Exposed before':nt,'Comparator before':nc,'Matched pairs':len(pairs),'Exposed unmatched':nt-len(pairs),'Comparator unmatched':nc-len(pairs),'Logit caliper':width,'Caliper multiplier':caliper_multiplier,'Random seed':seed,'Exposed retained (%)':100*len(pairs)/nt}
    return {'pairs':d[position_col].to_numpy()[pairs], 'scores':scores,'treatment':t,'matched_scores':scores[pairs],'balance':bal,'meta':meta,'distance':np.abs(logits[a]-logits[b])}


def matched_binary_outcome(df,pairs,outcome,event,negative):
    if event==negative: raise ValueError('Choose distinct outcome levels.')
    y=df[outcome]; valid=y.isin([event,negative]).to_numpy(); pairs=np.asarray(pairs,dtype=int)
    keep=valid[pairs].all(axis=1); selected=pairs[keep]; n=len(selected)
    if not n: raise ValueError('No matched pairs have two valid outcomes.')
    z=y.eq(event).fillna(False).to_numpy(dtype=int); a,b=z[selected].T; diff=a-b
    n10=int(((a==1)&(b==0)).sum()); n01=int(((a==0)&(b==1)).sum()); n11=int(((a==1)&(b==1)).sum()); n00=n-n10-n01-n11
    rd=float(diff.mean()); r1=float(a.mean()); r0=float(b.mean()); lo=hi=np.nan
    if n>=2 and diff.std(ddof=1)>0:
        half=float(stats.t.ppf(.975,n-1)*diff.std(ddof=1)/np.sqrt(n)); lo=max(-1.,rd-half); hi=min(1.,rd+half)
    disc=n10+n01; p=1.0 if disc==0 else np.nan; odds=ol=oh=np.nan
    if disc:
        bt=stats.binomtest(n10,disc,.5); p=bt.pvalue; ci=bt.proportion_ci(confidence_level=.95,method='exact')
        def odds_transform(v): return v/(1-v) if v<1 else np.inf
        odds=odds_transform(n10/disc); ol=odds_transform(ci.low); oh=odds_transform(ci.high)
    return {'Pairs with valid outcomes':n,'Pairs excluded for outcome':len(pairs)-n,'Both event':n11,'Exposed event only':n10,'Comparator event only':n01,'Neither event':n00,'Exposed risk':r1,'Comparator risk':r0,'Risk difference':rd,'RD 95% CI lower (approx)':lo,'RD 95% CI upper (approx)':hi,'Risk ratio (point estimate)':r1/r0 if r0>0 else np.nan,'Matched conditional OR':odds,'OR exact CI lower':ol,'OR exact CI upper':oh,'Exact McNemar p':p}


def propensity_workspace(st,d,confirmed,mapping,label,source,plt,io,flow):
    st.caption('Binary exposure, independent records, 1:1 nearest-neighbor matching without replacement. Matching uses baseline covariates only, not outcome values.')
    st.warning('Research prototype. Matching does not establish causality. Confirm cohort eligibility, exposure and outcome coding, temporal order, positivity, no unmeasured confounding and no repeated patients. Do not use post-exposure mediators or colliders as baseline confounders.')
    options=[c for c in confirmed if mapping[c]['type']=='categorical' and 2<=d[c].nunique()<=30]
    if not options: st.info('Confirm a categorical exposure with two or more observed levels in the dictionary.'); return
    exposure=st.selectbox('Exposure / treatment variable',options,format_func=label)
    levels=list(pd.unique(d[exposure].dropna())); treated=st.selectbox('Exposed / treated level',levels,format_func=str); control=st.selectbox('Unexposed / comparator level',[v for v in levels if v!=treated],format_func=str)
    outcomes=[c for c in options if c!=exposure]; outcome=st.selectbox('Binary outcome (not used for matching)',[None]+outcomes,format_func=lambda c:'Balance only (no outcome analysis)' if c is None else label(c))
    event=negative=None
    if outcome is not None:
        lv=list(pd.unique(d[outcome].dropna())); event=st.selectbox('Outcome event level',lv,format_func=str); negative=st.selectbox('Outcome non-event level',[v for v in lv if v!=event],format_func=str)
    cont=st.multiselect('Baseline continuous covariates',[c for c in confirmed if c not in (exposure,outcome) and mapping[c]['type']=='continuous'],format_func=label)
    cat=st.multiselect('Baseline categorical covariates',[c for c in confirmed if c not in (exposure,outcome) and mapping[c]['type']=='categorical'],format_func=label)
    cal=st.number_input('Caliper multiplier (SD of logit propensity score)',min_value=.01,max_value=2.,value=.2,step=.05)
    seed=int(st.number_input('Matching order seed',min_value=0,max_value=2147483647,value=2026,step=1))
    st.caption('Default caliper: 0.2 SD of estimated logit propensity scores (Austin, Pharm Stat 2011, doi:10.1002/pst.433). Fixed L2-penalized logistic regression (C=1), standardized continuous covariates, reference-coded categorical covariates. No tuning or imputation.')
    if not st.checkbox('I confirm exposure and eligibility coding, independent records and baseline covariate timing for this analysis.'): return
    if not (cont or cat): st.info('Select baseline covariates.'); return
    r=propensity_match(d,exposure,treated,control,cont,cat,cal,seed); meta=r['meta']; bal=r['balance'].copy(); bal['Covariate']=bal['Covariate'].map(lambda x:label(x) if x in mapping else label(x.split(': ',1)[0])+': '+x.split(': ',1)[1] if ': ' in x else x)
    summary=pd.DataFrame([meta]); st.subheader('Matching cohort'); st.dataframe(summary,hide_index=True,width='stretch')
    st.caption('Matched sample targets retained exposed records, not necessarily all exposed patients. Unmatched subjects and incomplete baseline records are excluded.')
    st.subheader('Covariate balance before and after matching'); st.dataframe(bal,hide_index=True,width='stretch')
    bad=int((bal['SMD after'].abs()>.1).sum()); undefined=int(bal['SMD after'].isna().sum())
    st.caption('Signed standardized mean differences use the same pre-match pooled group SD before and after matching; categorical indicators are evaluated separately. Absolute SMD 0.1 is a descriptive heuristic, not a significance test.')
    if bad or undefined: st.warning(f'{bad} covariate indicators exceed |SMD| 0.1; {undefined} are undefined. Review imbalance before interpreting outcomes.')
    if meta['Matched pairs']<30: st.warning('Fewer than 30 matched pairs; balance and outcome estimates may be unstable.')
    if meta['Exposed retained (%)']<80: st.warning('Less than 80% of eligible exposed records matched. Assess overlap and target-population change.')
    tables={'Matching cohort':summary,'Covariate balance':bal,'Cohort flow':flow}; figures={}
    def show_fig(fig,name):
        st.pyplot(fig); buf=io.BytesIO(); fig.savefig(buf,format='png',dpi=200,bbox_inches='tight'); figures[name]=buf.getvalue(); plt.close(fig); st.download_button('Download '+name,figures[name],name.replace(' ','_')+'.png','image/png',key='psm_'+name)
    if len(bal)<=80:
        fig,ax=plt.subplots(figsize=(8,max(3,len(bal)*.32+1))); yy=np.arange(len(bal)); ax.scatter(bal['SMD before'].abs(),yy,label='Before'); ax.scatter(bal['SMD after'].abs(),yy,label='After'); ax.axvline(.1,ls='--',color='gray'); ax.set_yticks(yy,bal.Covariate); ax.invert_yaxis(); ax.set_xlabel('Absolute standardized mean difference'); ax.legend(); fig.tight_layout(); show_fig(fig,'Love plot')
    else: st.info('Love plot omitted for more than 80 indicators; use the full balance table.')
    fig,axs=plt.subplots(1,2,figsize=(10,3.5),sharex=True); bins=np.linspace(0,1,21)
    for ax,aa,bb,title in [(axs[0],r['scores'][r['treatment']],r['scores'][~r['treatment']],'Before'),(axs[1],r['matched_scores'][:,0],r['matched_scores'][:,1],'After')]:
        ax.hist(aa,bins=bins,alpha=.5,weights=np.ones(len(aa))/len(aa),label='Exposed'); ax.hist(bb,bins=bins,alpha=.5,weights=np.ones(len(bb))/len(bb),label='Comparator'); ax.set_title(title); ax.set_xlabel('Propensity score'); ax.set_ylabel('Within-group fraction'); ax.legend()
    fig.tight_layout(); show_fig(fig,'Propensity overlap')
    methods=f'Propensity scores for {label(exposure)} ({treated} versus {control}) were estimated with L2-penalized logistic regression (C=1), using prespecified baseline covariates: '+', '.join(label(c) for c in cont+cat)+f'. Complete baseline records were matched 1:1 by nearest logit propensity score without replacement, using a caliper of {cal:g} SD of the logits ({meta["Logit caliper"]:.4g}) and seeded random exposed-record order (seed {seed}). Balance was assessed with absolute standardized mean differences using the fixed pre-match pooled SD.'
    results=f'Of {meta["Exposure eligible"]:,} records with selected exposure levels, {meta["Missing/invalid baseline excluded"]:,} were excluded for incomplete or invalid baseline covariates. Matching retained {meta["Matched pairs"]:,} pairs ({meta["Exposed retained (%)"]:.1f}% of complete baseline exposed records). After matching, {bad} indicators exceeded absolute SMD 0.1 and {undefined} had undefined SMDs.'
    limitations=['Observational matching cannot control unmeasured confounding or prove causality. Results refer to matched records; complete-case exclusions and imperfect overlap may change the target population.','Balance is assessed on the full matched cohort; outcome-specific exclusions can change balance. No clustered/repeated-record, multiple imputation, weighting, or multigroup matching support.','Outcome inference is conditional on formed pairs; approximate risk-difference intervals do not account for propensity estimation or matching-selection uncertainty.']
    if outcome is not None:
        st.subheader('Matched binary outcome'); st.caption('Pairwise outcome analysis: both records must have a valid selected outcome. Exact McNemar test and discordant-pair conditional odds ratio; approximate paired t interval for risk difference.')
        try:
            o=matched_binary_outcome(d,r['pairs'],outcome,event,negative); tables['Matched outcomes']=pd.DataFrame([o]); st.dataframe(tables['Matched outcomes'],hide_index=True,width='stretch')
            def fmt(v): return 'not estimable' if pd.isna(v) else 'infinite' if np.isinf(v) else f'{v:.4g}'
            methods+=f' The binary outcome {label(outcome)} ({event} versus {negative}) was analyzed using complete matched pairs, paired risk difference with approximate t-based interval, and exact McNemar inference. Conditional odds ratio and exact interval were calculated from discordant pairs.'
            results+=f' For {label(outcome)}, {o["Pairs with valid outcomes"]} pairs were evaluable and {o["Pairs excluded for outcome"]} excluded. Event proportions were {o["Exposed risk"]:.1%} and {o["Comparator risk"]:.1%}; paired risk difference {fmt(o["Risk difference"])} (approximate 95% CI {fmt(o["RD 95% CI lower (approx)"])} to {fmt(o["RD 95% CI upper (approx)"])}), exact McNemar p={fmt(o["Exact McNemar p"])}. Conditional matched OR {fmt(o["Matched conditional OR"])} (exact 95% CI {fmt(o["OR exact CI lower"])} to {fmt(o["OR exact CI upper"])}).'
            if o['Pairs excluded for outcome']: st.warning('Outcome-missing pairs excluded; compare balance in this subset before interpretation.'); limitations.append('Outcome-missing pairs were excluded; subset balance was not automatically recalculated.')
            if o['Exposed event only']+o['Comparator event only']<10: st.warning('Few discordant pairs: conditional OR is imprecise or not estimable.'); limitations.append('Few discordant pairs limit precision.')
        except ValueError as e: st.warning(str(e)); limitations.append(str(e))
    with st.expander('Scientific Writing Studio — matched analysis',expanded=True):
        prefix='SIMULATED DATA — DEMONSTRATION ONLY. ' if source=='Synthetic example' else 'DRAFT — independent statistical review required. '
        import hashlib
        key=hashlib.sha256(repr((methods,results,limitations,source)).encode()).hexdigest()[:16]
        methods=st.text_area('Methods',prefix+methods,height=200,key='psmethods_'+key); results=st.text_area('Results',results,height=180,key='psresults_'+key); limits=st.text_area('Limitations','\n'.join(limitations),height=180,key='pslimits_'+key)
        text=prefix+'\n\nMethods\n'+methods+'\n\nResults\n'+results+'\n\nLimitations\n'+limits
        st.download_button('Download matched analysis report (.txt)',text,'nsurgx_matching_report.txt','text/plain')
        if st.checkbox('Prepare matched analysis Word report'):
            from docx import Document
            from docx.shared import Inches
            doc=Document(); doc.add_heading('NSurgX 1.1 | Matched analysis',0); doc.add_paragraph(prefix)
            for h,p in [('Methods',methods),('Results',results),('Limitations',limits)]: doc.add_heading(h,1); doc.add_paragraph(p)
            for name,buf in figures.items(): doc.add_heading(name,1); doc.add_picture(io.BytesIO(buf),width=Inches(5.8))
            doc.add_paragraph('Full aggregate tables are available in the Excel report.'); buf=io.BytesIO(); doc.save(buf); st.download_button('Download matched Word report',buf.getvalue(),'nsurgx_matching_report.docx','application/vnd.openxmlformats-officedocument.wordprocessingml.document')
    x=io.BytesIO()
    with pd.ExcelWriter(x,engine='openpyxl') as writer:
        for name,t in tables.items():
            t=t.copy().replace([np.inf,-np.inf],['infinite','-infinite']); t=t.apply(lambda s:s.map(spreadsheet_safe)); t.to_excel(writer,sheet_name=name[:31],index=False)
        pd.DataFrame({'Report':[prefix,methods,results,limits]}).apply(lambda s:s.map(spreadsheet_safe)).to_excel(writer,sheet_name='Report',index=False)
    st.download_button('Download aggregate matching Excel report',x.getvalue(),'nsurgx_matching_results.xlsx','application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')
    st.caption('Exports contain aggregate results and selected labels, not patient-level matched records. Review for disclosure before sharing.')


# Public uploads: bounded, in-memory parsing; no disk writes or shared caching.
MAX_UPLOAD_BYTES=10*1024*1024
MAX_ROWS=20000
MAX_COLS=500
MAX_CELLS=1000000
MAX_TEXT=4096


def _check_upload(payload, filename):
    from pathlib import Path
    from zipfile import ZipFile
    from io import BytesIO
    if not payload or len(payload)>MAX_UPLOAD_BYTES:
        raise ValueError('File must be nonempty and at most 10 MiB.')
    ext=Path(filename).suffix.lower()
    if ext not in ('.csv','.xlsx'): raise ValueError('Use CSV or XLSX only.')
    if ext=='.xlsx':
        with ZipFile(BytesIO(payload)) as z:
            items=z.infolist()
            if len(items)>2000 or sum(i.file_size for i in items)>80*1024*1024 or any(i.flag_bits & 1 for i in items):
                raise ValueError('Workbook exceeds expanded size or complexity limits, or is encrypted.')
            if any('vbaproject' in i.filename.lower() or 'externallinks/' in i.filename.lower() for i in items):
                raise ValueError('Macros and external workbook links are not supported.')
        import defusedxml  # required for hardened XML parsing by openpyxl
    return ext


def upload_sheets(payload,filename):
    from io import BytesIO
    from openpyxl import load_workbook
    if _check_upload(payload,filename)=='.csv': return []
    wb=load_workbook(BytesIO(payload),read_only=True,data_only=False,keep_links=False)
    try:
        if len(wb.sheetnames)>100: raise ValueError('Workbook has too many worksheets.')
        return list(wb.sheetnames)
    finally: wb.close()


def read_public_upload(payload,filename,sheet=None):
    from io import BytesIO, StringIO
    import csv
    from openpyxl import load_workbook
    ext=_check_upload(payload,filename)
    def collect(iterator):
        try: header=list(next(iterator))
        except StopIteration: raise ValueError('No header row found.')
        while header and header[-1] is None: header.pop()
        if not header or len(header)>MAX_COLS: raise ValueError('Use 1–500 named columns.')
        names=[str(v).strip() if v is not None else '' for v in header]
        if any(not n or len(n)>200 for n in names) or len(set(names))!=len(names):
            raise ValueError('Column names must be nonblank, unique and at most 200 characters.')
        rows=[]
        for row in iterator:
            vals=list(row)
            if not vals: continue
            if len(vals)>len(names) and any(v is not None and v!='' for v in vals[len(names):]):
                raise ValueError('A row has data beyond its named columns.')
            if ext=='.csv' and len(vals)!=len(names): raise ValueError('CSV rows must have the same number of fields as the header.')
            vals=(vals+[None]*len(names))[:len(names)]
            if any(isinstance(v,str) and len(v)>MAX_TEXT for v in vals): raise ValueError('Text cells are limited to 4096 characters.')
            if len(rows)>=MAX_ROWS or (len(rows)+1)*len(names)>MAX_CELLS:
                raise ValueError('Dataset exceeds 20,000 rows or 1,000,000 cells.')
            rows.append([np.nan if v is None or (isinstance(v,str) and not v.strip()) else v for v in vals])
        if not rows: raise ValueError('No data rows found.')
        return pd.DataFrame(rows,columns=names)
    if ext=='.csv':
        return collect(iter(csv.reader(StringIO(payload.decode('utf-8-sig'),newline=''),strict=True)))
    wb=load_workbook(BytesIO(payload),read_only=True,data_only=False,keep_links=False)
    try:
        if sheet not in wb.sheetnames: raise ValueError('Select a valid worksheet.')
        ws=wb[sheet]
        if (ws.max_row or 0)>MAX_ROWS+1 or (ws.max_column or 0)>MAX_COLS:
            raise ValueError('Worksheet exceeds row or column limits. Remove excess formatted rows/columns.')
        ws.reset_dimensions()
        def values():
            for row in ws.iter_rows():
                if any(c.data_type in ('f','e') for c in row): raise ValueError('Formula and Excel error cells are not supported. Paste values into a new workbook first.')
                yield [c.value for c in row]
        return collect(iter(values()))
    finally: wb.close()


def suggest_type(name,series):
    import re
    n=re.sub(r'[^a-z0-9]+','_',str(name).lower()).strip('_')
    if n in ('id','name','email','phone','address','mrn','dob','date_of_birth','medical_record_number') or n.endswith(('_id','_identifier','_name','_date')) or n.startswith(('id_','date_')): return 'identifier'
    v=series.dropna(); k=v.nunique()
    if not k: return ''
    if k<=10: return 'categorical'
    if numeric(v).notna().all():
        if v.map(lambda x:isinstance(x,str) and len(x)>1 and x.startswith('0') and x.isdigit()).any(): return ''
        return 'continuous'
    if k<=30: return 'categorical'
    return ''


def public_dictionary(raw, supplied=None, synthetic=False):
    cols=list(raw.columns)
    default=pd.DataFrame({'code':cols,'label':cols,'type':[suggest_type(c,raw[c]) for c in cols],'missing_codes':'','applicable_years':''})
    if synthetic:
        default['type']=['continuous' if c in ('age_months','follow_up_days','simulated_risk_score') else 'categorical' for c in cols]
    if supplied is not None:
        validated=dictionary(supplied,cols)
        for i,c in enumerate(cols):
            if c in validated:
                m=validated[c]; default.loc[i,['label','type','missing_codes','applicable_years']]=[m['label'],m['type'],'|'.join(m['missing']),'|'.join(m['years'])]
    return default


def spreadsheet_safe(v):
    # Prevent spreadsheet formula execution in text cells, including leading whitespace.
    if isinstance(v,str) and (v.lstrip().startswith(('=','+','-','@')) or v.startswith(('\t','\r','\n'))): return "'"+v
    return v


def dictionary_csv(frame):
    return frame.apply(lambda col:col.map(spreadsheet_safe)).to_csv(index=False).encode('utf-8')


def main():
    import io, hashlib
    from pathlib import Path
    import streamlit as st
    import matplotlib.pyplot as plt
    from docx import Document
    from docx.shared import Inches
    st.set_page_config(page_title='NSurgX 1.1',page_icon='🧠',layout='wide',initial_sidebar_state='expanded')
    st.markdown("""<style>
    .block-container {max-width: 1250px; padding-top: 2.1rem; padding-bottom: 3rem;}
    [data-testid="stMetric"] {border: 1px solid #8495a555; border-radius: 12px; padding: 14px;}
    [data-testid="stSidebar"] h2 {font-size: 1.08rem;}
    </style>""", unsafe_allow_html=True)
    st.title('NSurgX | Clinical Research Studio')
    st.caption('VERSION 1.1 • Research preview • Biostatistics, prediction and study design')
    st.info('RESEARCH PREVIEW — synthetic example or authorized non-sensitive data. Public cloud processing; no patient-level or restricted data. Not for clinical decisions.')
    with st.sidebar:
        st.markdown('### NSurgX  /  1.1')
        st.caption('Research preview • non-sensitive data only')
        workspace=st.radio('Workspace',['Overview','Dataset analysis','Research design / sample size','Validation & help'],key='workspace_v11')
    if workspace=='Overview':
        st.subheader('Research dashboard')
        st.write('Choose a workspace from the sidebar. Start with study design or explore the fictional sample dataset / upload an authorized non-sensitive dataset.')
        for row in [[('01 / Prepare','CSV / Excel import, variable dictionary, cohort filters and missingness review.'),('02 / Analyze','Table 1, effect sizes, adjusted logistic regression and experimental imputation.')],[('03 / Predict','Logistic regression, random forest, gradient boosting, internal validation and calibration.'),('04 / Compare','Propensity score matching, balance diagnostics and matched binary outcomes.')],[('05 / Design','Sample size, power, detectable effects and diagnostic accuracy planning.'),('06 / Report','Editable statistical Methods and Results, figures, Word and Excel exports.')]]:
            for col,(heading,desc) in zip(st.columns(2),row):
                with col:
                    with st.container(border=True):
                        st.subheader(heading); st.write(desc)
        st.caption('Use Dataset analysis for preparation, analysis, prediction, matching and reporting. Use Research design / sample size for protocol planning.')
        st.markdown('**Research workflow:** define the question → verify the cohort and variable coding → prespecify analyses → review diagnostics → export and independently verify.')
        return
    if workspace=='Validation & help':
        st.subheader('Validation and safe use')
        st.markdown('**Status: research preview, not independently validated.** The accompanying validation script uses only synthetic or hand-calculated fixtures. Passing tests is not evidence of clinical validity.')
        st.markdown('**Privacy:** Public uploads are sent to the hosting server. Use fictional, openly licensed non-sensitive or otherwise authorized non-sensitive data only. Do not upload patient-level records (even if de-identified), restricted registry data, confidential material or personal identifiers. This app intentionally does not write uploaded files to disk or use shared data caches; hosting infrastructure and session retention are outside this guarantee. Close the session after use. Use an approved local environment for restricted studies.')
        st.markdown('**Local setup:** from the project folder, activate the existing Python environment and run:')
        st.code('python -m streamlit run app.py --server.address 127.0.0.1 --browser.gatherUsageStats false',language='bash')
        st.markdown('**Validation:** run `python validate_nsurgx.py` from the release folder. Compare study-specific analyses with independent statistical software and review assumptions with a statistician.')
        st.markdown('**Known limits:** independent rows; experimental imputation of continuous predictors only; random-split prediction only; binary 1:1 matching; no Cox regression or clustered models. Basic survival and standalone score ROC remain in v0.1.')
        return
    if workspace=='Research design / sample size':
        research_design_workspace(st,plt,io)
        return
    with st.sidebar:
        st.header('1. Dataset')
        source=st.radio('Choose data',['Synthetic example','Upload CSV / Excel'],key='data_source_v11')
        if source!='Synthetic example':
            st.warning('Files are transmitted to the public hosting server. No patient-level records, even de-identified; no restricted registries, confidential data or personal identifiers. Use only data you may lawfully share with this host.')
            consent=st.checkbox('I confirm this dataset and dictionary are non-sensitive, contain no patient-level or personal information, and I have permission to process them on this public service.',key='public_upload_consent')
            if not consent: st.stop()
            st.caption('CSV (UTF-8) or XLSX values only; 10 MiB/file, 20,000 rows, 500 columns and 1 million cells. No intentional permanent file storage; no guarantee of host retention or security.')
            upload=st.file_uploader('Dataset',type=['csv','xlsx'],key='public_dataset')
            if upload is None: st.stop()
        else: st.caption('Fictional hydrocephalus example, not clinical evidence.')
    du=None; supplied=None
    if source=='Synthetic example':
        path=Path(__file__).with_name('sample_data.csv')
        if not path.exists(): st.error('Missing bundled sample_data.csv.'); st.stop()
        payload=path.read_bytes(); sheet=None
        raw=pd.read_csv(io.BytesIO(payload),keep_default_na=False,na_values=[''])
    else:
        try:
            payload=upload.getvalue(); sheets=upload_sheets(payload,upload.name)
            with st.sidebar:
                sheet=st.selectbox('Dataset worksheet',sheets,key='dataset_sheet_'+hashlib.sha256(payload).hexdigest()) if sheets else None
            raw=read_public_upload(payload,upload.name,sheet)
        except Exception:
            st.error('Dataset could not be read. Use a UTF-8 CSV with unique headers and equal-width rows, or a values-only XLSX with unique named columns, within the stated limits.'); st.stop()
        with st.sidebar:
            st.header('2. Variable dictionary (optional)')
            st.caption('Use code, label, type; optional missing_codes and applicable_years. No restricted dictionaries.')
            du=st.file_uploader('Dictionary CSV / XLSX',type=['csv','xlsx'],key='public_dictionary')
        if du is not None:
            try:
                db=du.getvalue(); dsheets=upload_sheets(db,du.name)
                with st.sidebar:
                    dsheet=st.selectbox('Dictionary worksheet',dsheets,key='dict_sheet_'+hashlib.sha256(db).hexdigest()) if dsheets else None
                supplied=read_public_upload(db,du.name,dsheet)
                supplied.columns=[str(c).strip().lower() for c in supplied.columns]
                if supplied.columns.duplicated().any(): raise ValueError('Duplicate dictionary headers.')
                dictionary(supplied,list(raw.columns))
            except Exception:
                st.error('Dictionary could not be read or has invalid entries. Use unique code, label, type headers; codes must match dataset columns. Types: continuous, categorical, identifier, exclude or blank.'); st.stop()
    key=hashlib.sha256(payload+str(sheet).encode()+(du.getvalue()+str(dsheet).encode() if du is not None else b'')).hexdigest()
    cols=list(raw.columns)
    default=public_dictionary(raw,supplied,source=='Synthetic example')
    st.subheader('Dataset overview')
    a,b,c=st.columns(3); a.metric('Imported rows',f'{len(raw):,}'); b.metric('Variables',len(cols)); c.metric('Raw blank cells',f'{raw.isna().sum().sum():,}')
    with st.expander('Edit clinical variable labels and types',expanded=source!='Synthetic example' and du is None):
        st.write('Type suggestions are heuristic, not clinical definitions. Edit labels and confirm types using your data dictionary. Separate missing codes or applicable years with |. Leave unknown rules blank. Never assume that 0 or 9 means missing.')
        st.download_button('Download blank / prefilled dictionary CSV',dictionary_csv(default),'nsurgx_dictionary.csv','text/csv')
        editkey='dictionary_'+key+'_'+(hashlib.sha256(du.getvalue()).hexdigest() if du else 'none')
        edited=st.data_editor(default,disabled=['code'],column_config={'type':st.column_config.SelectboxColumn('type',options=['','continuous','categorical','identifier','exclude'])},hide_index=True,width='stretch',key=editkey)
        st.download_button('Save edited dictionary CSV',dictionary_csv(edited),'nsurgx_dictionary_edited.csv','text/csv')
    if source!='Synthetic example':
        st.caption('Dictionary CSV exports prefix spreadsheet-formula-like text with an apostrophe for safety. Review such fields before reuse.')
        review_key=hashlib.sha256((key+edited.to_csv(index=False)).encode()).hexdigest()
        if not st.checkbox('I reviewed the labels, suggested types, missing codes and applicability rules; I confirm that the data are non-sensitive.',key='review_'+review_key): st.stop()
    else: review_key=key
    try: mapping=dictionary(edited,cols)
    except Exception as e: st.error(str(e)); st.stop()
    label=lambda c: f"{mapping.get(c,{}).get('label',c)} [{c}]" if mapping.get(c,{}).get('label',c)!=c else c
    year=None
    if any(m['years'] for m in mapping.values()): year=st.selectbox('Column recording collection year',cols,index=cols.index('year') if 'year' in cols else 0,format_func=label)
    try:
        d,audit=prepare(raw,mapping,year)
    except Exception as e: st.error(str(e)); st.stop()
    if audit['Observed outside declared years'].sum():
        st.error('Observed values conflict with declared collection years. Correct your dictionary before running analyses.')
        st.dataframe(audit.loc[audit['Observed outside declared years']>0],hide_index=True,width='stretch'); st.stop()
    derived_notes=[]; derived_rows=[]; derived_codes=[]; map_summary=None
    allowed=[c for c in cols+derived_codes if mapping.get(c,{}).get('type') not in ('identifier','exclude')]
    confirmed=[c for c in allowed if mapping.get(c,{}).get('type') in ('continuous','categorical')]
    with st.sidebar:
        st.header('3. Define study cohort')
        nfilter=st.number_input('Number of sequential filters',0,8,0,1,key='filter_count_'+review_key)
        flow=[{'Step':'Imported','Rows':len(d),'Removed at step':0}]
        for i in range(int(nfilter)):
            if not allowed or d.empty: break
            col=st.selectbox(f'Filter {i+1} variable',allowed,format_func=label,key=f'fcol{i}')
            op=st.selectbox('Rule',['Include selected','Exclude selected','Numeric range','Nonmissing','Missing'],key=f'fop{i}')
            values=[]
            if op in ('Include selected','Exclude selected'):
                lv=list(pd.unique(d[col].dropna()))
                if len(lv)>1000: st.error('Too many levels for this filter; use a range or another variable.'); st.stop()
                values=st.multiselect('Values',lv,format_func=str,key=f'fval{i}_{col}_{op}')
                if not values: st.info('Choose filter values.'); st.stop()
            elif op=='Numeric range':
                nums=numeric(d[col]).dropna()
                if nums.empty: st.error('No numeric values.'); st.stop()
                low=st.number_input('Minimum',value=float(nums.min()),key=f'flo{i}_{col}'); high=st.number_input('Maximum',value=float(nums.max()),key=f'fhi{i}_{col}')
                if low>high: st.error('Minimum must not exceed maximum.'); st.stop()
                values=[low,high]
            old=len(d); d=cohort_filter(d,col,op,values)
            flow.append({'Step':f'{label(col)} | {op} | {values}','Rows':len(d),'Removed at step':old-len(d)})
        st.metric('Eligible rows',f'{len(d):,}')
        st.header('4. Choose analysis')
        mode=st.radio('Analysis',['Missing-data audit','Table 1 / group comparison','Logistic regression','Statistical test guide','Machine learning studio','Propensity score matching'],key='analysis_'+review_key)
    st.subheader('Cohort flow'); flow=pd.DataFrame(flow); st.dataframe(flow,hide_index=True,width='stretch')
    if d.empty: st.warning('No observations match these filters.'); st.stop()
    notes=['Review labels, small cell counts, and exports before sharing.','Research prototype; independently verify outputs.','Original blank cells may include structural missingness. Year applicability uses user-supplied rules.','Filters use AND logic, in the order shown. Exclusion filters also omit missing values. Nonblank text such as NA is preserved unless explicitly mapped as missing.']
    notes+=derived_notes
    tables={'Cohort flow':flow,'Variable dictionary':edited.copy()}; fig=None; writing_context=None; figure_bytes=None
    if derived_rows: tables['Derived checkbox counts']=pd.DataFrame(derived_rows)
    def lv(c): return list(pd.unique(d[c].dropna()))
    def choose_types(options):
        cont=st.multiselect('Continuous variables (confirmed type)',[c for c in options if mapping.get(c,{}).get('type')=='continuous'],format_func=label)
        cat=st.multiselect('Categorical variables (confirmed type)',[c for c in options if mapping.get(c,{}).get('type')=='categorical'],format_func=label)
        return cont,cat
    st.header(mode)
    try:
        if mode=='Propensity score matching':
            propensity_workspace(st,d,confirmed,mapping,label,source,plt,io,flow)
            return
        if mode=='Statistical test guide':
            goal=st.radio('Research question',['Describe one cohort','Compare independent groups','Adjusted association with binary outcome','Time-to-event outcome','Paired or repeated measurements'])
            guide={'Describe one cohort':'Table 1: median and IQR for continuous measures, counts and percentages for categorical measures. Consider means and SD for approximately symmetric variables.', 'Compare independent groups':'Table 1: Mann–Whitney U / Kruskal–Wallis for continuous rank comparisons; chi-square or Fisher exact for categorical comparisons. Rank tests are not necessarily tests of medians. Check independence and sparse cells.', 'Adjusted association with binary outcome':'Logistic regression with prespecified covariates, reference levels, adequate event counts and checks of linearity in log odds, separation, clustering and confounding.', 'Time-to-event outcome':'Kaplan–Meier / log-rank for unadjusted comparisons; Cox regression for adjusted analysis if proportional hazards is appropriate. Not implemented in this workspace; v0.1 has basic Kaplan–Meier.', 'Paired or repeated measurements':'Use paired tests, mixed models or GEE as appropriate. Current workspace assumes independent rows and does not implement these models.'}
            st.info(guide[goal]); st.caption('Guidance only; no automatic verification of design assumptions or selection based on significance.')
            tables['Test guide']=pd.DataFrame([{'Question':goal,'Recommendation':guide[goal]}])
        elif mode=='Missing-data audit':
            _,ca=prepare(raw.loc[d.index],mapping,year)
            st.caption('This raw missingness table uses dictionary year rules only.')
            st.dataframe(ca,hide_index=True,width='stretch'); tables['Missingness']=ca
            if 'year' in cols:
                selected=st.multiselect('Compare missingness by year for selected variables',[c for c in allowed if c in raw.columns],format_func=label)
                if selected:
                    rows=[]
                    for yr,part in raw.loc[d.index].groupby('year',dropna=False):
                        _,a=prepare(part[selected+([year] if year and year not in selected else [])],{c:mapping[c] for c in selected},year)
                        a=a[a.Code.isin(selected)].copy(); a.insert(0,'Year',str(yr)); rows.append(a)
                    yy=pd.concat(rows,ignore_index=True); st.dataframe(yy,hide_index=True,width='stretch'); tables['Missingness by year']=yy
        elif mode=='Table 1 / group comparison':
            if not confirmed: st.info('Confirm clinical variable types in the dictionary above first.'); st.stop()
            group=st.selectbox('Group by (optional)',[None]+[c for c in confirmed if mapping[c]['type']=='categorical' and 2<=d[c].nunique()<=50],format_func=lambda c:'Overall only' if c is None else label(c))
            selected=st.multiselect('Groups to include (2–8)',lv(group),format_func=str) if group else []
            if group and not 2<=len(selected)<=8: st.info('Choose 2–8 groups.'); st.stop()
            cont,cat=choose_types([c for c in confirmed if c!=group])
            if not (cont or cat): st.info('Select variables for Table 1.'); st.stop()
            notes+=['Continuous variables: median [Q1, Q3]; Mann–Whitney U for two groups or Kruskal–Wallis for more. Categorical percentages use nonmissing denominators; Pearson chi-square, Fisher exact for sparse 2×2, no p for other sparse tables. Exploratory unadjusted p-values. Independent rows assumed.','Missing/excluded rows include structural exclusions, unknown applicability and invalid numeric values where relevant. Group-missing or unselected groups excluded from grouped overall.']
            if group: notes.append(f'Group: {label(group)}; selected: {selected}; grouped N={int(d[group].isin(selected).sum())}; excluded={int((~d[group].isin(selected)).sum())}.')
            t=table1(d,group,selected,cont,cat,label)
            if group and len(selected)==2:
                t=table_effect_sizes(d,group,selected,cont,cat,label,t); notes.append('Signed standardized mean differences (first group minus second): pooled average variance for continuous and level-specific proportions for categorical variables. Not a significance test.')
            st.dataframe(t,hide_index=True,width='stretch'); tables['Table 1']=t
            writing_context={'mode':mode,'group':label(group) if group else None,'levels':selected}
        elif mode=='Machine learning studio':
            writing_context,ml_tables,figure_bytes,ml_notes=prediction_workspace(st,d,confirmed,mapping,label,source,plt,io)
            tables.update(ml_tables); notes.extend(ml_notes)
        else:
            opts=[c for c in confirmed if mapping[c]['type']=='categorical' and 2<=d[c].nunique()<=30]
            if not opts: st.info('Confirm a categorical outcome in the dictionary first.'); st.stop()
            outcome=st.selectbox('Outcome',opts,format_func=label); levels=lv(outcome)
            event=st.selectbox('Event level (e.g. Yes)',levels,format_func=str)
            negative=st.selectbox('Non-event / reference outcome',[v for v in levels if v!=event],format_func=str)
            cont,cat=choose_types([c for c in confirmed if c!=outcome]); refs={}
            for c in cat:
                if not 2<=d[c].nunique()<=30: st.error(f'{label(c)} needs 2–30 levels.'); st.stop()
                refs[c]=st.selectbox(f'Reference for {label(c)}',lv(c),format_func=str,key='ref_'+c)
            if not (cont or cat): st.info('Select exposure and adjustment variables.'); st.stop()
            if not st.checkbox('I have verified outcome coding, reference levels and study design.'): st.stop()
            method=st.radio('Missing predictor strategy',['Complete-case analysis','Multiple imputation (experimental; continuous predictors only)'])
            notes+=[f'Outcome: {label(outcome)}; event={event}; non-event={negative}. Other levels excluded.',f'Continuous predictors: {cont}; categorical reference levels: {refs}. Independent rows assumed; no clustering, penalization or external validation.']
            if method.startswith('Multiple'):
                st.warning('Only continuous predictors are imputed. Missing outcome or categorical predictors are excluded. Never impute structural, ineligible or unknown-applicability values. Derived BMI is not supported by this imputation workflow.')
                if not cont or 'derived_bmi' in cont: st.info('Choose recorded continuous predictors, not derived BMI.'); st.stop()
                # Block variables with declared inapplicable records or documented applicability exclusions unless restricted cohort has only applicable rows.
                for c in cont:
                    if mapping[c]['years'] and not raw.loc[d.index,year].map(token).isin(mapping[c]['years']).all(): st.error(f'{label(c)}: restrict cohort to declared applicable years first.'); st.stop()
                    if (d[c].notna() & numeric(d[c]).isna()).any(): st.error(f'{label(c)}: invalid nonnumeric values; explicitly review and code missing values first.'); st.stop()
                m=st.number_input('Number of imputations',5,50,20,5); cycles=st.number_input('Chained iterations per imputation',2,30,10,1); seed=st.number_input('Random seed',0,2147483647,2026,1)
                if not st.checkbox('I verified all imputed fields are applicable and missing values are genuine, MAR is plausible, and this imputation model is appropriate.'): st.stop()
                if not st.checkbox('Run pooled analysis (may be computationally intensive)'): st.stop()
                from threadpoolctl import threadpool_limits
                with st.spinner('Fitting imputed models…'), threadpool_limits(limits=1):
                    t,meta,warnings,ia=imputed_regression(d,outcome,event,negative,cont,cat,refs,label,int(m),int(cycles),int(seed))
                st.dataframe(ia,hide_index=True,width='stretch'); tables['Imputation audit']=ia
                notes.append('Experimental chained predictive mean matching (5 nearest observed donors where available; posterior normal regression draws), outcome and categorical covariates included as predictors; missing outcome/categorical values excluded. Rubin pooling of log odds with Barnard–Rubin t inference. No automatic convergence diagnostics or MAR verification; independently validate and compare with complete-case analysis.')
                try:
                    cc,cm,cw=regression(d,outcome,event,negative,cont,cat,refs,label); st.subheader('Complete-case sensitivity analysis'); st.dataframe(cc,hide_index=True,width='stretch'); tables['Complete-case sensitivity']=cc; tables['Complete-case sample']=pd.DataFrame([cm]); notes.extend(cw)
                except Exception as exc: st.warning(f'Complete-case sensitivity model unavailable: {exc}'); notes.append(f'Complete-case sensitivity model unavailable: {exc}')
                st.subheader('Pooled logistic regression')
            else:
                t,meta,warnings=regression(d,outcome,event,negative,cont,cat,refs,label)
                notes.append('Complete-case maximum-likelihood logistic regression with Wald 95% CI. No imputation.')
            st.dataframe(t,hide_index=True,width='stretch'); st.dataframe(pd.DataFrame([meta]),hide_index=True,width='stretch')
            tables['Logistic regression']=t; tables['Model sample']=pd.DataFrame([meta])
            if min(meta['Events'],meta['Non-events'])<10*meta['Model degrees of freedom']:
                warnings.append('Few events/non-events relative to model degrees of freedom; estimates may be unreliable.')
            for w in warnings: st.warning(w); notes.append(w)
            if len(t)<=40:
                fig,ax=plt.subplots(figsize=(8,max(2.5,len(t)*.42+1.2))); yy=np.arange(len(t)); orr=t['Adjusted OR'].to_numpy(); lo=t['95% CI lower'].to_numpy(); hi=t['95% CI upper'].to_numpy()
                ax.errorbar(orr,yy,xerr=[orr-lo,hi-orr],fmt='o',capsize=3); ax.axvline(1,color='gray',ls='--'); ax.set_xscale('log'); ax.set_yticks(yy,t['Term']); ax.invert_yaxis(); ax.set_xlabel('Adjusted odds ratio (95% CI)'); fig.tight_layout(); st.pyplot(fig)
                buf=io.BytesIO(); fig.savefig(buf,format='png',dpi=200,bbox_inches='tight'); st.download_button('Download forest plot',buf.getvalue(),'forest_plot.png','image/png'); figure_bytes=buf.getvalue()
            writing_context={'mode':mode,'method':method,'outcome':label(outcome),'event':str(event),'negative':str(negative),'continuous':[label(c) for c in cont],'references':{label(c):str(v) for c,v in refs.items()},'warnings':warnings,'figure':figure_bytes is not None}
        if writing_context is not None:
            with st.expander('Scientific Writing Studio — Methods, Results and Word manuscript',expanded=True):
                st.caption('Deterministic draft from the current analysis. No AI API, no invented clinical facts, no automatic determination of study design or ethics approval. Reopen and regenerate after changing any analysis settings.')
                title=st.text_input('Report title',value='NSurgX statistical report')
                study={}
                if source!='Synthetic example':
                    study['design']=st.text_input('Study design (optional; author-confirmed)')
                    study['source']=st.text_input('Data source and setting (optional; author-confirmed)')
                    study['period']=st.text_input('Study period (optional; author-confirmed)')
                draft=manuscript_draft(writing_context,tables,flow,notes,source=='Synthetic example',study)
                # Key by output and study context so edits cannot silently survive a changed analysis.
                draft_key=hashlib.sha256(repr(draft).encode()).hexdigest()[:16]
                for heading,paras in list(draft.items()):
                    if heading=='Analysis audit notes': continue
                    draft[heading]=st.text_area(heading,value='\n\n'.join(paras),height=220,key='studio_'+heading+'_'+draft_key).split('\n\n')
                st.markdown('**Reporting review — selected STROBE/SAMPL topics**')
                st.caption('Author self-check, not automated compliance certification or the complete STROBE checklist.')
                topics=['Study design, setting, dates and eligibility','Exposure/outcome definitions and coding','Missingness and exclusions, denominators and cohort flow','Statistical methods, reference groups and assumptions','Effect estimates, precision and p-values','Bias, confounding, sensitivity analyses and limitations','Ethics, data-use authorization, funding and disclosures']
                if mode=='Machine learning studio': topics.extend(['Prediction time and predictor availability; no outcome leakage','Training/test separation, internal validation, calibration and external validation needs'])
                checklist=[]
                for i,topic in enumerate(topics):
                    checked=st.checkbox('Reviewed: '+topic,key='studio_review_'+draft_key+'_'+str(i))
                    checklist.append(('Author marked reviewed: ' if checked else 'Needs author review: ')+topic)
                plain=title+'\n\n'+('SIMULATED DATA — DEMONSTRATION ONLY\n\n' if source=='Synthetic example' else 'DRAFT — Verify before publication.\n\n')+'\n\n'.join(h+'\n'+'\n\n'.join(p) for h,p in draft.items())+'\n\nReporting review\n'+'\n'.join(checklist)
                st.download_button('Download manuscript draft (.txt)',plain.encode('utf-8'),'nsurgx_manuscript_draft.txt','text/plain')
                if st.checkbox('Prepare Scientific Writing Studio Word document',key='studio_doc_'+draft_key):
                    word_studio=manuscript_word(title,draft,tables,checklist,figure_bytes,source=='Synthetic example')
                    st.download_button('Download manuscript Word document',word_studio,'nsurgx_manuscript_draft.docx','application/vnd.openxmlformats-officedocument.wordprocessingml.document')
        for note in notes: st.caption(note)
        def safe(v): return spreadsheet_safe(v)
        x=io.BytesIO()
        with pd.ExcelWriter(x,engine='openpyxl') as w:
            for name,t in tables.items():
                cleaned=t.copy()
                for col in cleaned.select_dtypes(include=['object','string']).columns: cleaned[col]=cleaned[col].map(safe)
                cleaned.columns=[safe(c) for c in cleaned.columns]; cleaned.to_excel(w,sheet_name=name[:31],index=False)
            pd.DataFrame({'Notes':[safe(n) for n in notes]}).to_excel(w,sheet_name='Methods',index=False)
        st.download_button('Download Excel results',x.getvalue(),'nsurgx_v11_results.xlsx','application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')
        # Word export is generated only when requested, and omits huge audit tables.
        if st.checkbox('Prepare Word report'):
            doc=Document(); doc.add_heading('NSurgX 1.1 | Research report',0)
            for n in notes: doc.add_paragraph(n)
            for name,t in tables.items():
                doc.add_heading(name,level=1)
                if len(t)>200 or len(t.columns)>10: doc.add_paragraph('See Excel export for the full table.'); continue
                table=doc.add_table(rows=1,cols=len(t.columns)); table.style='Table Grid'
                for cell,col in zip(table.rows[0].cells,t.columns): cell.text=str(col)
                for vals in t.itertuples(index=False,name=None):
                    for cell,v in zip(table.add_row().cells,vals): cell.text='—' if pd.isna(v) else f'{v:.4g}' if isinstance(v,float) else str(v)
            if figure_bytes is not None: doc.add_picture(io.BytesIO(figure_bytes),width=Inches(5.8))
            word=io.BytesIO(); doc.save(word); st.download_button('Download Word report',word.getvalue(),'nsurgx_v11_report.docx','application/vnd.openxmlformats-officedocument.wordprocessingml.document')
    except Exception as e: st.error(f'Analysis could not be completed: {e}')
    finally:
        if fig is not None: plt.close(fig)

if __name__=='__main__': main()

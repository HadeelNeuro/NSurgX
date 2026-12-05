"""Reproducible smoke and numerical regression tests; no real patient data."""
import unittest, io
from pathlib import Path
import numpy as np
import pandas as pd
from docx import Document
import app as a

D=pd.read_csv(Path(__file__).with_name('sample_data.csv'))
label=lambda x:x
class Validation(unittest.TestCase):
    def test_sample(self):
        self.assertEqual(D.shape,(160,8)); self.assertEqual(D.revision.sum(),34)
    def test_bmi(self):
        np.testing.assert_allclose(a.calculate_bmi(pd.Series([70,0]),pd.Series([175,175]),'kg','cm'),[70/1.75**2,np.nan],equal_nan=True)
    def test_checkbox_unknown(self):
        s=pd.Series(['on',None,None,'unexpected']); got=a.checkbox_decode(s,s,pd.Series([True,True,False,True]))
        self.assertEqual(list(got[:2]),['Yes','No']); self.assertTrue(got[2:].isna().all())
        groups=a.previous_surgery_groups(pd.Series(['No','Yes','No','Yes',None]),pd.Series(['No','No','Yes','Yes','No']))
        self.assertEqual(list(groups[:4]),['No previous surgery','Same area only','Different area only','Both areas']); self.assertTrue(pd.isna(groups.iloc[4]))
    def test_year_missingness(self):
        x=pd.DataFrame({'year':[2018,2019,2019],'v':[np.nan,9,1]}); m={'v':{'missing':['9'],'years':['2019']}}
        y,t=a.prepare(x,m,'year'); self.assertEqual(y.v.notna().sum(),1); r=t.loc[t.Code=='v'].iloc[0]; self.assertEqual(r['Outside declared years'],1); self.assertEqual(r['Coded missing (eligible)'],1)
    def test_table(self):
        t=a.table1(D,'infection',[0,1],['age_months'],['revision'],label)
        row=t.loc[(t.Variable=='revision')&(t['Level / summary']=='1')].iloc[0]; self.assertEqual(row['Group 1: 0 (N=122)'],'20 (16.4%)'); self.assertEqual(row['Group 2: 1 (N=38)'],'14 (36.8%)')
        t=a.table_effect_sizes(D,'infection',[0,1],['age_months'],['revision'],label,t); self.assertTrue(t['SMD (first − second)'].notna().any())
    def test_regression(self):
        t,m,w=a.regression(D,'revision',1,0,['age_months'],['sex','prior_shunt','infection'],{'sex':'F','prior_shunt':0,'infection':0},label)
        self.assertEqual(m['Events'],34); self.assertEqual(m['Complete cases'],160); np.testing.assert_allclose(t['Adjusted OR'],[1.0731,.9989,2.6947,3.2611],rtol=.002)
    def test_imputation(self):
        x=D.copy(); x.loc[::7,'age_months']=np.nan
        args=(x,'revision',1,0,['age_months'],['sex','prior_shunt','infection'],{'sex':'F','prior_shunt':0,'infection':0},label)
        t,m,w,audit=a.imputed_regression(*args,m=5,cycles=2,seed=2026); self.assertTrue(np.isfinite(t['Adjusted OR']).all()); self.assertEqual(m['Events'],34)
    def test_prediction(self):
        r=a.prediction_analysis(D,'revision',1,0,['age_months'],['sex','prior_shunt','infection']); self.assertEqual(r['sample'].iloc[0]['Test N'],48); self.assertEqual(r['sample'].iloc[0]['Training N'],112)
        metric=r['metrics'].set_index('Metric').Value; self.assertAlmostEqual(metric['ROC AUC'],.796,places=3); self.assertAlmostEqual(metric['Sensitivity'],.3)
    def test_power(self):
        x=a.design_sample('means',.5,.8,.05,1.,.1); self.assertEqual(x['n1'],64); self.assertEqual(x['n2'],64); self.assertEqual(x['recruit1'],72); self.assertGreaterEqual(x['power'],.8)
        e=a.design_mde('means',64,64); self.assertAlmostEqual(a.design_power('means',e,64,64),.8,places=6)
    def test_diagnostic(self):
        x=a.diagnostic_design(.9,.8,.2,.05,.05); self.assertEqual(x['disease'],139); self.assertEqual(x['nondisease'],246); self.assertEqual(x['total'],695)
    def test_matching(self):
        r=a.propensity_match(D,'prior_shunt',1,0,['age_months'],['sex']); p=r['pairs']; self.assertEqual(len(p),35); self.assertEqual(len(np.unique(p)),70); self.assertTrue((r['distance']<=r['meta']['Logit caliper']+1e-12).all())
        o=a.matched_binary_outcome(D,p,'revision',1,0); self.assertAlmostEqual(o['Matched conditional OR'],1.5); self.assertAlmostEqual(o['Risk difference'],3/35)
        x=pd.DataFrame({'y':[0,0,1,1]}); o=a.matched_binary_outcome(x,np.array([[0,1],[2,3]]),'y',1,0); self.assertEqual(o['Exact McNemar p'],1); self.assertTrue(np.isnan(o['Matched conditional OR']))
    def test_report(self):
        f=pd.DataFrame([{'Step':'Imported','Rows':160,'Removed at step':0}]); t=a.table1(D,None,[],['age_months'],['revision'],label)
        tables={'Table 1':t}; draft=a.manuscript_draft({'mode':'Table 1 / group comparison','group':None},tables,f,[],True)
        self.assertIn('simulated',' '.join(draft['Methods']).lower()); b=a.manuscript_word('Validation demo',draft,tables,['Review'],synthetic=True); self.assertEqual(len(Document(io.BytesIO(b)).tables),1)
if __name__=='__main__': unittest.main(verbosity=2)

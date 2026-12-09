import unittest

import numpy as np

from polarenc.source_domain_analysis import CELLS, SEEDS
from polarenc.source_domain_sst2_eval import STAGES, summarize
from polarenc.yelp_metrics import metrics


class TestPE8XHistoricalTarget(unittest.TestCase):
    def setUp(self):
        self.labels=np.array([0,0,1,1])
        vals={
            'sst2/MB':[-1,1,1,1], 'sst2/SB':[-1,-1,1,1],
            'amazon/MB':[-1,-1,-1,0], 'amazon/SB':[-1,-1,1,0],
        }
        self.scores={s:{i:{a:vals[a] for a in CELLS} for i in SEEDS} for s in STAGES}
        slots=[dict(event=20,pos=10,neg=10,denominator=100)]
        sites={'embed':dict(steps=slots,mode='signed'),'deep':dict(steps=slots,mode='binary')}
        records={a:dict(params=1,sites=sites,nll=metrics(np.array(m), self.labels)['nll'],
                        correct=int(((np.array(m)>0)==self.labels).sum())) for a,m in vals.items()}
        self.rates={s:{i:records.copy() for i in SEEDS} for s in STAGES}
        self.internal={'rates':dict.fromkeys(STAGES,True),'selected_accuracy_readable':True}

    def test_zero_tie_and_fixed_panel_interaction(self):
        r=summarize(self.scores,self.labels,self.rates,self.internal,n_positive=2,n_negative=2)
        self.assertEqual(r['best']['amazon_gap']['mean_pp'],50)
        self.assertEqual(r['best']['interaction']['primary']['interval_pp'],[50,50])
        self.assertEqual(r['best']['positive_discordance_by_seed']['0']['amazon'],{'SB_only':1,'MB_only':0})

    def test_refuses_missing_arm_and_independent_diagnosis_failure(self):
        self.rates['final'][9]['amazon/SB']=dict(self.rates['final'][9]['amazon/SB'],correct=-1)
        with self.assertRaisesRegex(ValueError,'disagree'):
            summarize(self.scores,self.labels,self.rates,self.internal,n_positive=2,n_negative=2)
        del self.scores['best'][9]['amazon/MB']
        with self.assertRaisesRegex(ValueError,'partial'):
            summarize(self.scores,self.labels,self.rates,self.internal,n_positive=2,n_negative=2)

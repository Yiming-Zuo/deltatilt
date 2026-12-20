import numpy as np
import pytest
from deltatilt.physical.calibration import Candidate
from deltatilt.physical.statistics import Interval
from deltatilt.physical.inference import nested_adoption
from deltatilt.physical_workflow import planning_outcome

@pytest.mark.parametrize('failed', ['ss','delta','both'])
def test_failed_fit_skips_planning_and_keeps_valid_nested_fallback(failed):
    candidates={name:Candidate(name,np.zeros(0),status='undecided_all_grid_items_failed' if name in (( 'ss','delta') if failed=='both' else (failed,)) else 'ok') for name in ('base','ss','delta')}
    visited=[]
    for name,c in candidates.items():
        p=planning_outcome(c,lambda name=name: (visited.append(name) or {'status':'ok','n_star':128}))
        assert (p['n_star'] is None)==(c.status!='ok')
    class Joint:
        status='ok'
        timings={}
        def difference_interval(self,a,b):
            assert candidates[a].status=='ok'
            return Interval(-2,-1)
    result=nested_adoption(candidates,Joint())
    expected={'ss':('base','delta'),'delta':('ss','ss'),'both':('base','base')}[failed]
    assert (result['baseline'],result['delta'])==expected
    assert set(visited)=={name for name,c in candidates.items() if c.status=='ok'}
    assert result['costs_retained']

def test_planning_input_error_is_retained_without_replacing_nstar():
    c=Candidate('ss',np.zeros(0))
    def malformed(): raise ValueError('missing fold coefficients')
    result=planning_outcome(c,malformed)
    assert result['n_star'] is None and result['status']=='planning_unresolved'
    assert 'missing fold' in result['reason']

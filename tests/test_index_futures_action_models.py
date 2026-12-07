import numpy as np
import pandas as pd
from evaluate_index_futures_action_models import date_weights,training_rows,weighted_fill,fit_predict
import evaluate_index_futures_action_models as action_models


def sample():
    return pd.DataFrame(dict(date=['20220103','20220103','20220201','20220301'],
        end=['20220201','20220201','20220301','20220401'],x=[1.,2.,3.,4.],
        delta_return=[.01,.02,-.03,.04],delta_dd=[.01,.01,-.02,.01]))


def test_strict_maturity_excludes_cutoff_and_future():
    d=sample();x=training_rows(d,'20220401')
    assert len(x)==3 and x.end.lt('20220401').all()


def test_duplicate_dates_do_not_multiply_weight():
    d=sample();w=date_weights(d,'20220501')
    assert np.isclose(w.sum(),3)
    # Equal-day copies split the day's weight.
    assert w[0]==w[1]
    duplicate=pd.concat([d,d]);u=date_weights(duplicate,'20220501')
    np.testing.assert_allclose(u[:4]*2,w)


def test_weighted_imputation_does_not_follow_duplicate_majority():
    x=np.array([[0.,np.nan],[10.,np.nan],[10.,np.nan]])
    np.testing.assert_array_equal(weighted_fill(x,np.array([.8,.1,.1])),[0.,0.])


def test_test_values_cannot_change_fitted_parameters():
    d=sample();a,p=fit_predict(d,d,['x'],'20220501')
    test=d.copy();test['x']=1e12
    b,q=fit_predict(d,test,['x'],'20220501')
    assert p==q and not np.allclose(a,b)


def test_future_target_mutation_cannot_change_training_predictions():
    d=sample();tr=training_rows(d,'20220401')
    before,_=fit_predict(tr,d,['x'],'20220401')
    future=d.copy();future.loc[future.end.ge('20220401'),['delta_return','delta_dd']]=999
    after,_=fit_predict(training_rows(future,'20220401'),d,['x'],'20220401')
    np.testing.assert_array_equal(before,after)


def test_early_history_expires_in_36_month_window_but_can_enter_60(monkeypatch):
    d=pd.DataFrame(dict(date=['20210501','20211201','20230103'],end=['20210601','20211230','20230201']))
    monkeypatch.setattr(action_models,'LOOKBACK_MONTHS',36)
    assert training_rows(d,'20251231').date.tolist()==['20230103']
    monkeypatch.setattr(action_models,'LOOKBACK_MONTHS',60)
    assert len(training_rows(d,'20251231'))==3

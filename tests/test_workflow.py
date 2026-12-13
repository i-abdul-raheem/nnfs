import numpy as np
import pandas as pd
import pytest
from nnfs.preprocessing import prepare_data
from nnfs.workflow import train_models, original_predictions, predict_dataframe, regression_metrics

@pytest.fixture
def prepared():
    rng = np.random.default_rng(42)
    X = pd.DataFrame({'x': rng.normal(size=120), 'category': ['a','b']*60})
    y = pd.Series(10 + 3*X['x'] + (X['category']=='b').astype(float))
    return X, prepare_data(X, y)

def config(data, grid=False):
    return {'architecture':[data['X_train'].shape[1], 12, 1],
        'training_mode':'grid_mode' if grid else 'single_mode',
        'hyperparameters':{'lr':[0.01,0.02],'epochs':[50],'batch_size':[16]} if grid else {'lr':0.02,'epochs':50,'batch_size':16},
        'early_stopping':{'enabled':False,'patience':1,'min_delta':1.0}}

@pytest.mark.parametrize('grid',[False,True])
def test_training(prepared,grid):
    X,data=prepared
    model,result=train_models(data,config(data,grid))
    assert len(model.train_loss_history)==50
    assert len(result['trials'])==(2 if grid else 1)
    prediction=original_predictions(model,data,data['X_test'])
    assert prediction.shape==(len(data['X_test']),)
    assert np.isfinite(prediction).all()
    assert regression_metrics(data['y_test_raw'],prediction)['RMSE'] < 3
    assert predict_dataframe(model,data,X.iloc[:3]).shape==(3,)
    with pytest.raises(ValueError):
        predict_dataframe(model,data,X[['x']])

def test_single_row_metrics():
    assert np.isnan(regression_metrics([1],[2])['R2'])

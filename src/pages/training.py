import pandas as pd
import streamlit as st
from nnfs.workflow import candidates, train_models
from utils.session_state import invalidate_training

st.title('Model Training')
st.text('Train your custom NumPy neural network and compare validation performance.')
data = st.session_state.get('prepared_data')
config = st.session_state.get('model_config')
if data is None or config is None:
    st.info('Complete preprocessing and save the model configuration first.')
    st.stop()
trials = candidates(config)
c1, c2, c3 = st.columns(3)
c1.metric('Training samples', len(data['X_train']))
c2.metric('Validation samples', len(data['X_val']))
c3.metric('Training configurations', len(trials))
st.code(str(config['architecture']), language='python')
st.dataframe(pd.DataFrame(trials), hide_index=True)
if len(trials) > 30:
    st.warning('Reduce the grid to at most 30 configurations before training.')
if st.button('Start training', type='primary', disabled=not trials or len(trials)>30):
    invalidate_training()
    bar = st.progress(0.0, text='Starting training…')
    def update(i, count, epoch, total, train_loss, val_loss):
        bar.progress(min(1.0, (i + epoch/total)/count),
                     text=f'Model {i+1}/{count} · Epoch {epoch}/{total} · Validation loss {val_loss:.5g}')
    try:
        model, results = train_models(data, config,
            seed=st.session_state['preprocessing_config']['random_state'], on_progress=update)
    except (ValueError, TypeError, FloatingPointError) as exc:
        bar.empty()
        st.error(f'Training failed: {exc}')
    else:
        st.session_state['trained_model'] = model
        st.session_state['training_results'] = results
        st.rerun()
model = st.session_state.get('trained_model')
results = st.session_state.get('training_results')
if model is not None and results is not None:
    st.success('Training completed successfully.')
    c1,c2,c3 = st.columns(3)
    c1.metric('Best validation RMSE', f"{results['validation_rmse']:.4g}")
    c2.metric('Epochs run (best model)', len(model.train_loss_history))
    c3.metric('Training time (best model)', f'{model.train_time:.2f} s')
    st.subheader('Learning curves')
    st.caption('Loss is calculated in the target space used for training.')
    history = pd.DataFrame({'Training loss':model.train_loss_history, 'Validation loss':model.val_loss_history},
                           index=range(1,len(model.train_loss_history)+1))
    history.index.name = 'Epoch'
    st.line_chart(history)
    st.subheader('Best hyperparameters')
    st.json(results['best_params'])
    st.subheader('Trial results (original target units)')
    st.dataframe(results['trials'], hide_index=True)
    st.download_button('Download trial results', results['trials'].to_csv(index=False), 'training_results.csv', 'text/csv')

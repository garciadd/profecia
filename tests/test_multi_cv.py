import copy
import json
from pathlib import Path
import pytest
from profecia.training.config import load_train_config
from profecia.visualization.progress import EpochProgress
from test_splits_and_models import world


def test_override_reads_own_model_parameters_without_rewriting(world):
    before=world.read_bytes()
    base=load_train_config(world)
    rf=load_train_config(world,model_name='RF')
    mlp=load_train_config(world,model_name='MLP')
    assert base==mlp
    assert rf['model']['name']=='RF'
    assert rf['model']['params']['n_estimators']==4
    assert 'hidden_layer_sizes' not in rf['model']['params']
    assert mlp['model']['params']['hidden_layer_sizes']==[8,4]
    assert 'n_estimators' not in mlp['model']['params']
    assert world.read_bytes()==before
    rf['cv']['search_space']['RF']['max_depth'][0]=999
    assert load_train_config(world,model_name='RF')['cv']['search_space']['RF']['max_depth'][0]==2


def test_batch_cannot_reuse_flat_params_of_another_model(world):
    text=world.read_text();a=text.index('[model.params.RF]');b=text.index('[validation]',a)
    world.write_text(text[:a]+'[model.params]\nhidden_layer_sizes=[8]\n'+text[b:])
    assert load_train_config(world)['model']['params']=={'hidden_layer_sizes':[8]}
    with pytest.raises(ValueError,match='flat parameters'):
        load_train_config(world,model_name='RF')


def test_progress_preserves_epochs_and_does_not_clear(capsys):
    view=EpochProgress('TEST',2);view.task(1,'MLP candidate 0')
    capsys.readouterr()
    view.feed('MLP · epoch 1/2 · TRAIN MSE=0.')
    assert capsys.readouterr().out==''
    view.feed('9 | VALIDATION MSE=1.0\n')
    first=capsys.readouterr().out
    view.feed('\x1b[31mMLP · epoch 2/2 · TRAIN MSE=0.8 | VALIDATION MSE=0.9\x1b[0m\r\n')
    second=capsys.readouterr().out
    assert 'epoch 1/2' in first and 'epoch 2/2' not in first
    assert 'epoch 2/2' in second and 'epoch 1/2' not in second
    assert '\r' not in first+second and '\x1b' not in first+second
    view.feed('LSTM 50%|████\n')
    assert capsys.readouterr().out==''
    view.feed('MLP · epoch 3/3 · TRAIN MSE=0.7')
    view.finish()
    assert 'epoch 3/3' in capsys.readouterr().out


def test_notebook_runs_two_models_saves_each_and_resumes(world):
    pytest.importorskip('torch')
    import matplotlib
    matplotlib.use('Agg')
    nb=json.loads((Path(__file__).parents[1]/'notebooks/03_validacion_y_busqueda.ipynb').read_text())
    world.write_text(world.read_text().replace('enabled=false','enabled=true').replace('n_iter=2','n_iter=1').replace('[cv]','[cv]\nmodels=["RF","MLP"]'))
    from profecia.splitting.dataset import prepare_splits
    prepare_splits(load_train_config(world))
    env={}
    for i,cell in enumerate(nb['cells']):
        if cell['cell_type']!='code':continue
        source=''.join(cell['source']).replace('/srv/profecia/config/train.toml',str(world))
        if i==1:source=source.replace('MODELS_TO_RUN = ["MLP"]','MODELS_TO_RUN = ["RF", "MLP"]')
        exec(compile(source,f'notebook_cell_{i}','exec'),env)
    assert len(env['COMPLETED'])==2
    assert env['CONFIGS']['RF']['model']['params']['n_estimators']==4
    assert env['CONFIGS']['MLP']['model']['params']['epochs']==2
    markers=[]
    for model in ['RF','MLP']:
        folder=env['SEARCHES'][(model,'years_03')]
        assert (folder/'selection.json').is_file()
        assert (folder/'ranking.csv').is_file()
        assert json.loads((folder/'metadata.json').read_text())['selected_params']
        markers.extend(folder.glob('candidate_*/fold_*/result.json'))
    before={str(p):p.stat().st_mtime_ns for p in markers}
    # Re-running uses the same identities: no fitting is repeated.
    source=''.join(nb['cells'][9]['source'])
    exec(compile(source,'resume_cell','exec'),env)
    assert before=={str(p):p.stat().st_mtime_ns for p in markers}

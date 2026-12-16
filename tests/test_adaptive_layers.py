"""Layer compatibility, adaptive state recovery, and validation-free final replay."""
from pathlib import Path
import json
import copy
import numpy as np
import pandas as pd
import pytest
from test_splits_and_models import world, change_model


def test_legacy_convlstm_weights_and_outputs_match():
    torch = pytest.importorskip('torch')
    from profecia.models.registry import build, options
    p = options('CONVLSTM', {'hidden_size': 3, 'dropout': 0., 'epochs': 2})
    assert 'num_layers' not in p and 'scheduler' not in p and 'monitor' not in p
    net = build('CONVLSTM', 4, p, 2026).eval()
    state = copy.deepcopy(net.state_dict())
    assert set(state) == {'cell.gates.weight', 'cell.gates.bias', 'head.1.weight', 'head.1.bias'}
    # The original one-layer recurrence, evaluated from its original weight keys.
    x = torch.randn(2, 3, 4, 3, 3)
    h = x.new_zeros((2, 3, 3, 3));c = torch.zeros_like(h)
    for t in range(3):
        gates = torch.nn.functional.conv2d(torch.cat((x[:, t], h), 1), state['cell.gates.weight'], state['cell.gates.bias'], padding=1)
        i, f, o, g = gates.chunk(4, 1)
        c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
        h = torch.sigmoid(o) * torch.tanh(c)
    expected = torch.nn.functional.linear(h[:, :, 1, 1], state['head.1.weight'], state['head.1.bias']).reshape(-1)
    torch.testing.assert_close(net(x), expected, atol=0, rtol=0)
    explicit = build('CONVLSTM', 4, {**p, 'num_layers': 1}, 77).eval()
    explicit.load_state_dict(state, strict=True)
    torch.testing.assert_close(explicit(x), expected, atol=0, rtol=0)


@pytest.mark.parametrize('layers', [2, 3])
def test_stacked_convlstm_trains_every_layer_and_resets_state(layers):
    torch = pytest.importorskip('torch')
    from profecia.models.registry import build
    net = build('CONVLSTM', 4, {'hidden_size': 3, 'num_layers': layers, 'dropout': 0.}, 2026)
    x = torch.randn(2, 3, 4, 3, 3, requires_grad=True)
    out = net(x);assert out.shape == (2,)
    out.square().mean().backward()
    for cell in [net.cell, *net.extra_cells]:
        assert cell.gates.weight.grad is not None
        assert torch.isfinite(cell.gates.weight.grad).all()
        assert cell.gates.weight.grad.abs().sum() > 0
    assert x.grad.abs().sum() > 0
    net.eval()
    first = net(x.detach()).detach();net(torch.randn_like(x))
    torch.testing.assert_close(net(x.detach()), first, atol=0, rtol=0)


@pytest.fixture
def flat_rows():
    rng = np.random.default_rng(42)
    x = rng.normal(size=80).astype('float32')
    frame = pd.DataFrame({'sample_id': np.arange(80), 'pixel_id': np.arange(80),
        'time_index': np.zeros(80, int), 'X': x, 'LAI': (2 + .3*x).astype('float32')})
    return frame.iloc[:60].copy(), frame.iloc[60:].copy(), frame


def controlled_metrics(original, start=0):
    """Different MSE/MAE minima isolate the selected monitor and scheduler state."""
    calls = start
    ma = [.20, .22, .21, .19, .20, .195]
    ms = [.09, .08, .085, .10, .11, .105]
    def metric(y, pred):
        nonlocal calls
        result = original(y, pred)
        if len(y) == 20:
            index = min(calls, len(ma)-1);calls += 1
            result.update(mae=ma[index], mse=ms[index], rmse=float(np.sqrt(ms[index])))
        return result
    return metric


def adaptive_params():
    return dict(hidden_layer_sizes=[4], epochs=6, batch_size=16, threads=1,
        monitor_rows=5, device='cpu', learning_rate=.01, weight_decay=0., patience=20,
        monitor='mae', scheduler={'name': 'plateau', 'factor': .5, 'patience': 0, 'min_lr': 1e-6})


def test_monitor_and_scheduler_resume_exactly(flat_rows, tmp_path, monkeypatch):
    torch = pytest.importorskip('torch')
    from profecia.training import engine
    train, valid, frame = flat_rows;original_metrics = engine.metrics
    p = adaptive_params()
    monkeypatch.setattr(engine, 'metrics', controlled_metrics(original_metrics))
    full, history, summary = engine.fit('MLP', p, 'auto', 2026, ['X'], 'LAI', train, frame, valid, tmp_path/'full')
    assert summary['best_step'] == 4 and summary['monitor_metric'] == 'mae'
    assert history.val_mse.idxmin() + 1 == 2
    np.testing.assert_allclose(history.learning_rate, [.01, .01, .005, .0025, .0025, .00125])
    baseline = torch.load(tmp_path/'full/last.pt', weights_only=False)
    original_replace = engine.os.replace
    def interrupted(source, dest):
        original_replace(source, dest)
        if Path(dest) == tmp_path/'resume/last.pt':
            if torch.load(dest, weights_only=False)['step'] == 3:
                raise RuntimeError('intentional interruption after committed checkpoint')
    with monkeypatch.context() as patch:
        patch.setattr(engine, 'metrics', controlled_metrics(original_metrics))
        patch.setattr(engine.os, 'replace', interrupted)
        with pytest.raises(RuntimeError, match='intentional interruption'):
            engine.fit('MLP', p, 'auto', 2026, ['X'], 'LAI', train, frame, valid, tmp_path/'resume')
    monkeypatch.setattr(engine, 'metrics', controlled_metrics(original_metrics, start=3))
    resumed, rh, rs = engine.fit('MLP', p, 'auto', 2026, ['X'], 'LAI', train, frame, valid, tmp_path/'resume')
    final = torch.load(tmp_path/'resume/last.pt', weights_only=False)
    pd.testing.assert_frame_equal(history, rh, check_exact=True)
    assert final['scheduler'] == baseline['scheduler']
    assert final['optimizer']['param_groups'] == baseline['optimizer']['param_groups']
    for key in baseline['weights']:
        torch.testing.assert_close(final['weights'][key], baseline['weights'][key], atol=0, rtol=0)
    for key in full.model.state_dict():
        torch.testing.assert_close(resumed.model.state_dict()[key], full.model.state_dict()[key], atol=0, rtol=0)
    # No new settings means the original MSE checkpoint policy.
    monkeypatch.setattr(engine, 'metrics', controlled_metrics(original_metrics))
    legacy = {k:v for k,v in p.items() if k not in ['monitor', 'scheduler']}
    _, _, result = engine.fit('MLP', legacy, 'auto', 2026, ['X'], 'LAI', train, frame, valid, tmp_path/'legacy')
    assert result['best_step'] == 2 and result['monitor_metric'] == 'mse'


def test_replay_needs_no_validation_or_test(flat_rows, tmp_path):
    pytest.importorskip('torch')
    from profecia.training.engine import fit
    train, valid, frame = flat_rows
    p = adaptive_params();p.update(epochs=3, lr_schedule=[.01, .003, .001])
    _, h, summary = fit('MLP', p, 'auto', 2026, ['X'], 'LAI', train, frame, work=tmp_path/'replay')
    assert h.val_mae.isna().all()
    assert h.learning_rate.tolist() == p['lr_schedule']
    assert h.next_learning_rate.tolist() == [.003, .001, .001]
    assert summary['learning_rate_policy'] == 'replay'
    p.pop('lr_schedule')
    with pytest.raises(ValueError, match='needs validation'):
        fit('MLP', p, 'auto', 2026, ['X'], 'LAI', train, frame, work=tmp_path/'invalid')


@pytest.mark.parametrize('params', [
    {'num_layers': 0}, {'num_layers': True}, {'num_layers': 1.5},
    {'monitor': 'unknown'}, {'scheduler': False}, {'scheduler': 'cosine'},
    {'scheduler': {'factor': 1}}, {'scheduler': {'factor': float('nan')}},
    {'scheduler': {'patience': -1}}, {'scheduler': {'patience': True}},
    {'scheduler': {'min_lr': -.1}}, {'scheduler': {'min_lr': 1.}},
    {'scheduler': {'misspelled': 1}}, {'scheduler': {'name':'none','factor':.5}},
    {'lr_schedule': []}, {'lr_schedule': [True]*80}, {'lr_schedule': [.001]*2},
])
def test_invalid_policies_fail_before_training(params):
    from profecia.models.registry import options
    with pytest.raises(ValueError):
        options('CONVLSTM', params)


def test_cv_selection_replays_a_real_fold_into_final_training(world):
    pytest.importorskip('torch')
    from profecia.splitting.dataset import prepare_splits
    from profecia.training.workflow import plan_search, select_best, train_final
    cfg = change_model(world, 'MLP');cfg['cv'].update(enabled=True, n_iter=1)
    cfg['model']['params'].update(epochs=4, monitor='mae', device='cpu',
        scheduler={'name':'plateau', 'patience':0, 'min_lr':1e-6})
    root = prepare_splits(cfg);search, _ = plan_search(cfg, root, 'years_03')
    # Source result fixtures model folds with distinct durations and actual LR traces.
    for fold, step, rates in [(1, 2, [.001,.001,.0005,.0005]), (2, 4, [.001,.0005,.00025,.00025])]:
        folder=search/f'candidate_000/fold_{fold:02d}';folder.mkdir(parents=True)
        (folder/'result.json').write_text(json.dumps({'best_step':step, 'best_at_limit':step==4, 'validation':{'mae':.2}}))
        pd.DataFrame({'step':range(1,5), 'learning_rate':rates}).to_csv(folder/'history.csv',index=False)
    selected=select_best(cfg,root,'years_03')
    assert selected['params']['epochs']==3
    assert selected['learning_rate_schedule_source']['fold']==2
    assert selected['params']['lr_schedule']==[.001,.0005,.00025]
    assert 'MAE' in selected['method']
    final=train_final(cfg,root,'years_03')
    result=json.loads((final/'result.json').read_text())
    assert result['validation_rows']==0 and result['learning_rate_policy']=='replay'
    assert pd.read_csv(final/'history.csv').learning_rate.tolist()==selected['params']['lr_schedule']


def test_manual_selection_and_stacked_model_save_load(world):
    torch=pytest.importorskip('torch')
    from profecia.splitting.dataset import prepare_splits, ExperimentData
    from profecia.training.workflow import train_final
    from profecia.training.inputs import load_fitted
    cfg=change_model(world,'CONVLSTM')
    cfg['model']['params'].update(num_layers=2, epochs=3, device='cpu', monitor='mae',
        scheduler={'name':'plateau','patience':0,'min_lr':1e-6})
    root=prepare_splits(cfg);final=train_final(cfg,root,'years_03')
    record=json.loads((final.parent/'selection.json').read_text())
    assert len(record['params']['lr_schedule'])==record['params']['epochs']
    result=json.loads((final/'result.json').read_text())
    assert result['validation_rows']==0 and result['params']['num_layers']==2
    data=ExperimentData(cfg,root,'years_03');rows=data.rows('TEST').head(4)
    loaded=load_fitted(final/'model','cpu')
    assert len(loaded.model.extra_cells)==1
    assert np.isfinite(loaded.predict(rows,data.frame)).all()
    assert pd.read_csv(final/'history.csv').learning_rate.tolist()==record['params']['lr_schedule']


@pytest.mark.skipif(__import__('importlib').util.find_spec('torch') is None, reason='torch unavailable')
def test_stacked_convlstm_cuda_if_available():
    import torch
    if not torch.cuda.is_available():pytest.skip('Real CUDA GPU required')
    from profecia.models.registry import build
    net=build('CONVLSTM',4,{'hidden_size':3,'num_layers':2},2026).cuda()
    x=torch.randn(2,3,4,3,3,device='cuda',requires_grad=True)
    net(x).square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())

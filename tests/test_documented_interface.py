"""Documentation coverage and shared individual-report defaults."""
from pathlib import Path
import json
import tomllib
import pytest
from profecia.evaluation import individual_report
from profecia.evaluation.saved import load_analysis_config

ROOT = Path(__file__).parents[1]


def leaves(values, prefix=''):
    for key, value in values.items():
        path = f'{prefix}.{key}' if prefix else key
        if isinstance(value, dict):
            yield from leaves(value, path)
        else:
            yield path


def test_every_template_field_has_a_manual_entry():
    manual = (ROOT/'docs/configuration.md').read_text()
    for name in ['paths', 'data', 'train', 'evaluation']:
        fields = list(leaves(tomllib.loads((ROOT/f'config/{name}.toml').read_text())))
        for field in fields:
            assert f'| `{field}` |' in manual


def test_helper_keeps_existing_analysis_defaults(monkeypatch):
    import profecia.evaluation.individual as module
    class Capture:
        def __init__(self, sources, settings, name):
            self.entries = sources
            self.config = load_analysis_config(settings)
    monkeypatch.setattr(module, 'SavedEvaluationSession', Capture)
    session = individual_report('/saved/prediction')
    old = load_analysis_config({'analysis': {'bootstrap_repeats': 0},
        'storage': {'use_tmp_storage': True, 'tmp_storage': '/srv/tmp_analysis'},
        'display': {'save_figures': False}})
    assert {k:v for k,v in session.config.items() if k != 'report'} == old
    alternate = individual_report('/saved/prediction', save_figures=True,
        analysis={'bootstrap_repeats': 20}, storage={'use_tmp_storage': False},
        report={'year_selection': 'even', 'show_baselines': False})
    assert alternate.config['analysis']['bootstrap_repeats'] == 20
    assert alternate.config['analysis']['region_block_side_pixels'] == 10
    assert alternate.config['storage']['use_tmp_storage'] is False
    assert alternate.config['report']['max_years'] == 5
    assert alternate.config['report']['year_selection'] == 'even'
    assert alternate.config['save_figures'] is True


@pytest.mark.parametrize('kwargs', [
    {'analysis': {'bootstraps': 3}}, {'storage': {'local_dir': '/tmp'}},
    {'report': {'years': 5}}, {'report': {'max_years': 0}},
    {'report': {'max_years': True}}, {'report': {'year_selection': 'random'}},
    {'report': {'show_baselines': 1}}, {'save_figures': 1},
])
def test_helper_rejects_mistyped_options_before_reading_sources(kwargs):
    with pytest.raises((ValueError, TypeError)):
        individual_report('/not/read', **kwargs)

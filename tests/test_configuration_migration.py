"""Shared path semantics and safe migration of existing working documents."""
from pathlib import Path
import json
import tomllib
import pytest
from profecia.configuration import load_paths_config, migrate_configuration, dump_toml
from profecia.data.config import load_config, write_data_config
from profecia.training.config import load_train_config
from profecia.data.master import build_master_table
from profecia.data.inspection import variable_array
import numpy as np


def test_data_dictionary_roundtrip_includes_annual_rules(project):
    document=tomllib.loads(project['config'].read_text())
    document['aggregation']={'annual':{'TP':'sum','SSRD':'sum'}}
    saved=write_data_config(document,project['root']/'generated.toml')
    cfg=load_config(saved)
    assert cfg.variables==('LAI','T2M','TP','SSRD','NDEP')
    assert cfg.predictors==('T2M','TP','SSRD','NDEP')
    assert cfg.annual_rules['TP']=='sum'


@pytest.mark.parametrize('key',['data_dir','processed_base_dir','tmp_storage'])
def test_storage_roots_must_be_absolute(project,key):
    path=project['root']/'paths.toml';document=tomllib.loads(path.read_text())
    document['paths'][key]='relative/path';path.write_text(dump_toml(document))
    with pytest.raises(ValueError,match='absolute'):load_paths_config(path)


def test_target_is_separate_and_repeated_target_is_rejected(project):
    p=project['config'];text=p.read_text();p.write_text(text.replace('predictor_names=[','predictor_names=["LAI",'))
    with pytest.raises(ValueError):load_config(p)


def test_migration_preserves_selection_and_backs_up_originals(project):
    modern=load_config(project['config']).selection()
    paths=project['root']/'paths.toml';catalog=tomllib.loads(paths.read_text())
    catalog['paths'].update(project_dir='.',data_dir='raw',processed_base_dir='.',tmp_storage='scratch',model_base_dir='models')
    catalog['aggregation']={'annual':{'TP':'sum','SSRD':'sum'}}
    paths.write_text(dump_toml(catalog))
    data=tomllib.loads(project['config'].read_text());data['data']['variable_names']=['LAI',*data['data'].pop('predictor_names')]
    project['config'].write_text(dump_toml(data))
    old_paths=paths.read_bytes();old_data=project['config'].read_bytes()
    result=migrate_configuration(project['config'])
    assert result['changed'] and len(result['backups'])==2
    backups=[Path(p).read_bytes() for p in result['backups']]
    assert old_paths in backups and old_data in backups
    assert load_config(project['config']).selection()==modern
    assert not migrate_configuration(project['config'])['changed']
    assert 'aggregation' not in tomllib.loads(paths.read_text())


def test_invalid_migration_leaves_pair_unchanged(project):
    paths=project['root']/'paths.toml'
    data=project['config'];data.write_text(data.read_text().replace('data_value_type="real"','data_value_type="climatology"'))
    before=[data.read_bytes(),paths.read_bytes()]
    with pytest.raises(ValueError):migrate_configuration(data)
    assert before==[data.read_bytes(),paths.read_bytes()]
    assert not list(project['root'].glob('*.bak'))


def test_new_transform_identity_distinguishes_historical_definition(project):
    p=project['config']
    for kind,key,value in [('anomaly','anomaly_reference','selected_period_mean'),('trend','trend_definition','change_from_period_start')]:
        p.write_text(p.read_text().replace('data_value_type="real"',f'data_value_type="{kind}"').replace('data_value_type="anomaly"',f'data_value_type="{kind}"'))
        assert load_config(p).selection()[key]==value


def test_legacy_saved_anomaly_reference_remains_readable(project):
    p=project['config'];p.write_text(p.read_text().replace('data_value_type="real"','data_value_type="anomaly"'))
    build_master_table(p,on_event=None)
    root=project['root']/'out';meta=root/'processed/metadata.json'
    expected=variable_array(root,'LAI',restore_real=True).values.copy()
    document=json.loads(meta.read_text());product=document['variables']['LAI']['processing']['preprocess_products']
    product['climatology']=product.pop('mean');meta.write_text(json.dumps(document))
    np.testing.assert_allclose(variable_array(root,'LAI',restore_real=True),expected,equal_nan=True)


@pytest.mark.parametrize('reader', ['training', 'inference'])
def test_shared_path_validation_applies_to_other_stages(project, reader):
    paths=project['root']/'paths.toml';document=tomllib.loads(paths.read_text())
    document['paths']['processed_base_dir']='relative/output'
    paths.write_text(dump_toml(document))
    request=project['root']/'stage.toml'
    request.write_text('[dataset]\npaths_config="paths.toml"\nmaster_dir="out"\n[evaluation]\nsplit_name="fixture"\n' if reader=='inference' else '[dataset]\npaths_config="paths.toml"\nmaster_dir="out"\n')
    if reader=='training':
        call=load_train_config
    else:
        from profecia.inference import load_inference_config
        call=load_inference_config
    with pytest.raises(ValueError,match='absolute'):call(request)


def test_legacy_monthly_anomaly_reference_remains_readable(project):
    # Build period-mean anomalies, then emulate a historical per-month reference
    # whose equal means leave the numerical example unchanged.
    p=project['config'];text=p.read_text().replace('temporal_resolution="annual"','temporal_resolution="monthly"').replace('data_value_type="real"','data_value_type="anomaly"');p.write_text(text)
    build_master_table(p,on_event=None)
    root=project['root']/'out';meta=root/'processed/metadata.json'
    expected=variable_array(root,'LAI',restore_real=True).values.copy()
    document=json.loads(meta.read_text());product=document['variables']['LAI']['processing']['preprocess_products']
    reference=product.pop('mean');array_path=root/'processed'/reference['path']
    a=np.load(array_path);np.save(array_path,np.repeat(a[None],12,axis=0))
    reference['dims']=['month',*reference['dims']];reference['shape']=[12,*reference['shape']]
    product['climatology']=reference;meta.write_text(json.dumps(document))
    np.testing.assert_allclose(variable_array(root,'LAI',restore_real=True),expected,equal_nan=True)

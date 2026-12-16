import json
from pathlib import Path
import shutil
import os
import pytest
from profecia.storage.workspace import copy_file, stage_training_inputs


def test_backup_keeps_open_checkpoint_snapshot(tmp_path,monkeypatch):
    source=tmp_path/'last.pt';destination=tmp_path/'remote/last.pt'
    source.write_bytes(b'old valid checkpoint')
    original=shutil.copyfileobj
    def replaced_while_copying(src,dst,length):
        replacement=tmp_path/'replacement';replacement.write_bytes(b'new checkpoint with a different length')
        os.replace(replacement,source)
        original(src,dst,length)
    monkeypatch.setattr(shutil,'copyfileobj',replaced_while_copying)
    copy_file(source,destination)
    assert destination.read_bytes()==b'old valid checkpoint'
    assert source.read_bytes()==b'new checkpoint with a different length'


def test_staging_uses_manifest_and_active_validation_only(tmp_path):
    root=tmp_path/'main';processed=root/'processed';processed.mkdir(parents=True)
    (processed/'master_table.parquet').write_bytes(b'table')
    split=root/'splits/continents';split.mkdir(parents=True)
    (split/'Africa').mkdir();(split/'Africa/partition.parquet').write_bytes(b'mask')
    (split/'metadata.json').write_text(json.dumps({'hashes':{'Africa/partition.parquet':'test'}}))
    validations=split/'validations';validations.mkdir()
    active=validations/'cv01.parquet';active.write_bytes(b'active')
    (validations/'other.parquet').write_bytes(b'do not transfer')
    dest=tmp_path/'local'
    stage_training_inputs({'master_dir':str(root)},dest,split,active)
    assert (dest/'processed/master_table.parquet').read_bytes()==b'table'
    assert (dest/'splits/continents/Africa/partition.parquet').read_bytes()==b'mask'
    assert (dest/'splits/continents/validations/cv01.parquet').read_bytes()==b'active'
    assert not (dest/'splits/continents/validations/other.parquet').exists()
    # A changed scientific input is recopied even if metadata did not change.
    (processed/'master_table.parquet').write_bytes(b'new table')
    stage_training_inputs({'master_dir':str(root)},dest,split,active)
    assert (dest/'processed/master_table.parquet').read_bytes()==b'new table'


def test_finished_job_skips_input_staging(tmp_path,monkeypatch):
    from profecia.training import runner
    import profecia.storage.workspace as storage
    dest=tmp_path/'final';dest.mkdir();(dest/'result.json').write_text(json.dumps({'job_id':'saved'}))
    def fail(*args,**kwargs):raise AssertionError('Should not stage a finished job')
    monkeypatch.setattr(storage,'stage_training_inputs',fail)
    job={'config':{'master_dir':str(tmp_path)},'directory':str(dest),'job_id':'saved','label':'finished'}
    assert runner._run(job)['status']=='reused'
    job['job_id']='another'
    with pytest.raises(ValueError):runner._run(job)


def test_training_notebook_has_case_outer_loop(tmp_path,monkeypatch):
    import gc
    from profecia.training import workflow
    p=Path(__file__).parents[1]/'notebooks/04_entrenar_modelo.ipynb'
    n=json.loads(p.read_text())
    source=next(''.join(c['source']) for c in n['cells'] if c['cell_type']=='code' and 'from profecia.training.workflow import train_final' in ''.join(c['source']))
    calls=[]
    def fit(cfg,root,case):
        calls.append((cfg['model']['name'],case))
        return tmp_path/case/cfg['model']['name']
    monkeypatch.setattr(workflow,'train_final',fit)
    env=dict(MODELS_TO_RUN=['RF','MLP'],CASES_TO_RUN=['Africa','Asia'],
        CONFIGS={name:{'model':{'name':name}} for name in ['RF','MLP']},SPLITS=tmp_path,gc=gc)
    exec(compile(source,str(p),'exec'),env)
    assert calls==[('RF','Africa'),('MLP','Africa'),('RF','Asia'),('MLP','Asia')]


def test_job_reuses_preverified_validation_hash(tmp_path,monkeypatch):
    from profecia.training import workflow
    def fail(*args,**kwargs):raise AssertionError('Do not read validation twice')
    monkeypatch.setattr(workflow,'sha256_file',fail)
    job=workflow._job({},tmp_path,'Africa',tmp_path,'run',{},'label',
        validation=tmp_path/'mask.parquet',validation_checksum='verified')
    assert job['validation_sha256']=='verified'


def test_completed_final_does_not_reload_master(tmp_path,monkeypatch):
    from profecia.training import workflow,runner
    from profecia.models.registry import options
    root=tmp_path/'run';folder=root/'final';(folder/'model').mkdir(parents=True)
    (folder/'model/model.pt').write_bytes(b'weights');(folder/'metadata.json').write_text('{}')
    params=options('MLP',{'epochs':3,'device':'cpu'})
    config={'training':{'parameter_source':'manual'},'cv':{'enabled':False},'model':{'name':'MLP','params':params}}
    expected=workflow._job(config,tmp_path,'Africa',root,'runid',params,'finished',save_model=True)
    (folder/'result.json').write_text(json.dumps({'job_id':expected['job_id'],'params':params,'model_files':{'model.pt':'existing'}}))
    monkeypatch.setattr(workflow,'training_case',lambda root,case:case)
    monkeypatch.setattr(workflow,'run_directory',lambda *args:(root,'runid',{}))
    def fail(*args,**kwargs):raise AssertionError('Do not reload a finished fit')
    monkeypatch.setattr(workflow,'ExperimentData',fail);monkeypatch.setattr(runner,'run_jobs',fail)
    assert workflow.train_final(config,tmp_path,'Africa')==folder

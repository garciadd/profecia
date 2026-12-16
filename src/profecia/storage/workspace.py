"""Stage shared inputs locally; publish completed products to primary storage."""
from pathlib import Path
from contextlib import contextmanager
import hashlib
import json
import os
import shutil
import tempfile
import warnings


def storage_options(roots):
    """Validate absolute local storage settings, independently of project roots."""
    import tempfile
    from profecia.configuration import absolute_directory
    enabled = roots.get('use_tmp_storage', False)
    if not isinstance(enabled, bool):
        raise ValueError('paths.use_tmp_storage must be true or false')
    value = roots.get('tmp_storage', str(Path(tempfile.gettempdir())/'profecia_work'))
    return dict(use_tmp_storage=enabled, tmp_storage=str(absolute_directory(value, 'paths.tmp_storage')))


def atomic_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name('.'+path.name+'.tmp-'+str(os.getpid()))
    try:
        temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
        os.replace(temp,path)
    finally:
        temp.unlink(missing_ok=True)


def copy_file(source, destination):
    source,destination=Path(source),Path(destination)
    destination.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent,prefix='.copy-',delete=False) as handle:
        temp=Path(handle.name)
    try:
        # A checkpoint may be atomically replaced while its backup is copying.
        # Compare with the open snapshot, not with a newer file at source's path.
        with source.open('rb') as original, temp.open('wb') as copied:
            snapshot = os.fstat(original.fileno())
            shutil.copyfileobj(original, copied, length=1024*1024)
            copied.flush()
            if os.fstat(copied.fileno()).st_size != snapshot.st_size:
                raise OSError('Copied file size differs; local source retained')
            if os.fstat(original.fileno()).st_size != snapshot.st_size:
                raise OSError('Source changed in place during copy; local source retained')
        os.chmod(temp, snapshot.st_mode & 0o777)
        os.utime(temp, ns=(snapshot.st_atime_ns, snapshot.st_mtime_ns))
        os.replace(temp,destination)
        if destination.stat().st_size != snapshot.st_size:
            raise OSError('Published file size differs; local source retained')
    finally:
        temp.unlink(missing_ok=True)


def copy_inputs(source, destination):
    source,destination=Path(source),Path(destination)
    for p in source.rglob('*'):
        if not p.is_file() or any(x.startswith('.') for x in p.relative_to(source).parts):continue
        q=destination/p.relative_to(source)
        if q.is_file() and q.stat().st_size==p.stat().st_size and q.stat().st_mtime_ns==p.stat().st_mtime_ns:continue
        copy_file(p,q)


def local_root(config):
    opts=config.get('storage',{})
    if not opts.get('use_tmp_storage',False):return None
    root=Path(opts['tmp_storage'])
    try:
        root.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryFile(dir=root) as f:f.write(b'probe');f.flush()
    except OSError as e:
        warnings.warn(f'Local workspace unavailable ({e}); using primary storage',RuntimeWarning)
        return None
    key=hashlib.sha256(str(Path(config['master_dir']).resolve()).encode()).hexdigest()[:16]
    return root/key


@contextmanager
def workspace_lock(config):
    import fcntl
    root=local_root(config)
    if root is None:
        yield None;return
    root.mkdir(exist_ok=True)
    with (root/'.lock').open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        try:yield root/'project'
        finally:fcntl.flock(handle,fcntl.LOCK_UN)


def stage_project(config, destination, split_root=None, model_dir=None):
    from profecia.data.layout import project_directory, processed_directory
    primary=project_directory(config['master_dir']);destination=Path(destination)
    copy_inputs(processed_directory(primary),destination/'processed')
    if split_root:
        split_root=Path(split_root).resolve()
        copy_inputs(split_root,destination/split_root.relative_to(primary))
    if model_dir:
        model_dir=Path(model_dir).resolve()
        target=destination/'loaded_models'/hashlib.sha256(str(model_dir).encode()).hexdigest()[:16]
        copy_inputs(model_dir,target)
        return target
    return destination


def translate(value, local, primary):
    if isinstance(value,dict):return {k:translate(v,local,primary) for k,v in value.items()}
    if isinstance(value,list):return [translate(v,local,primary) for v in value]
    if isinstance(value,str) and (value==str(local) or value.startswith(str(local)+'/')):
        return str(primary)+value[len(str(local)):]
    return value


def publish(source, destination, local=None, primary=None, checkpoints_only=False):
    source,destination=Path(source),Path(destination)
    files=[p for p in source.rglob('*') if p.is_file() and '.tmp' not in p.name and not p.name.startswith('.')]
    if checkpoints_only:files=[p for p in files if p.name in ['last.pt','last.joblib']]
    # Completion markers are always written after their dependencies.
    files.sort(key=lambda p:(p.name in ['result.json','evaluation.json'],str(p)))
    for p in files:
        q=destination/p.relative_to(source)
        if p.suffix=='.json' and local is not None:
            atomic_json(q,translate(json.loads(p.read_text()),local,primary))
        else:copy_file(p,q)
    if not checkpoints_only and (source/'result.json').is_file():
        for name in ['last.pt','last.joblib']:(destination/name).unlink(missing_ok=True)


def cleanup_local(config):
    """Explicit cleanup; refuse to discard any fit not published successfully."""
    root=local_root(config)
    if root is None or not root.exists():return False
    from profecia.data.layout import project_directory
    primary=project_directory(config['master_dir'])
    with workspace_lock(config) as project:
        for folder in [p.parent for p in project.rglob('request.json') if 'loaded_models' not in p.relative_to(project).parts]:
            result=folder/'result.json';remote=primary/folder.relative_to(project)/'result.json'
            if not result.is_file() or not remote.is_file():
                raise RuntimeError(f'Unpublished local work retained: {folder}')
            if json.loads(result.read_text())['job_id']!=json.loads(remote.read_text())['job_id']:
                raise RuntimeError('Local and published results differ; local files retained')
        for file in project.glob('evaluations/*/*/*/predictions.parquet'):
            marker=file.parent/'evaluation.json'
            remote=primary/marker.relative_to(project)
            if not marker.is_file() or not remote.is_file():
                raise RuntimeError(f'Unpublished local evaluation retained: {file.parent}')
            if json.loads(marker.read_text())['identity']!=json.loads(remote.read_text())['identity']:
                raise RuntimeError('Local and published evaluations differ; local files retained')
        shutil.rmtree(project,ignore_errors=False) if project.exists() else None
    return True


def stage_training_inputs(config, destination, split_root, validation=None):
    """Copy declared immutable split products, not every CV/model subdirectory.

    File stat comparisons still detect changed inputs. No freshness assumptions
    based only on the parent directory or metadata. No scientific data is cached
    inside the notebook process.
    """
    from profecia.data.layout import project_directory, processed_directory
    primary=project_directory(config['master_dir'])
    destination=Path(destination); split_root=Path(split_root).resolve()
    copy_inputs(processed_directory(primary),destination/'processed')
    target=destination/split_root.relative_to(primary)
    metadata=split_root/'metadata.json'
    info=json.loads(metadata.read_text())
    for relative in info['hashes']:
        rel=Path(relative)
        if rel.is_absolute() or '..' in rel.parts:
            raise ValueError('Invalid split product path')
        source=split_root/rel; output=target/rel
        a=source.stat(); b=output.stat() if output.is_file() else None
        if b is None or (a.st_size,a.st_mtime_ns)!=(b.st_size,b.st_mtime_ns):
            copy_file(source,output)
    copy_file(metadata,target/'metadata.json')
    if validation:
        source=Path(validation).resolve();output=destination/source.relative_to(primary)
        a=source.stat();b=output.stat() if output.is_file() else None
        if b is None or (a.st_size,a.st_mtime_ns)!=(b.st_size,b.st_mtime_ns):
            copy_file(source,output)
    return destination

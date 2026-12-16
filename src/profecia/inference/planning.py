"""Plan sequential inference without loading scientific tables or model weights."""
from pathlib import Path
import json
from profecia.splitting.dataset import verify_splits


def _names(values, field):
    if not isinstance(values, list) or not all(isinstance(v, str) and v for v in values):
        raise ValueError(f'{field} must be a list of names')
    if len(set(values)) != len(values):
        raise ValueError(f'Duplicate names in {field}')
    return values


def _folder(value, field):
    if not isinstance(value, str) or not value or value in ('.', '..') or Path(value).name != value:
        raise ValueError(f'{field} must be a simple folder name')
    return value


def plan_predictions(config):
    """Expand models × selected cases, retaining explicit per-case overrides.

    An empty cases list selects every saved case in that split. The same final
    model can be broadcast to any split; matching the training mode is not required.
    """
    master = Path(config['master_dir'])
    targets = config.get('targets')
    if targets is None:
        targets = [dict(split_name=Path(config['split_root']).name,
                        cases=config.get('cases', []), case_models=config.get('case_models', {}))]
    if not isinstance(targets, list) or not targets:
        raise ValueError('Select at least one evaluation target')
    jobs = []
    outputs = {}
    for target in targets:
        split_name = _folder(target['split_name'], 'split_name')
        metadata = verify_splits(master / 'splits' / split_name)
        cases = _names(target.get('cases', []), 'cases') or list(metadata['cases'])
        unknown = set(cases) - set(metadata['cases'])
        if unknown:
            raise ValueError(f'Unknown cases in {split_name}: {sorted(unknown)}; available: {metadata["cases"]}')
        overrides = target.get('case_models', {})
        unknown = set(overrides) - set(cases)
        if unknown:
            raise ValueError(f'case_models contains unselected cases in {split_name}: {sorted(unknown)}')
        for case in cases:
            models = dict(config.get('models', {}))
            models.update(target.get('models', {}))
            models.update(overrides.get(case, {}))
            if not models:
                raise ValueError(f'No final models selected for {split_name}/{case}')
            for label, directory in models.items():
                _folder(label, 'model label')
                model = Path(directory).expanduser().resolve()
                folder = model / 'model' if (model / 'model').is_dir() else model
                description = json.loads((folder / 'model.json').read_text())
                weights = folder / ('model.pt' if (folder / 'model.pt').is_file() else 'model.joblib')
                for file in (weights, folder / 'scaler.joblib'):
                    if not file.is_file():
                        raise FileNotFoundError(file)
                output = master / 'predictions' / split_name / case / label / _folder(config['name'], 'name')
                key = str(output)
                if key in outputs:
                    if outputs[key] != str(model):
                        raise ValueError(f'Two different models would write to {output}; use distinct model labels')
                    continue
                outputs[key] = str(model)
                jobs.append(dict(split_name=split_name, case=case, model_label=label,
                    family=description['name'], model_dir=str(model), mode=metadata['definition']['split']['mode'],
                    output=str(output)))
    return jobs

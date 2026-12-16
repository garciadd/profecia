import tomllib
from pathlib import Path
import pytest
from profecia.data import load_config, write_data_config, build_master_table


def test_roundtrip_and_same_dataset(project):
    source = project['config']
    settings = tomllib.loads(source.read_text())
    generated = write_data_config(settings, source.with_name('generated.toml'))
    assert load_config(generated).selection() == load_config(source).selection()
    first = build_master_table(source)
    second = build_master_table(generated)
    assert second['dataset_id'] == first['dataset_id']
    assert second['reused'] is True


def test_no_accidental_overwrite_or_invalid_write(project):
    source = project['config']
    original = source.read_bytes()
    settings = tomllib.loads(original.decode())
    with pytest.raises(FileExistsError):
        write_data_config(settings, source)
    settings['data']['start_year'] = 3000
    with pytest.raises(ValueError):
        write_data_config(settings, source, overwrite=True)
    assert source.read_bytes() == original
    absent = source.with_name('invalid.toml')
    with pytest.raises(ValueError):
        write_data_config(settings, absent)
    assert not absent.exists()


def test_explicit_overwrite_and_escaping(project):
    source = project['config']
    settings = tomllib.loads(source.read_text())
    settings['data']['output_dir'] = 'a "quoted" folder'
    settings['data']['paths_config'] = Path(project['root'])/'paths.toml'
    write_data_config(settings, source, overwrite=True)
    assert load_config(source).output_dir.name == 'a "quoted" folder'


def test_english_templates_and_public_import():
    root = Path(__file__).parents[1]
    catalog = tomllib.loads((root/'config/paths.toml').read_text())
    cfg = load_config(root/'config/data.toml')
    assert catalog['masks']['landcover']['classes']['20'] == 'Forest'
    assert cfg.excluded_classes['landcover'] == [90, 100]

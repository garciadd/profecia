"""The real-data distribution contains no demo entry points or simulation branches."""
from pathlib import Path
import ast
import importlib.util
import tomllib

ROOT = Path(__file__).parents[1]


def test_demo_entry_points_are_absent():
    for module in ['profecia.evaluation.demo', 'profecia.inference.demo']:
        assert importlib.util.find_spec(module) is None
    assert not (ROOT/'config/demo.toml').exists()
    assert not (ROOT/'notebooks/00_demo_evaluacion.ipynb').exists()
    for path in (ROOT/'src/profecia').rglob('*.py'):
        source = path.read_text()
        assert 'synthetic' not in source
        assert 'SIMULATED' not in source
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                assert 'demo' not in node.name.lower()


def test_remaining_working_configurations_keep_their_values():
    assert {p.stem for p in (ROOT/'config').glob('*.toml')} == {'paths', 'data', 'train', 'evaluation'}
    for path in (ROOT/'config').glob('*.toml'):
        assert tomllib.loads(path.read_text())

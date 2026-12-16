"""One experiment root contains data, partitions, fitting and prediction products."""
from pathlib import Path
import json


def project_directory(path):
    path = Path(path).expanduser().resolve()
    if path.name == "processed" and (path / "metadata.json").is_file():
        return path.parent
    return path


def processed_directory(path):
    path = Path(path).expanduser().resolve()
    if (path / "metadata.json").is_file():
        return path  # Read historical flat layouts in place.
    return path / "processed"

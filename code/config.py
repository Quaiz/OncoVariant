#!/usr/bin/env python
"""
Configuration Loader Module.
Loads configs/config.yaml and parses it into a dot-accessible python object.
"""
import yaml
from pathlib import Path
from types import SimpleNamespace

def dict_to_namespace(d):
    """Recursively convert dictionary to SimpleNamespace for dot notation access."""
    if isinstance(d, dict):
        return SimpleNamespace(**{k: dict_to_namespace(v) for k, v in d.items()})
    elif isinstance(d, list):
        return [dict_to_namespace(i) for i in d]
    else:
        return d

def load_config(config_path: str = "configs/config.yaml") -> SimpleNamespace:
    """Load config file and return dot-accessible config namespace."""
    path = Path(config_path)
    if not path.is_absolute():
        # Resolve path relative to project root (parent of code/ directory)
        project_root = Path(__file__).resolve().parent.parent
        path = project_root / config_path
        
    if not path.exists():
        raise FileNotFoundError(f"Config file not found at: {path}")
        
    with open(path, "r") as f:
        config_dict = yaml.safe_load(f)
        
    return dict_to_namespace(config_dict)

if __name__ == "__main__":
    # Test loading
    print("Testing config loader...")
    config = load_config()
    print(f"Base Directory: {config.paths.base_dir}")
    print(f"Batch Size:     {config.training.batch_size}")
    print(f"LSTM Hidden:    {config.model.lstm_hidden}")
    print("Config loader: SUCCESS!")

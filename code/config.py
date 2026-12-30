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
    project_root = Path(__file__).resolve().parent.parent
    path = Path(config_path)
    if not path.is_absolute():
        # Resolve path relative to project root (parent of code/ directory)
        path = project_root / config_path
        
    if not path.exists():
        raise FileNotFoundError(f"Config file not found at: {path}")
        
    with open(path, "r", encoding="utf-8") as f:
        config_dict = yaml.safe_load(f)

    # Resolve relative base_dir against project root so the repo is portable
    if "paths" in config_dict and "base_dir" in config_dict["paths"]:
        base_dir_path = Path(config_dict["paths"]["base_dir"])
        if not base_dir_path.is_absolute():
            config_dict["paths"]["base_dir"] = str((project_root / base_dir_path).resolve())
        
    return dict_to_namespace(config_dict)

if __name__ == "__main__":
    # Test loading
    print("Testing config loader...")
    config = load_config()
    print(f"Base Directory: {config.paths.base_dir}")
    print(f"Batch Size:     {config.training.batch_size}")
    print(f"LSTM Hidden:    {config.model.lstm_hidden}")
    print("Config loader: SUCCESS!")

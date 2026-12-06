"""Resolve repository-relative paths without embedding a workstation or server root."""
from pathlib import Path
import json
import os
from functools import lru_cache

ROOT = Path(__file__).resolve().parent


@lru_cache(maxsize=65536)
def repository_path(relative):
    """Return an absolute path using optional input/output root overrides."""
    value = str(relative).replace('\\', '/')
    if value.startswith(('D:/', '/home/')):
        raise ValueError('Unconfigured source-machine path: ' + value)
    settings = _settings()
    for prefix, key, env in [('inputs/', 'input_root', 'EO_INPUT_ROOT'),
                             ('outputs/', 'output_root', 'EO_OUTPUT_ROOT')]:
        if value.startswith(prefix):
            base = Path(os.environ.get(env, settings[key])).expanduser()
            if not base.is_absolute():
                base = ROOT / base
            return str((base / value[len(prefix):]).resolve())
    return str((ROOT / value).resolve())


@lru_cache(maxsize=1)
def _settings():
    return json.loads((ROOT / 'paths.json').read_text(encoding='utf-8'))

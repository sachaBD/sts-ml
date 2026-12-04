"""LightSpeed full-run environment with resumable seed-and-prefix snapshots."""
from functools import cache
from importlib.util import module_from_spec, spec_from_file_location
import os
from pathlib import Path
import sysconfig


@cache
def native():
    root = Path(__file__).resolve().parents[2]
    build = root / 'build' / os.environ.get('STSRL_BUILD_DIR', 'main')
    path = build / 'environments/run' / ('_run_env' + sysconfig.get_config_var('EXT_SUFFIX'))
    spec = spec_from_file_location('_run_env', path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

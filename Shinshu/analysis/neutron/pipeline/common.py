"""Helpers shared by pipeline/ and checks/.

- puts mc_study/ on sys.path so that `my_utils` can be imported from any cwd
- loads pipeline/config.yaml and resolves its paths
- finds parquet files of one sample, sorted by seed
"""
import re
import sys
from pathlib import Path

import yaml

NEUTRON_DIR = Path(__file__).resolve().parents[1]   # mc_study/neutron
MC_STUDY_DIR = NEUTRON_DIR.parent                   # mc_study (contains my_utils/)
DEFAULT_CONFIG = Path(__file__).resolve().parent / 'config.yaml'

if str(MC_STUDY_DIR) not in sys.path:
    sys.path.insert(0, str(MC_STUDY_DIR))

PARENT_PDG = {'lambda': 3122, 'gamma': 22, 'neutron': 2112, 'pi0': 111}


def load_config(path=None):
    path = Path(path) if path else DEFAULT_CONFIG
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for key, value in cfg['paths'].items():
        p = Path(value).expanduser()
        cfg['paths'][key] = p if p.is_absolute() else (NEUTRON_DIR / p).resolve()
    return cfg


def iter_samples(cfg, particle=None, energy=None):
    """(particle, energy) pairs: the one given on the command line, or all from the config."""
    if particle and energy:
        yield particle, str(energy)
        return
    for p, energies in cfg['samples'].items():
        if particle and p != particle:
            continue
        for e in energies:
            yield p, str(e)


def seed_of(path):
    """Seed number from 'xxx_seed_2002.edm4hep.root' or 'zdc_neutron_50_200_2002.parquet'."""
    name = Path(path).name
    m = re.search(r'seed_(\d+)', name) or re.search(r'_(\d+)\.parquet$', name)
    return int(m.group(1)) if m else -1


def find_parquet(directory, kind, particle, energy):
    """Files '<kind>_<particle>_<energy>.parquet' or '<kind>_<particle>_<energy>_<seed>.parquet'.

    The match is exact, so energy '50' does NOT pick up '..._50_200_2002.parquet'
    (the original glob '<kind>_<particle>_<energy>*' did).
    """
    pattern = re.compile(rf'^{re.escape(kind)}_{re.escape(particle)}_{re.escape(str(energy))}(_\d+)?\.parquet$')
    files = [f for f in Path(directory).glob(f'{kind}_{particle}_{energy}*.parquet') if pattern.match(f.name)]
    return sorted(files, key=seed_of)


def load_parquet(directory, kind, particle, energy, required=True):
    import awkward as ak
    files = find_parquet(directory, kind, particle, energy)
    if not files:
        if required:
            raise FileNotFoundError(f'No {kind}_{particle}_{energy}[_seed].parquet in {directory}')
        return None, []
    return ak.concatenate([ak.from_parquet(f) for f in files], axis=0), files

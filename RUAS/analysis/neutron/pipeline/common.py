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


# ---------------------------------------------------------------------------
# Geometry constants: read once from DD4hep at production (01_root2parquet.py, eic-shell),
# stored as geometry.yaml next to the sample, read back by the analysis steps.
# ---------------------------------------------------------------------------
GEOMETRY_FILE = 'geometry.yaml'


def geometry_from_dd4hep(compact=None):
    """ZDC constants from the DD4hep geometry used by ddsim. Lengths in mm, angle in rad."""
    import math
    import os
    import dd4hep                                   # only available inside eic-shell
    compact = compact or os.path.expandvars('$DETECTOR_PATH/$DETECTOR_CONFIG.xml')
    if '$' in compact:
        raise RuntimeError('DETECTOR_PATH / DETECTOR_CONFIG not set: source setup.sh inside eic-shell')
    det = dd4hep.Detector.getInstance()
    det.fromXML(compact)
    c = det.constantAsDouble                        # DD4hep internal units: cm, rad
    cm = 10.0
    th = c('ionCrossingAngle')
    r_face = (c('ZDC_WSi_r_pos') - 0.5 * c('ZDC_WSi_z')) * cm   # WSi front face, distance along ZDC axis
    return {
        'Z0': r_face * math.cos(th),                # global z of WSi front face on the ZDC axis
        'X0': r_face * math.sin(th),                # global x of the same point
        'crossing_angle': th,
        'half_x': 0.5 * c('ZDC_WSi_x') * cm,        # WSi half width  (local x)
        'half_y': 0.5 * c('ZDC_WSi_y') * cm,        # WSi half height (y)
        'wsi_face_r': r_face,
        'zdc_r_pos': c('ZDC_r_pos') * cm,           # ZDC reference position (old Shinshu Z0)
        'compact': compact,
    }


def write_geometry(geo, outdir):
    path = Path(outdir) / GEOMETRY_FILE
    with open(path, 'w') as f:
        yaml.safe_dump({k: (float(v) if isinstance(v, (int, float)) else v) for k, v in geo.items()},
                       f, sort_keys=False)
    return path


def load_geometry(sample_dir, override=None):
    """Geometry of a sample: <sample_dir>/geometry.yaml, or an explicit override file. No silent defaults."""
    path = Path(override) if override else Path(sample_dir) / GEOMETRY_FILE
    if not path.exists():
        raise FileNotFoundError(f'{path} not found: rerun 01_root2parquet.py in eic-shell, '
                                f'or pass --geometry <file.yaml>')
    with open(path) as f:
        return yaml.safe_load(f)

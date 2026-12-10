"""Truth-level helpers for Lambda -> n pi0 -> n gamma gamma.

The Lambda flies along the beam line of the ZDC (theta_x = -25 mrad from the IP), so the
decay vertex is fixed by one number, z_vtx. Each daughter is a straight line (neutral) from
the vertex to the ZDC front face (z0 = 35500 mm).

Invariant mass from the 3 daughters, with no pi0 mass constraint:
    p_i = |p_i| * unit(hit_i - vertex),   |p_n| = sqrt(E_n^2 - m_n^2),  |p_gamma| = E_gamma
    M^2 = (sum E)^2 - |sum p|^2
"""
import awkward as ak
import numpy as np
import pyarrow.parquet as pq

#Z0 = 35500.0               # ZDC front face [mm]
#BEAM_SLOPE = np.tan(-0.025)  # x/z of the ZDC axis (Lambda direction)
#X0 = Z0 * BEAM_SLOPE       # ZDC centre at the front face, about -887.6 mm
#HALF = 270.0               # half size of the WSi face [mm] (hits are within |x - X0|, |y| < ~270)

# Geometry: set by init_geometry() from the sample's geometry.yaml (written by 01_root2parquet.py).
# Unset until then, so a missing geometry fails instead of silently using old numbers.
Z0 = BEAM_SLOPE = X0 = HALF_X = HALF_Y = None


def init_geometry(geo):
    """geo: dict from common.load_geometry() / common.geometry_from_dd4hep()."""
    global Z0, BEAM_SLOPE, X0, HALF_X, HALF_Y
    Z0 = float(geo['Z0'])                         # global z of the WSi front face on the ZDC axis [mm]
    BEAM_SLOPE = float(np.tan(geo['crossing_angle']))   # x/z of the ZDC axis
    X0 = Z0 * BEAM_SLOPE                          # x of the ZDC axis at the front face [mm]
    HALF_X = float(geo['half_x'])                 # WSi half width  [mm] (280)
    HALF_Y = float(geo['half_y'])                 # WSi half height [mm] (270)

M_N, M_LAMBDA, M_PI0 = 0.93957, 1.115683, 0.134977
C_MM_PER_NS = 299.792458

CHILD_COLS = ['MCParticles.PDG', 'MCParticles.momentum.x', 'MCParticles.momentum.y', 'MCParticles.momentum.z',
              'MCParticles.vertex.x', 'MCParticles.vertex.y', 'MCParticles.vertex.z',
              'MCParticles.endpoint.z', 'MCParticles.time']


def read_columns(path, columns):
    names = pq.ParquetFile(path).schema_arrow.names
    return ak.from_arrow(pq.read_table(path, columns=[c for c in columns if c in names]))


def lambda_daughters(children):
    """children (from root2parquet.py) -> dict of numpy arrays, one row per event.

    Objects: 0 = neutron, 1 = leading photon, 2 = second photon (photons sorted by energy).
    Each has E, p (3-vector), position on the ZDC front face, slope (dx/dz, dy/dz) and endpoint z.
    """
    pdg = children['MCParticles.PDG']
    p = {c: children[f'MCParticles.momentum.{c}'] for c in 'xyz'}
    pabs = np.sqrt(p['x']**2 + p['y']**2 + p['z']**2)
    is_n, is_g = pdg == 2112, pdg == 22
    # order photons by energy (descending)
    g_order = ak.argsort(ak.where(is_g, pabs, -1.0), axis=1, ascending=False)

    def pick(mask_or_idx, k=0):
        if isinstance(mask_or_idx, int):
            idx = g_order[:, mask_or_idx:mask_or_idx + 1]
        else:
            idx = ak.argmax(mask_or_idx, axis=1, keepdims=True)
        get = lambda a: ak.to_numpy(ak.flatten(a[idx]))
        return {'px': get(p['x']), 'py': get(p['y']), 'pz': get(p['z']), 'p': get(pabs),
                'vx': get(children['MCParticles.vertex.x']), 'vy': get(children['MCParticles.vertex.y']),
                'vz': get(children['MCParticles.vertex.z']), 'endz': get(children['MCParticles.endpoint.z'])}

    objs = [pick(is_n), pick(0), pick(1)]
    out = {'vtx_x': objs[0]['vx'], 'vtx_y': objs[0]['vy'], 'vtx_z': objs[0]['vz']}
    for k, o in enumerate(objs):
        mass = M_N if k == 0 else 0.0
        sx, sy = o['px'] / o['pz'], o['py'] / o['pz']
        out[f'E{k}'] = np.sqrt(o['p']**2 + mass**2)
        out[f'x{k}'] = o['vx'] + (Z0 - o['vz']) * sx      # position on the ZDC front face
        out[f'y{k}'] = o['vy'] + (Z0 - o['vz']) * sy
        out[f'sx{k}'] = sx                                 # slope dx/dz
        out[f'sy{k}'] = sy
        out[f'endz{k}'] = o['endz']
        out[f'p{k}'] = np.stack([o['px'], o['py'], o['pz']], axis=1)
    return out


def in_acceptance(d, half=None):
    """All 3 daughters reach the ZDC front face inside the WSi area (not absorbed / converted before)."""
    ok = np.ones(len(d['E0']), boo  l)
    hx, hy = (HALF_X, HALF_Y) if half is None else (half, half)   # explicit half= still works
    for k in range(3):
        #ok &= (np.abs(d[f'x{k}'] - X0) < half) & (np.abs(d[f'y{k}']) < half) & (d[f'endz{k}'] > Z0 - 100.0)
        ok &= (np.abs(d[f'x{k}'] - X0) < hx) & (np.abs(d[f'y{k}']) < hy) & (d[f'endz{k}'] > Z0 - 100.0)
    return ok


def invariant_mass(E, X, Y, vtx_z, masses=(M_N, 0.0, 0.0)):
    """E, X, Y: arrays (n, 3) = energy and position on the ZDC front face of (n, gamma1, gamma2).
    The vertex is on the Lambda line at vtx_z. Returns (M_Lambda, m_gammagamma)."""
    vx = (vtx_z * BEAM_SLOPE)[:, None]
    dx, dy, dz = X - vx, Y - 0.0, (Z0 - vtx_z)[:, None] * np.ones_like(X)
    norm = np.sqrt(dx**2 + dy**2 + dz**2)
    m = np.asarray(masses)[None, :]
    pabs = np.sqrt(np.clip(E**2 - m**2, 0, None))
    P = np.stack([pabs * dx / norm, pabs * dy / norm, pabs * dz / norm], axis=-1)   # (n, 3, 3)

    def mass(sel):
        Es, Ps = E[:, sel].sum(1), P[:, sel].sum(1)
        return np.sqrt(np.clip(Es**2 - (Ps**2).sum(-1), 0, None))
    return mass([0, 1, 2]), mass([1, 2])


# ------------------------------------------------------------------ truth per sample (graph targets)
def read_events(files, columns, nmax=-1, batch_size=1000):
    """Read some columns of several parquet files, at most nmax events (-1 = all), in batches."""
    out, n = [], 0
    for f in files:
        pf = pq.ParquetFile(f)
        names = pf.schema_arrow.names
        for batch in pf.iter_batches(batch_size=batch_size, columns=[c for c in columns if c in names]):
            out.append(ak.from_arrow(batch))
            n += len(out[-1])
            if 0 <= nmax <= n:
                return ak.concatenate(out)[:nmax]
    return ak.concatenate(out) if out else ak.Array([])


def truth_lambda(children_files, nmax=-1):
    """Per event (n, 3) arrays for objects 0 = n, 1 = leading gamma, 2 = second gamma."""
    d = lambda_daughters(read_events(children_files, CHILD_COLS, nmax))
    #ok = np.stack([(np.abs(d[f'x{k}'] - X0) < HALF) & (np.abs(d[f'y{k}']) < HALF) & (d[f'endz{k}'] > Z0 - 100)
    ok = np.stack([(np.abs(d[f'x{k}'] - X0) < HALF_X) & (np.abs(d[f'y{k}']) < HALF_Y) & (d[f'endz{k}'] > Z0 - 100)
                   for k in range(3)], 1)
    g = lambda key: np.stack([d[f'{key}{k}'] for k in range(3)], 1)
    return {'E': g('E'), 'x': g('x'), 'y': g('y'), 'sx': g('sx'), 'sy': g('sy'), 'ok': ok, 'vtx_z': d['vtx_z']}


def truth_single(parent_files, particle, nmax=-1):
    """Single n -> object 0, single gamma -> object 1; the other objects are empty (ok = False)."""
    cols = ['MCParticles.momentum.x', 'MCParticles.momentum.y', 'MCParticles.momentum.z', 'MCParticles.vertex.x',
            'MCParticles.vertex.y', 'MCParticles.vertex.z', 'MCParticles.endpoint.z']
    a = read_events(parent_files, cols, nmax)
    v = {c.split('.', 1)[1]: ak.to_numpy(ak.firsts(a[c])) for c in cols}
    p = np.sqrt(v['momentum.x']**2 + v['momentum.y']**2 + v['momentum.z']**2)
    mass = M_N if particle == 'neutron' else 0.0
    sx, sy = v['momentum.x'] / v['momentum.z'], v['momentum.y'] / v['momentum.z']
    x = v['vertex.x'] + (Z0 - v['vertex.z']) * sx
    y = v['vertex.y'] + (Z0 - v['vertex.z']) * sy
    k = 0 if particle == 'neutron' else 1
    nev = len(p)
    out = {key: np.zeros((nev, 3)) for key in ('E', 'x', 'y', 'sx', 'sy')}
    out['ok'] = np.zeros((nev, 3), bool)
    out['E'][:, k], out['x'][:, k], out['y'][:, k], out['sx'][:, k], out['sy'][:, k] = np.sqrt(p**2 + mass**2), x, y, sx, sy
    #out['ok'][:, k] = (np.abs(x - X0) < HALF) & (np.abs(y) < HALF) & (v['endpoint.z'] > Z0 - 100)
    out['ok'][:, k] = (np.abs(x - X0) < HALF_X) & (np.abs(y) < HALF_Y) & (v['endpoint.z'] > Z0 - 100)
    out['vtx_z'] = np.full(nev, np.nan)
    return out

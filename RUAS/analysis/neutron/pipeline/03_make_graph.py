"""Step 3: parquet -> graphs + truth for the Lambda GNN (lambda_gnn/train.py). One graph per event.

  1. hits        HCal eDep > 2 MeV, WSi eDep > 0.1 MeV                         (config.yaml: graph)
                 time dt = t - (z - Z0)/c - Z0/c = delay after a light-speed particle from the IP [ns]
                 (the prompt peak is at dt ~ 40 ps, i.e. t_corr ~ Z0/c + 0.04 ns)
                 Z0, X0 (WSi front face on the ZDC axis) and the acceptance half sizes are read from
                 <dir>/geometry.yaml (written by 01_root2parquet.py from DD4hep), or --geometry FILE
  2. detectors   WSi pixel (silicon 1, 7, 13), WSi pad (other silicon), HCal
  3. clustering  per layer: energy-weighted 2D histogram with a FIXED bin width -> Gaussian smoothing
                 -> local maxima at least min_peak_distance apart and above peak_fraction * layer max
                 -> every hit goes to its NEAREST peak (none farther than max_hit_distance),
                 so a hit is in at most one cluster and almost no energy is lost
  4. graph       node = one cluster of one layer
                 edge = clusters in the same layer or in consecutive layers (both directions);
                        WSi layer 13 and HCal layer 1 are consecutive
                 edge_attr = geometry of the pair (pseudo-3D, as in the original make_graph.py), see below
  5. truth       Lambda daughters / single particle, and which daughter each node belongs to

Node features x (16):
    0:3   (mean_x - X0)/100, mean_y/100, (z - Z0)/1000            [mm]
    3     log10(E / GeV)
    4:6   rms_x/10, rms_y/10                                      [mm]
    6     log10(number of hits)
    7:10  detector one-hot (WSi pixel, WSi pad, HCal)
    10    prompt time: energy-weighted mean dt of the hits with dt < 0.5 ns, / 0.1 ns, clipped [-1, 5]
          (no prompt hit: earliest dt)
    11    earliest dt / 0.1 ns, clipped [-1, 5]
    12:16 energy fraction in dt < 0.1, 0.1-0.5, 0.5-2, > 2 ns
Edge features edge_attr (7), for the message j -> i (edge_index = [j, i]), d = node j - node i:
    0:3   dx/100, dy/100, dz/100                                  [mm]
    3     dR/100, R = distance from the ZDC axis                  [mm]
    4:6   atan2(dx, dz), atan2(dy, dz): local direction (same layer: +-pi/2 or 0)
    6     d(prompt time) / 0.1 ns, clipped [-5, 5]
Truth per graph (object 0 = n, 1 = leading gamma, 2 = second gamma; see lambda_truth.py):
    y_lambda (1 Lambda / 0 single), obj_E/x/y/sx/sy (1, 3), obj_ok (1, 3) object reached the WSi face,
    vtx_z (Lambda decay z), beam_E, n_clusters,
    node_obj (nodes,) nearest truth line at the node z, 3 = none (> 40 mm for gamma, > 80 mm for n)

Output: <graph_dir>/<tag>/<particle>_<energy>.pt   (tag default 'main'; lambda_gnn/train.py --data <that dir>)

  python pipeline/03_make_graph.py                                  # all samples, nmax per particle from config
  python pipeline/03_make_graph.py --particle lambda --energy 200 --nmax 1000 --tag test
  python pipeline/03_make_graph.py --time-smear 0.030 --tag smear30  # 30 ps per hit

The original make_graph.py (5 node features, no truth, 15 mm circles) is kept in the parent folder;
its graphs were used by run_gnn.ipynb (single gamma / n study).
"""
import argparse
import time
import zlib
from pathlib import Path

import common
import awkward as ak
import numpy as np
import pyarrow.parquet as pq
import torch
from scipy.ndimage import gaussian_filter, maximum_filter
from torch_geometric.data import Data

import lambda_truth as lt

WSI = 'ZDC_WSi_Hits'
HCAL = 'HcalFarForwardZDCHits'
T0 = None                                   # light from the IP to the ZDC face [ns]; set in main() after lt.init_geometry()
N_FEAT = 16
N_EDGE_FEAT = 7
PROMPT_WINDOW = 0.5                         # ns
TIME_BINS = [0.1, 0.5, 2.0]                 # ns, edges of the energy-fraction bins
N_WSI_LAYERS = 13                           # HCal layer l -> global layer 13 + l


# ---------------------------------------------------------------- 1-2. hits
def hit_columns():
    cols = []
    for prefix, layer_key in ((WSI, 'silicon'), (HCAL, 'layer')):
        cols += [f'{prefix}.{c}' for c in ('eDep', 'time', 'position.x', 'position.y', 'position.z', layer_key)]
    return cols


def iter_zdc(files, nmax, chunk):
    """Yield the zdc events (hit columns only) in chunks of at most `chunk` events, nmax in total (-1 = all)."""
    n = 0
    for f in files:
        for batch in pq.ParquetFile(f).iter_batches(batch_size=chunk, columns=hit_columns()):
            zdc = ak.from_arrow(batch)
            if nmax >= 0:
                zdc = zdc[:nmax - n]
            if len(zdc) == 0:
                return
            n += len(zdc)
            yield zdc


def flat_hits(zdc, det, layer_key, thr, rng, time_smear=0.0, late_cut=None):
    """Hits above threshold, flattened, with per-event offsets. 't' is dt [ns]."""
    keep = zdc[f'{det}.eDep'] > thr
    z = zdc[f'{det}.position.z'][keep]
    cols = {'x': zdc[f'{det}.position.x'][keep], 'y': zdc[f'{det}.position.y'][keep], 'z': z,
            't': zdc[f'{det}.time'][keep] - (z - lt.Z0) / lt.C_MM_PER_NS - T0,
            'e': zdc[f'{det}.eDep'][keep], 'l': zdc[f'{det}.{layer_key}'][keep]}
    counts = ak.to_numpy(ak.num(cols['e']))
    flat = {k: ak.to_numpy(ak.flatten(v)) for k, v in cols.items()}
    if time_smear > 0:                       # sensor time resolution per hit
        flat['t'] = flat['t'] + rng.normal(0.0, time_smear, len(flat['t']))
    if late_cut is not None:                 # drop slow hits before clustering
        sel = flat['t'] <= late_cut
        ev = np.repeat(np.arange(len(counts)), counts)
        counts = np.bincount(ev[sel], minlength=len(counts))
        flat = {k: v[sel] for k, v in flat.items()}
    return np.concatenate([[0], np.cumsum(counts)]), flat


def split_detectors(zdc, gcfg, rng, time_smear, late_cut):
    """[(offsets, flat hits, detector id, global layer offset, clustering config)] for pixel, pad, HCal."""
    off_w, w = flat_hits(zdc, WSI, 'silicon', gcfg['wsi_energy_threshold'], rng, time_smear, late_cut)
    off_h, h = flat_hits(zdc, HCAL, 'layer', gcfg['hcal_energy_threshold'], rng, time_smear, late_cut)
    pix = (w['l'] % 6) == 1
    sub = lambda sel: (np.concatenate([[0], np.cumsum(sel)])[off_w], {k: v[sel] for k, v in w.items()})
    return [(*sub(pix), 0, 0, gcfg['wsi_cluster']), (*sub(~pix), 1, 0, gcfg['wsi_cluster']),
            (off_h, h, 2, N_WSI_LAYERS, gcfg['hcal_cluster'])]


# ---------------------------------------------------------------- 3. clustering
def cluster_layer(h, det_id, glayer, cc):
    """Clusters of one layer: rows [mean_x, mean_y, z, E, rms_x, rms_y, nhits, det, prompt, tmin, 4 fractions, layer]."""
    x, y, e, t = h['x'], h['y'], h['e'], h['t']
    b = cc['bin_mm']
    x0, y0 = x.min() - 2 * b, y.min() - 2 * b
    nx, ny = int((x.max() + 2 * b - x0) // b) + 1, int((y.max() + 2 * b - y0) // b) + 1
    hist, xe, ye = np.histogram2d(x, y, weights=e, bins=[nx, ny], range=[[x0, x0 + nx * b], [y0, y0 + ny * b]])
    sm = gaussian_filter(hist, sigma=1.0)
    size = 2 * int(round(cc['min_peak_distance_mm'] / b)) + 1
    peaks = np.argwhere((sm == maximum_filter(sm, size=size)) & (sm > sm.max() * cc['peak_fraction']))
    px, py = xe[peaks[:, 0]] + b / 2, ye[peaks[:, 1]] + b / 2
    d = np.hypot(x[:, None] - px[None, :], y[:, None] - py[None, :])
    owner = d.argmin(1)
    owner[d.min(1) > cc['max_hit_distance_mm']] = -1
    rows = []
    for k in range(len(peaks)):
        m = owner == k
        if not m.any():
            continue
        w, tk = e[m], t[m]
        mx, my = np.average(x[m], weights=w), np.average(y[m], weights=w)
        prompt = tk < PROMPT_WINDOW
        t_prompt = np.average(tk[prompt], weights=w[prompt]) if prompt.any() else tk.min()
        frac = np.bincount(np.digitize(tk, TIME_BINS), weights=w, minlength=4) / w.sum()
        rows.append([mx, my, h['z'][m].mean(), w.sum(),
                     np.sqrt(np.average((x[m] - mx)**2, weights=w)), np.sqrt(np.average((y[m] - my)**2, weights=w)),
                     m.sum(), det_id, t_prompt, tk.min(), *frac, glayer])
    return rows


def event_clusters(dets, i):
    rows = []
    for off, flat, det_id, layer0, cc in dets:
        sl = slice(off[i], off[i + 1])
        ev = {k: v[sl] for k, v in flat.items()}
        for layer in np.unique(ev['l']):
            m = ev['l'] == layer
            rows.extend(cluster_layer({k: v[m] for k, v in ev.items()}, det_id, layer0 + int(layer), cc))
    return np.array(rows, dtype=np.float64).reshape(-1, 15)


# ---------------------------------------------------------------- 4. graph
def node_features(c):
    f = np.zeros((len(c), N_FEAT), np.float32)
    f[:, 0] = (c[:, 0] - lt.X0) / 100.0
    f[:, 1] = c[:, 1] / 100.0
    f[:, 2] = (c[:, 2] - lt.Z0) / 1000.0
    f[:, 3] = np.log10(np.maximum(c[:, 3], 1e-6))
    f[:, 4], f[:, 5] = c[:, 4] / 10.0, c[:, 5] / 10.0
    f[:, 6] = np.log10(c[:, 6])
    f[np.arange(len(c)), 7 + c[:, 7].astype(int)] = 1.0
    f[:, 10] = np.clip(c[:, 8] / 0.1, -1, 5)
    f[:, 11] = np.clip(c[:, 9] / 0.1, -1, 5)
    f[:, 12:16] = c[:, 10:14]
    return f


def layer_edges(c):
    """All pairs in the same or consecutive (global) layers, both directions, and their edge features."""
    layer = c[:, 14]
    i, j = np.nonzero(np.abs(layer[:, None] - layer[None, :]) <= 1)
    keep = i != j
    i, j = i[keep], j[keep]                         # message j -> i
    dx, dy, dz = c[j, 0] - c[i, 0], c[j, 1] - c[i, 1], c[j, 2] - c[i, 2]
    R = np.hypot(c[:, 0] - lt.X0, c[:, 1])
    attr = np.stack([dx / 100, dy / 100, dz / 100, (R[j] - R[i]) / 100, np.arctan2(dx, dz), np.arctan2(dy, dz),
                     np.clip((c[j, 8] - c[i, 8]) / 0.1, -5, 5)], 1).astype(np.float32)
    return torch.from_numpy(np.stack([j, i]).astype(np.int64)), torch.from_numpy(attr)


def assign_nodes(c, tr):
    """Nearest truth line (object k) at the node z; 3 if none is close enough."""
    dz = c[:, 2] - lt.Z0
    d = np.full((len(c), 3), np.inf)
    for k in range(3):
        if tr['ok'][k]:
            d[:, k] = np.hypot(c[:, 0] - (tr['x'][k] + tr['sx'][k] * dz), c[:, 1] - (tr['y'][k] + tr['sy'][k] * dz))
    lab = d.argmin(1)
    lab[d.min(1) > np.where(lab == 0, 80.0, 40.0)] = 3
    return lab


def make_graph(c, tr, is_lambda, beam_E, vtx_z):
    if len(c) == 0:        # no cluster: one zero node, kept so that the event count is known
        x = torch.zeros((1, N_FEAT))
        ei, ea = torch.zeros((2, 0), dtype=torch.long), torch.zeros((0, N_EDGE_FEAT))
        node_obj = torch.full((1,), 3, dtype=torch.long)
    else:
        x = torch.from_numpy(node_features(c))
        ei, ea = layer_edges(c)
        node_obj = torch.from_numpy(assign_nodes(c, tr))
    f = lambda a: torch.tensor(np.asarray(a, np.float32)).view(1, 3)
    return Data(x=x, edge_index=ei, edge_attr=ea, node_obj=node_obj,
                y_lambda=torch.tensor([1.0 if is_lambda else 0.0]),
                obj_E=f(tr['E']), obj_x=f(tr['x']), obj_y=f(tr['y']), obj_sx=f(tr['sx']), obj_sy=f(tr['sy']),
                obj_ok=torch.tensor(tr['ok']).view(1, 3), vtx_z=torch.tensor([vtx_z], dtype=torch.float32),
                beam_E=torch.tensor([beam_E]), n_clusters=torch.tensor([len(c)]))


def build_sample(pdir, particle, energy, nmax, gcfg, chunk, time_smear=0.0, late_cut=None):
    files = common.find_parquet(pdir, 'zdc', particle, energy)
    if not files:
        raise FileNotFoundError(f'No zdc_{particle}_{energy}[_seed].parquet in {pdir}')
    if particle == 'lambda':
        truth = lt.truth_lambda(common.find_parquet(pdir, 'children', particle, energy), nmax)
    else:
        truth = lt.truth_single(common.find_parquet(pdir, 'parent', particle, energy), particle, nmax)
    beam_E = float(energy) if energy.isdigit() else float('nan')       # '50_200' (uniform sample) -> nan
    rng = np.random.default_rng(zlib.crc32(f'{particle}_{energy}'.encode()))
    graphs, n0 = [], 0
    for zdc in iter_zdc(files, nmax, chunk):
        dets = split_detectors(zdc, gcfg, rng, time_smear, late_cut)
        for i in range(len(zdc)):
            ev = n0 + i
            tr = {k: truth[k][ev] for k in ('E', 'x', 'y', 'sx', 'sy', 'ok')}
            graphs.append(make_graph(event_clusters(dets, i), tr, particle == 'lambda', beam_E, truth['vtx_z'][ev]))
        n0 += len(zdc)
        print(f'  {particle} {energy}: {n0} events', flush=True)
    if n0 != len(truth['E']):
        raise RuntimeError(f'{particle} {energy}: {n0} zdc events but {len(truth["E"])} truth events '
                           '(remake the parquet files with pipeline/01_root2parquet.py)')
    return graphs, files


def main():
    cfg = common.load_config()
    gcfg = cfg['graph']
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--particle')
    ap.add_argument('--energy')
    ap.add_argument('--dir', default=str(cfg['paths']['parquet_dir']), help='parquet directory')
    ap.add_argument('--outdir', default=str(cfg['paths']['graph_dir']))
    ap.add_argument('--tag', default='main', help='output sub-directory: <outdir>/<tag>/')
    ap.add_argument('--nmax', type=int, default=None,
                    help='events per sample, -1 = all (default: graph.nmax of the particle in config.yaml)')
    ap.add_argument('--chunk', type=int, default=1000, help='events read and clustered at a time (memory)')
    ap.add_argument('--time-smear', type=float, default=0.0, help='Gaussian time resolution per hit [ns], e.g. 0.030')
    ap.add_argument('--late-cut', type=float, default=None, help='drop hits later than this dt [ns] before clustering')
    ap.add_argument('--geometry', default=None,
                    help='geometry.yaml to use (default: <dir>/geometry.yaml written by 01_root2parquet.py)')
    args = ap.parse_args()

    # geometry (Z0, X0, acceptance) from the sample itself, not hard-coded
    global T0
    lt.init_geometry(common.load_geometry(args.dir, args.geometry))
    T0 = lt.Z0 / lt.C_MM_PER_NS
    print(f'geometry: Z0={lt.Z0:.1f} mm  X0={lt.X0:.1f} mm  half={lt.HALF_X:.0f}x{lt.HALF_Y:.0f} mm  '
          f'(from {args.geometry or Path(args.dir) / common.GEOMETRY_FILE})', flush=True)

    outdir = Path(args.outdir) / args.tag
    outdir.mkdir(parents=True, exist_ok=True)
    for particle, energy in common.iter_samples(cfg, args.particle, args.energy):
        t0 = time.time()
        nmax = args.nmax if args.nmax is not None else gcfg['nmax'].get(particle, -1)
        graphs, files = build_sample(args.dir, particle, energy, nmax, gcfg, args.chunk, args.time_smear, args.late_cut)
        out = outdir / f'{particle}_{energy}.pt'
        torch.save(graphs, out)
        nodes = np.array([g.num_nodes for g in graphs])
        edges = np.array([g.num_edges for g in graphs])
        ok3 = np.mean([bool(g.obj_ok.all()) for g in graphs])
        print(f'{particle} {energy}: {len(files)} files -> {len(graphs)} graphs, nodes median {np.median(nodes):.0f} '
              f'(max {nodes.max()}), edges median {np.median(edges):.0f}, all 3 objects on ZDC {ok3:.3f} -> {out}  '
              f'[{time.time() - t0:.0f} s]', flush=True)
        del graphs


if __name__ == '__main__':
    main()

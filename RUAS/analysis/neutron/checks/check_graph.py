"""OLD single gamma / n study: check the graphs of the ORIGINAL ../make_graph.py and the teacher labels
(pipeline/02_make_teacher_labels.py) used by run_gnn.ipynb. For the Lambda graphs of
pipeline/03_make_graph.py use lambda_gnn/draw_graph.py and the summary printed by 03_make_graph.py.

Replaces check_pt.py and draw_graph.ipynb. For each sample it prints
  - number of graphs / labels and whether they match (graph i <-> label i)
  - fraction of empty graphs (events with no cluster: 1 zero node, no edge)
  - nodes / edges per graph, feature ranges, parent PDG of the labels
and writes to <check_dir>/graph/:
  - graph_summary_<sample>.png   nodes, edges, node features, label energy
  - graph_event_<sample>_<i>.png r-z display of the first non-empty graphs

Node features are x = [peak_x, peak_y, layer, energy, mean_t]
(draw_graph.ipynb read column 0 as energy; that was wrong).

  python checks/check_graph.py                                       # all samples in config.yaml
  python checks/check_graph.py --particle neutron --energy 50_200 --tag 1000
  python checks/check_graph.py --file graph_data/calo_graph_list_gamma_25.pt
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'pipeline'))
import common  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch_geometric.data import Data  # noqa: E402
from torch.serialization import add_safe_globals  # noqa: E402

add_safe_globals([Data])
FEATURES = ['peak_x [mm]', 'peak_y [mm]', 'layer', 'energy [GeV]', 'mean_t [ns]']


def is_empty(g):
    return g.num_edges == 0 and g.num_nodes == 1 and float(g.x.abs().sum()) == 0.0


def draw_event(g, title, out):
    x = g.x.numpy()
    r = np.hypot(x[:, 0], x[:, 1])
    layer, energy, t = x[:, 2], x[:, 3], x[:, 4]
    fig, ax = plt.subplots(figsize=(9, 5))
    for a, b in g.edge_index.t().numpy():
        ax.plot([layer[a], layer[b]], [r[a], r[b]], color='gray', lw=0.4, alpha=0.4)
    sc = ax.scatter(layer, r, s=20 + 300 * energy / max(energy.max(), 1e-12), c=t, cmap='viridis')
    fig.colorbar(sc, ax=ax, label='mean_t [ns]')
    ax.set_xlabel('layer (WSi silicon 1-13 and HCal 1-64 share this axis)')
    ax.set_ylabel('R = sqrt(x^2 + y^2) [mm]')
    ax.set_title(f'{title}  nodes={g.num_nodes} edges={g.num_edges}  (size=energy, color=time)')
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def check(graph_file, label_file, outdir, name, ndraw):
    graphs = torch.load(graph_file, weights_only=False)
    print(f'\n=== {name}\n  graphs : {graph_file}  ({len(graphs)})')
    labels = None
    if label_file and Path(label_file).exists():
        labels = torch.load(label_file, weights_only=False)
        status = 'OK' if len(labels) == len(graphs) else 'MISMATCH  <-- graph i and label i are not the same event'
        print(f'  labels : {label_file}  ({len(labels)})  {status}')
    else:
        print(f'  labels : not found ({label_file})')

    empty = np.array([is_empty(g) for g in graphs])
    nodes = np.array([g.num_nodes for g in graphs])[~empty]
    edges = np.array([g.num_edges for g in graphs])[~empty]
    print(f'  empty graphs: {empty.sum()} / {len(graphs)} ({100 * empty.mean():.1f} %)')
    if (~empty).any():
        print(f'  nodes/graph : mean {nodes.mean():.1f}, median {np.median(nodes):.0f}, max {nodes.max()}')
        print(f'  edges/graph : mean {edges.mean():.1f}, median {np.median(edges):.0f}, max {edges.max()}')
        feats = torch.cat([g.x for g, e in zip(graphs, empty) if not e]).numpy()
        for k, f in enumerate(FEATURES):
            print(f'  {f:13s}: min {feats[:, k].min():10.4g}  max {feats[:, k].max():10.4g}')
        bad = [i for i, g in enumerate(graphs) if g.edge_index.dim() != 2 or g.edge_attr.dim() != 2]
        if bad:
            print(f'  {len(bad)} graphs have 1-D edge_index/edge_attr (made by the old make_graph.py), e.g. {bad[:5]}')

    if labels is not None:
        pdg = [int(l['pdg'][0]) if len(l['pdg']) else 0 for l in labels]
        vals, cnt = np.unique(pdg, return_counts=True)
        print('  label PDG   : ' + ', '.join(f'{v}: {c}' for v, c in zip(vals, cnt)))

    outdir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 4, figsize=(20, 8))
    axes = axes.ravel()
    axes[0].bar(['non-empty', 'empty'], [(~empty).sum(), empty.sum()])
    axes[0].set_title('graphs')
    if (~empty).any():
        axes[1].hist(nodes, bins=50)
        axes[1].set_title('nodes / graph (non-empty)')
        axes[2].hist(edges, bins=50)
        axes[2].set_title('edges / graph (non-empty)')
        for k in range(5):
            axes[3 + k].hist(feats[:, k], bins=100)
            axes[3 + k].set_title(f'node {FEATURES[k]}')
        axes[6].set_yscale('log')
    fig.suptitle(name)
    fig.tight_layout()
    fig.savefig(outdir / f'graph_summary_{name}.png')
    plt.close(fig)

    drawn = 0
    for i, g in enumerate(graphs):
        if drawn >= ndraw:
            break
        if not is_empty(g):
            draw_event(g, f'{name} event {i}', outdir / f'graph_event_{name}_{i}.png')
            drawn += 1
    print(f'  plots -> {outdir}/graph_*_{name}*.png')


def main():
    cfg = common.load_config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--particle')
    ap.add_argument('--energy')
    ap.add_argument('--tag', default='')
    ap.add_argument('--file', help='check just this graph .pt file')
    ap.add_argument('--graph-dir', default=str(cfg['paths']['graph_dir']))
    ap.add_argument('--teacher-dir', default=str(cfg['paths']['teacher_dir']))
    ap.add_argument('--ndraw', type=int, default=3, help='event displays per sample')
    ap.add_argument('--outdir', default=str(cfg['paths']['check_dir'] / 'graph'), help='where plots go')
    args = ap.parse_args()
    outdir = Path(args.outdir)

    if args.file:
        f = Path(args.file)
        name = f.stem.replace('calo_graph_list_', '')
        check(f, Path(args.teacher_dir) / f'teacher_labels_{name}.pt', outdir, name, args.ndraw)
        return

    suffix = f'_{args.tag}' if args.tag else ''
    for particle, energy in common.iter_samples(cfg, args.particle, args.energy):
        name = f'{particle}_{energy}{suffix}'
        gfile = Path(args.graph_dir) / f'calo_graph_list_{name}.pt'
        if not gfile.exists():
            print(f'\n=== {name}: {gfile} not found')
            continue
        check(gfile, Path(args.teacher_dir) / f'teacher_labels_{name}.pt', outdir, name, args.ndraw)


if __name__ == '__main__':
    main()

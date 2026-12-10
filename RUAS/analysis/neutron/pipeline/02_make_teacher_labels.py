"""OLD single gamma / n study only (run_gnn.ipynb). Not used by the Lambda GNN, whose truth is
stored in the graphs by 03_make_graph.py.

parquet (parent / children) -> teacher labels for run_gnn.ipynb.

Script version of ../get_teacher_label.ipynb. For each event a record
  number_of_particles, pdg, energy, direction_x, direction_y, direction_z, vertex_z
is built from the parent particle (and, for lambda/pi0, also from the children).

Output: <teacher_dir>/teacher_labels_<particle>_<energy>[_<tag>].pt
        <teacher_dir>/children_labels_<particle>_<energy>[_<tag>].pt   (lambda, pi0)

The first `teacher_nmax` events of config.yaml are kept. run_gnn.ipynb pairs label i with graph i of
the ORIGINAL ../make_graph.py (run it with the same number of events).

  python pipeline/02_make_teacher_labels.py                          # all samples in config.yaml
  python pipeline/02_make_teacher_labels.py --particle neutron --energy 50_200 --tag 1000

The sanity-check plots of the notebook are in checks/check_parquet.py.
"""
import argparse
from pathlib import Path

import common
import awkward as ak
import torch


def teacher_labels(truth):
    """Same content as get_teacher_labels() in the notebook, built without a Python loop."""
    return ak.zip({
        'number_of_particles': ak.num(truth['MCParticles.PDG']),
        'pdg':         truth['MCParticles.PDG'],
        'energy':      truth['MCParticles.momentum'],
        'direction_x': truth['MCParticles.direction.x'],
        'direction_y': truth['MCParticles.direction.y'],
        'direction_z': truth['MCParticles.direction.z'],
        'vertex_z':    truth['MCParticles.vertex.z'],
    }, depth_limit=1)


def main():
    cfg = common.load_config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--particle')
    ap.add_argument('--energy')
    ap.add_argument('--dir', default=str(cfg['paths']['parquet_dir']), help='parquet directory')
    ap.add_argument('--outdir', default=str(cfg['paths']['teacher_dir']))
    ap.add_argument('--nmax', type=int, default=cfg['teacher_nmax'], help='events to keep, -1 = all')
    ap.add_argument('--tag', default='', help='suffix for the output name, e.g. 1000')
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    sl = slice(None) if args.nmax < 0 else slice(0, args.nmax)
    suffix = f'_{args.tag}' if args.tag else ''

    for particle, energy in common.iter_samples(cfg, args.particle, args.energy):
        parent, files = common.load_parquet(args.dir, 'parent', particle, energy)
        labels = teacher_labels(parent)[sl]
        out = outdir / f'teacher_labels_{particle}_{energy}{suffix}.pt'
        torch.save(labels, out)
        print(f'{particle} {energy}: {len(files)} files, {len(parent)} events -> {len(labels)} labels -> {out}')

        if particle in ('lambda', 'pi0'):
            children, _ = common.load_parquet(args.dir, 'children', particle, energy)
            out = outdir / f'children_labels_{particle}_{energy}{suffix}.pt'
            torch.save(teacher_labels(children)[sl], out)
            print(f'  children labels -> {out}')


if __name__ == '__main__':
    main()

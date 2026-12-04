"""Check the parquet files made by step 1 (input of steps 2 and 3).

For each sample it prints
  - files and number of events in truth / parent / zdc (/ children); all must agree,
    because graph i and teacher label i are matched by event index
  - parent particles per event (should be exactly 1) and their PDG
  - events with no ZDC hit at all, and with no hit above the step-3 thresholds
    (these become empty graphs)
  - NaN / inf in the hit columns
and writes to <check_dir>/parquet/:
  - parquet_truth_<sample>.png   parent: hit position at ZDC front, momentum, endpoint z, ...
  - parquet_zdc_<sample>.png     per detector: hits/event, sum eDep, eDep, time, x-y, layer

Only the needed columns are read (with pyarrow), so the multi-GB files in parquet/ are OK.

  python checks/check_parquet.py                                     # all samples in config.yaml
  python checks/check_parquet.py --dir parquet_skimmed --particle neutron --energy 50_200
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'pipeline'))
import common  # noqa: E402

import awkward as ak  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

DETECTORS = {'ZDC_WSi_Hits': 'silicon', 'HcalFarForwardZDCHits': 'layer'}
PARENT_COLS = ['MCParticles.PDG', 'MCParticles.momentum', 'MCParticles.extrapolate.x',
               'MCParticles.extrapolate.y', 'MCParticles.endpoint.z', 'MCParticles.vertex.z']


def read(files, columns, max_events):
    """Concatenate the given columns of several parquet files (column names contain dots)."""
    arrays = []
    for f in files:
        names = pq.ParquetFile(f).schema_arrow.names
        cols = [c for c in columns if c in names]
        arrays.append(ak.from_arrow(pq.read_table(f, columns=cols)))
    out = ak.concatenate(arrays) if arrays else None
    return out if (out is None or max_events < 0) else out[:max_events]


def nrows(files):
    return sum(pq.ParquetFile(f).metadata.num_rows for f in files)


def flat(a):
    return ak.to_numpy(ak.flatten(a, axis=None))


def check(cfg, pdir, particle, energy, max_events, outdir):
    name = f'{particle}_{energy}'
    print(f'\n=== {name}  ({pdir})')
    files = {k: common.find_parquet(pdir, k, particle, energy) for k in ('truth', 'parent', 'zdc', 'children')}
    if not files['zdc']:
        print('  no zdc files, skipped')
        return
    counts = {k: nrows(v) for k, v in files.items() if v}
    print('  files : ' + ', '.join(f'{k} {len(v)}' for k, v in files.items() if v))
    same = len(set(counts.values())) == 1
    print('  events: ' + ', '.join(f'{k} {n}' for k, n in counts.items()) + ('  OK' if same else '  MISMATCH'))

    # ---- parent
    parent = read(files['parent'], PARENT_COLS, max_events)
    npar = ak.to_numpy(ak.num(parent['MCParticles.PDG']))
    vals, cnt = np.unique(npar, return_counts=True)
    print('  parents/event: ' + ', '.join(f'{v}: {c}' for v, c in zip(vals, cnt))
          + ('' if set(vals) == {1} else '  <-- expected exactly 1'))
    pdg, pcnt = np.unique(flat(parent['MCParticles.PDG']), return_counts=True)
    print('  parent PDG   : ' + ', '.join(f'{v}: {c}' for v, c in zip(pdg, pcnt)))
    p = flat(parent['MCParticles.momentum'])
    if len(p):
        print(f'  parent |p|   : {p.min():.1f} - {p.max():.1f} GeV, mean {p.mean():.1f}')

    # ---- zdc
    cols = []
    for det, lkey in DETECTORS.items():
        cols += [f'{det}.{c}' for c in ('eDep', 'time', 'position.x', 'position.y', 'position.z', lkey)]
    zdc = read(files['zdc'], cols, max_events)
    n = len(zdc)
    thr = {'ZDC_WSi_Hits': cfg['graph']['wsi_energy_threshold'],
           'HcalFarForwardZDCHits': cfg['graph']['hcal_energy_threshold']}
    any_hit = np.zeros(n, bool)
    any_above = np.zeros(n, bool)
    for det in DETECTORS:
        e = zdc[f'{det}.eDep']
        any_hit |= ak.to_numpy(ak.num(e)) > 0
        any_above |= ak.to_numpy(ak.sum(e > thr[det], axis=1)) > 0
        for c in ('eDep', 'time', 'position.x', 'position.y', 'position.z'):
            v = flat(zdc[f'{det}.{c}'])
            if len(v) and not np.isfinite(v).all():
                print(f'  {det}.{c}: {np.count_nonzero(~np.isfinite(v))} NaN/inf values')
    print(f'  events with no ZDC hit           : {n - any_hit.sum()} / {n} ({100 * (1 - any_hit.mean()):.1f} %)')
    print(f'  events with no hit above threshold: {n - any_above.sum()} / {n} '
          f'({100 * (1 - any_above.mean()):.1f} %)  -> empty graphs in step 3')

    # ---- plots
    outdir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 5, figsize=(28, 5))
    axes[0].hist2d(flat(parent['MCParticles.extrapolate.x']), flat(parent['MCParticles.extrapolate.y']), bins=100, cmin=1)
    axes[0].set(title='parent position at ZDC front', xlabel='x [mm]', ylabel='y [mm]')
    for ax, c, t in zip(axes[1:], PARENT_COLS[1:2] + PARENT_COLS[4:] + ['nparent'],
                        ['|p| [GeV]', 'endpoint z [mm]', 'vertex z [mm]', 'parents / event']):
        ax.hist(npar if c == 'nparent' else flat(parent[c]), bins=100)
        ax.set(title=t, yscale='log')
    fig.suptitle(f'parent {name}')
    fig.tight_layout()
    fig.savefig(outdir / f'parquet_truth_{name}.png')
    plt.close(fig)

    fig, axes = plt.subplots(2, 6, figsize=(32, 10))
    for row, (det, lkey) in zip(axes, DETECTORS.items()):
        e = zdc[f'{det}.eDep']
        row[0].hist(ak.to_numpy(ak.num(e)), bins=100)
        row[0].set(title=f'{det}: hits / event', yscale='log')
        row[1].hist(ak.to_numpy(ak.sum(e, axis=1)), bins=100)
        row[1].set(title='sum eDep / event [GeV]', yscale='log')
        ev = flat(e)
        row[2].hist(ev[ev > 0], bins=np.logspace(-6, 0, 100))
        row[2].axvline(thr[det], color='r', ls='--', label='step-3 threshold')
        row[2].set(title='eDep / hit [GeV]', xscale='log', yscale='log')
        row[2].legend()
        row[3].hist(flat(zdc[f'{det}.time']), bins=100)
        row[3].set(title='time [ns]', yscale='log')
        row[4].hist2d(flat(zdc[f'{det}.position.x']), flat(zdc[f'{det}.position.y']), bins=100, cmin=1)
        row[4].set(title='hit x-y', xlabel='x [mm]', ylabel='y [mm]')
        row[5].hist(flat(zdc[f'{det}.{lkey}']), bins=np.arange(0.5, 66.5 if lkey == 'layer' else 14.5))
        row[5].set(title=lkey)
    fig.suptitle(f'zdc {name}')
    fig.tight_layout()
    fig.savefig(outdir / f'parquet_zdc_{name}.png')
    plt.close(fig)
    print(f'  plots -> {outdir}/parquet_*_{name}.png')


def main():
    cfg = common.load_config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--particle')
    ap.add_argument('--energy')
    ap.add_argument('--dir', default=str(cfg['paths']['parquet_dir']), help='parquet directory')
    ap.add_argument('--max-events', type=int, default=-1, help='use only the first N events (-1 = all)')
    ap.add_argument('--outdir', default=str(cfg['paths']['check_dir'] / 'parquet'), help='where plots go')
    args = ap.parse_args()
    for particle, energy in common.iter_samples(cfg, args.particle, args.energy):
        check(cfg, args.dir, particle, energy, args.max_events, Path(args.outdir))


if __name__ == '__main__':
    main()

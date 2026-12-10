"""Check edm4hep ROOT files before step 1 (raw simulation output or skimmed files).

Script version of validate.ipynb. For each file it prints
  - the trees and number of events
  - whether every branch needed by step 1 (my_utils/definitions.py) exists
  - ZDC collections found, with hits/event and the fraction of events without hits
  - PDG of the generated particles (generatorStatus == 1)
and writes <check_dir>/root/root_<file>.png (hits/event and sum of energy per collection).

  python checks/check_root.py wsi/neutron_..._seed_2002.edm4hep.root
  python checks/check_root.py wsi/ --max-files 3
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
import uproot  # noqa: E402

from my_utils import definitions as defs  # noqa: E402


def short(name):
    return name.split('/')[-1]


def check(path, outdir):
    print(f'\n=== {path}')
    with uproot.open(path) as f:
        trees = {k.split(';')[0]: f[k] for k in f.keys() if isinstance(f[k], uproot.TTree)}
        for name, t in trees.items():
            print(f'  tree {name}: {t.num_entries} entries, {len(t.keys())} branches')
        if 'events' in trees:
            truth_t = zdc_t = trees['events']
        elif {'truth', 'zdc'} <= set(trees):
            truth_t, zdc_t = trees['truth'], trees['zdc']
        else:
            print('  neither "events" nor "truth"+"zdc": step 1 cannot read this file')
            return

        have = {short(k) for k in truth_t.keys()} | {short(k) for k in zdc_t.keys()}
        missing = [b for b in defs.truth_branches + defs.zdc_branches if b not in have]
        print('  branches needed by step 1: ' + ('all present' if not missing else f'MISSING {missing}'))

        collections = sorted({short(k).split('.')[0] for k in zdc_t.keys()
                              if 'ZDC' in short(k) and short(k).endswith('.cellID')})
        fig, axes = plt.subplots(2, max(len(collections), 1), figsize=(6 * max(len(collections), 1), 9), squeeze=False)
        for i, col in enumerate(collections):
            ekey = next((f'{col}.{e}' for e in ('eDep', 'energy') if f'{col}.{e}' in have), None)
            arr = zdc_t.arrays([f'{col}.cellID'] + ([ekey] if ekey else []), library='ak')
            if arr[f'{col}.cellID'].ndim < 2:      # not a per-hit (jagged) branch
                continue
            nh = ak.to_numpy(ak.num(arr[f'{col}.cellID']))
            print(f'  {col:32s}: hits/event mean {nh.mean():8.1f}, max {nh.max():6d}, '
                  f'no hit in {np.mean(nh == 0) * 100:5.1f} % of events')
            axes[0][i].hist(nh, bins=100)
            axes[0][i].set(title=f'{col}: hits / event', yscale='log')
            if ekey:
                axes[1][i].hist(ak.to_numpy(ak.sum(arr[ekey], axis=1)), bins=100)
                axes[1][i].set(title=f'sum {ekey.split(".")[-1]} / event [GeV]', yscale='log')

        if 'MCParticles.PDG' in have:
            mc = truth_t.arrays(['MCParticles.PDG', 'MCParticles.generatorStatus'], library='ak')
            gen = mc['MCParticles.PDG'][mc['MCParticles.generatorStatus'] == 1]
            vals, cnt = np.unique(ak.to_numpy(ak.flatten(gen)), return_counts=True)
            print('  generated PDG (status 1): ' + ', '.join(f'{v}: {c}' for v, c in zip(vals, cnt)))

    outdir.mkdir(parents=True, exist_ok=True)
    out = outdir / f'root_{Path(path).name.replace(".root", "")}.png'
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    print(f'  plot -> {out}')


def main():
    cfg = common.load_config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('input', help='ROOT file or directory')
    ap.add_argument('--max-files', type=int, default=-1)
    ap.add_argument('--outdir', default=str(cfg['paths']['check_dir'] / 'root'), help='where plots go')
    args = ap.parse_args()
    src = Path(args.input)
    files = sorted(src.rglob('*.root'), key=common.seed_of) if src.is_dir() else [src]
    if args.max_files >= 0:
        files = files[:args.max_files]
    for f in files:
        check(f, Path(args.outdir))


if __name__ == '__main__':
    main()

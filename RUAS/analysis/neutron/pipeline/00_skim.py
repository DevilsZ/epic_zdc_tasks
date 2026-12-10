"""Step 0 (optional): skim edm4hep ROOT files -> small ROOT files with trees 'truth' and 'zdc'.

Same selection as the original ../skim.py (WSi geometry only):
  - keep the branches in my_utils/definitions.py (truth_branches, zdc_branches)
  - add momentum / direction / extrapolated position to the truth
  - keep only MC particles with generatorStatus == 1

Replaces skim.py + loop_skim_wsi.sh: give either one file or a directory.

  python pipeline/00_skim.py --input wsi/neutron_..._seed_2002.edm4hep.root --output skimmed/
  python pipeline/00_skim.py --input wsi/ --output skimmed/
"""
import argparse
from pathlib import Path

import common  # noqa: F401  (sets sys.path for my_utils)
import uproot

from my_utils import definitions as defs
from my_utils import my_cuts


def skim_file(infile, outfile, zdc_front_z):
    with uproot.open(infile) as f:
        tree = f['events']
        truth = tree.arrays(defs.truth_branches, library='ak')
        zdc = tree.arrays(defs.zdc_branches, library='ak')

    truth = my_cuts.add_truth_branches(truth, zdc_front_z, False)
    truth = truth[truth['MCParticles.generatorStatus'] == 1]

    with uproot.recreate(outfile) as out:
        out['truth'] = {k: truth[k] for k in truth.fields}
        out['zdc'] = {k: zdc[k] for k in zdc.fields}


def main():
    cfg = common.load_config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--input', required=True, help='edm4hep ROOT file or directory (searched for *edm4hep.root)')
    ap.add_argument('--output', default=str(cfg['paths']['skim_dir']), help='output directory')
    args = ap.parse_args()

    src = Path(args.input)
    files = sorted(src.rglob('*edm4hep.root')) if src.is_dir() else [src]
    outdir = Path(args.output)
    outdir.mkdir(parents=True, exist_ok=True)
    geo = common.geometry_from_dd4hep() 
    for infile in files:
        outfile = outdir / f'{infile.stem}_skimmed.root'   # xxx.edm4hep.root -> xxx.edm4hep_skimmed.root
        print(f'Skimming: {infile} -> {outfile}')
        #skim_file(infile, outfile, cfg['zdc_front_z'])
        skim_file(infile, outfile, geo['Z0'])
    print('Done.')


if __name__ == '__main__':
    main()

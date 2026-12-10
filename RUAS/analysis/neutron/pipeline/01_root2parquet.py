"""Step 1: edm4hep ROOT (raw or skimmed) -> parquet, one set of files per seed.

Same physics as the original ../root2parquet.py:
  truth    : MCParticles + momentum / direction / extrapolated position at the ZDC front
  parent   : truth with PDG == parent PDG and generatorStatus == 1
  children : (lambda, pi0 only) particles whose vertex is within 0.01 mm of the parent's
             decay point; events are kept only if the decay products match
             definitions.target_pdg_<particle>
  zdc      : WSi + HCal hits with decoded cellIDs (system, layer/silicon, x, y)

Output: <savedir>/{truth,parent,zdc[,children]}_<particle>_<energy>_<seed>.parquet
        <savedir>/geometry.yaml   ZDC constants (Z0 = WSi front face, X0, crossing angle, half sizes)
                                  read from the DD4hep geometry ($DETECTOR_PATH/$DETECTOR_CONFIG);
                                  used by the later steps instead of hard-coded numbers.
                                  One geometry per savedir: a different existing geometry.yaml is an error.

  python pipeline/01_root2parquet.py --dir wsi/ --particle neutron --energy 50_200
  python pipeline/01_root2parquet.py --dir skimmed/ --particle gamma --energy 25_100
  python pipeline/01_root2parquet.py ... --geometry geometry.yaml   # outside eic-shell (no dd4hep)

Changes from the original (results are otherwise identical):
  - the tree layout (raw 'events' or skimmed 'truth'/'zdc') is detected automatically
  - the seed is taken with a regex; the original kept '.edm4hep' in the seed of
    un-skimmed inputs, giving names like truth_x_50_2002.edm4hep.root.parquet
  - --pattern lets you match other file names (or give one file name)
  - default pattern '{particle}_*_{energy}GeV_seed_*': energy 50 no longer also matches 150 GeV
"""
import argparse
import re
from pathlib import Path

import common  # noqa: F401
import awkward as ak
import numpy as np
import uproot

from my_utils import definitions as defs
from my_utils import my_cuts

TARGET_PDG = {
    'lambda': defs.target_pdg_lambda,
    'gamma': defs.target_pdg_photon,
    'neutron': defs.target_pdg_neutron,
    'pi0': defs.target_pdg_pi0,
}


def read_file(path, step_size=1000):
    with uproot.open(path) as f:
        keys = {k.split(';')[0] for k in f.keys()}
    if 'events' in keys:
        truth_tree, zdc_tree = 'events', 'events'
    elif {'truth', 'zdc'} <= keys:
        truth_tree, zdc_tree = 'truth', 'zdc'
    else:
        raise RuntimeError(f'{path}: neither an "events" tree nor "truth"+"zdc" trees ({sorted(keys)})')

    truth = ak.concatenate(list(uproot.iterate({str(path): truth_tree}, filter_name=defs.truth_branches,
                                               library='ak', step_size=step_size)))
    zdc = ak.concatenate(list(uproot.iterate({str(path): zdc_tree}, filter_name=defs.zdc_branches,
                                             library='ak', step_size=step_size)))
    return truth, zdc


def convert(truth, zdc, particle, zdc_front_z):
    parent_pdg = common.PARENT_PDG[particle]
    target_pdg = TARGET_PDG[particle]
    children = None

    truth = my_cuts.add_truth_branches(truth, zdc_front_z, False)
    parent = truth[(truth['MCParticles.PDG'] == parent_pdg) & (truth['MCParticles.generatorStatus'] == 1)]

    if particle in ('lambda', 'pi0'):
        truth['MCParticles.distance_from_SV'] = np.sqrt(
            (truth['MCParticles.vertex.x'] - parent['MCParticles.endpoint.x'][:, 0])**2
            + (truth['MCParticles.vertex.y'] - parent['MCParticles.endpoint.y'][:, 0])**2
            + (truth['MCParticles.vertex.z'] - parent['MCParticles.endpoint.z'][:, 0])**2)
        children = truth[truth['MCParticles.distance_from_SV'] <= 0.01]

        # number of decay products
        mask = ak.num(children['MCParticles.PDG']) == len(target_pdg)
        truth, parent, children, zdc = truth[mask], parent[mask], children[mask], zdc[mask]
        # decay mode
        mask = ak.all(ak.sort(children['MCParticles.PDG'], axis=-1) == ak.Array([sorted(target_pdg)]), axis=-1)
        truth, parent, children, zdc = truth[mask], parent[mask], children[mask], zdc[mask]

    my_cuts.decode_zdc_cellIDs(zdc)
    return truth, parent, children, zdc


def main():
    cfg = common.load_config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dir', default=str(cfg['paths']['raw_dir']), help='input directory')
    ap.add_argument('--particle', required=True, choices=sorted(common.PARENT_PDG))
    ap.add_argument('--energy', required=True, help='energy label used in file names, e.g. 50 or 50_200')
    ap.add_argument('--savedir', default=str(cfg['paths']['parquet_dir']))
    ap.add_argument('--pattern', default='{particle}_*_{energy}GeV_seed_*.edm4hep*.root',
                    help='glob for input files (default: %(default)s)')
    ap.add_argument('--geometry', default=None,
                    help='geometry.yaml to use instead of reading DD4hep (e.g. outside eic-shell)')
    args = ap.parse_args()

    savedir = Path(args.savedir)
    savedir.mkdir(parents=True, exist_ok=True)
    files = sorted(Path(args.dir).glob(args.pattern.format(particle=args.particle, energy=args.energy)),
                   key=common.seed_of)
    print(f'{args.particle} {args.energy} GeV: {len(files)} files in {args.dir}')
    if not files:
        raise SystemExit('No input files found; check --dir / --pattern')

    # ZDC geometry: from DD4hep (same geometry as ddsim) or an explicit file; stored with the sample
    geo = common.load_geometry(None, args.geometry) if args.geometry else common.geometry_from_dd4hep()
    existing = savedir / common.GEOMETRY_FILE
    if existing.exists():
        old = common.load_geometry(savedir)
        diff = [k for k in ('Z0', 'X0', 'crossing_angle', 'half_x', 'half_y')
                if abs(float(old[k]) - float(geo[k])) > 1e-6]
        if diff:
            raise SystemExit(f'{existing} has a different geometry ({diff}); use a new --savedir per geometry')
    common.write_geometry(geo, savedir)
    print(f'geometry: Z0={geo["Z0"]:.1f} mm  X0={geo["X0"]:.1f} mm  angle={geo["crossing_angle"]} rad  '
          f'half={geo["half_x"]:.0f}x{geo["half_y"]:.0f} mm -> {existing}')

    for path in files:
        seed = common.seed_of(path)
        tag = f'{args.particle}_{args.energy}' + (f'_{seed}' if seed >= 0 else '')
        truth, zdc = read_file(path)
        n_in = len(zdc)
        truth, parent, children, zdc = convert(truth, zdc, args.particle, geo['Z0'])

        ak.to_parquet(truth, savedir / f'truth_{tag}.parquet')
        ak.to_parquet(zdc, savedir / f'zdc_{tag}.parquet')
        ak.to_parquet(parent, savedir / f'parent_{tag}.parquet')
        if children is not None:
            ak.to_parquet(children, savedir / f'children_{tag}.parquet')
        print(f'  {path.name}: {n_in} events -> {len(zdc)} kept -> {savedir}/*_{tag}.parquet')


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""
Merge tracker-style ZDC hits (one hit per Geant4 step) into ONE hit per cell.

Input : Shinshu zdc_<particle>_<energy>_<seed>.parquet (from 01_root2parquet.py)
Output: same file name in --outdir, same field names, one entry per (event, cellID),
        so 02/03 pipeline steps run unchanged with  --dir <outdir>.
        truth_/parent_/children_ parquet files and geometry.yaml of the sample are copied alongside.

Per merged cell (collection = ZDC_WSi_Hits, HcalFarForwardZDCHits):
  .eDep          sum of eDep of kept steps
  .time          earliest kept step time            (prompt / leading-edge time)
  .time_wmean    energy-weighted mean time of kept steps
  .position.x/y/z  energy-weighted mean step position (global, mm)
  .center.x/y/z  cell centre (global, mm); per-layer pitch + offset fitted from the data
  .nsteps        number of kept steps in the cell
  .e_late        energy of steps dropped by --late-cut (0 if no cut)
  any other per-hit field (cellID, decoded silicon/layer/x/y/system, time_corrected, ...):
                 value of the earliest kept step
Fields not belonging to the merged collections are copied unchanged.

Late cut (same definition as 03_make_graph.py --late-cut):
  dt = t - z/c   (= t - (z - Z0)/c - Z0/c),  steps with dt > --late-cut are dropped BEFORE summing.
  Default: no cut -> cell sums equal raw totals.

Usage:
  python merge_hits_per_cell.py --indir outputs/parquet --outdir outputs/parquet_merged
  python merge_hits_per_cell.py --indir outputs/parquet --outdir outputs/parquet_merged_lc50 --late-cut 50
  python merge_hits_per_cell.py --files outputs/parquet/zdc_neutron_50_1002.parquet --outdir outputs/parquet_merged
"""
import argparse
import glob
import math
import os
import shutil
import sys

import awkward as ak
import numpy as np

C_MM_PER_NS = 299.792458
CROSSING_ANGLE = -0.025  # rad, ZDC rotation about y

# collection -> (cellID encoding, layer field)
COLLECTIONS = {
    "ZDC_WSi_Hits": ("system:8,silicon:6,x:24:-12,y:-12", "silicon"),
    "HcalFarForwardZDCHits": ("system:8,layer:8,slice:5,x:32:-16,y:-16", "layer"),
}
ENERGY_FIELDS = ("eDep", "energy")


# ----------------------------------------------------------------------------
def parse_encoding(enc):
    fields, pos = [], 0
    for item in enc.split(","):
        parts = item.strip().split(":")
        if len(parts) == 2:
            offset, width = pos, int(parts[1])
        else:
            offset, width = int(parts[1]), int(parts[2])
        fields.append((parts[0], offset, abs(width), width < 0))
        pos = offset + abs(width)
    return fields


def decode(cellid, offset, width, signed):
    v = ((cellid.astype(np.uint64) >> np.uint64(offset)) & np.uint64((1 << width) - 1)).astype(np.int64)
    return np.where(v >= (1 << (width - 1)), v - (1 << width), v) if signed else v


def to_local(x, z, th):
    return x * math.cos(th) - z * math.sin(th), x * math.sin(th) + z * math.cos(th)


def to_global(xl, zl, th):
    return xl * math.cos(th) + zl * math.sin(th), -xl * math.sin(th) + zl * math.cos(th)


def fit_grid(lay, idx, pos):
    """Per layer: cell centre = pitch*idx + offset.
    Cell centre per index = midpoint of min/max step position (independent of the shower density
    gradient inside the cell); fit uses indices with >= 20 steps, outermost index on each side
    excluded (partial cells at the detector edge)."""
    out = {}
    for L in np.unique(lay):
        m = lay == L
        ui, inv = np.unique(idx[m], return_inverse=True)
        if len(ui) < 2:
            continue
        lo = np.full(len(ui), np.inf)
        hi = np.full(len(ui), -np.inf)
        np.minimum.at(lo, inv, pos[m])
        np.maximum.at(hi, inv, pos[m])
        n = np.bincount(inv)
        sel = n >= 20
        if len(ui) >= 5:
            sel[0] = sel[-1] = False
        if sel.sum() < 2:
            sel = n > 0
        p, o = np.polyfit(ui[sel].astype(float), 0.5 * (lo + hi)[sel], 1)
        out[int(L)] = (float(p), float(o))
    return out


# ----------------------------------------------------------------------------
def merge_collection(arr, coll, enc, layer_field, late_cut, angle, log):
    """arr: full record array (events). Returns dict of new jagged fields for this collection."""
    pre = coll + "."
    fields = [f for f in arr.fields if f.startswith(pre)]
    if pre + "cellID" not in fields:
        log(f"  {coll}: not in file, skipped")
        return None
    efield = next((pre + e for e in ENERGY_FIELDS if pre + e in fields), None)
    for req in (efield, pre + "time", pre + "position.x", pre + "position.y", pre + "position.z"):
        if req is None or req not in fields:
            log(f"  {coll}: missing {req}, skipped")
            return None

    counts = ak.num(arr[pre + "cellID"]).to_numpy()
    n_ev = len(counts)
    # per-hit fields = same jagged structure as cellID
    hit_fields = [f for f in fields if f != pre + "cellID" and
                  arr[f].ndim == 2 and np.array_equal(ak.num(arr[f]).to_numpy(), counts)]
    hit_fields = [pre + "cellID"] + hit_fields
    other = [f for f in fields if f not in hit_fields]
    if other:
        log(f"  {coll}: fields not per-hit, copied unchanged: {other}")

    flat = {f: ak.flatten(arr[f]).to_numpy() for f in hit_fields}
    evt = np.repeat(np.arange(n_ev), counts)
    cid = flat[pre + "cellID"].astype(np.uint64)
    e = flat[efield].astype(np.float64)
    t = flat[pre + "time"].astype(np.float64)
    x, y, z = (flat[pre + f"position.{a}"].astype(np.float64) for a in "xyz")

    # late cut on dt = t - z/c (as 03_make_graph.py)
    dt = t - z / C_MM_PER_NS
    keep = np.ones(len(e), bool) if late_cut is None else dt <= late_cut

    # group by (event, cellID); order inside group by time -> first = earliest
    order = np.lexsort((t, cid, evt))
    ev_s, cid_s, keep_s = evt[order], cid[order], keep[order]
    new = np.ones(len(order), bool)
    new[1:] = (ev_s[1:] != ev_s[:-1]) | (cid_s[1:] != cid_s[:-1])
    gid = np.cumsum(new) - 1                       # group id per sorted hit
    n_groups = gid[-1] + 1 if len(gid) else 0

    e_s = e[order]
    ek = np.where(keep_s, e_s, 0.0)
    esum = np.bincount(gid, weights=ek, minlength=n_groups)
    elate = np.bincount(gid, weights=np.where(keep_s, 0.0, e_s), minlength=n_groups)
    nkeep = np.bincount(gid, weights=keep_s.astype(float), minlength=n_groups).astype(np.int64)
    wsum = np.where(esum > 0, esum, 1.0)

    def wmean(v):
        return np.bincount(gid, weights=ek * v[order], minlength=n_groups) / wsum

    # earliest KEPT step per group (index into sorted arrays)
    first_kept = np.full(n_groups, -1, np.int64)
    kidx = np.flatnonzero(keep_s)
    # kidx sorted; first occurrence of each group among kept
    if len(kidx):
        g_k = gid[kidx]
        firsts = np.ones(len(kidx), bool)
        firsts[1:] = g_k[1:] != g_k[:-1]
        first_kept[g_k[firsts]] = kidx[firsts]

    valid = nkeep > 0                              # cells with at least one kept step
    fk = first_kept[valid]
    src = order[fk]                                # original flat index of earliest kept step

    out_flat = {}
    for f in hit_fields:
        out_flat[f] = flat[f][src]                 # cellID, decoded fields, time_corrected, ...
    out_flat[efield] = esum[valid].astype(flat[efield].dtype)
    out_flat[pre + "time"] = t[src].astype(flat[pre + "time"].dtype)
    out_flat[pre + "time_wmean"] = wmean(t)[valid].astype(np.float32)
    px, py, pz = wmean(x)[valid], wmean(y)[valid], wmean(z)[valid]
    for a, v in zip("xyz", (px, py, pz)):
        out_flat[pre + f"position.{a}"] = v.astype(flat[pre + f"position.{a}"].dtype)
    out_flat[pre + "nsteps"] = nkeep[valid]
    out_flat[pre + "e_late"] = elate[valid].astype(np.float32)

    # cell centre: per-layer grid fitted on step positions (local frame), z = weighted local z
    dec = {n: decode(cid, o, w, s) for n, o, w, s in parse_encoding(enc)}
    xl, zl = to_local(x, z, angle)
    lay_all = dec[layer_field]
    gx = fit_grid(lay_all, dec["x"], xl)
    gy = fit_grid(lay_all, dec["y"], y)
    cid_c = out_flat[pre + "cellID"].astype(np.uint64)
    decc = {n: decode(cid_c, o, w, s) for n, o, w, s in parse_encoding(enc)}
    lay_c, ix_c, iy_c = decc[layer_field], decc["x"], decc["y"]
    px_l, pz_l = to_local(px, pz, angle)

    def lookup(grid, lay, idx):
        nL = int(max(lay.max(initial=0), max(grid, default=0))) + 1
        p, o = np.full(nL, np.nan), np.full(nL, np.nan)
        for L, (pp, oo) in grid.items():
            p[L], o[L] = pp, oo
        return p[lay] * idx + o[lay]

    cxl = lookup(gx, lay_c, ix_c)
    cyl = lookup(gy, lay_c, iy_c)
    cxg, czg = to_global(cxl, pz_l, angle)
    out_flat[pre + "center.x"] = cxg.astype(np.float32)
    out_flat[pre + "center.y"] = cyl.astype(np.float32)
    out_flat[pre + "center.z"] = czg.astype(np.float32)

    # back to jagged per event (events with zero cells kept)
    ev_cell = ev_s[fk]
    new_counts = np.bincount(ev_cell, minlength=n_ev)
    jag = {f: ak.unflatten(v, new_counts) for f, v in out_flat.items()}

    log(f"  {coll}: {len(e)} steps -> {int(valid.sum())} cells "
        f"({int(keep.sum()) / max(valid.sum(), 1):.2f} kept steps/cell); "
        f"E in {e.sum():.4g} GeV = kept {esum.sum():.4g} + late {elate.sum():.4g}"
        + (f"; late cut dt <= {late_cut} ns dropped {int((~keep).sum())} steps, "
           f"{int(n_groups - valid.sum())} cells fully late" if late_cut is not None else ""))
    log(f"    fitted cell grid (local frame) per {layer_field}: pitch_x/offset_x | pitch_y/offset_y [mm]")
    for L in sorted(gx):
        px_, ox_ = gx[L]
        py_, oy_ = gy.get(L, (np.nan, np.nan))
        log(f"      {L:3d}: {px_:7.3f} {ox_:+8.3f} | {py_:7.3f} {oy_:+8.3f}")
    return jag, other


def process_file(path, outdir, args, log):
    arr = ak.from_parquet(path)
    log(f"\n{path}: {len(arr)} events")
    out = {f: arr[f] for f in arr.fields}
    for coll in args.collections:
        enc, layer_field = COLLECTIONS.get(coll, (None, None))
        if enc is None:
            log(f"  {coll}: unknown collection (no encoding), skipped")
            continue
        res = merge_collection(arr, coll, enc, layer_field, args.late_cut, args.angle, log)
        if res is None:
            continue
        jag, other = res
        for f in [f for f in out if f.startswith(coll + ".") and f not in other]:
            out.pop(f)                             # old per-hit fields, replaced by merged ones
        out.update(jag)
    rec = ak.zip(out, depth_limit=1)
    dst = os.path.join(outdir, os.path.basename(path))
    ak.to_parquet(rec, dst)
    log(f"  -> {dst}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--indir", help="dir with zdc_*.parquet (truth_/parent_/children_ copied too)")
    g.add_argument("--files", nargs="+", help="explicit zdc_*.parquet files")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--late-cut", type=float, default=None,
                    help="drop steps with dt = t - z/c > LATE_CUT [ns] before summing (default: no cut)")
    ap.add_argument("--collections", nargs="+", default=list(COLLECTIONS))
    ap.add_argument("--angle", type=float, default=None,
                    help="ZDC rotation about y [rad] (default: crossing_angle from <sample dir>/geometry.yaml, "
                         f"else {CROSSING_ANGLE})")
    ap.add_argument("--no-copy", action="store_true", help="do not copy truth_/parent_/children_ files")
    args = ap.parse_args()

    if os.path.abspath(args.outdir) == os.path.abspath(args.indir or ""):
        sys.exit("ERROR: --outdir must differ from --indir (files would be overwritten)")
    os.makedirs(args.outdir, exist_ok=True)
    files = args.files or sorted(glob.glob(os.path.join(args.indir, "zdc_*.parquet")))
    if not files:
        sys.exit("ERROR: no zdc_*.parquet files found")

    lines = []

    def log(s=""):
        print(s, flush=True)
        lines.append(s)

    geo_file = os.path.join(os.path.dirname(files[0]), "geometry.yaml")
    if args.angle is None:
        if os.path.exists(geo_file):
            import yaml
            with open(geo_file) as fh:
                args.angle = float(yaml.safe_load(fh)["crossing_angle"])
            angle_src = geo_file
        else:
            args.angle, angle_src = CROSSING_ANGLE, "built-in default (no geometry.yaml)"
    else:
        angle_src = "--angle"
    log(f"merge_hits_per_cell: late_cut = {args.late_cut} ns, collections = {args.collections}, "
        f"angle = {args.angle} rad ({angle_src})")
    if not args.no_copy and os.path.exists(geo_file):
        shutil.copy2(geo_file, args.outdir)               # merged sample keeps its geometry
        log(f"  copied geometry.yaml")
    for f in files:
        process_file(f, args.outdir, args, log)
        if not args.no_copy:
            d, b = os.path.split(f)
            for pre in ("truth_", "parent_", "children_"):
                comp = os.path.join(d, pre + b[len("zdc_"):])
                if os.path.exists(comp):
                    shutil.copy2(comp, args.outdir)
                    log(f"  copied {os.path.basename(comp)}")
    with open(os.path.join(args.outdir, "merge_log.txt"), "a") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()

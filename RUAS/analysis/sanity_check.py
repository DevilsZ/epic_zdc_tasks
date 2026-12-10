#!/usr/bin/env python3
"""
Sanity check for a ddsim edm4hep output file (ZDC WSi + SiPM-on-tile HCal).

Outputs (headless, no display needed):
  * sanity_<name>.pdf : summary text pages + one dashboard page per collection + truth page
  * individual PNGs   : one per panel (skip with --no-png)
  * summary.txt
Works with calorimeter-style hits (.energy) and tracker-style hits (.eDep, .time).

Usage:
    python sanity_check.py outputs/root/neutron_trk_N10_50GeV_seed_1002.edm4hep.root
    python sanity_check.py FILE --outdir outputs/sanity/neutron_50_1002
    python sanity_check.py FILE --no-png                              # PDF + summary only
    python sanity_check.py FILE --collections ZDC_WSi_Hits            # only WSi

Checks:
  * branches required by Shinshu my_utils/definitions.py (present / missing)
  * all ZDC collections and hit counts
  * CellID encoding stored in the file (via podio, if available)
  * decoded cellID fields; layer list
  * cell pitch per layer from cellID index vs. position (works for tracker hits too)
  * hit z / layer distributions, x-y maps (global + ZDC-local frame), time
  * per-event hit multiplicity and energy sum, longitudinal profile
  * hits per cellID: all events + one auto-chosen event (WSi and HCal hit), readable cell labels
  * primary particle (generatorStatus==1) PDG, momentum, angle

Expected for Shinshu ZDC_WSi.xml: silicon 1..13, pixel layers 1/7/13 = 0.5 mm, pads = 1 mm.
Stock epic ZDC_WSi.xml:           silicon 1..23, pixel layers 1/12/23 = 4x3 mm, pads = 10 mm.
"""
import argparse
import math
import os
import sys

import matplotlib

matplotlib.use("Agg")  # headless: never opens a window
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
import numpy as np  # noqa: E402
import uproot  # noqa: E402
import awkward as ak  # noqa: E402

CROSSING_ANGLE = -0.025  # rad, ZDC axis rotated about y

# collection -> (default cellID encoding, name of layer field)
COLLECTIONS = {
    "ZDC_WSi_Hits": ("system:8,silicon:6,x:24:-12,y:-12", "silicon"),
    "HcalFarForwardZDCHits": ("system:8,layer:8,slice:5,x:32:-16,y:-16", "layer"),
}

# branches read by Shinshu 01_root2parquet.py (my_utils/definitions.py: zdc_branches + key truth)
REQUIRED = [
    "ZDC_WSi_Hits.cellID", "ZDC_WSi_Hits.eDep", "ZDC_WSi_Hits.time",
    "ZDC_WSi_Hits.position.x", "ZDC_WSi_Hits.position.y", "ZDC_WSi_Hits.position.z",
    "HcalFarForwardZDCHits.cellID", "HcalFarForwardZDCHits.eDep", "HcalFarForwardZDCHits.time",
    "HcalFarForwardZDCHits.position.x", "HcalFarForwardZDCHits.position.y", "HcalFarForwardZDCHits.position.z",
    "MCParticles.PDG", "MCParticles.generatorStatus", "MCParticles.momentum.x",
    "MCParticles.vertex.x", "MCParticles.endpoint.x", "MCParticles.daughters_begin",
]


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def parse_encoding(enc):
    """DD4hep id string -> list of (name, offset, width, signed).
    'name:width' follows previous field; 'name:offset:width'; negative width = signed."""
    fields, pos = [], 0
    for item in enc.split(","):
        parts = item.strip().split(":")
        name = parts[0]
        if len(parts) == 2:
            offset, width = pos, int(parts[1])
        else:
            offset, width = int(parts[1]), int(parts[2])
        signed = width < 0
        width = abs(width)
        fields.append((name, offset, width, signed))
        pos = offset + width
    return fields


def decode(cellid, offset, width, signed):
    val = (cellid.astype(np.uint64) >> np.uint64(offset)) & np.uint64((1 << width) - 1)
    val = val.astype(np.int64)
    if signed:
        val = np.where(val >= (1 << (width - 1)), val - (1 << width), val)
    return val


def find_branch(tree, coll, leaf):
    target = f"{coll}.{leaf}"
    for k in tree.keys(recursive=True):
        if k == target or k.endswith("/" + target):
            return k
    return None


def read(tree, coll, leaf):
    """-> (jagged array, flat numpy) or (None, None)"""
    b = find_branch(tree, coll, leaf)
    if b is None:
        return None, None
    arr = tree[b].array(library="ak")
    return arr, ak.flatten(arr).to_numpy()


def encoding_from_file(path, coll):
    if str(path).endswith(".parquet"):
        # parquet has no podio metadata; importing podio/ROOT next to pyarrow also crashes
        # at interpreter exit inside eic-shell ("double free or corruption")
        return "<parquet input: built-in encoding>"
    try:
        from podio.root_io import Reader  # inside eic-shell

        reader = Reader(path)
        for cat in ("metadata", "runs"):
            if cat not in reader.categories:
                continue
            for frame in reader.get(cat):
                for key in (f"{coll}__CellIDEncoding", f"{coll}__CellIDEncodingString"):
                    try:
                        val = frame.get_parameter(key)
                        if val:
                            return str(val)
                    except Exception:
                        pass
    except Exception as e:
        return f"<not found: {type(e).__name__}>"
    return "<not found in metadata>"


def pitch_from_index(idx, pos):
    """Cell size = slope of position vs. integer cell index (robust for tracker hits)."""
    if len(np.unique(idx)) < 2:
        return float("nan")
    return float(np.polyfit(idx.astype(float), pos, 1)[0])


# ----------------------------------------------------------------------------
# drawing: each panel is a function (ax, fig) -> None, drawn on the PDF page and
# (optionally) on its own PNG figure
# ----------------------------------------------------------------------------
def draw_hist(data, xlabel, title, bins=100, logy=False, discrete=False, weights=None):
    def f(ax, fig):
        b = bins
        if discrete:
            lo, hi = int(np.min(data)), int(np.max(data))
            b = np.arange(lo - 0.5, hi + 1.5, 1)
        ax.hist(data, bins=b, weights=weights, histtype="stepfilled", alpha=0.8)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("entries" if weights is None else "sum weight")
        if logy:
            ax.set_yscale("log")
        ax.set_title(title, fontsize=10)
    return f


def draw_hist2d(x, y, xlabel, ylabel, title, bins=100, weights=None):
    def f(ax, fig):
        h = ax.hist2d(x, y, bins=bins, weights=weights, norm=LogNorm(), cmap="viridis")
        fig.colorbar(h[3], ax=ax)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10)
    return f


def draw_bar(x, y, xlabel, ylabel, title):
    def f(ax, fig):
        ax.bar(x, y)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10)
    return f


class Report:
    """Collects panels into dashboard pages (PDF) and optional single PNGs."""

    def __init__(self, outdir, png=True):
        self.outdir, self.png = outdir, png
        self.pages = []      # (title, [(name, drawfn), ...])
        self.n_png = 0

    def new_page(self, title):
        self.pages.append((title, []))

    def add(self, name, drawfn, data_ok=True):
        if not data_ok:
            return
        self.pages[-1][1].append((name, drawfn))
        if self.png:
            fig, ax = plt.subplots(figsize=(7, 4.5))
            drawfn(ax, fig)
            fig.tight_layout()
            fig.savefig(os.path.join(self.outdir, name + ".png"), dpi=120)
            plt.close(fig)
            self.n_png += 1

    @staticmethod
    def _text_pages(pdf, lines, title, per_page=75):
        for i in range(0, max(len(lines), 1), per_page):
            fig = plt.figure(figsize=(8.27, 11.69))  # A4 portrait
            fig.text(0.04, 0.975, f"{title}  (page {i // per_page + 1})", fontsize=11, weight="bold", va="top")
            fig.text(0.04, 0.95, "\n".join(lines[i:i + per_page]), family="monospace", fontsize=6.6, va="top")
            pdf.savefig(fig)
            plt.close(fig)

    def write_pdf(self, path, summary_lines, title):
        with PdfPages(path) as pdf:
            self._text_pages(pdf, summary_lines, title)
            for ptitle, panels in self.pages:
                if not panels:
                    continue
                n = len(panels)
                ncol = 4 if n > 6 else (3 if n > 2 else n)
                nrow = math.ceil(n / ncol)
                fig, axes = plt.subplots(nrow, ncol, figsize=(4.6 * ncol, 3.6 * nrow + 0.6), squeeze=False)
                for ax, (name, fn) in zip(axes.flat, panels):
                    fn(ax, fig)
                for ax in list(axes.flat)[n:]:
                    ax.axis("off")
                fig.suptitle(ptitle, fontsize=14, weight="bold")
                fig.tight_layout(rect=(0, 0, 1, 0.97))
                pdf.savefig(fig)
                plt.close(fig)
            d = pdf.infodict()
            d["Title"] = title


# ----------------------------------------------------------------------------
# hits per cellID (shows per-step vs per-cell storage)
# ----------------------------------------------------------------------------
LAYER_TAG = {"silicon": "S", "layer": "L"}


def resolve_encoding(path, coll, args, enc_default):
    enc_file = encoding_from_file(path, coll)
    enc = args.encoding.get(coll) if args.encoding else None
    return enc or (enc_file if not enc_file.startswith("<") else enc_default)


def cell_labels(cids, enc, layer_field):
    """Readable label per cellID, e.g. WSi 'S09 x-108 y-51', HCal 'L01 x+0 y-1'."""
    dec = {n: decode(cids, o, w, s) for n, o, w, s in parse_encoding(enc)}
    lay = dec.get(layer_field, np.zeros(len(cids), dtype=np.int64))
    xs = dec.get("x", np.zeros(len(cids), dtype=np.int64))
    ys = dec.get("y", np.zeros(len(cids), dtype=np.int64))
    tag = LAYER_TAG.get(layer_field, layer_field[:1].upper())
    return [f"{tag}{a:02d} x{b:+d} y{c:+d}" for a, b, c in zip(lay, xs, ys)]


def hits_per_cell(ev, path, args, R, log):
    log("\n==================== hits per cellID ====================")
    log("  (1 hit/cell = per-cell storage; >1 = several Geant4 steps / particles in the same cell)")
    colls = [c for c in args.collections if find_branch(ev, c, "cellID") is not None]
    if not colls:
        log("  no collections")
        return
    data = {}
    for c in colls:
        enc_default, layer_field = COLLECTIONS.get(c, ("system:8", "layer"))
        eleaf = "eDep" if find_branch(ev, c, "eDep") else "energy"
        cid_j, _ = read(ev, c, "cellID")
        e_j, _ = read(ev, c, eleaf)
        t_j, _ = read(ev, c, "time")
        data[c] = dict(cid=cid_j, e=e_j, t=t_j, eleaf=eleaf, layer=layer_field,
                       enc=resolve_encoding(path, c, args, enc_default))

        # all events: hits per (event, cellID)
        evt = ak.flatten(ak.broadcast_arrays(ak.local_index(cid_j, axis=0), cid_j)[0]).to_numpy().astype(np.uint64)
        cel = ak.flatten(cid_j).to_numpy().astype(np.uint64)
        if len(cel) == 0:
            log(f"  {c}: no hits")
            continue
        order = np.lexsort((cel, evt))
        ev_s, ce_s = evt[order], cel[order]
        new = np.ones(len(ce_s), bool)
        new[1:] = (ev_s[1:] != ev_s[:-1]) | (ce_s[1:] != ce_s[:-1])
        n = np.diff(np.append(np.flatnonzero(new), len(ce_s)))
        q = np.percentile(n, [50, 90, 99])
        log(f"  {c} (all events): {len(cel)} hits in {len(n)} fired cells -> {len(cel) / len(n):.2f} hits/cell; "
            f"median {q[0]:.0f}, 90% {q[1]:.0f}, 99% {q[2]:.0f}, max {n.max()}; "
            f"{np.mean(n > 1) * 100:.1f}% cells with >1 hit")
        data[c]["n_all"] = n
        ns_j, ns = read(ev, c, "nsteps")                 # present in merge_hits_per_cell.py output
        if ns is not None and len(ns):
            q = np.percentile(ns, [50, 90, 99])
            log(f"    merged file: Geant4 steps summed per cell (.nsteps): mean {ns.mean():.2f}, "
                f"median {q[0]:.0f}, 90% {q[1]:.0f}, 99% {q[2]:.0f}, max {ns.max()}")
            data[c]["nsteps"] = ns

    # choose a good event: hits in every collection, WSi multiplicity near median of non-empty events
    nh = {c: ak.num(d["cid"]).to_numpy() for c, d in data.items()}
    ok = np.all([nh[c] > 0 for c in data], axis=0)
    if args.event >= 0:
        iev = args.event
        log(f"  event {iev} chosen by --event")
    elif ok.any():
        ref = nh[colls[0]]
        cand = np.flatnonzero(ok)
        iev = int(cand[np.argmin(np.abs(ref[cand] - np.median(ref[cand])))])
        log(f"  event {iev} chosen automatically: hits in all collections, "
            f"{colls[0]} multiplicity closest to median of such events ({ok.sum()} candidates)")
    else:
        log("  no event with hits in all collections")
        return

    R.new_page(f"Hits per cellID  —  all events + event {iev}")
    for c, d in data.items():
        if "n_all" in d:
            tag = "wsi" if "WSi" in c else ("hcal" if "Hcal" in c else c)
            R.add(f"{tag}_12_hits_per_cell_all",
                  draw_hist(d["n_all"], "hits per fired cell", f"{c}: hits per cell (all events)",
                            logy=True, discrete=d["n_all"].max() < 200, bins=100))
        if "nsteps" in d:
            R.add(f"{tag}_12b_nsteps_per_cell",
                  draw_hist(d["nsteps"], "Geant4 steps summed per cell", f"{c}: .nsteps (merged)",
                            logy=True, discrete=d["nsteps"].max() < 200, bins=100))
    for c, d in data.items():
        tag = "wsi" if "WSi" in c else ("hcal" if "Hcal" in c else c)
        cid = d["cid"][iev].to_numpy().astype(np.uint64)
        if len(cid) == 0:
            log(f"\n  {c}, event {iev}: no hits")
            continue
        e = d["e"][iev].to_numpy()
        t = d["t"][iev].to_numpy() if d["t"] is not None else np.full(len(cid), np.nan)
        u, inv, cnt = np.unique(cid, return_inverse=True, return_counts=True)
        esum = np.bincount(inv, weights=e)
        tmin = np.full(len(u), np.inf)
        tmax = np.full(len(u), -np.inf)
        np.minimum.at(tmin, inv, t)
        np.maximum.at(tmax, inv, t)
        labels = cell_labels(u, d["enc"], d["layer"])
        order = np.argsort(-cnt)
        log(f"\n  {c}, event {iev}: {len(cid)} hits in {len(u)} cells -> {len(cid) / len(u):.2f} hits/cell, "
            f"{np.mean(cnt > 1) * 100:.1f}% cells with >1 hit")
        log(f"  cell label = {LAYER_TAG.get(d['layer'], 'L')}<{d['layer']}> x<index> y<index>  (decoded cellID)")
        log(f"    {'cell':>18s} {'cellID':>17s} {'hits':>5s} {'sum ' + d['eleaf'] + '[MeV]':>15s} "
            f"{'t_min[ns]':>10s} {'t_max[ns]':>10s}")
        for k in order[:args.ntop]:
            log(f"    {labels[k]:>18s} {int(u[k]):17d} {cnt[k]:5d} {esum[k] * 1e3:15.4f} "
                f"{tmin[k]:10.2f} {tmax[k]:10.2f}")
        top = order[:20]
        R.add(f"{tag}_13_ev{iev}_hits_per_cell",
              draw_hist(cnt, "hits per cell", f"{c}: event {iev}, hits per cell",
                        logy=True, discrete=cnt.max() < 200, bins=50))
        R.add(f"{tag}_14_ev{iev}_top_cells",
              draw_barh([labels[k] for k in top][::-1], cnt[top][::-1], "hits in cell",
                        f"{c}: event {iev}, top {len(top)} cells"))


def draw_barh(labels, values, xlabel, title):
    def f(ax, fig):
        ax.barh(range(len(values)), values)
        ax.set_yticks(range(len(values)))
        ax.set_yticklabels(labels, fontsize=6, family="monospace")
        ax.set_xlabel(xlabel)
        ax.set_title(title, fontsize=10)
    return f


# ----------------------------------------------------------------------------
# per-collection analysis
# ----------------------------------------------------------------------------
def analyze(ev, path, coll, enc_default, layer_field, args, R, log, tag):
    n_ev = ev.num_entries
    log(f"\n==================== {coll} ====================")
    if find_branch(ev, coll, "cellID") is None:
        log("  NOT FOUND in file")
        return

    hit_type = "tracker (eDep)" if find_branch(ev, coll, "eDep") else "calorimeter (energy)"
    eleaf = "eDep" if "eDep" in hit_type else "energy"
    log(f"  hit type              : {hit_type}")

    enc_file = encoding_from_file(path, coll)
    enc = args.encoding.get(coll) if args.encoding else None
    enc = enc or (enc_file if not enc_file.startswith("<") else enc_default)
    log(f"  CellID encoding (file): {enc_file}")
    log(f"  encoding used         : {enc}")

    e_jag, e = read(ev, coll, eleaf)
    _, cid = read(ev, coll, "cellID")
    _, x = read(ev, coll, "position.x")
    _, y = read(ev, coll, "position.y")
    _, z = read(ev, coll, "position.z")
    _, t = read(ev, coll, "time")

    log(f"  hits                  : {len(e)} total, {len(e) / max(n_ev, 1):.1f}/event")
    if len(e) == 0:
        log("  WARNING: no hits")
        return

    th = args.angle
    xl = x * math.cos(th) - z * math.sin(th)
    zl = x * math.sin(th) + z * math.cos(th)
    log(f"  {eleaf} [GeV]          : min {e.min():.3g}  median {np.median(e):.3g}  max {e.max():.3g}")
    log(f"  global z [mm]         : {z.min():.1f} .. {z.max():.1f}")
    log(f"  local  x [mm]         : {xl.min():.1f} .. {xl.max():.1f}")
    log(f"  y [mm]                : {y.min():.1f} .. {y.max():.1f}")
    log(f"  local  z [mm]         : {zl.min():.1f} .. {zl.max():.1f}")
    if t is not None:
        log(f"  time [ns]             : min {t.min():.3g}  median {np.median(t):.3g}  max {t.max():.3g}")

    dec = {}
    log("  decoded cellID fields:")
    for name, off, w, s in parse_encoding(enc):
        v = decode(cid, off, w, s)
        dec[name] = v
        u = np.unique(v)
        log(f"    {name:8s} off {off:2d} w {w:2d} {'signed' if s else '      '} "
            f"unique {len(u):5d}  range {u.min()} .. {u.max()}")

    nhit = ak.num(e_jag).to_numpy()
    esum = ak.sum(e_jag, axis=1).to_numpy()
    nb = min(50, max(5, n_ev))

    R.new_page(f"{coll}  —  {hit_type},  {n_ev} events,  {len(e)} hits")
    R.add(f"{tag}_01_hit_{eleaf}", draw_hist(e, f"hit {eleaf} [GeV]", f"hit {eleaf}", logy=True))
    R.add(f"{tag}_02_hits_per_event", draw_hist(nhit, "hits / event", "hits per event", bins=nb))
    R.add(f"{tag}_03_esum_per_event", draw_hist(esum, f"sum {eleaf} / event [GeV]", f"sum {eleaf} per event", bins=nb))
    R.add(f"{tag}_04_global_z", draw_hist(z, "global z [mm]", "global z", bins=200))
    R.add(f"{tag}_05_local_z_Eweighted",
          draw_hist(zl, "ZDC-local z [mm]", "local z (energy weighted)", bins=200, weights=e))
    R.add(f"{tag}_06_global_xy", draw_hist2d(x, y, "global x [mm]", "global y [mm]", "global x-y"))
    R.add(f"{tag}_07_local_xy_Eweighted",
          draw_hist2d(xl, y, "local x [mm]", "y [mm]", "local x-y (energy weighted)", weights=e))
    R.add(f"{tag}_08_global_zx", draw_hist2d(z, x, "global z [mm]", "global x [mm]", "side view z-x"))
    if t is not None:
        R.add(f"{tag}_09_time", draw_hist(t, "hit time [ns]", "hit time", bins=200, logy=True))
        R.add(f"{tag}_09b_time_vs_localz", draw_hist2d(zl, t, "local z [mm]", "time [ns]", "time vs local z"))

    if layer_field in dec and "x" in dec and "y" in dec:
        lv = dec[layer_field]
        ul = np.unique(lv)
        log(f"  per-{layer_field} table (pitch = slope of position vs cell index):")
        log(f"    {layer_field:>8s} {'hits':>7s} {'E_sum[GeV]':>11s} {'<z_loc>[mm]':>12s} "
            f"{'pitch_x[mm]':>11s} {'pitch_y[mm]':>11s}")
        for L in ul:
            m = lv == L
            log(f"    {L:8d} {m.sum():7d} {e[m].sum():11.4g} {zl[m].mean():12.1f} "
                f"{pitch_from_index(dec['x'][m], xl[m]):11.3f} {pitch_from_index(dec['y'][m], y[m]):11.3f}")
        eps = np.array([e[lv == L].sum() for L in ul])
        R.add(f"{tag}_10_energy_vs_{layer_field}",
              draw_bar(ul, eps, f"decoded '{layer_field}'", f"sum {eleaf} [GeV]", "longitudinal profile"))

    for name, v in dec.items():
        R.add(f"{tag}_11_cellid_{name}",
              draw_hist(v, f"decoded '{name}'", f"cellID field '{name}'", discrete=(np.ptp(v) < 500)))

    log(f"  hits/event            : mean {nhit.mean():.1f}  min {nhit.min()}  max {nhit.max()}")
    log(f"  sum {eleaf}/event [GeV]: mean {esum.mean():.4g}  min {esum.min():.4g}  max {esum.max():.4g}")


# ----------------------------------------------------------------------------
# parquet input: Shinshu zdc_*.parquet (+ truth_*.parquet, geometry.yaml in the same folder)
# wrapped so the code above can use it like the ROOT 'events' tree
# ----------------------------------------------------------------------------
class _Column:
    def __init__(self, arr):
        self._arr = arr

    def array(self, library="ak"):
        return self._arr


class ParquetEvents:
    def __init__(self, path):
        self.cols = {}
        z = ak.from_parquet(path)
        self.cols.update({f: z[f] for f in z.fields})
        d, b = os.path.split(path)
        self.truth_file = os.path.join(d, "truth_" + b[len("zdc_"):]) if b.startswith("zdc_") else None
        if self.truth_file and os.path.exists(self.truth_file):
            t = ak.from_parquet(self.truth_file)
            self.cols.update({f: t[f] for f in t.fields if f.startswith("MCParticles.")})
        else:
            self.truth_file = None
        self.num_entries = len(z)

    def keys(self, recursive=True):
        return list(self.cols)

    def __getitem__(self, key):
        return _Column(self.cols[key])


def geometry_angle(path):
    """crossing_angle from geometry.yaml next to the input file (written by RUAS 01_root2parquet.py)."""
    g = os.path.join(os.path.dirname(os.path.abspath(path)), "geometry.yaml")
    if not os.path.exists(g):
        return None, None
    try:
        import yaml
        with open(g) as fh:
            return float(yaml.safe_load(fh)["crossing_angle"]), g
    except Exception:
        return None, None


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file", help="ddsim output .edm4hep.root, or a Shinshu/RUAS zdc_*.parquet "
                                 "(truth_*.parquet + geometry.yaml in the same folder are used if present)")
    ap.add_argument("--outdir", default=None, help="output dir (default: sanity_<filename>/)")
    ap.add_argument("--collections", nargs="+", default=list(COLLECTIONS),
                    help=f"collections to inspect (default: {' '.join(COLLECTIONS)})")
    ap.add_argument("--encoding", nargs="+", default=None, metavar="COLL=ENC",
                    help='override encoding, e.g. ZDC_WSi_Hits="system:8,silicon:6,x:24:-12,y:-12"')
    ap.add_argument("--angle", type=float, default=None,
                    help=f"ZDC rotation about y [rad] (default: geometry.yaml next to the input, else {CROSSING_ANGLE})")
    ap.add_argument("--no-png", action="store_true", help="skip individual PNGs (PDF + summary only)")
    ap.add_argument("--event", type=int, default=-1,
                    help="event for the hits-per-cellID table (default: auto, one with WSi and HCal hits)")
    ap.add_argument("--ntop", type=int, default=15, help="rows in the per-cell table (most-hit cells)")
    args = ap.parse_args()
    if args.encoding:
        args.encoding = dict(s.split("=", 1) for s in args.encoding)

    is_parquet = args.file.endswith(".parquet")
    base = os.path.basename(args.file).replace(".edm4hep.root", "").replace(".root", "").replace(".parquet", "")
    outdir = args.outdir or f"sanity_{base}"
    os.makedirs(outdir, exist_ok=True)
    R, lines = Report(outdir, png=not args.no_png), []

    def log(s=""):
        print(s)
        lines.append(s)

    if is_parquet:
        ev = ParquetEvents(args.file)
    else:
        ev = uproot.open(args.file)["events"]
    allkeys = ev.keys(recursive=True)
    if args.angle is None:
        args.angle, gsrc = geometry_angle(args.file)
        if args.angle is None:
            args.angle, gsrc = CROSSING_ANGLE, "built-in default"
    else:
        gsrc = "--angle"
    log(f"File            : {args.file}" + ("  (parquet)" if is_parquet else ""))
    if is_parquet:
        log(f"Truth file      : {ev.truth_file or '<none: MCParticles section skipped>'}")
    log(f"Events          : {ev.num_entries}")
    log(f"Crossing angle  : {args.angle} rad ({gsrc})")
    log(f"DETECTOR_PATH   : {os.environ.get('DETECTOR_PATH', '<unset>')}  (at check time, not sim time)")
    log(f"DETECTOR_CONFIG : {os.environ.get('DETECTOR_CONFIG', '<unset>')}")

    # ---- branches needed by Shinshu converter
    log("\nBranches required by Shinshu definitions.py:")
    missing = []
    for b in REQUIRED:
        ok = any(k == b or k.endswith("/" + b) for k in allkeys)
        if not ok:
            missing.append(b)
        log(f"  [{'OK' if ok else 'MISSING'}] {b}")
    log(f"=> {'ALL PRESENT' if not missing else f'{len(missing)} MISSING'}")

    # ---- all ZDC collections
    colls = sorted({k.split("/")[-1].split(".")[0] for k in allkeys
                    if "ZDC" in k and not k.split("/")[-1].startswith("_")})
    log("\nZDC collections in file:")
    for c in colls:
        b = find_branch(ev, c, "cellID")
        n = int(ak.sum(ak.num(ev[b].array(library="ak")))) if b else -1
        log(f"  {c:40s} {n:10d} hits" if b else f"  {c:40s} (no cellID)")

    # ---- per collection
    for coll in args.collections:
        enc_default, layer_field = COLLECTIONS.get(coll, ("system:8", "layer"))
        tag = "wsi" if "WSi" in coll else ("hcal" if "Hcal" in coll else coll)
        analyze(ev, args.file, coll, enc_default, layer_field, args, R, log, tag)

    # ---- hits per cellID (all events + one good event)
    hits_per_cell(ev, args.file, args, R, log)

    # ---- primaries
    _, pdg = read(ev, "MCParticles", "PDG")
    _, st = read(ev, "MCParticles", "generatorStatus")
    log("\n==================== MCParticles ====================")
    if pdg is not None and st is not None:
        _, px = read(ev, "MCParticles", "momentum.x")
        _, py = read(ev, "MCParticles", "momentum.y")
        _, pz = read(ev, "MCParticles", "momentum.z")
        m = st == 1
        p = np.sqrt(px[m] ** 2 + py[m] ** 2 + pz[m] ** 2)
        ang = np.arctan2(px[m], pz[m])
        cnt = {int(a): int(b) for a, b in zip(*np.unique(pdg[m], return_counts=True))}
        log(f"  primaries (status 1): {int(m.sum())}  PDG counts {cnt}")
        if m.sum():
            log(f"  |p| [GeV]   : {p.min():.3f} .. {p.max():.3f}")
            log(f"  atan(px/pz) : {ang.min():.4f} .. {ang.max():.4f} rad (expect ~ {args.angle})")
            R.new_page(f"MCParticles  —  primaries (generatorStatus 1), PDG {cnt}")
            R.add("mc_01_primary_p", draw_hist(p, "primary |p| [GeV]", "primary |p|", bins=50))
            R.add("mc_02_primary_angle", draw_hist(ang, "primary atan(px/pz) [rad]", "primary angle", bins=50))
    else:
        log("  not found")

    pdf_path = os.path.join(outdir, f"sanity_{base}.pdf")
    n_pages = sum(1 for _, p in R.pages if p)
    log(f"\nPDF : {pdf_path}  ({n_pages} dashboard pages + summary)")
    log(f"PNGs: {R.n_png}" + ("" if R.png else "  (--no-png)"))
    R.write_pdf(pdf_path, lines, f"ZDC sanity check: {os.path.basename(args.file)}")
    with open(os.path.join(outdir, "summary.txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"Summary: {os.path.join(outdir, 'summary.txt')}")
    sys.exit(0 if not missing else 2)


if __name__ == "__main__":
    main()

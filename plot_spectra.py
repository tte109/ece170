import argparse
import csv
import os
import sys

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, label
from scipy.signal import find_peaks
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SOURCES = [
    dict(path="source_b.jpg",  name="Source B (Hg lamp, JPEG)", cal="lines:cfl"),
    dict(path="IMG_0324.DNG",  name="Source A (RAW)",           cal="crossover"),
    dict(path="source_a.jpg",  name="Source A (JPEG)",          cal="crossover"),
]
OUTDIR = "spectra_out"
PLOT_RANGE = (400, 700)   # nm; phone IR-cut filters remove most light above ~690 nm

# Reference lines (nm): label, used-for-calibration flag.
# Hg = mercury vapour. Tb/Eu = rare-earth tri-phosphor of fluorescent tubes and
# CFLs - their presence means the lamp is phosphor-coated (a fluorescent lamp,
# which is a low-pressure mercury lamp). Blends of nearby lines (the yellow
# group, the Eu/Tb red group) are shown but not used for fitting.
LINES = {
    "hg":  {404.66: ("Hg 404.7", True), 435.83: ("Hg 435.8", True),
            546.07: ("Hg 546.1", True), 578.0: ("Hg 577/579", True)},
    "cfl": {404.66: ("Hg 404.7", False), 435.83: ("Hg 435.8", True),
            487.7: ("Tb 488", True), 546.07: ("Hg 546.1 + Tb 543", True),
            578.0: ("Hg 577/9", False), 588.0: ("Tb/Eu 586-593", False),
            611.6: ("Eu 611.6", True)},
}

# Wavelengths at which the color channels cross for monochromatic light.
# sRGB values are computed from the CIE 1931 observer (G=B 491 nm, R=G
# 570-574 nm depending on white balance). Raw values are typical of phone
# sensors (Sony stacked CMOS) - about +-8 nm; measure your own with the Hg
# lamp shot in RAW (the script prints the crossovers it finds after a
# line calibration) and put them here.
CROSSOVER_NM = {"raw": {"GB": 492.0, "RG": 583.0},
                "srgb": {"GB": 491.0, "RG": 572.0}}

def load_linear(path):
    """Return (linear float RGB image, display uint8 RGB image, meta dict)."""
    ext = os.path.splitext(path)[1].lower()
    meta = {"path": path}
    if ext in (".dng", ".cr2", ".cr3", ".nef", ".arw", ".raf", ".orf", ".rw2"):
        import rawpy
        with rawpy.imread(path) as r:
            lin = r.postprocess(gamma=(1, 1), no_auto_bright=True,
                                user_wb=[1, 1, 1, 1],
                                output_color=rawpy.ColorSpace.raw,
                                output_bps=16, half_size=True).astype(np.float32)
            meta["kind"] = "raw"
            meta["daylight_wb"] = np.array(r.daylight_whitebalance[:3], float)
            meta["daylight_wb"] /= meta["daylight_wb"][1]
            meta["cam_to_srgb"] = np.array(r.color_matrix)[:, :3]
            meta["black"] = float(np.mean(r.black_level_per_channel))
            meta["white"] = float(r.white_level)
        meta["clip_level"] = 0.98 * 65535
        disp = lin * meta["daylight_wb"]
    else:
        bgr = cv2.imread(path, cv2.IMREAD_COLOR)
        if bgr is None:
            sys.exit(f"cannot read {path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
        meta["kind"] = "srgb"
        meta["clip_level"] = 0.985
        disp = lin.copy()
    disp = disp / max(np.percentile(disp, 99.9), 1e-9)
    disp8 = (np.clip(disp, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)
    return lin, disp8, meta


def auto_strip(lin, meta):
    """Locate the spectrum: strongly colored, above-noise pixels, grouped into
    the chain of blobs (stacked along one axis, similar width) that has the
    most pixels of its least common dominant color. A white/orange zero-order
    image or a single colored reflection scores low because it lacks the
    other colors."""
    bal = lin * meta.get("daylight_wb", np.ones(3))
    bal = bal - np.median(bal.reshape(-1, 3), axis=0)          # remove background
    small = max(lin.shape[:2]) > 2500
    if small:
        bal = cv2.resize(bal, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    sc = 2 if small else 1
    mx, mn = bal.max(axis=2), bal.min(axis=2)
    bright = cv2.GaussianBlur(mx, (0, 0), 2)
    sat = cv2.GaussianBlur(np.clip((mx - mn) / (np.abs(mx) + 1e-9), 0, 2), (0, 0), 2)
    mad = np.median(np.abs(bright - np.median(bright)))
    thr = min(np.median(bright) + 8 * 1.4826 * mad, 0.25 * np.percentile(bright, 99.5))
    mask = (sat > 0.8) & (bright > thr)
    k = max(3, int(0.015 * max(mask.shape)))
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    lab, n = label(cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8)) > 0)
    dom = np.argmax(bal, axis=2)
    comps = []
    for i in range(1, n + 1):
        sel = (lab == i) & (mask > 0)
        c = int(sel.sum())
        if c < 30:
            continue
        ys, xs = np.nonzero(sel)
        comps.append(dict(n=c, hist=np.bincount(dom[sel], minlength=3),
                          box=(xs.min(), ys.min(), xs.max(), ys.max()), xs=xs, ys=ys))
    if not comps:
        sys.exit("no spectrum found - give --roi x0,y0,x1,y1")

    def overlap(a, b):  # overlap of two intervals, relative to the longer one
        lo, hi = max(a[0], b[0]), min(a[1], b[1])
        return max(0, hi - lo) / max(1, max(a[1] - a[0], b[1] - b[0]))

    best = None
    for ax in ("x", "y"):                       # ax = dispersion axis hypothesis
        for seed in comps:
            acr = lambda c: (c["box"][1], c["box"][3]) if ax == "x" else (c["box"][0], c["box"][2])
            chain = [c for c in comps if overlap(acr(seed), acr(c)) > 0.5]
            h = np.sum([c["hist"] for c in chain], axis=0)
            score = h.min()   # a spectrum needs red AND green AND blue pixels
            if best is None or score > best[0]:
                best = (score, chain)
    chain = best[1]
    xs = np.concatenate([c["xs"] for c in chain])
    ys = np.concatenate([c["ys"] for c in chain])
    # dispersion axis: the direction along which the color changes
    redness = (bal[ys, xs, 0] - bal[ys, xs, 2]) / (np.abs(bal[ys, xs]).sum(axis=1) + 1e-9)
    cx = abs(np.corrcoef(redness, xs)[0, 1]) if xs.std() > 0 else 0
    cy = abs(np.corrcoef(redness, ys)[0, 1]) if ys.std() > 0 else 0
    axis = "x" if cx >= cy else "y"
    x0, x1 = np.percentile(xs, [0.5, 99.5]).astype(int) * sc
    y0, y1 = np.percentile(ys, [0.5, 99.5]).astype(int) * sc
    return x0, y0, x1, y1, axis


def find_strip(lin, meta, roi=None, axis=None):
    """Return dict with axis ('x' or 'y'), along-range (a0,a1), across-range (c0,c1)."""
    if roi is None:
        x0, y0, x1, y1, axis_found = auto_strip(lin, meta)
        axis = axis or axis_found
    else:
        x0, y0, x1, y1 = roi
        axis = axis or ("x" if (x1 - x0) >= (y1 - y0) else "y")
    if axis == "x":
        a0, a1, c0, c1 = x0, x1, y0, y1
    else:
        a0, a1, c0, c1 = y0, y1, x0, x1
    # pad along the axis so faint ends are kept
    pad = int(0.15 * (a1 - a0))
    n_along = lin.shape[1] if axis == "x" else lin.shape[0]
    a0, a1 = max(0, a0 - pad), min(n_along - 1, a1 + pad)
    # across: keep the core where the strip is >= 50 % of its peak
    tot = lin.sum(axis=2)
    sub = tot[c0:c1 + 1, a0:a1 + 1] if axis == "x" else tot[a0:a1 + 1, c0:c1 + 1].T
    across = gaussian_filter1d(sub.mean(axis=1), 2)
    across -= across.min()
    core = np.nonzero(across >= 0.5 * across.max())[0]
    c0, c1 = c0 + core[0], c0 + core[-1]
    return dict(axis=axis, a0=int(a0), a1=int(a1), c0=int(c0), c1=int(c1))


def take_strip(img, s):
    """Cut the strip and return it as (across, along, ch) array."""
    if s["axis"] == "x":
        return img[s["c0"]:s["c1"] + 1, s["a0"]:s["a1"] + 1]
    return np.transpose(img[s["a0"]:s["a1"] + 1, s["c0"]:s["c1"] + 1], (1, 0, 2))


def background(lin, s):
    """Median background from bands on both sides of the strip."""
    w = s["c1"] - s["c0"] + 1
    n_across = lin.shape[0] if s["axis"] == "x" else lin.shape[1]
    parts = []
    for lo, hi in [(s["c0"] - 3 * w, s["c0"] - 2 * w), (s["c1"] + 2 * w, s["c1"] + 3 * w)]:
        lo, hi = max(0, lo), min(n_across - 1, hi)
        if hi - lo >= 3:
            t = dict(s, c0=lo, c1=hi)
            parts.append(np.median(take_strip(lin, t), axis=0))
    if not parts:
        return np.zeros(3)
    return np.median(np.mean(parts, axis=0), axis=0)  # one value per channel


def find_zero_order(lin, meta, s):
    """Look for the (much brighter) undiffracted slit image along the axis.
    Returns its position along the axis, or None."""
    tot = lin.sum(axis=2)
    w = s["c1"] - s["c0"] + 1
    cmid = (s["c0"] + s["c1"]) // 2
    lo, hi = max(0, cmid - 4 * w - 20), cmid + 4 * w + 20
    band = tot[lo:hi] if s["axis"] == "x" else tot[:, lo:hi].T
    prof = gaussian_filter1d(band.max(axis=0), 3)
    strip_peak = prof[s["a0"]:s["a1"] + 1].max()
    prof_out = prof.copy()
    prof_out[max(0, s["a0"] - 10):s["a1"] + 10] = 0
    i = int(np.argmax(prof_out))
    if prof_out[i] < 2.0 * strip_peak:
        return None
    # centroid of the part above half maximum around the peak
    half = prof_out[i] / 2
    l = i
    while l > 0 and prof_out[l] > half:
        l -= 1
    r = i
    while r < len(prof_out) - 1 and prof_out[r] > half:
        r += 1
    x = np.arange(l, r + 1)
    return float(np.sum(x * prof_out[l:r + 1]) / np.sum(prof_out[l:r + 1]))


def crossovers(prof, smooth):
    """Positions (fractional index) where G=B and R=G, searched outward from the G peak."""
    R, G, B = (gaussian_filter1d(prof[:, k], smooth) for k in range(3))
    tot = R + G + B
    valid = tot > 0.15 * tot.max()
    idx = np.nonzero(valid)[0]
    lo, hi = idx[0], idx[-1]
    pG = lo + int(np.argmax(G[lo:hi + 1]))
    pB = lo + int(np.argmax(B[lo:hi + 1]))
    pR = lo + int(np.argmax(R[lo:hi + 1]))

    def walk(start, step, a, b):  # first index where a > b, walking from start
        i = start
        while lo <= i + step <= hi:
            if a[i + step] > b[i + step] and a[i] <= b[i]:
                d0, d1 = b[i] - a[i], b[i + step] - a[i + step]
                return i + step * d0 / (d0 - d1)
            i += step
        return None

    gb = walk(pG, 1 if pB > pG else -1, B, G)
    rg = walk(pG, 1 if pR > pG else -1, R, G)
    return gb, rg


def centroid(y, i):
    """Centroid of the peak at index i over the part above half its height,
    stopping where the signal starts rising again (next peak)."""
    half = y[i] / 2
    l, r = i, i
    while l > 0 and y[l - 1] > half and y[l - 1] <= y[l]:
        l -= 1
    while r < len(y) - 1 and y[r + 1] > half and y[r + 1] <= y[r]:
        r += 1
    x = np.arange(l, r + 1)
    w = y[l:r + 1] - half
    return float(np.sum(x * w) / np.sum(w)) if w.sum() > 0 else float(i)


def fit_linear(px, nm):
    px, nm = np.asarray(px, float), np.asarray(nm, float)
    deg = 2 if len(px) >= 5 else 1
    c = np.polyfit(px, nm, deg)
    return c, nm - np.polyval(c, px)


def calibrate(prof, meta, s, cal, lin):
    """Return (poly coefficients px->nm, description, extra info dict)."""
    n = len(prof)
    smooth = max(2.0, n / 150)
    info = {}
    if cal.startswith("lines"):
        lineset = LINES[cal.split(":")[1] if ":" in cal else "cfl"]
        # initial guess from the channel crossovers
        c0, _, _ = calibrate(prof, meta, s, "crossover", lin)
        tot = gaussian_filter1d(prof.sum(axis=1), smooth)
        pk, _ = find_peaks(tot, prominence=0.04 * tot.max(), distance=max(3, n // 60))
        pk = np.array([centroid(tot, p) for p in pk])   # robust to clipped flat tops
        coef = c0
        for tol in (25, 12, 8):
            pairs = []
            for lam, (_, use) in lineset.items():
                if not use:
                    continue
                pred = np.polyval(coef, pk)
                j = int(np.argmin(np.abs(pred - lam)))
                if abs(pred[j] - lam) < tol:
                    pairs.append((pk[j], lam))
            if len(pairs) >= 2:
                px, nm = zip(*pairs)
                coef = np.polyfit(px, nm, 2 if len(pairs) >= 5 and tol < 25 else 1)
        resid = np.array(nm) - np.polyval(coef, px)
        info["matched"] = [(float(p), l, lineset[l][0]) for p, l in pairs]
        info["resid_nm"] = resid
        desc = (f"{len(pairs)} lines matched, rms residual "
                f"{np.sqrt(np.mean(resid ** 2)):.1f} nm")
        return coef, desc, info

    if cal == "crossover":
        ref = CROSSOVER_NM[meta["kind"]]
        gb, rg = crossovers(prof, smooth)
        if gb is None or rg is None:
            sys.exit("could not find the color-channel crossovers; use --cal PX:NM,...")
        info["gb_px"], info["rg_px"] = gb, rg
        z = find_zero_order(lin, meta, s) if meta["kind"] == "raw" else None
        if z is not None:
            zl = z - s["a0"]           # zero order in strip coordinates
            info["zero_order_px"] = z
            # grating law, small-angle: (x - x0) = k * lambda.  Fit k to both
            # crossovers; their mismatch is a self-consistency check.
            d = np.array([gb - zl, rg - zl])
            lam = np.array([ref["GB"], ref["RG"]])
            k = np.sum(d * lam) / np.sum(lam ** 2)
            coef = np.array([1 / k, -zl / k])
            resid = lam - np.polyval(coef, [gb, rg])
            info["resid_nm"] = resid
            desc = (f"zero order + G=B/R=G crossovers ({ref['GB']:.0f}/{ref['RG']:.0f} nm), "
                    f"consistency {np.abs(resid).max():.1f} nm, typ. +-10 nm")
        else:
            coef = np.polyfit([gb, rg], [ref["GB"], ref["RG"]], 1)
            desc = (f"G=B/R=G crossovers ({ref['GB']:.0f}/{ref['RG']:.0f} nm), "
                    f"typ. +-10 nm (JPEG: worse)")
        return coef, desc, info

    if cal.startswith("poly:"):
        # reuse a calibration printed by an earlier run (same camera position,
        # same zoom, uncropped image): nm = polyval(coef, pixel_along_axis)
        c = np.array([float(v) for v in cal[5:].split(",")])
        # shift from image pixel to strip index
        coef = np.poly1d(c)(np.poly1d([1, s["a0"]])).coeffs
        return coef, "reused polynomial", info

    pairs = [tuple(map(float, p.split(":"))) for p in cal.split(",")]
    px, nm = zip(*pairs)
    coef, resid = fit_linear(np.array(px) - s["a0"], nm)
    info["resid_nm"] = resid
    return coef, f"manual, {len(pairs)} points", info


def planck_uv(T):
    """CIE 1960 (u, v) of a blackbody, Krystek 1985 approximation (1000-15000 K)."""
    u = (0.860117757 + 1.54118254e-4 * T + 1.28641212e-7 * T ** 2) / \
        (1 + 8.42420235e-4 * T + 7.08145163e-7 * T ** 2)
    v = (0.317398726 + 4.22806245e-5 * T + 4.20481691e-8 * T ** 2) / \
        (1 - 2.89741816e-5 * T + 1.61456053e-7 * T ** 2)
    return u, v


def cct_duv(cam_rgb, meta):
    """Correlated color temperature and Duv from raw camera RGB."""
    srgb = meta["cam_to_srgb"] @ (np.asarray(cam_rgb) * meta["daylight_wb"])
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722],
                  [0.0193, 0.1192, 0.9505]])
    X, Y, Z = M @ srgb
    x, y = X / (X + Y + Z), Y / (X + Y + Z)
    u, v = 4 * X / (X + 15 * Y + 3 * Z), 6 * Y / (X + 15 * Y + 3 * Z)
    Ts = np.arange(1000, 15000, 5.0)
    pu, pv = planck_uv(Ts)
    d = np.hypot(u - pu, v - pv)
    i = int(np.argmin(d))
    duv = d[i] * np.sign(v - pv[i])
    return Ts[i], duv, (x, y)


def zero_order_color(lin, meta, s, z):
    """Mean raw RGB of unclipped pixels of the zero-order image, minus background."""
    if z is None or meta["kind"] != "raw":
        return None
    w = s["c1"] - s["c0"] + 1
    cmid = (s["c0"] + s["c1"]) // 2
    zc = int(round(z))
    if s["axis"] == "x":
        reg = lin[max(0, cmid - 4 * w - 20):cmid + 4 * w + 20, max(0, zc - 3 * w):zc + 3 * w]
    else:
        reg = lin[max(0, zc - 3 * w):zc + 3 * w, max(0, cmid - 4 * w - 20):cmid + 4 * w + 20]
    px = reg.reshape(-1, 3)
    tot = px.sum(axis=1)
    ok = (px.max(axis=1) < meta["clip_level"]) & (tot > 0.25 * tot.max())
    if ok.sum() < 20:
        return None
    return px[ok].mean(axis=0) - background(lin, s)


def led_pump_test(wl, prof):
    """White LEDs = blue LED (~450 nm) + yellow phosphor. Look for that blue
    peak and the cyan dip (~480-490 nm) after it."""
    tot = prof.sum(axis=1)
    def at(lam, half=5):
        m = (wl > lam - half) & (wl < lam + half)
        return tot[m].mean() if m.any() else np.nan
    blue, cyan, green = at(450), at(485), at(540)
    return dict(blue450=blue / green, cyan485=cyan / green,
                dip=bool(blue > 1.1 * cyan))


def analyze(src, outdir):
    path = src["path"]
    name = src.get("name", os.path.basename(path))
    cal = src.get("cal", "crossover")
    lin, disp, meta = load_linear(path)
    s = find_strip(lin, meta, src.get("roi"), src.get("axis"))
    strip = take_strip(lin, s)
    bg = background(lin, s)
    prof = strip.mean(axis=0) - bg                       # (along, 3)
    clipped = (strip >= meta["clip_level"]).any(axis=2).mean()

    coef, desc, info = calibrate(prof, meta, s, cal, lin)
    px = np.arange(len(prof))
    wl = np.polyval(coef, px)
    if wl[0] > wl[-1]:                                    # make wavelength increase
        wl, prof, px = wl[::-1], prof[::-1], px[::-1]
        strip_disp = take_strip(disp, s)[:, ::-1]
    else:
        strip_disp = take_strip(disp, s)

    print(f"\n=== {name} ===")
    print(f"  file      : {path}  ({'raw sensor data' if meta['kind'] == 'raw' else 'processed sRGB'})")
    print(f"  strip     : axis {s['axis']}, along {s['a0']}-{s['a1']}, across {s['c0']}-{s['c1']} px")
    print(f"  range     : {wl.min():.0f}-{wl.max():.0f} nm, "
          f"{abs(coef[-2]):.3f} nm/px")
    img_poly = np.poly1d(coef)(np.poly1d([1, -s["a0"]])).coeffs   # nm vs image pixel
    print(f"  calibr.   : {desc}")
    print(f"  poly      : --cal poly:{','.join(f'{c:.6g}' for c in img_poly)}"
          f"   (nm vs pixel along {s['axis']}; reusable for uncropped shots from the same position)")
    if "matched" in info:
        for p, lam, lab in info["matched"]:
            print(f"              px {p + s['a0']:7.1f} -> {lab}")
        print("  residuals : " + ", ".join(f"{r:+.1f}" for r in info["resid_nm"]) + " nm")
    if clipped > 0.005:
        print(f"  WARNING   : {100 * clipped:.1f} % of strip pixels clipped - "
              f"peaks are flattened, shoot darker")

    diag = {}
    if meta["kind"] == "raw" and "zero_order_px" in info:
        zc = zero_order_color(lin, meta, s, info["zero_order_px"])
        print(f"  zero order: found at px {info['zero_order_px']:.0f} along axis")
        if zc is not None:
            T, duv, xy = cct_duv(zc, meta)
            diag["cct"] = (T, duv, xy)
            print(f"  color    : CCT ~ {T:.0f} K, Duv {duv:+.4f}, xy = ({xy[0]:.3f}, {xy[1]:.3f})"
                  f"   [from unclipped zero-order pixels]")
    if not cal.startswith("lines") and meta["kind"] == "raw":
        t = led_pump_test(wl, prof)
        diag["led"] = t
        print(f"  LED test  : signal(450)/signal(540) = {t['blue450']:.2f}, "
              f"signal(485)/signal(540) = {t['cyan485']:.2f}, "
              f"blue peak + cyan dip: {'YES' if t['dip'] else 'no'}")

    # ---- CSV
    base, ext = os.path.splitext(os.path.basename(path))
    stem = os.path.join(outdir, f"{base}_{ext[1:].lower()}")
    with open(stem + "_spectrum.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["pixel", "wavelength_nm", "R", "G", "B", "sum"])
        for p, l, (r, g, b) in zip(px, wl, prof):
            wr.writerow([int(p + s["a0"]), f"{l:.2f}", f"{r:.4g}", f"{g:.4g}", f"{b:.4g}", f"{r + g + b:.4g}"])

    # ---- figure
    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(9, 6.2), sharex=True,
                                   gridspec_kw=dict(height_ratios=[1, 3], hspace=0.05))
    ax0.imshow(strip_disp, aspect="auto",
               extent=[wl[0], wl[-1], strip_disp.shape[0], 0], interpolation="bilinear")
    ax0.set_yticks([])
    sub = desc
    if "cct" in diag:
        T, duv, _ = diag["cct"]
        sub += f"\nzero-order color: CCT ~ {T:.0f} K, Duv {duv:+.4f}"
    ax0.set_title(f"{name}\n{sub}", fontsize=9.5, loc="left")
    plot_profile(ax1, wl, prof, meta, cal, diag)
    fig.savefig(stem + "_spectrum.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved     : {stem}_spectrum.png, {stem}_spectrum.csv")
    return dict(name=name, wl=wl, prof=prof, kind=meta["kind"], cal=cal, diag=diag)


CH_COLORS = ("#d62728", "#2ca02c", "#1f5fd6")


def plot_profile(ax, wl, prof, meta, cal, diag, rng=PLOT_RANGE):
    for k, (c, lab) in enumerate(zip(CH_COLORS, ("R", "G", "B"))):
        ax.plot(wl, prof[:, k], color=c, lw=1.2, label=f"{lab} channel")
    ax.plot(wl, prof.sum(axis=1), color="0.1", lw=2, label="R+G+B")
    if cal.startswith("lines"):
        lineset = LINES["hg"] if cal == "lines:hg" else LINES["cfl"]
        for lam, (lab, _) in lineset.items():
            if wl.min() < lam < wl.max():
                ax.axvline(lam, color="0.6", lw=0.8, ls="--", zorder=0)
                ax.text(lam, 0.99, lab + " ", rotation=90, va="top", ha="right", fontsize=7,
                        color="0.35", transform=ax.get_xaxis_transform())
    else:
        # where a phosphor white LED would show its fingerprint
        ax.axvspan(440, 460, color="#1f5fd6", alpha=0.08, lw=0, zorder=0)
        ax.axvspan(475, 495, color="0.5", alpha=0.08, lw=0, zorder=0)
        ax.text(450, 0.99, "white-LED blue\npump peak", ha="center", va="top", fontsize=7,
                color="0.35", transform=ax.get_xaxis_transform())
        ax.text(485, 0.88, "LED\ncyan dip", ha="center", va="top", fontsize=7,
                color="0.35", transform=ax.get_xaxis_transform())
    units = "raw counts (no WB)" if meta["kind"] == "raw" else "linearised sRGB"
    ax.set_ylabel(f"intensity, {units}")
    ax.set_xlabel("wavelength (nm)")
    ax.set_xlim(*rng)
    m = (wl >= rng[0]) & (wl <= rng[1])
    ax.set_ylim(top=1.3 * prof[m].sum(axis=1).max())   # headroom for labels
    ax.grid(alpha=0.25, lw=0.5)
    ax.legend(fontsize=8, loc="upper right", frameon=False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def compare(results, outdir):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    greys = ["0.1", "#7a3fbf", "#d17a00", "#1b9e9e", "#888888"]
    for r, c in zip(results, greys):
        m = (r["wl"] >= PLOT_RANGE[0]) & (r["wl"] <= PLOT_RANGE[1])
        dnm = abs(r["wl"][1] - r["wl"][0])
        t = gaussian_filter1d(r["prof"].sum(axis=1), max(0.5, 1.5 / dnm))[m]
        ax.plot(r["wl"][m], t / t.max(), lw=1.8, color=c, label=r["name"])
    for lam, (lab, use) in LINES["cfl"].items():
        if use:
            ax.axvline(lam, color="0.75", lw=0.7, ls="--", zorder=0)
    ax.set_xlim(*PLOT_RANGE)
    ax.set_xlabel("wavelength (nm)")
    ax.set_ylabel("R+G+B, normalised to peak")
    ax.set_title("All sources, R+G+B, smoothed (camera response not removed; RAW and JPEG are not\n"
                 "directly comparable in height - compare peak positions and overall shape)",
                 fontsize=10, loc="left")
    ax.grid(alpha=0.25, lw=0.5)
    ax.legend(fontsize=8, frameon=False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    out = os.path.join(outdir, "comparison.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\ncomparison plot: {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("files", nargs="*", help="images (.DNG/.jpg/.png); none = use SOURCES list")
    ap.add_argument("--name", action="append", help="label (repeat per file)")
    ap.add_argument("--cal", action="append",
                    help="crossover | lines:cfl | lines:hg | PX:NM,PX:NM,... (repeat per file)")
    ap.add_argument("--roi", help="x0,y0,x1,y1 of the strip (applies to all files given)")
    ap.add_argument("--axis", choices=["x", "y"], help="dispersion axis")
    ap.add_argument("--out", default=OUTDIR)
    a = ap.parse_args()

    if a.files:
        srcs = []
        for i, f in enumerate(a.files):
            d = dict(path=f)
            if a.name and i < len(a.name):
                d["name"] = a.name[i]
            if a.cal and i < len(a.cal):
                d["cal"] = a.cal[i]
            if a.roi:
                d["roi"] = tuple(int(v) for v in a.roi.split(","))
            if a.axis:
                d["axis"] = a.axis
            srcs.append(d)
    else:
        srcs = SOURCES
    os.makedirs(a.out, exist_ok=True)
    results = [analyze(s, a.out) for s in srcs]
    if len(results) > 1:
        compare(results, a.out)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Guardex AI - training-free multi-instance detector (classical CV, CPU only).

Structure follows the three questions:
  Q1 SEARCH   : normalise -> background model -> foreground -> split -> size consensus
  Q2 DESCRIBE : colour (circular hue hist + Lab a*b*), shape, uniform-LBP texture
  Q3 DECIDE   : Mode A cluster (k-means + silhouette) / Mode B exemplar prototype
No pretrained model, weights or DNN of any kind is used (see check_rules.py).

  python detect.py --image photo.jpg [--exemplar apple=x,y,w,h ...] --out out.jpg --json out.json
  python detect.py --folder photos/ --out outs/
  python detect.py --video clip.mp4 --out out.mp4
"""
import argparse, copy, glob, json, math, os, sys, time
import cv2
import numpy as np
import yaml
from scipy import ndimage as ndi
from scipy.spatial.distance import cdist
from skimage.morphology import h_maxima
from skimage.segmentation import watershed

HERE = os.path.dirname(os.path.abspath(__file__))
HUE_BINS, SAT_BINS, LBP_BINS = 12, 4, 10
AB_SCALE = 20.0          # Lab a*,b* units -> descriptor units (colour discrimination between neighbouring hues)
cv2.setNumThreads(1)


# ----------------------------------------------------------------------------- config
def load_cfg(path=None, overrides=None):
    with open(path or os.path.join(HERE, "config.yaml")) as f:
        cfg = yaml.safe_load(f)
    for k, v in (overrides or {}).items():          # dotted keys, e.g. "illum.enabled"
        d = cfg
        parts = k.split(".")
        for p in parts[:-1]:
            d = d[p]
        d[parts[-1]] = v
    return cfg


# ============================================================================ Q1: SEARCH
def to_lab(bgr_u8):
    return cv2.cvtColor(bgr_u8.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)  # L 0..100, a/b signed


def normalise(img, cfg):
    """Gray-world (partial, clipped) + CLAHE on L + light blur."""
    c = cfg["illum"]
    out = img
    if c["enabled"]:
        m = img[::4, ::4].reshape(-1, 3).mean(0)
        gain = m.mean() / np.maximum(m, 1.0)
        gain = np.clip(1.0 + c["grayworld_strength"] * (gain - 1.0), c["gain_min"], c["gain_max"])
        out = np.clip(img.astype(np.float32) * gain, 0, 255).astype(np.uint8)
        lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
        lab[..., 0] = cv2.createCLAHE(clipLimit=c["clahe_clip"], tileGridSize=(8, 8)).apply(lab[..., 0])
        out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    if c["blur_sigma"] > 0:
        out = cv2.GaussianBlur(out, (0, 0), c["blur_sigma"])
    return out


def highlight_mask(hsv, cfg):
    c = cfg["illum"]
    m = ((hsv[..., 2] > c["hl_v"] * 255) & (hsv[..., 1] < c["hl_s"] * 255)).astype(np.uint8)
    return cv2.dilate(m, np.ones((3, 3), np.uint8)) > 0


def estimate_background(lab, cfg):
    """k-means (Lab) on the image border; keep the clusters that dominate the border."""
    b = cfg["bg"]
    h, w = lab.shape[:2]
    bw = max(3, int(b["border_frac"] * min(h, w)))
    pts = np.concatenate([lab[:bw].reshape(-1, 3), lab[-bw:].reshape(-1, 3),
                          lab[bw:-bw, :bw].reshape(-1, 3), lab[bw:-bw, -bw:].reshape(-1, 3)])
    pts = np.ascontiguousarray(pts[:: max(1, len(pts) // 1500)], dtype=np.float32)
    cv2.setRNGSeed(0)
    k = min(b["k"], len(pts))
    _, lbl, cen = cv2.kmeans(pts, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 15, 0.5),
                             1, cv2.KMEANS_PP_CENTERS)
    share = np.bincount(lbl.ravel(), minlength=k) / len(pts)
    keep = share >= b["min_share"]
    if not keep.any():
        keep[np.argmax(share)] = True
    return cen[keep]


def fg_score(lab, centres, cfg):
    """Fuse chroma distance to the background model + edge density + centre-surround saliency."""
    b = cfg["bg"]
    h, w = lab.shape[:2]
    d = np.full((h, w), np.inf, np.float32)
    for c in centres:
        dab = np.hypot(lab[..., 1] - c[1], lab[..., 2] - c[2])
        dL = lab[..., 0] - c[0]
        dLw = np.where(dL < 0, b["w_dark"] * dL, b["w_light"] * dL)   # shadow: darker, same chroma
        d = np.minimum(d, np.sqrt(dab * dab + dLw * dLw))
    dn = np.clip(d / b["dist_scale"], 0, 1)
    L = lab[..., 0]
    mag = cv2.magnitude(cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3))
    ed = cv2.boxFilter(mag, -1, (b["edge_k"], b["edge_k"]))
    en = np.clip(ed / (np.percentile(ed[::4, ::4], 99) + 1e-6), 0, 1)
    small = cv2.resize(lab, (max(8, w // 4), max(8, h // 4)), interpolation=cv2.INTER_AREA)
    fine = cv2.GaussianBlur(small, (0, 0), 1.0)
    coarse = cv2.GaussianBlur(small, (0, 0), 0.15 * max(small.shape[:2]))
    df = fine - coarse
    sal = np.sqrt(0.25 * df[..., 0] ** 2 + df[..., 1] ** 2 + df[..., 2] ** 2)
    sn = cv2.resize(np.clip(sal / (np.percentile(sal, 99) + 1e-6), 0, 1), (w, h))
    s = (b["w_color"] * dn + b["w_edge"] * en + b["w_sal"] * sn) / (b["w_color"] + b["w_edge"] + b["w_sal"])
    return s.astype(np.float32), d


def foreground_mask(score, bgr, cfg):
    b = cfg["bg"]
    u8 = np.clip(score * 255, 0, 255).astype(np.uint8)
    t, _ = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    t = max(t / 255.0, b["thr_floor"])
    m = (score > t).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (b["open_k"],) * 2))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (b["close_k"],) * 2))
    m = ndi.binary_fill_holes(m).astype(np.uint8)
    if b["grabcut"] and m.any():
        gc = np.full(m.shape, cv2.GC_BGD, np.uint8)
        gc[cv2.dilate(m, np.ones((9, 9), np.uint8)) > 0] = cv2.GC_PR_BGD
        gc[m > 0] = cv2.GC_PR_FGD
        gc[cv2.erode(m, np.ones((9, 9), np.uint8)) > 0] = cv2.GC_FGD
        bg_m, fg_m = np.zeros((1, 65)), np.zeros((1, 65))
        cv2.grabCut(bgr, gc, None, bg_m, fg_m, 2, cv2.GC_INIT_WITH_MASK)
        m = ((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)).astype(np.uint8)
    return m, t


def _defect_split(sub, a_thr, depth_frac):
    """Cut a low-solidity blob along its two deepest convexity defects (bottles / cartons)."""
    cnts, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    if len(c) < 10:
        return None
    hull = cv2.convexHull(c, returnPoints=False)
    try:
        df = cv2.convexityDefects(c, hull)
    except cv2.error:
        return None
    if df is None:
        return None
    area = cv2.contourArea(c)
    df = np.asarray(df).reshape(-1, 4)
    deep = [(d[3] / 256.0, tuple(int(v) for v in c[int(d[2])].ravel()[:2])) for d in df if d[3] / 256.0 >= depth_frac * math.sqrt(area)]
    if len(deep) < 2:
        return None
    deep.sort(reverse=True)
    cut = sub.copy()
    cv2.line(cut, deep[0][1], deep[1][1], 0, 2)
    n, lbl = cv2.connectedComponents(cut, connectivity=4)
    if n < 3:
        return None
    areas = np.bincount(lbl.ravel())[1:]
    if (areas < a_thr).any():
        return None
    # give the cut line to its nearest fragment so no pixels are lost
    idx = ndi.distance_transform_edt(lbl == 0, return_distances=False, return_indices=True)
    lbl = lbl[idx[0], idx[1]] * (sub > 0)
    return lbl


def split_mask(mask, gray, cfg):
    """distance transform + h-maxima markers + watershed; Hough rescue; convexity-defect cuts.
    Returns (labels, info)."""
    sc = cfg["split"]
    m8 = (mask > 0).astype(np.uint8)
    n, cc, stats, _ = cv2.connectedComponentsWithStats(m8, connectivity=8)
    info = {"r_ref": 0.0, "a_ref": 0.0, "n_cc": n - 1, "splits": 0}
    if n <= 1:
        return np.zeros(mask.shape, np.int32), info, np.zeros(mask.shape, np.float32), np.zeros(mask.shape, np.int32)
    dt = cv2.distanceTransform(m8, cv2.DIST_L2, 5)
    areas = stats[1:, cv2.CC_STAT_AREA]
    valid = areas >= sc["min_area_frac"] * mask.size
    if not valid.any():
        return np.zeros(mask.shape, np.int32), info, dt, np.zeros(mask.shape, np.int32)
    maxdt = ndi.maximum(dt, cc, index=np.arange(1, n))
    r_ref = float(np.median(maxdt[valid]))
    a_ref = math.pi * r_ref ** 2
    info.update(r_ref=r_ref, a_ref=a_ref)
    if not sc["enabled"]:
        cc2 = cc.copy()
        cc2[~np.isin(cc, np.where(valid)[0] + 1)] = 0
        return cc2.astype(np.int32), info, dt, cc2.astype(np.int32)

    dts = cv2.GaussianBlur(dt, (0, 0), sc["dt_sigma"])
    # h-maxima per component crop on quantised distance values (full-frame reconstruction is far too slow)
    Q = 8.0
    hq = max(1, int(round(sc["h_frac"] * r_ref * Q)))
    markers = np.zeros(mask.shape, np.int32)
    nm = 0
    for i, s in enumerate(ndi.find_objects(cc), start=1):
        if s is None or not valid[i - 1]:
            continue
        crop = np.where(cc[s] == i, dts[s] * Q, 0).astype(np.int32)
        lm, k = ndi.label(h_maxima(crop, hq), structure=np.ones((3, 3)))
        markers[s][lm > 0] = lm[lm > 0] + nm
        nm += k
    ws = watershed(-dts, markers, mask=m8 > 0)
    # components the h-maxima missed (small items): give each its own marker
    left, nl = ndi.label((m8 > 0) & (ws == 0), structure=np.ones((3, 3)))
    if nl:
        ws = ws + np.where(left > 0, left + ws.max(), 0)
        markers = markers + np.where(left > 0, left + markers.max(), 0)
    # reject fragments far below the median item area (drop their markers, re-flood)
    thr = sc["min_frag_frac"] * a_ref
    for _ in range(3):
        fa = np.bincount(ws.ravel(), minlength=ws.max() + 1)
        cc_of = ndi.maximum(cc, ws, np.arange(1, ws.max() + 1)).astype(int)
        cc_sz = np.bincount(cc.ravel(), minlength=n)
        bad = [i for i in range(1, len(fa)) if 0 < fa[i] < thr and cc_sz[cc_of[i - 1]] > fa[i] * 1.0001]
        if not bad:
            break
        markers[np.isin(markers, bad)] = 0
        ws = watershed(-dts, markers, mask=m8 > 0)
    # Hough-circle rescue + convexity-defect cuts on blobs that are still "too big"
    big = np.bincount(ws.ravel(), minlength=ws.max() + 1)[1:]
    nxt = ws.max() + 1
    sl = ndi.find_objects(ws)
    for i, s in enumerate(sl, start=1):
        if s is None:
            continue
        area = big[i - 1]
        if area < sc["hough_area_ratio"] * a_ref:
            continue
        cn0, _ = cv2.findContours((ws == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        c0 = max(cn0, key=cv2.contourArea)
        sol0 = cv2.contourArea(c0) / max(cv2.contourArea(cv2.convexHull(c0)), 1.0)
        (_, (bw0, bh0), _) = cv2.minAreaRect(c0)
        asp0 = max(bw0, bh0) / max(min(bw0, bh0), 1.0)
        rf0 = cv2.contourArea(c0) / max(bw0 * bh0, 1.0)
        # Hough (round items) only for blobs that look like fused round items; bottles/cartons are elongated / rectangular
        round_blob = asp0 <= sc["hough_max_aspect"] and rf0 <= sc["hough_max_rect_fill"]
        rthr = sc["rescue_frag_frac"] * a_ref
        pad = 3
        ys = slice(max(s[0].start - pad, 0), s[0].stop + pad)
        xs = slice(max(s[1].start - pad, 0), s[1].stop + pad)
        sub = (ws[ys, xs] == i).astype(np.uint8)
        new = None
        if sc["hough_enabled"] and r_ref >= 6 and round_blob:
            g = cv2.GaussianBlur(gray[ys, xs], (0, 0), 1.5)
            cir = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, 1, 1.1 * r_ref, param1=110, param2=22,
                                   minRadius=int(0.65 * r_ref), maxRadius=int(1.35 * r_ref))
            if cir is not None:
                cs = [(x, y) for x, y, r in cir[0] if 0 <= int(y) < sub.shape[0] and 0 <= int(x) < sub.shape[1] and sub[int(y), int(x)]]
                if len(cs) >= 2:
                    mk = np.zeros(sub.shape, np.int32)
                    for j, (x, y) in enumerate(cs[:6], 1):
                        cv2.circle(mk, (int(x), int(y)), 2, j, -1)
                    d_sub = cv2.GaussianBlur(cv2.distanceTransform(sub, cv2.DIST_L2, 5), (0, 0), 1.0)
                    cand = watershed(-d_sub, mk, mask=sub > 0)
                    fa = np.bincount(cand.ravel())[1:]
                    if len(fa) >= 2 and (fa >= rthr).all():
                        new = cand
        if new is None and area > sc["defect_area_ratio"] * a_ref:
            cnts, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if cnts:
                c = max(cnts, key=cv2.contourArea)
                if sol0 < sc["rescue_max_solidity"]:
                    new = _defect_split(sub, rthr, sc["defect_depth_frac"])
        if new is not None:
            region = ws[ys, xs]
            for j in range(2, new.max() + 1):
                region[new == j] = nxt
                nxt += 1
            ws[ys, xs] = region
    parents = (cc > 0)
    info["splits"] = int(len(np.unique(ws[ws > 0])) - len(np.unique(cc[cc > 0])))
    return ws.astype(np.int32), info, dt, markers.astype(np.int32)


def size_filter(cands, cfg):
    """Robust size consensus on log-area. Returns (kept, rejected)."""
    sf = cfg["size_filter"]
    if not sf["enabled"] or len(cands) < 3:
        return cands, []
    la = np.log([c["area"] for c in cands])
    med = np.median(la)
    mad = 1.4826 * np.median(np.abs(la - med))
    tol = sf["k"] * max(mad, sf["mad_floor"])
    keep, rej = [], []
    for c, l in zip(cands, la):
        ok = abs(l - med) <= tol and c["area"] >= sf["min_ratio"] * math.exp(med)
        (keep if ok else rej).append(c)
    return keep, rej


# ============================================================================ Q2: DESCRIBE
def _hue_hist(hdeg, w):
    pos = hdeg / (360.0 / HUE_BINS)
    f = np.floor(pos)
    i0 = f.astype(int) % HUE_BINS
    fr = pos - f
    return (np.bincount(i0, weights=w * (1 - fr), minlength=HUE_BINS)
            + np.bincount((i0 + 1) % HUE_BINS, weights=w * fr, minlength=HUE_BINS))


def _lbp_hist(gray, m, tol=1.5):
    g = gray.astype(np.float32)
    if g.shape[0] < 4 or g.shape[1] < 4:
        return np.zeros(LBP_BINS, np.float32)
    c = g[1:-1, 1:-1]
    sh = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
    bits = np.stack([(g[1 + dy:g.shape[0] - 1 + dy, 1 + dx:g.shape[1] - 1 + dx] > c + tol) for dy, dx in sh]).astype(np.int8)
    trans = (bits != np.roll(bits, 1, axis=0)).sum(0)
    code = np.where(trans <= 2, bits.sum(0), 9)              # uniform LBP, 10 bins
    mm = m[1:-1, 1:-1]
    if not mm.any():
        return np.zeros(LBP_BINS, np.float32)
    h = np.bincount(code[mm], minlength=LBP_BINS)[:LBP_BINS].astype(np.float32)
    return h / h.sum()


def describe(norm_bgr, hsv, lab, hl, cand, pixel_keep=None, seg_mask=None):
    """Compact lighting-robust descriptor of one region. Returns (groups, raw)."""
    x0, y0, x1, y1 = cand["bbox"]
    m = (cand["mask"] if seg_mask is None else seg_mask)
    r = max(1.0, math.sqrt(m.sum() / math.pi))
    k = max(1, int(0.12 * r))
    core = cv2.erode(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1,) * 2)) > 0
    core &= ~hl[y0:y1, x0:x1]
    if pixel_keep is not None:
        core &= pixel_keep
    if core.sum() < 12:
        core = m & ~hl[y0:y1, x0:x1]
        if core.sum() < 12:
            core = m
    h = hsv[y0:y1, x0:x1][core]
    ab = lab[y0:y1, x0:x1][core]
    s = h[:, 1] / 255.0
    v = h[:, 2] / 255.0
    hdeg = h[:, 0].astype(np.float32) * 2.0
    wgt = (s * (v > 0.15)).astype(np.float32)
    n = len(h)
    hh = _hue_hist(hdeg, wgt) / n                                 # mass = mean saturation (grey objects -> ~0)
    sh = np.bincount(np.minimum((s * SAT_BINS).astype(int), SAT_BINS - 1), minlength=SAT_BINS) / n
    mean_ab = ab[:, 1:3].mean(0)
    if wgt.sum() > 1e-3:
        ang = math.degrees(math.atan2((wgt * np.sin(np.radians(hdeg))).sum(), (wgt * np.cos(np.radians(hdeg))).sum())) % 360
    else:
        ang = 0.0
    color = np.concatenate([np.sqrt(hh), np.sqrt(sh), mean_ab / AB_SCALE]).astype(np.float32)

    mu8 = m.astype(np.uint8)
    cnts, _ = cv2.findContours(mu8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cnts, key=cv2.contourArea)
    A = float(mu8.sum())
    P = max(cv2.arcLength(c, True), 1.0)
    circ = min(1.0, 4 * math.pi * A / (P * P) * 1.1)             # 1.1: digital-perimeter bias correction
    hull = cv2.convexHull(c)
    sol = min(1.0, A / max(cv2.contourArea(hull), 1.0))
    (_, (rw, rh), _) = cv2.minAreaRect(c)
    rw, rh = max(rw, 1.0), max(rh, 1.0)
    aspect = max(rw, rh) / min(rw, rh)
    rect_fill = min(1.0, A / (rw * rh))
    hu = cv2.HuMoments(cv2.moments(mu8, True)).ravel()[:3]
    hu_t = np.clip(-np.log10(np.abs(hu) + 1e-7), 0, 7) / 7.0
    ell = 1.0
    if len(c) >= 5:
        (_, (ea, eb), _) = cv2.fitEllipse(c)
        ell = (math.pi * ea * eb / 4.0) / A
    shape = np.array([circ, sol, rect_fill, min(aspect, 4.0) / 4.0, *hu_t], np.float32)

    gray = lab[y0:y1, x0:x1, 0].astype(np.float32) * 2.55
    tex = np.sqrt(_lbp_hist(gray, core))
    groups = {"color": color, "shape": shape, "texture": tex.astype(np.float32)}
    raw = {"mean_hue_deg": ang, "mean_sat": float(s.mean()), "mean_val": float(v.mean()),
           "mean_a": float(mean_ab[0]), "mean_b": float(mean_ab[1]), "circularity": circ, "solidity": sol,
           "aspect": aspect, "rect_fill": rect_fill, "hu": hu_t.tolist(), "ellipse_ratio": ell,
           "hue_hist": hh.tolist(), "sat_hist": sh.tolist(), "lbp_hist": (tex ** 2).tolist()}
    return groups, raw


def weighted_vec(groups, cfg):
    w = cfg["weights"]
    return np.concatenate([w[g] * groups[g] / math.sqrt(len(groups[g])) for g in ("color", "shape", "texture")])


# ============================================================================ Q3: DECIDE
def _rng_for(seed):
    return np.random.RandomState(seed)


def kmeans_np(X, k, seed, iters=40):
    rng = _rng_for(seed)
    c = [X[rng.randint(len(X))]]
    for _ in range(1, k):                                         # k-means++
        d2 = cdist(X, np.array(c), "sqeuclidean").min(1)
        p = d2 / d2.sum() if d2.sum() > 0 else None
        c.append(X[rng.choice(len(X), p=p)])
    c = np.array(c)
    for _ in range(iters):
        lab = cdist(X, c, "sqeuclidean").argmin(1)
        nc = np.array([X[lab == j].mean(0) if (lab == j).any() else c[j] for j in range(k)])
        if np.allclose(nc, c):
            break
        c = nc
    lab = cdist(X, c, "sqeuclidean").argmin(1)
    return lab, c, float(((X - c[lab]) ** 2).sum())


def silhouette(X, lab):
    D = cdist(X, X)
    s = []
    for i in range(len(X)):
        same = (lab == lab[i])
        if same.sum() <= 1:
            s.append(0.0)
            continue
        a = D[i, same].sum() / (same.sum() - 1)
        b = min(D[i, lab == j].mean() for j in set(lab) if j != lab[i])
        s.append((b - a) / max(a, b, 1e-9))
    return float(np.mean(s))


def auto_cluster(X, cfg):
    """k in 1..k_max by silhouette (k=1 when no clear structure). Returns (labels, centres, k, sil)."""
    cl = cfg["cluster"]
    n = len(X)
    if n < 3:
        return np.zeros(n, int), X.mean(0, keepdims=True), 1, 0.0
    best = (None, -1.0, 1)
    for k in range(2, min(cl["k_max"], n - 1) + 1):
        runs = [kmeans_np(X, k, seed, ) for seed in range(cl["restarts"])]
        lab, cen, _ = min(runs, key=lambda r: r[2])
        if len(set(lab)) < k:
            continue
        cd = cdist(cen, cen)
        if cd[np.triu_indices(k, 1)].min() < cl["sep_min"]:
            continue
        sil = silhouette(X, lab)
        if sil > best[1]:
            best = ((lab, cen), sil, k)
    if best[0] is None or best[1] < cl["sil_min"]:
        return np.zeros(n, int), X.mean(0, keepdims=True), 1, max(best[1], 0.0)
    lab, cen = best[0]
    return lab, cen, best[2], best[1]


def _in_range(v, lo, hi, wrap=False):
    if wrap or lo > hi:
        return v >= lo or v <= hi
    return lo <= v <= hi


def name_cluster(stats, cfg, fallback_idx):
    for rule in cfg["naming"]:
        ok = True
        for key, st in (("hue", "hue"), ("sat", "sat"), ("val", "val"), ("circ", "circ"), ("aspect", "aspect"),
                        ("rect_fill", "rect_fill"), ("solidity", "solidity")):
            if key in rule and not _in_range(stats[st], rule[key][0], rule[key][1]):
                ok = False
                break
        if ok:
            return rule["label"], True
    return cfg["fallback_names"][fallback_idx % len(cfg["fallback_names"])], False


def _cluster_stats(raws):
    hue_x = sum(math.cos(math.radians(r["mean_hue_deg"])) * r["mean_sat"] for r in raws)
    hue_y = sum(math.sin(math.radians(r["mean_hue_deg"])) * r["mean_sat"] for r in raws)
    return {"hue": math.degrees(math.atan2(hue_y, hue_x)) % 360,
            "sat": float(np.mean([r["mean_sat"] for r in raws])), "val": float(np.mean([r["mean_val"] for r in raws])),
            "circ": float(np.median([r["circularity"] for r in raws])),
            "aspect": float(np.median([r["aspect"] for r in raws])),
            "rect_fill": float(np.median([r["rect_fill"] for r in raws])),
            "solidity": float(np.median([r["solidity"] for r in raws]))}


def mode_a(cands, cfg):
    """Two-level grouping: (1) shape-only partition, only if the evidence is strong (e.g. bottle vs carton vs round
    fruit); (2) colour+shape+texture clustering inside each shape group. k is chosen by silhouette at both levels."""
    shape_cfg = {"cluster": cfg["shape_split"]}
    Xs = np.stack([c["groups"]["shape"][:4] for c in cands])
    sl, _, ks, _ = auto_cluster(Xs, shape_cfg)
    for c in cands:
        c["pre_flags"] = []
    cnt = np.bincount(sl, minlength=ks)
    if ks > 1 and (cnt < 2).any():                       # a lone odd shape never becomes a class of its own
        big = [g for g in range(ks) if cnt[g] >= 2]
        if not big:
            sl = np.zeros_like(sl)
        else:
            cen_s = {g: Xs[sl == g].mean(0) for g in big}
            for i in np.where(np.isin(sl, [g for g in range(ks) if cnt[g] < 2]))[0]:
                sl[i] = min(big, key=lambda g: np.linalg.norm(Xs[i] - cen_s[g]))
                cands[i]["pre_flags"].append("shape_outlier")
        remap = {g: j for j, g in enumerate(sorted(set(sl)))}
        sl = np.array([remap[g] for g in sl])
        ks = len(remap)
    names, fb, gid, k_tot, sils = {}, 0, 0, 0, []
    for g in range(ks):
        idx = np.where(sl == g)[0]
        X = np.stack([cands[i]["vec"] for i in idx])
        lab, cen, k, sil = auto_cluster(X, cfg)
        sils.append(round(sil, 3))
        order = np.argsort(-np.bincount(lab, minlength=k))
        for j in order:
            sub = [cands[idx[i]] for i in np.where(lab == j)[0]]
            nm, matched = name_cluster(_cluster_stats([c["raw"] for c in sub]), cfg, fb)
            if not matched:
                fb += 1
            names[gid] = nm
            for i in np.where(lab == j)[0]:
                c = cands[idx[i]]
                c["cluster"], c["label"] = gid, nm
                c["dist"] = float(np.linalg.norm(c["vec"] - cen[j]))
                c["n_cluster"] = int((lab == j).sum())
            gid += 1
        k_tot += k
    seen = {}
    for c in cands:
        seen.setdefault(c["label"], set()).add(c["cluster"])
    for c in cands:                                      # two clusters, one name: likely colour-cast confusion
        if len(seen[c["label"]]) > 1:
            c["pre_flags"].append("ambiguous_name")
    return {"mode": "A", "shape_groups": int(ks), "k_total": int(k_tot), "silhouette": sils, "names": names}


def parse_exemplars(items):
    out = {}
    for it in items or []:
        cls, box = it.split("=")
        out[cls] = [float(v) for v in box.split(",")]
    return out


def mode_b(cands, ctx, exemplars, cfg, scale):
    """Few-shot: prototype descriptor per class + Mahalanobis (diag) accept + template-matching second vote."""
    ex = cfg["exemplar"]
    norm, hsv, lab, hl, fg = ctx["norm"], ctx["hsv"], ctx["lab"], ctx["hl"], ctx["fg"]
    H, W = fg.shape
    rng = np.random.RandomState(0)
    protos = {}
    for cls, (x, y, w, h) in exemplars.items():
        bx0, by0, bx1, by1 = [int(round(v * scale)) for v in (x, y, x + w, y + h)]
        bx0, by0, bx1, by1 = max(bx0, 0), max(by0, 0), min(bx1, W), min(by1, H)
        # exemplar region = candidate with largest overlap, else foreground inside the box
        best, bo = None, 0
        for c in cands:
            a0, b0, a1, b1 = c["bbox"]
            ov = max(0, min(a1, bx1) - max(a0, bx0)) * max(0, min(b1, by1) - max(b0, by0))
            if ov > bo:
                best, bo = c, ov
        if best is not None and bo > 0.3 * (bx1 - bx0) * (by1 - by0):
            ec = best
        else:
            sub = fg[by0:by1, bx0:bx1] > 0
            ec = {"bbox": (bx0, by0, bx1, by1), "mask": sub if sub.any() else np.ones_like(sub, bool)}
        g0, raw0 = describe(norm, hsv, lab, hl, ec)
        samples = []
        for _ in range(ex["bootstrap"]):
            keep = rng.rand(*ec["mask"].shape) < 0.55
            g, _ = describe(norm, hsv, lab, hl, ec, pixel_keep=keep)
            samples.append(weighted_vec(g, cfg))
        mu = weighted_vec(g0, cfg)
        sig = np.maximum(np.std(samples, 0), ex["sigma_floor"] / math.sqrt(len(mu)))
        # back-projection template (normalised colour) for the second vote
        em = np.zeros((H, W), np.uint8)
        x0, y0, x1, y1 = ec["bbox"]
        em[y0:y1, x0:x1] = ec["mask"].astype(np.uint8)
        hist = cv2.calcHist([hsv], [0, 1], em, [30, 32], [0, 180, 0, 256])
        cv2.normalize(hist, hist, 0, 255, cv2.NORM_MINMAX)
        bp = cv2.calcBackProject([hsv], [0, 1], hist, [0, 180, 0, 256], 1)
        protos[cls] = {"mu": mu, "sig": sig, "bp": bp, "box": (bx0, by0, bx1, by1), "raw": raw0}
    for c in cands:
        best = None
        for cls, p in protos.items():
            z = (c["vec"] - p["mu"]) / p["sig"]
            maha = float(math.sqrt(np.mean(z ** 2)))
            cos = 1 - float(np.dot(c["vec"], p["mu"]) / (np.linalg.norm(c["vec"]) * np.linalg.norm(p["mu"]) + 1e-9))
            if best is None or maha < best[1]:
                best = (cls, maha, cos)
        c["best"] = best
    # second vote: multi-scale template matching on the colour back-projection
    for cls, p in protos.items():
        bp = cv2.blur(p["bp"], (3, 3))
        half = cv2.resize(bp, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        bx0, by0, bx1, by1 = p["box"]
        tmpl = half[by0 // 2:by1 // 2, bx0 // 2:bx1 // 2]
        p["resp"] = []
        for s in ex["tm_scales"]:
            t = cv2.resize(tmpl, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            if t.shape[0] < 4 or t.shape[1] < 4 or t.shape[0] >= half.shape[0] or t.shape[1] >= half.shape[1]:
                continue
            if t.std() < 1e-3:
                continue
            p["resp"].append((cv2.matchTemplate(half, t, cv2.TM_CCOEFF_NORMED), t.shape))
    for c in cands:
        cls, maha, cos = c["best"]
        p = protos[cls]
        x0, y0, x1, y1 = c["bbox"]
        cx, cy = (x0 + x1) // 4, (y0 + y1) // 4                  # half-res centre
        vote = 0.0
        for resp, (th, tw) in p["resp"]:
            ya, yb = max(cy - th // 2 - 2, 0), min(cy - th // 2 + 3, resp.shape[0])
            xa, xb = max(cx - tw // 2 - 2, 0), min(cx - tw // 2 + 3, resp.shape[1])
            if yb > ya and xb > xa:
                vote = max(vote, float(resp[ya:yb, xa:xb].max()))
        c["tm_vote"] = vote
        ok = maha <= ex["maha_thr"] and vote >= ex["tm_min"]
        c["label"] = cls if ok else "unmatched"
        c["dist"] = maha
        c["maha"], c["cos"] = maha, cos
        c["n_cluster"] = 0
    return {"mode": "B", "prototypes": list(protos)}


# ----------------------------------------------------------------------------- confidence + NMS
def _iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / max(u, 1e-9)


def nms(cands, thr):
    cands = sorted(cands, key=lambda c: -c["conf"])
    keep = []
    for c in cands:
        if all(_iou(c["bbox"], k["bbox"]) < thr for k in keep):
            keep.append(c)
    return keep


def score_confidence(cands, ctx, cfg, mode):
    cf = cfg["confidence"]
    grad = ctx["grad"]
    g95 = np.percentile(grad[::3, ::3], 95) + 1e-6
    H, W = ctx["fg"].shape
    by_cluster = {}
    for c in cands:
        by_cluster.setdefault(c.get("cluster", c["label"]), []).append(c)
    for key, mem in by_cluster.items():
        meds = {"d": np.median([c["dist"] for c in mem]), "circ": np.median([c["raw"]["circularity"] for c in mem]),
                "area": np.median([c["area"] for c in mem])}
        for c in mem:
            x0, y0, x1, y1 = c["bbox"]
            m = c["mask"]
            ring = m & ~(cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
            edge = float(np.clip(grad[y0:y1, x0:x1][ring].mean() / g95, 0, 1)) if ring.any() else 0.0
            if c.get("from_split"):
                edge = 0.5 * edge + 0.5 * 0.6                   # shared cut edges have no image evidence
            solid = min(1.0, c["raw"]["solidity"] / 0.93)
            contrast = float(np.clip(ctx["score"][y0:y1, x0:x1][m].mean() / 0.55, 0, 1))
            seg = 0.4 * (0.35 + 0.65 * edge) + 0.3 * solid + 0.3 * contrast
            touches = x0 <= 1 or y0 <= 1 or x1 >= W - 1 or y1 >= H - 1
            c["flags"] = list(c.get("pre_flags", []))
            if touches:
                seg *= 0.8
                c["flags"].append("touches_border")
            if mode == "A":
                if len(mem) >= 3:
                    dist = math.exp(-(c["dist"] / (3 * max(meds["d"], 0.05))) ** 2)
                elif len(mem) == 2:
                    dist = 0.75
                else:
                    dist = 0.65
                    c["flags"].append("singleton_cluster")
            else:
                dist = math.exp(-(c["maha"] / (1.5 * cfg["exemplar"]["maha_thr"])) ** 2)
                dist = 0.75 * dist + 0.25 * float(np.clip(c.get("tm_vote", 0) / 0.6, 0, 1))
                if c["label"] == "unmatched":
                    dist *= 0.4
                    c["flags"].append("no_exemplar_match")
            dc = abs(c["raw"]["circularity"] - meds["circ"]) / 0.20
            da = abs(math.log(max(c["area"], 1) / max(meds["area"], 1))) / math.log(2.5)
            shape = 1.0 - 0.5 * min(dc, 1.0) - 0.5 * min(da, 1.0) if len(mem) > 1 else 0.8
            if not 0.8 <= c["raw"]["ellipse_ratio"] <= 1.25:
                shape *= 0.85
            c["conf"] = float(np.clip(seg ** cf["w_seg"] * max(dist, 1e-3) ** cf["w_dist"] * max(shape, 1e-3) ** cf["w_shape"] * ctx["penalty"], 0, 1))
            c["parts"] = {"segmentation": round(seg, 3), "distance": round(dist, 3), "shape": round(shape, 3)}
            c["needs_review"] = c["conf"] < cf["review_below"] or any(f in ("shape_outlier", "ambiguous_name") for f in c["flags"])
            if c["needs_review"]:
                c["flags"].append("needs_review")


# ============================================================================ pipeline
class Detector:
    def __init__(self, cfg=None):
        self.cfg = cfg or load_cfg()

    def process(self, bgr, exemplars=None, debug=False, state=None):
        cfg = self.cfg
        T = {}
        t0 = time.perf_counter()
        H0, W0 = bgr.shape[:2]
        scale = min(1.0, cfg["work_size"] / max(H0, W0))
        img = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else bgr
        T["resize"] = time.perf_counter()
        norm = normalise(img, cfg)
        hsv = cv2.cvtColor(norm, cv2.COLOR_BGR2HSV)
        lab = to_lab(norm)
        hl = highlight_mask(hsv, cfg)
        T["normalise"] = time.perf_counter()
        if state is not None and state.get("bg") is not None and state["age"] < cfg["video"]["bg_refresh"]:
            centres = state["bg"]
            state["age"] += 1
        else:
            centres = estimate_background(lab, cfg)
            if state is not None:
                state["bg"], state["age"] = centres, 0
        score, dist = fg_score(lab, centres, cfg)
        fg, thr = foreground_mask(score, norm, cfg)
        T["segment"] = time.perf_counter()
        warnings = []
        fg_frac = float(fg.mean())
        if fg_frac > cfg["bg"]["max_fg_frac"]:
            warnings.append("foreground covers %.0f%% of image: background model unreliable" % (100 * fg_frac))
        gray = np.clip(lab[..., 0] * 2.55, 0, 255).astype(np.uint8)
        labels, sinfo, dt, markers = split_mask(fg, gray, cfg)
        T["split"] = time.perf_counter()

        H, W = fg.shape
        cands = []
        for i, s in enumerate(ndi.find_objects(labels), start=1):
            if s is None:
                continue
            m = labels[s] == i
            a = int(m.sum())
            if a < cfg["split"]["min_area_frac"] * H * W:
                continue
            cands.append({"id": i, "bbox": (s[1].start, s[0].start, s[1].stop, s[0].stop), "mask": m, "area": a})
        # which candidates came from a split of a bigger connected component?
        ncc, cc = cv2.connectedComponents(fg.astype(np.uint8), connectivity=8)
        cc_count = {}
        for c in cands:
            ys, xs = np.where(c["mask"])
            c["cc"] = int(cc[c["bbox"][1] + ys[0], c["bbox"][0] + xs[0]])
            cc_count[c["cc"]] = cc_count.get(c["cc"], 0) + 1
        for c in cands:
            c["from_split"] = cc_count[c["cc"]] > 1
        cands, rejected = size_filter(cands, cfg)
        if not cands:
            T["end"] = time.perf_counter()
            return self._pack([], {}, ctx=None, T=T, t0=t0, scale=scale, shape=(H0, W0), warnings=warnings + ["no objects found"],
                              info={"split": sinfo, "rejected_by_size": len(rejected), "fg_thr": float(thr)}, debug=None)
        for c in cands:
            g, raw = describe(norm, hsv, lab, hl, c)
            c["groups"], c["raw"], c["vec"] = g, raw, weighted_vec(g, cfg)
        T["describe"] = time.perf_counter()

        info = {"split": sinfo, "rejected_by_size": len(rejected), "fg_thr": round(float(thr), 3), "fg_frac": round(fg_frac, 3)}
        ctx = {"norm": norm, "hsv": hsv, "lab": lab, "hl": hl, "fg": fg, "score": score,
               "grad": cv2.magnitude(cv2.Sobel(lab[..., 0], cv2.CV_32F, 1, 0), cv2.Sobel(lab[..., 0], cv2.CV_32F, 0, 1)), "penalty": 1.0}
        # "background and object colours too close" -> say so, lower confidence
        obj_d = np.median([dist[c["bbox"][1]:c["bbox"][3], c["bbox"][0]:c["bbox"][2]][c["mask"]].mean() for c in cands])
        info["median_obj_bg_distance_lab"] = round(float(obj_d), 2)
        if obj_d < cfg["confidence"]["low_contrast_dist"]:
            ctx["penalty"] = cfg["confidence"]["low_contrast_penalty"]
            warnings.append("object and background colours are very close (Lab distance %.1f): confidence lowered" % obj_d)
        if exemplars:
            info["decide"] = mode_b(cands, ctx, exemplars, cfg, scale)
            mode = "B"
        else:
            info["decide"] = mode_a(cands, cfg)
            mode = "A"
        score_confidence(cands, ctx, cfg, mode)
        cands = nms(cands, cfg["confidence"]["nms_iou"])
        T["decide"] = time.perf_counter()
        dbg = None
        if debug:
            dbg = {"1_normalised": norm, "2_bg_distance": cv2.applyColorMap(np.clip(score * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_JET),
                   "3_foreground_mask": (fg * 255).astype(np.uint8), "4_dist_transform": cv2.applyColorMap(np.clip(dt / (dt.max() + 1e-6) * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS),
                   "5_markers": _colorize(markers), "6_watershed": _colorize(labels)}
        return self._pack(cands, {}, ctx, T, t0, scale, (H0, W0), warnings, info, dbg)

    def _pack(self, cands, _, ctx, T, t0, scale, shape, warnings, info, debug):
        keys = ["resize", "normalise", "segment", "split", "describe", "decide"]
        stage, prev = {}, t0
        for k in keys:
            if k in T:
                stage[k] = round((T[k] - prev) * 1000, 2)
                prev = T[k]
        total = (time.perf_counter() - t0) * 1000
        insts = []
        cands = sorted(cands, key=lambda c: (c["bbox"][1] // max(1, int(40 * 1)), c["bbox"][0]))
        for n, c in enumerate(sorted(cands, key=lambda c: (round(c["bbox"][1] / 40), c["bbox"][0])), 1):
            x0, y0, x1, y1 = c["bbox"]
            cn, _ = cv2.findContours(c["mask"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cn = max(cn, key=cv2.contourArea)
            cn = cv2.approxPolyDP(cn, 1.2, True)[:, 0, :].astype(np.float32) + [x0, y0]
            cn = cn / scale
            raw = {k: (round(v, 4) if isinstance(v, float) else [round(u, 4) for u in v] if isinstance(v, list) else v) for k, v in c["raw"].items()}
            insts.append({"id": n, "label": c["label"], "confidence": round(c["conf"], 3), "needs_review": bool(c["needs_review"]),
                          "flags": sorted(set(c["flags"])), "bbox_xywh": [round(x0 / scale, 1), round(y0 / scale, 1), round((x1 - x0) / scale, 1), round((y1 - y0) / scale, 1)],
                          "contour": [[round(float(a), 1), round(float(b), 1)] for a, b in cn], "area_px": round(c["area"] / scale ** 2),
                          "confidence_parts": c["parts"], "descriptor": raw})
        counts = {}
        for i in insts:
            counts[i["label"]] = counts.get(i["label"], 0) + 1
        return {"image_size": [shape[1], shape[0]], "instances": insts, "counts": counts, "needs_review": sum(i["needs_review"] for i in insts),
                "warnings": warnings, "info": info, "timing_ms": {"total": round(total, 2), **stage}, "debug": debug, "scale": scale}


def _colorize(lbl):
    rng = np.random.RandomState(3)
    pal = rng.randint(40, 255, (int(lbl.max()) + 2, 3)).astype(np.uint8)
    pal[0] = 0
    return pal[lbl]


# ============================================================================ drawing
PALETTE = [(60, 180, 75), (0, 130, 255), (230, 80, 80), (200, 60, 200), (0, 200, 220), (40, 90, 240), (180, 180, 0)]


def _dashed(img, pts, color, th, dash=9):
    pts = np.vstack([pts, pts[:1]])
    on, acc = True, 0.0
    for a, b in zip(pts[:-1], pts[1:]):
        seg = float(np.hypot(*(b - a)))
        if seg == 0:
            continue
        n = max(1, int(seg // 2))
        for j in range(n):
            p, q = a + (b - a) * j / n, a + (b - a) * (j + 1) / n
            if on:
                cv2.line(img, tuple(int(v) for v in p), tuple(int(v) for v in q), color, th, cv2.LINE_AA)
            acc += seg / n
            if acc >= dash:
                on, acc = not on, 0.0


def draw(img, res):
    out = img.copy()
    H, W = out.shape[:2]
    f = max(0.5, max(H, W) / 1400.0)
    th = max(2, int(round(2.2 * f)))
    labels = sorted(res["counts"])
    for inst in res["instances"]:
        col = PALETTE[labels.index(inst["label"]) % len(PALETTE)] if inst["label"] in labels else (255, 255, 255)
        pts = np.array(inst["contour"], np.float32)
        if inst["needs_review"]:
            _dashed(out, pts, col, th)
        else:
            cv2.polylines(out, [pts.astype(np.int32)], True, col, th, cv2.LINE_AA)
        x, y, w, h = inst["bbox_xywh"]
        txt = "#%d %s %.2f%s" % (inst["id"], inst["label"], inst["confidence"], " ?" if inst["needs_review"] else "")
        (tw, thh), bl = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.55 * f, 1)
        tx, ty = int(x), int(max(y - 4, thh + 4))
        cv2.rectangle(out, (tx, ty - thh - 4), (tx + tw + 6, ty + 3), col, -1)
        cv2.putText(out, txt, (tx + 3, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.55 * f, (255, 255, 255), 1, cv2.LINE_AA)
    banner = "  |  ".join("%s: %d" % (k, v) for k, v in sorted(res["counts"].items())) or "no objects"
    banner += "   (review: %d)" % res["needs_review"]
    bh = int(30 * f) + 6
    cv2.rectangle(out, (0, 0), (W, bh), (30, 30, 30), -1)
    cv2.putText(out, banner, (8, int(bh * 0.72)), cv2.FONT_HERSHEY_SIMPLEX, 0.7 * f, (255, 255, 255), max(1, int(f * 1.5)), cv2.LINE_AA)
    for j, wmsg in enumerate(res["warnings"][:2]):
        cv2.putText(out, "! " + wmsg, (8, bh + int(22 * f) * (j + 1)), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * f, (0, 0, 255), 1, cv2.LINE_AA)
    return out


# ============================================================================ CLI
def _save_json(res, path):
    r = {k: v for k, v in res.items() if k not in ("debug", "scale")}
    with open(path, "w") as f:
        json.dump(r, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))


def _save_debug(res, base):
    if res["debug"]:
        for k, v in res["debug"].items():
            cv2.imwrite("%s_%s.png" % (base, k), v)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image"), ap.add_argument("--folder"), ap.add_argument("--video")
    ap.add_argument("--out", required=True), ap.add_argument("--json")
    ap.add_argument("--exemplar", action="append", help="class=x,y,w,h  (original-image pixels; repeatable)")
    ap.add_argument("--config"), ap.add_argument("--debug", action="store_true")
    a = ap.parse_args()
    det = Detector(load_cfg(a.config))
    ex = parse_exemplars(a.exemplar)
    if a.image:
        img = cv2.imread(a.image)
        if img is None:
            sys.exit("cannot read " + a.image)
        res = det.process(img, ex, a.debug)
        cv2.imwrite(a.out, draw(img, res))
        if a.json:
            _save_json(res, a.json)
        if a.debug:
            _save_debug(res, os.path.splitext(a.out)[0] + "_dbg")
        print(json.dumps({"counts": res["counts"], "needs_review": res["needs_review"], "warnings": res["warnings"], "ms": res["timing_ms"]["total"]}))
    elif a.folder:
        os.makedirs(a.out, exist_ok=True)
        summary = {}
        for p in sorted(sum([glob.glob(os.path.join(a.folder, e)) for e in ("*.jpg", "*.jpeg", "*.png", "*.bmp")], [])):
            img = cv2.imread(p)
            if img is None:
                continue
            res = det.process(img, ex, a.debug)
            b = os.path.splitext(os.path.basename(p))[0]
            cv2.imwrite(os.path.join(a.out, b + "_out.jpg"), draw(img, res))
            _save_json(res, os.path.join(a.out, b + ".json"))
            if a.debug:
                _save_debug(res, os.path.join(a.out, b + "_dbg"))
            summary[b] = {"counts": res["counts"], "needs_review": res["needs_review"], "ms": res["timing_ms"]["total"]}
            print(b, summary[b])
        with open(os.path.join(a.out, "summary.json"), "w") as f:
            json.dump(summary, f, indent=1)
    elif a.video:
        cap = cv2.VideoCapture(a.video)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        W, H = int(cap.get(3)), int(cap.get(4))
        vw = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
        state, n, tot = {"bg": None, "age": 0}, 0, 0.0
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            res = det.process(fr, ex, False, state)
            vw.write(draw(fr, res))
            n += 1
            tot += res["timing_ms"]["total"]
        vw.release()
        print(json.dumps({"frames": n, "mean_ms_per_frame": round(tot / max(n, 1), 2)}))
    else:
        ap.error("give --image, --folder or --video")


if __name__ == "__main__":
    main()

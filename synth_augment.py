#!/usr/bin/env python3
"""Synthetic test set: rendered fruit / bottles / cartons on several tables + augmented variants.

!! EVERYTHING produced here is SYNTHETIC. Ground truth boxes come free from the visible masks.
!! Results on this set say nothing certain about real photos.

  python synth_augment.py --out data/test --seeds 100-111          # fruit scenes + 12 variants each
  python synth_augment.py --out data/dev  --seeds 0-5
Scenes with seed % 6 == 5 are "stretch" scenes (bottles + cartons) and are reported separately.
"""
import argparse, json, math, os
import cv2
import numpy as np

W, H = 1280, 720
COL = {"orange": (30, 125, 245), "red": (35, 30, 200), "green": (50, 190, 130), "yellow": (60, 210, 240)}
STREAK = {"red": (60, 110, 215), "green": (70, 205, 175), "yellow": (50, 170, 235), "orange": (25, 95, 235)}


def table_bg(kind, rng):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    if kind == "white":
        img = np.ones((H, W, 3), np.float32) * np.array([236, 236, 233], np.float32)
    elif kind == "wood":
        grain = np.sin(yy / 5.0 + 6 * cv2.GaussianBlur(rng.randn(H, W).astype(np.float32), (0, 0), 25) * 40) * 0.06 + 1
        img = grain[..., None] * np.array([70, 118, 160], np.float32)
    elif kind == "dark":
        img = np.ones((H, W, 3), np.float32) * np.array([40, 38, 42], np.float32)
    else:  # light check cloth ("patterned-lite")
        t = (((xx // 64) + (yy // 64)) % 2)[..., None]
        img = t * np.array([225, 205, 185], np.float32) + (1 - t) * np.array([238, 238, 238], np.float32)
    light = 1.0 + 0.18 * (1 - np.hypot(xx - W * 0.4, yy - H * 0.3) / np.hypot(W, H))
    img = img * light[..., None] + rng.randn(H, W, 1).astype(np.float32) * 2.5
    return np.clip(img, 0, 255)


def _lowfreq(n, sigma, rng):
    a = cv2.GaussianBlur(rng.randn(n, n).astype(np.float32), (0, 0), sigma)
    return a / (np.abs(a).max() + 1e-6)


def sphere_item(r, kind, color, rng):
    n = int(2 * r + 8)
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    c = (n - 1) / 2.0
    ry = r * (0.93 if kind == "apple" else 1.0)
    dx, dy = (xx - c) / r, (yy - c) / ry
    d = np.sqrt(dx * dx + dy * dy)
    alpha = np.clip((1 - d) * r, 0, 1)
    nz = np.sqrt(np.clip(1 - d * d, 0, 1))
    l = np.array([-0.45, -0.55, 0.70]); l /= np.linalg.norm(l)
    lam = np.clip(dx * l[0] + dy * l[1] + nz * l[2], 0, 1)
    base = np.array(COL[color], np.float32)
    if kind == "apple":
        mix = (_lowfreq(n, r / 4.0, rng) * 0.5 + 0.5)[..., None]
        base = base * (1 - 0.6 * mix) + np.array(STREAK[color], np.float32) * 0.6 * mix
        tex = 1 + 0.10 * _lowfreq(n, 2.0, rng)
    else:
        tex = 1 + 0.12 * cv2.GaussianBlur(rng.randn(n, n).astype(np.float32), (0, 0), 1.1) * 2.5
    col = base * (0.35 + 0.80 * lam)[..., None] * tex[..., None]
    h = np.array([0, 0, 1.0]) + l; h /= np.linalg.norm(h)
    spec = np.clip(dx * h[0] + dy * h[1] + nz * h[2], 0, 1) ** (45 if kind == "orange" else 30)
    col = col + (255 * 0.85 * spec)[..., None]
    if kind == "apple":                                     # stem dimple
        dd = np.hypot((xx - c) / (0.14 * r), (yy - (c - 0.78 * ry)) / (0.10 * r))
        col = col * (1 - 0.65 * np.clip(1 - dd, 0, 1))[..., None]
    return np.clip(col, 0, 255), alpha


def bottle_item(r, color, rng, angle):
    bw, bl, nw, nl = int(1.5 * r), int(3.3 * r), int(0.55 * r), int(1.6 * r)
    n = int(bl + nl + 40)
    cvs = np.zeros((n, n), np.uint8)
    cx = n // 2
    top = (n - (bl + nl)) // 2
    cv2.rectangle(cvs, (cx - bw // 2, top + nl), (cx + bw // 2, top + nl + bl), 255, -1)
    cv2.circle(cvs, (cx - bw // 2 + 8, top + nl + 8), 8, 0, -1)
    cv2.fillPoly(cvs, [np.array([[cx - bw // 2, top + nl + 4], [cx - nw // 2, top + 6], [cx + nw // 2, top + 6], [cx + bw // 2, top + nl + 4]])], 255)
    cv2.rectangle(cvs, (cx - nw // 2, top), (cx + nw // 2, top + 14), 255, -1)
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    half = np.where(yy < top + nl * 0.6, nw / 2.0, bw / 2.0)
    u = np.clip((xx - cx) / half, -1, 1)
    lam = np.sqrt(1 - u * u) * 0.8 + 0.2
    base = np.array(COL_BOTTLE[color], np.float32)
    col = base * (0.4 + 0.8 * lam)[..., None]
    col = col + (200 * np.exp(-((u + 0.45) / 0.12) ** 2))[..., None]
    label = (yy > top + nl + bl * 0.35) & (yy < top + nl + bl * 0.7)
    col[label] = col[label] * 0.3 + np.array([235, 235, 235], np.float32) * 0.7
    M = cv2.getRotationMatrix2D((n / 2, n / 2), angle, 1.0)
    col = cv2.warpAffine(col, M, (n, n), flags=cv2.INTER_LINEAR)
    a = cv2.warpAffine(cvs, M, (n, n), flags=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    return np.clip(col, 0, 255), a


COL_BOTTLE = {"green": (70, 130, 40), "brown": (25, 55, 100), "blue": (140, 85, 30)}
COL_CARTON = {"white": (238, 238, 238), "blue": (190, 110, 40), "purple": (150, 60, 110)}


def carton_item(r, color, rng, angle):
    cw, ch = int(1.8 * r), int(2.6 * r)
    n = int(max(cw, ch) * 1.6) + 16
    cvs = np.zeros((n, n), np.uint8)
    x0, y0 = (n - cw) // 2, (n - ch) // 2
    cv2.rectangle(cvs, (x0, y0), (x0 + cw, y0 + ch), 255, -1)
    base = np.array(COL_CARTON[color], np.float32)
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    col = np.ones((n, n, 3), np.float32) * base * (0.78 + 0.2 * (1 - (xx - x0) / cw)).clip(0.7, 1)[..., None]
    top = yy < y0 + 0.22 * ch
    col[top] = col[top] * 0.8 + 255 * 0.2
    stripe = (yy > y0 + 0.5 * ch) & (yy < y0 + 0.62 * ch)
    col[stripe] = col[stripe] * 0.45 + np.array([40, 40, 200], np.float32) * 0.55 if color == "white" else col[stripe] * 0.5 + 120
    M = cv2.getRotationMatrix2D((n / 2, n / 2), angle, 1.0)
    col = cv2.warpAffine(col, M, (n, n), flags=cv2.INTER_LINEAR)
    a = cv2.warpAffine(cvs, M, (n, n), flags=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    return np.clip(col, 0, 255), a


def render_scene(seed):
    rng = np.random.RandomState(seed)
    stretch = (seed % 6 == 5)
    table = ["white", "wood", "dark", "cloth"][seed % 4]
    img = table_bg(table, rng)
    items = []
    r0 = rng.uniform(32, 52)
    apple_cols = list(rng.choice(["red", "green", "yellow"], size=rng.randint(1, 3), replace=False))
    specs = []
    if stretch:
        for _ in range(rng.randint(3, 5)):
            specs.append(("bottle", rng.choice(["green", "brown", "blue"]), r0 * 0.9))
        for _ in range(rng.randint(3, 5)):
            specs.append(("carton", rng.choice(["white", "blue", "purple"]), r0 * 0.9))
    else:
        specs += [("orange", "orange", r0 * rng.uniform(0.9, 1.1)) for _ in range(rng.randint(4, 6))]
        specs += [("apple", str(rng.choice(apple_cols)), r0 * rng.uniform(0.9, 1.1)) for _ in range(rng.randint(4, 6))]
        if seed % 5 == 0:                                   # one clearly smaller orange (size consensus must allow it)
            specs[0] = ("orange", "orange", r0 * 0.62)
    rng.shuffle(specs)
    placed = []                                             # (x, y, rad)
    touching = seed % 3 != 1                                # most scenes have a touching pair
    for idx, (cls, col, r) in enumerate(specs):
        rad = r * (2.0 if cls in ("bottle", "carton") else 1.0)
        for _try in range(400):
            if touching and idx % 4 == 1 and placed:        # place next to the previous item: touching / slightly overlapping
                px, py, pr = placed[-1]
                ang = rng.uniform(0, 2 * math.pi)
                dist = (pr + rad) * rng.uniform(0.88, 1.0)
                x, y = px + dist * math.cos(ang), py + dist * math.sin(ang)
            else:
                x, y = rng.uniform(rad + 20, W - rad - 20), rng.uniform(rad + 40, H - rad - 20)
            if not (rad + 5 < x < W - rad - 5 and rad + 5 < y < H - rad - 5):
                continue
            lim = 0.86 if (touching and idx % 4 == 1) else 1.08
            if all(math.hypot(x - px, y - py) >= lim * (rad + pr) for px, py, pr in placed):
                break
        placed.append((x, y, rad))
        items.append((cls, col, r, x, y))
    owner = np.full((H, W), -1, np.int32)
    full_masks = []
    for i, (cls, col, r, x, y) in enumerate(items):
        if cls in ("orange", "apple"):
            layer, a = sphere_item(r, cls, col, rng)
        elif cls == "bottle":
            layer, a = bottle_item(r, col, rng, float(rng.choice([rng.uniform(-30, 30), rng.uniform(60, 120)])))
        else:
            layer, a = carton_item(r, col, rng, rng.uniform(-35, 35))
        n = layer.shape[0]
        x0, y0 = int(round(x - n / 2)), int(round(y - n / 2))
        xs0, ys0, xs1, ys1 = max(x0, 0), max(y0, 0), min(x0 + n, W), min(y0 + n, H)
        sl = (slice(ys0 - y0, ys1 - y0), slice(xs0 - x0, xs1 - x0))
        a_c, l_c = a[sl], layer[sl]
        # soft contact shadow (darkens table, same hue) drawn before the item
        sh = np.zeros((H, W), np.float32)
        cv2.ellipse(sh, (int(x + 0.22 * r), int(y + 0.55 * r)), (int(1.05 * r * (1.4 if cls in ("bottle", "carton") else 1)), int(0.62 * r * (1.4 if cls in ("bottle", "carton") else 1))), 0, 0, 360, 1.0, -1)
        sh = cv2.GaussianBlur(sh, (0, 0), 0.32 * r)
        dark = 0.30 if table == "dark" else 0.48
        img *= (1 - dark * sh)[..., None]
        reg = img[ys0:ys1, xs0:xs1]
        img[ys0:ys1, xs0:xs1] = reg * (1 - a_c[..., None]) + l_c * a_c[..., None]
        m = np.zeros((H, W), bool)
        m[ys0:ys1, xs0:xs1] = a_c > 0.5
        full_masks.append(m)
        owner[m] = i
    insts = []
    for i, (cls, *_rest) in enumerate(items):
        vis = owner == i
        if full_masks[i].sum() > 0 and vis.sum() >= 0.5 * full_masks[i].sum():
            insts.append({"cls": cls, "mask": vis, "area": int(vis.sum())})
    return img, insts, {"table": table, "kind": "stretch" if stretch else "fruit", "touching": touching}


# ----------------------------------------------------------------------------- augmentations
def _cast(img, g):
    return np.clip(img * np.array(g, np.float32), 0, 255)


def _shadow(img, rng):
    band = np.zeros((H, W), np.float32)
    p = np.array([[rng.uniform(0, W * 0.6), 0], [rng.uniform(W * 0.5, W), 0], [rng.uniform(W * 0.5, W), H], [rng.uniform(0, W * 0.4), H]], np.int32)
    cv2.fillPoly(band, [p], 1.0)
    band = cv2.GaussianBlur(band, (0, 0), 28)
    return img * (1 - 0.55 * band)[..., None]


def _geom(img, insts, M, size):
    out = cv2.warpAffine(img, M, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    new = []
    for it in insts:
        m = cv2.warpAffine(it["mask"].astype(np.uint8), M, size, flags=cv2.INTER_NEAREST) > 0
        if m.sum() >= 0.3 * it["area"] * abs(np.linalg.det(M[:, :2])):
            new.append({**it, "mask": m, "area": int(m.sum())})
    return out, new


def variants(img, insts, rng):
    out = {"orig": (img, insts)}
    out["bright_lo"] = (np.clip(img * 0.55, 0, 255), insts)
    out["bright_hi"] = (np.clip(img * 1.3 + 15, 0, 255), insts)
    out["cast_warm"] = (_cast(img, (0.78, 1.0, 1.25)), insts)
    out["cast_cool"] = (_cast(img, (1.25, 1.0, 0.8)), insts)
    out["shadow"] = (_shadow(img, rng), insts)
    ang = rng.uniform(-25, 25)
    out["rot"] = _geom(img, insts, cv2.getRotationMatrix2D((W / 2, H / 2), ang, 0.85), (W, H))
    s = rng.uniform(0.6, 0.8)
    M = np.array([[s, 0, W * (1 - s) / 2], [0, s, H * (1 - s) / 2]], np.float32)
    out["scale"] = _geom(img, insts, M, (W, H))
    out["blur"] = (cv2.GaussianBlur(img, (0, 0), 2.5), insts)
    out["noise"] = (np.clip(img + rng.randn(*img.shape).astype(np.float32) * 9, 0, 255), insts)
    out["jpeg"] = (img, insts)                                   # JPEG q=20 applied on save
    # CCTV-like crop: 640x360, soft, compressed
    crop = img[40:H - 40, 70:W - 70]
    cs = 640.0 / crop.shape[1]
    M2 = np.array([[cs, 0, -70 * cs], [0, cs, -40 * cs]], np.float32)
    ci, cinst = _geom(cv2.GaussianBlur(img, (0, 0), 0.9), insts, M2, (640, int(crop.shape[0] * cs)))
    out["cctv"] = (ci, cinst)
    # bad light: dim, colour cast, hard shadow band, noise
    bad = _shadow(_cast(img * 0.6, (0.85, 1.0, 1.2)), rng)
    out["badlight"] = (np.clip(bad + rng.randn(*img.shape).astype(np.float32) * 6, 0, 255), insts)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", required=True, help="e.g. 100-111")
    a = ap.parse_args()
    lo, hi = [int(v) for v in a.seeds.split("-")]
    os.makedirs(a.out, exist_ok=True)
    gt = {}
    for seed in range(lo, hi + 1):
        img, insts, meta = render_scene(seed)
        rng = np.random.RandomState(seed + 999)
        for name, (im, ins) in variants(img, insts, rng).items():
            q = 20 if name in ("jpeg",) else (40 if name == "cctv" else 92)
            fn = "s%03d_%s.jpg" % (seed, name)
            cv2.imwrite(os.path.join(a.out, fn), np.clip(im, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, q])
            boxes = []
            for it in ins:
                ys, xs = np.where(it["mask"])
                if len(xs) == 0:
                    continue
                boxes.append({"cls": it["cls"], "box": [int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)]})
            gt[fn] = {"synthetic": True, "variant": name, **meta, "boxes": boxes}
    with open(os.path.join(a.out, "gt.json"), "w") as f:
        json.dump(gt, f, indent=1)
    print("wrote %d images to %s (SYNTHETIC)" % (len(gt), a.out))


if __name__ == "__main__":
    main()

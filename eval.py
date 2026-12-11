#!/usr/bin/env python3
"""Evaluation: per-class precision / recall / count error at IoU 0.5, count-exact rate, ms per image,
per-variant breakdown, ablations and failure dumps.

  python eval.py --data data/test --out results            # synthetic set (flagged as synthetic)
  python eval.py --data real_photos --gt real_photos/gt.json --out results_real   # your annotated photos (annotate.py)

Ground-truth format (gt.json): {"img.jpg": {"boxes": [{"cls": "apple", "box": [x, y, w, h]}], "synthetic": bool}}
A prediction matches a GT box of the same BASE class (label text before " (") at IoU >= 0.5, greedy by confidence.
Unnamed clusters ("type-A") never match a named GT class: they count as FP + FN (no free credit).
"""
import argparse, json, os, statistics, time
from collections import Counter, defaultdict
import cv2
import numpy as np
from detect import Detector, draw, load_cfg

ABLATIONS = {
    "full pipeline": {},
    "no illumination norm.": {"illum.enabled": False},
    "no watershed split": {"split.enabled": False},
    "no size filter": {"size_filter.enabled": False},
}


def iou_xywh(a, b):
    ax1, ay1, bx1, by1 = a[0], a[1], b[0], b[1]
    ix = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    i = ix * iy
    return i / max(a[2] * a[3] + b[2] * b[3] - i, 1e-9)


def base(label):
    return label.split(" (")[0]


def match(preds, gts):
    """returns per-class tp, fp, fn dicts; matching is greedy by confidence."""
    tp, fp, fn = Counter(), Counter(), Counter()
    used = set()
    for p in sorted(preds, key=lambda p: -p["confidence"]):
        pc = base(p["label"])
        best, bi = None, 0.5
        for j, g in enumerate(gts):
            if j in used or g["cls"] != pc:
                continue
            v = iou_xywh(p["bbox_xywh"], g["box"])
            if v >= bi:
                best, bi = j, v
        if best is None:
            fp[pc] += 1
        else:
            used.add(best)
            tp[pc] += 1
    for j, g in enumerate(gts):
        if j not in used:
            fn[g["cls"]] += 1
    return tp, fp, fn


def run(det, data_dir, gt, names, keep_results=False):
    rows = []
    for fn in names:
        img = cv2.imread(os.path.join(data_dir, fn))
        res = det.process(img)
        g = gt[fn]
        tp, fp, fn_ = match(res["instances"], g["boxes"])
        pc = Counter(base(i["label"]) for i in res["instances"])
        gc = Counter(b["cls"] for b in g["boxes"])
        classes = set(pc) | set(gc)
        exact = all(pc[c] == gc[c] for c in classes)
        rows.append({"file": fn, "tp": tp, "fp": fp, "fn": fn_, "pc": pc, "gc": gc, "exact": exact,
                     "ms": res["timing_ms"]["total"], "variant": g.get("variant", "?"), "kind": g.get("kind", "fruit"),
                     "size": max(img.shape[:2]), "res": res if keep_results else None, "review": res["needs_review"]})
    return rows


def summarise(rows):
    out = {}
    classes = sorted({c for r in rows for c in list(r["gc"]) + list(r["pc"])})
    for c in classes:
        tp = sum(r["tp"][c] for r in rows); fp = sum(r["fp"][c] for r in rows); fn = sum(r["fn"][c] for r in rows)
        err = [abs(r["pc"][c] - r["gc"][c]) for r in rows if (r["pc"][c] or r["gc"][c])]
        out[c] = {"precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1), "tp": tp, "fp": fp, "fn": fn,
                  "count_mae": float(np.mean(err)) if err else 0.0}
    TP = sum(v["tp"] for v in out.values()); FP = sum(v["fp"] for v in out.values()); FN = sum(v["fn"] for v in out.values())
    out["ALL"] = {"precision": TP / max(TP + FP, 1), "recall": TP / max(TP + FN, 1), "tp": TP, "fp": FP, "fn": FN,
                  "count_mae": float(np.mean([sum(abs(r["pc"][c] - r["gc"][c]) for c in set(r["pc"]) | set(r["gc"])) for r in rows]))}
    out["_exact"] = float(np.mean([r["exact"] for r in rows]))
    out["_n"] = len(rows)
    return out


def md_table(s, title):
    lines = ["**%s**  (%d images, count-exact on %.0f%% of images)" % (title, s["_n"], 100 * s["_exact"]), "",
             "| class | precision | recall | TP | FP | FN | mean abs count err / img |", "|---|---|---|---|---|---|---|"]
    for c in [k for k in s if not k.startswith("_")]:
        v = s[c]
        lines.append("| %s | %.1f%% | %.1f%% | %d | %d | %d | %.2f |" % (c, 100 * v["precision"], 100 * v["recall"], v["tp"], v["fp"], v["fn"], v["count_mae"]))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True), ap.add_argument("--gt"), ap.add_argument("--out", default="results")
    ap.add_argument("--no-ablation", action="store_true")
    a = ap.parse_args()
    gt = json.load(open(a.gt or os.path.join(a.data, "gt.json")))
    names = sorted(n for n in gt if os.path.exists(os.path.join(a.data, n)))
    synthetic = all(gt[n].get("synthetic", False) for n in names)
    os.makedirs(a.out, exist_ok=True)
    cfg = load_cfg()
    det = Detector(cfg)
    warm = cv2.imread(os.path.join(a.data, names[0]))
    for _ in range(3):
        det.process(warm)                                       # warm-up (imports, caches) is not counted
    rows = run(det, a.data, gt, names, keep_results=True)
    fruit = [r for r in rows if r["kind"] == "fruit"]
    stretch = [r for r in rows if r["kind"] != "fruit"]

    md = ["# Evaluation%s" % ("  (SYNTHETIC test set: rendered scenes, not real photos)" if synthetic else ""), ""]
    md.append(md_table(summarise(fruit), "Headline: apples + oranges"))
    if stretch:
        md += ["", md_table(summarise(stretch), "Stretch: bottles + cartons")]
    # timing
    t1280 = [r["ms"] for r in rows if r["size"] >= 1000]
    t640 = [r["ms"] for r in rows if r["size"] < 1000]
    md += ["", "**Timing (this machine, 1 CPU core, per image, excludes JPEG decode and drawing)**", "",
           "| input | n | median ms | mean ms | p95 ms |", "|---|---|---|---|---|"]
    for nm, t in (("1280x720 (resized internally to 640)", t1280), ("640x360 CCTV-like", t640)):
        if t:
            md.append("| %s | %d | %.1f | %.1f | %.1f |" % (nm, len(t), statistics.median(t), statistics.mean(t), float(np.percentile(t, 95))))
    # per-variant
    md += ["", "**Per-variant breakdown (apples + oranges)**", "", "| variant | images | recall | precision | count-exact |", "|---|---|---|---|---|"]
    byv = defaultdict(list)
    for r in fruit:
        byv[r["variant"]].append(r)
    for v, rs in sorted(byv.items()):
        s = summarise(rs)["ALL"]
        md.append("| %s | %d | %.0f%% | %.0f%% | %.0f%% |" % (v, len(rs), 100 * s["recall"], 100 * s["precision"], 100 * np.mean([r["exact"] for r in rs])))
    # failures
    bad = sorted(rows, key=lambda r: -(sum(r["fp"].values()) + sum(r["fn"].values())))
    bad = [r for r in bad if sum(r["fp"].values()) + sum(r["fn"].values()) > 0][:8]
    fd = os.path.join(a.out, "failures")
    os.makedirs(fd, exist_ok=True)
    md += ["", "**Worst images (saved to %s/)**" % fd, "", "| image | predicted | ground truth | FP | FN |", "|---|---|---|---|---|"]
    for r in bad:
        img = cv2.imread(os.path.join(a.data, r["file"]))
        out = draw(img, r["res"])
        for g in gt[r["file"]]["boxes"]:
            x, y, w, h = g["box"]
            cv2.rectangle(out, (x, y), (x + w, y + h), (255, 255, 255), 1)
        cv2.imwrite(os.path.join(fd, r["file"].replace(".jpg", "_fail.jpg")), out)
        md.append("| %s | %s | %s | %d | %d |" % (r["file"], dict(r["res"]["counts"]), dict(r["gc"]), sum(r["fp"].values()), sum(r["fn"].values())))
    # ablations (fruit images only; each row re-runs the whole pipeline with one stage disabled)
    if not a.no_ablation:
        md += ["", "**Ablation (apples + oranges; one stage disabled per row)**", "",
               "| configuration | precision | recall | count-exact | median ms |", "|---|---|---|---|---|"]
        fnames = [r["file"] for r in fruit]
        for nm, ov in ABLATIONS.items():
            d = Detector(load_cfg(None, ov))
            for _ in range(2):
                d.process(warm)
            rr = run(d, a.data, gt, fnames)
            s = summarise(rr)
            md.append("| %s | %.1f%% | %.1f%% | %.0f%% | %.1f |" % (nm, 100 * s["ALL"]["precision"], 100 * s["ALL"]["recall"], 100 * s["_exact"], statistics.median(r["ms"] for r in rr)))
    md.append("")
    open(os.path.join(a.out, "results.md"), "w").write("\n".join(md))
    json.dump({"headline": {k: v for k, v in summarise(fruit).items()}, "n_images": len(rows)}, open(os.path.join(a.out, "results.json"), "w"), indent=1)
    print("\n".join(md))


if __name__ == "__main__":
    main()

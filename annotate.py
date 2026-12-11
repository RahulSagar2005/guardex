#!/usr/bin/env python3
"""annotate.py - tiny ground-truth box helper for REAL photos (needs a display; not usable headless).

  python annotate.py photos/ --classes apple,orange --out photos/gt.json

Keys: 1..9 = pick class then drag a box (ENTER/SPACE confirms, c cancels) | u = undo last box |
      n = next image | q = save and quit.   Output feeds eval.py:  python eval.py --data photos --gt photos/gt.json
"""
import argparse, glob, json, os
import cv2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder"), ap.add_argument("--classes", required=True), ap.add_argument("--out", required=True)
    a = ap.parse_args()
    classes = a.classes.split(",")
    gt = json.load(open(a.out)) if os.path.exists(a.out) else {}
    files = sorted(sum([glob.glob(os.path.join(a.folder, e)) for e in ("*.jpg", "*.jpeg", "*.png")], []))
    for p in files:
        fn = os.path.basename(p)
        img = cv2.imread(p)
        s = min(1.0, 1200.0 / max(img.shape[:2]))
        boxes = gt.get(fn, {}).get("boxes", [])
        while True:
            view = cv2.resize(img, None, fx=s, fy=s)
            for b in boxes:
                x, y, w, h = [int(v * s) for v in b["box"]]
                cv2.rectangle(view, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(view, b["cls"], (x, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.putText(view, "%s | classes: %s | n=next u=undo q=quit" % (fn, " ".join("%d:%s" % (i + 1, c) for i, c in enumerate(classes))),
                        (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
            cv2.imshow("annotate", view)
            k = cv2.waitKey(0) & 0xFF
            if k == ord("q"):
                gt[fn] = {"synthetic": False, "boxes": boxes}
                json.dump(gt, open(a.out, "w"), indent=1)
                return
            if k == ord("n"):
                break
            if k == ord("u") and boxes:
                boxes.pop()
            if ord("1") <= k <= ord("9") and k - ord("1") < len(classes):
                x, y, w, h = cv2.selectROI("annotate", view, False)
                if w > 2 and h > 2:
                    boxes.append({"cls": classes[k - ord("1")], "box": [round(x / s), round(y / s), round(w / s), round(h / s)]})
        gt[fn] = {"synthetic": False, "boxes": boxes}
        json.dump(gt, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()

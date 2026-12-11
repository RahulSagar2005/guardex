# Guardex AI - training-free multi-instance product detector

Finds, outlines, numbers, labels and counts every instance of each product type in a photo, a folder, or a video stream.
**No pretrained model, no weights, no training data, no GPU, offline.** Classical CV only (OpenCV imgproc, NumPy, SciPy, scikit-image).
One `config.yaml`, no per-image constants.

```
pip install -r requirements.txt            # Python 3.10+ (built on 3.12)
python check_rules.py                      # fails if any banned import / model file / cv2.dnn / cascade is present
python detect.py --image photo.jpg --out out.jpg --json out.json [--debug]
python detect.py --image photo.jpg --exemplar apple=x,y,w,h --exemplar orange=x,y,w,h --out out.jpg   # Mode B (few-shot)
python detect.py --folder photos/ --out outs/
python detect.py --video clip.mp4 --out out.mp4
python synth_augment.py --out data/test --seeds 100-111 && python eval.py --data data/test --out results
python annotate.py photos/ --classes apple,orange --out photos/gt.json   # your real photos -> eval.py --gt
```

Files (8): `detect.py` `config.yaml` `check_rules.py` `eval.py` `synth_augment.py` `annotate.py` `requirements.txt` `README.md`.

## Approach (for the form)
The image is first lighting-normalised (partial gray-world + CLAHE on L). A background colour model is then learned from the image
border alone (k-means in Lab) and fused with edge density and centre-surround saliency; Otsu plus morphology gives a foreground mask.
Touching items are separated by distance transform, h-maxima markers and watershed (Hough-circle and convexity-defect rescue for
stubborn blobs), and a median+MAD size consensus drops specks. Each region gets a colour/shape/texture descriptor; the descriptors of
this one image are clustered (k-means, k by silhouette) and each cluster is named by an editable colour/shape rule table, or
by a few exemplar boxes (Mode B). Confidence combines segmentation quality, distance to the cluster/prototype and shape consistency;
uncertain items are drawn dashed and flagged, never dropped.

## The three questions

### 1. How do I SEARCH the image?  (`normalise`, `estimate_background`, `fg_score`, `foreground_mask`, `split_mask`, `size_filter`)
- **Illumination**: gray-world gains (strength 0.6, clipped 0.7-1.45, deliberately partial so a coloured table is not "corrected" away),
  CLAHE on L, Gaussian blur. Highlights = V>0.93 & S<0.20: *ignored* when describing and closed by fill-holes (no inpainting; cheaper).
  Shadows: darker pixels with unchanged chroma get their L-difference weighted 0.2, so a soft shadow does not become foreground.
- **Background without knowing its colour**: k-means (k=3) on the 5% border strip; clusters covering >=15% of the border are "background".
  Score = 0.70 chroma/Lab distance to the nearest background cluster + 0.10 edge density + 0.20 centre-surround saliency. Otsu threshold
  (floor 0.30) -> open/close -> fill holes. GrabCut refinement exists behind `bg.grabcut: true` (off: costs time, no measured gain here).
- **Splitting**: distance transform, h-maxima (h = 0.22 x reference radius) computed per component crop, watershed. Fragments below 22% of the
  reference item area get their marker removed. Rescue for blobs still >=1.6x a reference item: Hough circles (only for blobs with aspect
  <=2.6 and rect-fill <=0.86, i.e. possibly fused round items) or the two deepest convexity defects (blobs with solidity <0.93); rescue
  fragments must be >=60% of an item. Ellipse-fit residual is stored per item and feeds confidence.
- **Size consensus**: keep |log(area/median)| <= 3 x max(1.4826 MAD, 0.45): a ~3.5x size range survives (big + small orange).

### 2. How do I DESCRIBE a region?  (`describe`, `weighted_vec`)
| group | content | dim | weight |
|---|---|---|---|
| colour | 12-bin circular hue histogram (soft-binned, saturation-weighted, sqrt) + 4-bin saturation hist + mean Lab a*, b* | 18 | **0.50** |
| shape | circularity, solidity, min-area-rect fill, aspect, Hu moments 1-3 | 7 | **0.30** |
| texture | 10-bin uniform LBP (hand-written, dead-zone 1.5) | 10 | **0.20** |

Each group is divided by sqrt(dim) before weighting, so the weights are the real contribution of each group. Colour is sampled from an
eroded core with highlight pixels removed.

### 3. How do I DECIDE the label?  (`mode_a`, `mode_b`, `score_confidence`)
- **Mode A (default, zero input)**: level 1 shape-only partition (only on strong evidence, e.g. bottle vs carton vs round; a lone odd shape is
  attached to the nearest group and flagged `shape_outlier`), level 2 colour+shape+texture k-means, k in 1..5 by silhouette (best silhouette
  <0.45 => one class). Clusters are named by the first matching rule in `config.yaml: naming` (hue range with wrap-around, saturation,
  circularity, aspect, rect-fill, solidity). No rule fires => `type-A`, `type-B`... If two clusters get the same name (typical colour-cast
  confusion) the items are flagged `ambiguous_name` and sent to review. The rule table is data: add a row for any product.
- **Mode B (`--exemplar class=x,y,w,h`)**: prototype descriptor + per-dimension spread from 16 pixel-subsample bootstraps of the exemplar
  (floored); accept if RMS z-distance <= 3.0. Second vote: multi-scale (0.7/1.0/1.4) template matching on the normalised hue-saturation
  back-projection. Fails either vote => labelled `unmatched`, dashed, flagged.
- **Confidence** = seg^0.40 x distance^0.35 x shape^0.25 (x0.6 when object and background colours are too close). seg = contour edge
  support, solidity, contrast to background. Below 0.55, or flagged `shape_outlier`/`ambiguous_name`: dashed outline + `needs_review`.
  NMS (IoU 0.55) at the end.

## Results (SYNTHETIC test set - rendered scenes, NOT real photos)
Test set: seeds 100-111 (never looked at while developing; development used seeds 0-5). 12 scenes x 13 variants = 156 images
(orig, brightness x2, warm/cool cast, shadow band, rotation, scale, blur, noise, JPEG q20, 640x360 CCTV crop, "bad light"). Ground truth =
visible masks (objects >=30% visible are counted). The test set was evaluated once; no code or config change was made afterwards.

| apples + oranges (130 images) | precision | recall | TP | FP | FN |
|---|---|---|---|---|---|
| apple | 97.0% | 93.3% | 546 | 17 | 39 |
| orange | 96.5% | 95.4% | 558 | 20 | 27 |
| **all** | **95.6%** | **94.4%** | 1104 | 51 | 66 |

Count exact (every class) on **79%** of images (target 80%: **missed by 1 point**). Wrongly named items appear as FP in other classes.

| target | result |
|---|---|
| recall >= 90% | 94.4% (met) |
| precision >= 90% | 95.6% (met) |
| count exact >= 80% of images | 79% (not met) |
| < 150 ms / 1280-px photo | median 95.7 ms, p95 133 ms, 640x360 median 90 ms (met, on this 1-core sandbox CPU) |

Per variant (count-exact): orig/blur/bright/CCTV/JPEG/noise/rot 90%, scale 80%, shadow 80%, cast_cool 70%, **cast_warm 50%, badlight 30%**.

**Ablation** (same 130 images):

| configuration | precision | recall | count-exact | median ms |
|---|---|---|---|---|
| full pipeline | 95.6% | 94.4% | 79% | 89.0 |
| no illumination normalisation | 90.8% | 90.7% | 69% | 76.4 |
| no watershed split | 77.8% | 65.6% | 27% | 69.7 |
| no size filter | 95.6% | 94.4% | 79% | 75.0 |

The size filter shows **no measurable effect** here: the synthetic scenes contain no specks or table-sized blobs, so this test cannot
prove it earns its place. It stays because it guards against real-world clutter; this is unverified.

Stretch (bottles + cartons, 26 images): precision 49.6%, recall 60.5%, count-exact 19%. Not good enough; see limits.
Full tables, per-variant breakdown and worst images: `results/results.md`, `results/failures/`.

## Honest limits and failures
- **All numbers are synthetic.** No real photos were supplied, so there are no hand-annotated real images. Rendered balls on clean
  tables are easier than a factory photo. Run `annotate.py` + `eval.py --gt` on your own photos before believing any number here.
- **Colour casts and bad light break the naming, not the finding.** Under a strong warm cast (cast_warm 50%, badlight 30% count-exact)
  objects are still found, but red/yellow apples are named "orange". These are mostly dashed and flagged (`ambiguous_name`), not silent.
- **Items in deep shadow on a dark table** can be missed entirely (colour too close to the shadowed background); the "colours too close"
  warning only fires when the *detected* objects are close to the background, so a fully missed object is not flagged.
- **Bottles/cartons are a stretch case.** Colour-first clustering groups random-coloured bottles by colour; label stripes split items;
  elongated items defeat the distance-transform size reference. Cartons are named only when rect-fill and solidity rules fire.
- **Mode B** was only demonstrated on one image (9/9 correct), not evaluated. Its distance floor is generous: one apple exemplar also
  accepted green and yellow apples. Give one exemplar per variety to separate them.
- **Video** reuses the background model for 30 frames and re-clusters every frame; there is no tracking, so IDs and cluster membership can
  flicker. Per-frame cost ~90 ms (24-frame test clip), not evaluated for accuracy.
- Cold start: the first image in a fresh process took ~240 ms (imports/initialisation); steady state is ~90-95 ms.
- Timing was measured on a 1-core sandbox, not your laptop: re-run `python eval.py` there.
- `annotate.py` needs a display and could not be run in the headless build environment (syntax-checked only).
- Not handled: overlapping fruit hidden by more than ~50%, transparent/reflective bottles, multi-product patterned tables that match the
  border statistics, camera motion blur beyond sigma 2.5.

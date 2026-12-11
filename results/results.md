# Evaluation  (SYNTHETIC test set: rendered scenes, not real photos)

**Headline: apples + oranges**  (130 images, count-exact on 79% of images)

| class | precision | recall | TP | FP | FN | mean abs count err / img |
|---|---|---|---|---|---|---|
| apple | 97.0% | 93.3% | 546 | 17 | 39 | 0.18 |
| bottle | 0.0% | 0.0% | 0 | 7 | 0 | 7.00 |
| carton | 0.0% | 0.0% | 0 | 6 | 0 | 3.00 |
| orange | 96.5% | 95.4% | 558 | 20 | 27 | 0.35 |
| type-A | 0.0% | 0.0% | 0 | 1 | 0 | 1.00 |
| ALL | 95.6% | 94.4% | 1104 | 51 | 66 | 0.64 |

**Stretch: bottles + cartons**  (26 images, count-exact on 19% of images)

| class | precision | recall | TP | FP | FN | mean abs count err / img |
|---|---|---|---|---|---|---|
| apple | 0.0% | 0.0% | 0 | 14 | 0 | 3.50 |
| bottle | 69.0% | 75.0% | 78 | 35 | 26 | 0.88 |
| carton | 50.0% | 44.0% | 40 | 40 | 51 | 2.04 |
| type-A | 0.0% | 0.0% | 0 | 27 | 0 | 3.86 |
| type-B | 0.0% | 0.0% | 0 | 4 | 0 | 2.00 |
| ALL | 49.6% | 60.5% | 118 | 120 | 77 | 4.65 |

**Timing (this machine, 1 CPU core, per image, excludes JPEG decode and drawing)**

| input | n | median ms | mean ms | p95 ms |
|---|---|---|---|---|
| 1280x720 (resized internally to 640) | 144 | 95.7 | 99.7 | 133.4 |
| 640x360 CCTV-like | 12 | 90.2 | 100.9 | 138.7 |

**Per-variant breakdown (apples + oranges)**

| variant | images | recall | precision | count-exact |
|---|---|---|---|---|
| badlight | 10 | 77% | 77% | 30% |
| blur | 10 | 98% | 99% | 90% |
| bright_hi | 10 | 98% | 99% | 90% |
| bright_lo | 10 | 98% | 99% | 90% |
| cast_cool | 10 | 94% | 96% | 70% |
| cast_warm | 10 | 83% | 86% | 50% |
| cctv | 10 | 98% | 99% | 90% |
| jpeg | 10 | 98% | 99% | 90% |
| noise | 10 | 98% | 99% | 90% |
| orig | 10 | 98% | 99% | 90% |
| rot | 10 | 99% | 100% | 90% |
| scale | 10 | 92% | 94% | 80% |
| shadow | 10 | 97% | 98% | 80% |

**Worst images (saved to results/failures/)**

| image | predicted | ground truth | FP | FN |
|---|---|---|---|---|
| s107_cast_cool.jpg | {'carton': 9, 'type-A': 8} | {'carton': 4, 'bottle': 4} | 17 | 8 |
| s107_bright_hi.jpg | {'carton': 9, 'bottle': 6} | {'carton': 4, 'bottle': 4} | 15 | 8 |
| s107_bright_lo.jpg | {'carton': 5, 'bottle': 7} | {'carton': 4, 'bottle': 4} | 11 | 7 |
| s107_shadow.jpg | {'bottle': 3, 'carton': 3, 'apple (green)': 7} | {'carton': 4, 'bottle': 4} | 11 | 6 |
| s107_badlight.jpg | {'carton': 5, 'bottle': 6} | {'carton': 4, 'bottle': 4} | 9 | 6 |
| s107_cast_warm.jpg | {'bottle': 5, 'type-B': 1, 'type-A': 5} | {'carton': 4, 'bottle': 4} | 8 | 5 |
| s101_orig.jpg | {'type-B': 3, 'type-A': 4, 'bottle': 2} | {'carton': 3, 'bottle': 4} | 7 | 5 |
| s107_cctv.jpg | {'bottle': 6, 'type-A': 3} | {'carton': 4, 'bottle': 4} | 6 | 5 |

**Ablation (apples + oranges; one stage disabled per row)**

| configuration | precision | recall | count-exact | median ms |
|---|---|---|---|---|
| full pipeline | 95.6% | 94.4% | 79% | 89.0 |
| no illumination norm. | 90.8% | 90.7% | 69% | 76.4 |
| no watershed split | 77.8% | 65.6% | 27% | 69.7 |
| no size filter | 95.6% | 94.4% | 79% | 75.0 |

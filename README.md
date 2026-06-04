# YOLO-VPB 🚗

**Vertical Position Bias for Pothole and Manhole Detection in High-Aspect-Ratio Dashcam Images**
Problem: Standard YOLO models assume **square inputs** (e.g. 640×640).  
Real dashcam footage is **wide and rectangular** — in our dataset, 540×1536 px (ratio 1:2.84).

Forcing square inputs causes two compounding failures:
- **Geometric distortion** — letterboxing breaks bounding box localization for small objects like potholes
- **Wasted capacity** — over 60% of pixels become uninformative padding

Beyond geometry, dashcam images have a strong **vertical spatial prior**: road damage *always* appears in the **lower part of the frame**. Standard detectors ignore this completely.


## Our Solution: YOLO-VPB

We add a learnable **row-wise bias** to the three PAN neck outputs (P3, P4, P5):

```
Y = X + σ · b

X : feature tensor  [B × C × H × W]
b : row bias        [1 × 1 × H × 1]  — one scalar per row, broadcast
σ : learnable scale — controls overall bias magnitude
```

After training, the bias learns to:
- 🔴 **Amplify** road-surface rows (lower frame)  
- 🔵 **Suppress** sky and horizon rows (upper frame)

**Total cost: 122 parameters (+0.0047% overhead)**

| Scale | Stride | Rows | Params |
|-------|--------|------|--------|
| P3 | 8 | 68 | 69 |
| P4 | 16 | 34 | 35 |
| P5 | 32 | 17 | 18 |
| **Total** | — | — | **122** |

---

## Dataset: RePoMaD

**Re**al-world **Po**thole and **Ma**nhole **D**ataset — collected in Konya, Turkey.

| | |
|---|---|
| Resolution | 540 × 1536 px |
| Total images | 640 |
| Labeled images | 418 |
| Background images | 222 |
| Pothole boxes | 484 |
| Manhole boxes | 236 |
| Night images | 16.9% |
| Conditions | Daytime · Nighttime · Rain |

📦 **Download:** [RePoMad.rar](https://github.com/zehracee/YOLO-VPB/raw/main/RePoMad.rar)

Place the dataset at `dataset/RePoMad/` with the structure:
```
dataset/RePoMad/
├── images/
│   ├── img_001.jpg
│   └── ...
└── labels/
    ├── img_001.txt   ← YOLO format: class cx cy w h
    └── ...
```

Classes: `0 = pothole` · `1 = manhole`

---


## Files

```
YOLO-VPB/
├── yolo_vpb.py          ← Main file: VPB module, trainer, folds, training
├── README.md
├── requirements.txt
├── ├── dataset/
			RePoMad

```

---

## Citation

```bibtex
@article{yucel2026yolovpb,
  title   = {YOLO-VPB: Vertical Position Bias for Pothole and Manhole
             Detection in High-Aspect-Ratio Dashcam Images},
  author  = {Yucel, Zehra},
  year    = {2025},
  note    = {https://github.com/zehracee/YOLO-VPB}
}
```

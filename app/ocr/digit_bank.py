"""Local offline digit bank and custom handwritten digit trainer (OpenCV HOG + scikit-learn)."""
import os
import pickle
import re
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

_MODEL_CACHE: Dict[str, object] = {"mtime": None, "payload": None}


def get_digit_bank_dir() -> Path:
    """Returns the writable per-user digit_bank directory and ensures 0-9 folders exist."""
    base = Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "OMREvaluationSystem" / "digit_bank"
    for d in "0123456789":
        (base / d).mkdir(parents=True, exist_ok=True)
    return base


def get_model_path() -> Path:
    """Returns path to the per-user trained custom digit classifier."""
    return get_digit_bank_dir() / "custom_digit_model.pkl"


def get_bundled_model_path() -> Path:
    """Returns path to the pre-trained model bundled in resources/ (for client installers)."""
    if getattr(sys, "frozen", False):
        base = Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
    else:
        base = Path(__file__).resolve().parent.parent.parent
    return base / "resources" / "custom_digit_model.pkl"


def get_digit_bank_counts() -> Dict[str, int]:
    """Returns the number of saved sample images per digit (0-9)."""
    bank = get_digit_bank_dir()
    exts = {".png", ".jpg", ".jpeg", ".bmp"}
    counts: Dict[str, int] = {}
    for d in "0123456789":
        d_dir = bank / d
        counts[d] = sum(1 for p in d_dir.iterdir() if p.is_file() and p.suffix.lower() in exts)
    return counts


def extract_digit_features(img: np.ndarray) -> Optional[np.ndarray]:
    """Extracts normalized 28x28 HOG + 7x7 ink-density features from a digit crop."""
    if img is None or img.size == 0:
        return None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img.copy()
    ys, xs = np.where(gray < 175)
    if len(xs) < 25:
        return None
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    sub = 255 - gray[y0:y1 + 1, x0:x1 + 1]
    sh, sw = sub.shape
    side = max(sh, sw) + 4
    canvas = np.zeros((side, side), dtype=np.uint8)
    dy, dx = (side - sh) // 2, (side - sw) // 2
    canvas[dy:dy + sh, dx:dx + sw] = sub

    norm28 = cv2.resize(canvas, (28, 28), interpolation=cv2.INTER_AREA)
    f28 = norm28.astype(np.float32) / 255.0
    gx = cv2.Sobel(f28, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(f28, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    ang = (np.arctan2(gy, gx) + np.pi) * (8.0 / (2.0 * np.pi))
    bins = np.clip(ang.astype(np.int32), 0, 7)
    hog_cells = []
    for r in range(0, 28, 7):
        for c in range(0, 28, 7):
            hist = np.bincount(bins[r:r + 7, c:c + 7].ravel(), weights=mag[r:r + 7, c:c + 7].ravel(), minlength=8)
            norm = float(np.linalg.norm(hist)) + 1e-6
            hog_cells.append((hist / norm).astype(np.float32))
    grid7 = cv2.resize(norm28, (7, 7), interpolation=cv2.INTER_AREA).flatten().astype(np.float32) / 255.0
    return np.concatenate(hog_cells + [grid7])


def save_corrected_20q_digits(id_boxes_path: Path, corrected_ht: str, stem: str) -> int:
    """Saves occupied 20Q ID box crops into digit_bank/<digit>/ when box count matches typed digits."""
    if not id_boxes_path.exists():
        return 0
    ht_u = str(corrected_ht or "").strip().upper()
    if "-" in ht_u:
        id_part = ht_u.split("-")[-1]
    else:
        id_part = ht_u
    id_digits = re.sub(r"\D", "", id_part)
    if not id_digits or len(id_digits) > 3:
        return 0

    cl_id = cv2.imread(str(id_boxes_path))
    if cl_id is None or cl_id.size == 0:
        return 0

    bw_id = cl_id.shape[1] / 3.0
    occupied = []
    for b in range(3):
        b_crop = cl_id[4:-4, int(b * bw_id + 6):int((b + 1) * bw_id - 6)]
        if b_crop.size == 0:
            continue
        c_gray = cv2.cvtColor(b_crop, cv2.COLOR_BGR2GRAY)
        ys, xs = np.where(c_gray < 175)
        if len(xs) < 45:
            continue
        ink_h = int(ys.max() - ys.min() + 1)
        ink_w = int(xs.max() - xs.min() + 1)
        if ink_w >= 2.2 * ink_h and ink_h <= 12:
            continue  # Ignore '-' dash
        tight = b_crop[
            max(0, int(ys.min()) - 2):min(b_crop.shape[0], int(ys.max()) + 3),
            max(0, int(xs.min()) - 2):min(b_crop.shape[1], int(xs.max()) + 3),
        ]
        occupied.append((b, tight))

    if len(occupied) != len(id_digits):
        return 0

    bank = get_digit_bank_dir()
    safe_stem = re.sub(r"[^A-Za-z0-9_-]", "_", stem)
    saved = 0
    for (b, crop_img), digit in zip(occupied, id_digits):
        out_path = bank / digit / f"{safe_stem}_b{b}.png"
        if cv2.imwrite(str(out_path), crop_img):
            saved += 1
    return saved


def train_digit_model(min_samples_per_class: int = 2, min_classes: int = 2) -> Tuple[bool, str, Dict[str, int]]:
    """Trains an offline SVC digit classifier on all samples in digit_bank/0..9."""
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    bank = get_digit_bank_dir()
    exts = {".png", ".jpg", ".jpeg", ".bmp"}
    X_list = []
    y_list = []
    counts: Dict[str, int] = {}

    per_class_feats: Dict[str, list] = {}
    for d in "0123456789":
        feats = []
        for p in sorted((bank / d).iterdir()):
            if p.is_file() and p.suffix.lower() in exts:
                im = cv2.imread(str(p))
                f = extract_digit_features(im)
                if f is not None:
                    feats.append(f)
        counts[d] = len(feats)
        if len(feats) >= min_samples_per_class:
            per_class_feats[d] = feats

    if len(per_class_feats) < min_classes:
        return (
            False,
            f"Need at least {min_samples_per_class} samples in at least {min_classes} digit folders "
            f"(currently {len(per_class_feats)} digits qualify).",
            counts,
        )

    for d, feats in per_class_feats.items():
        for f in feats:
            X_list.append(f)
            y_list.append(d)

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list)
    clf = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=5.0, probability=True, random_state=42))
    clf.fit(X, y)

    model_path = get_model_path()
    tmp_path = model_path.with_suffix(".tmp")
    payload = {
        "model": clf,
        "classes": sorted(per_class_feats.keys()),
        "counts": counts,
    }
    with open(tmp_path, "wb") as f:
        pickle.dump(payload, f)
    os.replace(tmp_path, model_path)
    _MODEL_CACHE["mtime"] = None
    _MODEL_CACHE["payload"] = None

    total_used = len(y_list)
    return (
        True,
        f"Trained custom digit model on {total_used} samples across {len(per_class_feats)} digits ({', '.join(sorted(per_class_feats.keys()))}).",
        counts,
    )


def predict_digit(box_bgr: np.ndarray) -> Tuple[str, float]:
    """Predicts a digit (0-9) and probability using the custom trained model if available."""
    model_path = get_model_path()
    if not model_path.exists():
        model_path = get_bundled_model_path()
    if not model_path.exists():
        return "", 0.0

    try:
        mtime = model_path.stat().st_mtime
        if _MODEL_CACHE["mtime"] != mtime or _MODEL_CACHE["payload"] is None:
            with open(model_path, "rb") as f:
                _MODEL_CACHE["payload"] = pickle.load(f)
                _MODEL_CACHE["mtime"] = mtime
        payload = _MODEL_CACHE["payload"]
        feat = extract_digit_features(box_bgr)
        if feat is None:
            return "", 0.0
        probs = payload["model"].predict_proba([feat])[0]
        best_idx = int(np.argmax(probs))
        classes = payload["model"].classes_
        return str(classes[best_idx]), float(probs[best_idx])
    except Exception:
        return "", 0.0

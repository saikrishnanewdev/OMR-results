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
_LETTER_MODEL_CACHE: Dict[str, object] = {"mtime": None, "payload": None}
_ONNX_CACHE: Dict[str, object] = {"sess": None, "input_name": None}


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


def extract_digit_features(img: np.ndarray, allow_blank: bool = False) -> Optional[np.ndarray]:
    """Extracts normalized 28x28 Sobel HOG + 7x7 ink-density features from a crop."""
    if img is None or img.size == 0:
        return None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img.copy()
    ys, xs = np.where(gray < 175)
    if len(xs) < 25:
        return np.zeros(177, dtype=np.float32) if allow_blank else None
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


def predict_onnx_digit(box_bgr: np.ndarray) -> Tuple[str, float]:
    """Predicts a digit (0-9) using the bundled lightweight MNIST ONNX CNN."""
    if getattr(sys, "frozen", False):
        base = Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
    else:
        base = Path(__file__).resolve().parent.parent.parent
    onnx_path = base / "resources" / "mnist_digit.onnx"
    if not onnx_path.exists():
        return "", 0.0

    try:
        if _ONNX_CACHE["sess"] is None:
            import onnxruntime as ort
            sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
            _ONNX_CACHE["sess"] = sess
            _ONNX_CACHE["input_name"] = sess.get_inputs()[0].name

        gray = cv2.cvtColor(box_bgr, cv2.COLOR_BGR2GRAY) if box_bgr.ndim == 3 else box_bgr.copy()
        ys, xs = np.where(gray < 175)
        if len(xs) < 25:
            return "", 0.0
        sub = 255 - gray[int(ys.min()):int(ys.max()) + 1, int(xs.min()):int(xs.max()) + 1]
        # Slightly thicken thin pen strokes to match MNIST stroke weight
        sub = cv2.dilate(sub, np.ones((2, 2), np.uint8), iterations=1)
        sh, sw = sub.shape
        side = int(max(sh, sw) * 1.35)
        canvas = np.zeros((side, side), dtype=np.uint8)
        dy, dx = (side - sh) // 2, (side - sw) // 2
        canvas[dy:dy + sh, dx:dx + sw] = sub
        norm28 = cv2.resize(canvas, (28, 28), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        inp = norm28.reshape(1, 1, 28, 28)

        logits = _ONNX_CACHE["sess"].run(None, {_ONNX_CACHE["input_name"]: inp})[0][0]
        exp_l = np.exp(logits - np.max(logits))
        probs = exp_l / np.sum(exp_l)
        best_idx = int(np.argmax(probs))
        return str(best_idx), float(probs[best_idx])
    except Exception:
        return "", 0.0


# ------------------------------------------------------------------------------
# A-Z Letter Bank (20Q Candidate Name boxes)
# ------------------------------------------------------------------------------

def get_letter_bank_dir() -> Path:
    """Returns the writable per-user letter_bank directory and ensures A-Z + SPACE folders exist."""
    base = Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "OMREvaluationSystem" / "letter_bank"
    for ch in list("ABCDEFGHIJKLMNOPQRSTUVWXYZ") + ["SPACE"]:
        (base / ch).mkdir(parents=True, exist_ok=True)
    return base


def get_letter_model_path() -> Path:
    """Returns path to the per-user trained custom letter classifier."""
    return get_letter_bank_dir() / "custom_letter_model.pkl"


def get_bundled_letter_model_path() -> Path:
    """Returns path to the pre-trained letter model bundled in resources/."""
    if getattr(sys, "frozen", False):
        base = Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
    else:
        base = Path(__file__).resolve().parent.parent.parent
    return base / "resources" / "custom_letter_model.pkl"


def get_letter_bank_counts() -> Dict[str, int]:
    """Returns the number of saved sample images per letter (A-Z + SPACE)."""
    bank = get_letter_bank_dir()
    exts = {".png", ".jpg", ".jpeg", ".bmp"}
    return {
        ch: sum(1 for p in (bank / ch).iterdir() if p.is_file() and p.suffix.lower() in exts)
        for ch in list("ABCDEFGHIJKLMNOPQRSTUVWXYZ") + ["SPACE"]
    }


def extract_20q_name_boxes(name_raw_bgr: np.ndarray, include_internal_spaces: bool = False) -> list:
    """Splits 20Q name_raw into letter box crops (and optionally internal space boxes) using red vertical grid lines."""
    if name_raw_bgr is None or name_raw_bgr.size == 0:
        return []
    h, w = name_raw_bgr.shape[:2]
    b, g, r = cv2.split(name_raw_bgr)
    red_col = ((r.astype(int) - g.astype(int) > 30) & (r.astype(int) - b.astype(int) > 30)).mean(axis=0)
    r_xs = np.where(red_col > 0.30)[0]
    v_lines = []
    for rx in r_xs:
        if not v_lines or rx > v_lines[-1][-1] + 2:
            v_lines.append([int(rx)])
        else:
            v_lines[-1].append(int(rx))
    centers = [int(round(sum(gr) / len(gr))) for gr in v_lines]

    cells = [(centers[i], centers[i + 1]) for i in range(len(centers) - 1) if 28 <= (centers[i + 1] - centers[i]) <= 60]
    if len(cells) < 5:
        return []

    clean = name_raw_bgr.copy()
    cb, cg, cr = cv2.split(clean)
    red_mask = (cr > 95) & (cr.astype(int) - cg.astype(int) > 15) & (cr.astype(int) - cb.astype(int) > 10)
    clean[red_mask] = [255, 255, 255]

    all_cells = []
    for idx, (x0, x1) in enumerate(cells):
        box = clean[4:max(5, h - 4), min(w - 1, x0 + 3):max(x0 + 4, x1 - 3)]
        if box.size == 0:
            continue
        gray = cv2.cvtColor(box, cv2.COLOR_BGR2GRAY)
        ys, xs = np.where(gray < 175)
        if len(xs) < 30:
            all_cells.append((idx, box, False))
        else:
            tight = box[
                max(0, int(ys.min()) - 2):min(box.shape[0], int(ys.max()) + 3),
                max(0, int(xs.min()) - 2):min(box.shape[1], int(xs.max()) + 3),
            ]
            all_cells.append((idx, tight, True))

    if not include_internal_spaces:
        return [(idx, crop) for idx, crop, occ in all_cells if occ]

    occ_indices = [i for i, (_, _, occ) in enumerate(all_cells) if occ]
    if not occ_indices:
        return []
    return all_cells[occ_indices[0]:occ_indices[-1] + 1]


def save_corrected_20q_letters(name_raw_path: Path, corrected_name: str, stem: str) -> int:
    """Saves occupied 20Q Name box crops (and internal SPACE boxes) into letter_bank/."""
    if not name_raw_path.exists():
        return 0
    norm_name = re.sub(r"\s+", " ", re.sub(r"[^A-Z\s]", " ", str(corrected_name or "").upper())).strip()
    letters_only = norm_name.replace(" ", "")
    if not letters_only:
        return 0

    name_raw = cv2.imread(str(name_raw_path))
    bank = get_letter_bank_dir()
    safe_stem = re.sub(r"[^A-Za-z0-9_-]", "_", stem)
    saved = 0

    all_boxes = extract_20q_name_boxes(name_raw, include_internal_spaces=True)
    if all_boxes and len(all_boxes) == len(norm_name):
        for (idx, crop_img, _), ch in zip(all_boxes, norm_name):
            folder = "SPACE" if ch == " " else ch
            out_path = bank / folder / f"{safe_stem}_n{idx}.png"
            if cv2.imwrite(str(out_path), crop_img):
                saved += 1
        return saved

    occupied = extract_20q_name_boxes(name_raw, include_internal_spaces=False)
    if len(occupied) != len(letters_only):
        return 0
    for (idx, crop_img), ch in zip(occupied, letters_only):
        out_path = bank / ch / f"{safe_stem}_n{idx}.png"
        if cv2.imwrite(str(out_path), crop_img):
            saved += 1
    return saved


def train_letter_model(min_samples_per_class: int = 2, min_classes: int = 2) -> Tuple[bool, str, Dict[str, int]]:
    """Trains an offline SVC letter classifier on all samples in letter_bank/A..Z."""
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    bank = get_letter_bank_dir()
    exts = {".png", ".jpg", ".jpeg", ".bmp"}
    X_list, y_list = [], []
    counts: Dict[str, int] = {}
    per_class_feats: Dict[str, list] = {}

    for ch in list("ABCDEFGHIJKLMNOPQRSTUVWXYZ") + ["SPACE"]:
        feats = []
        for p in sorted((bank / ch).iterdir()):
            if p.is_file() and p.suffix.lower() in exts:
                im = cv2.imread(str(p))
                f = extract_digit_features(im, allow_blank=(ch == "SPACE"))
                if f is not None:
                    feats.append(f)
        counts[ch] = len(feats)
        if len(feats) >= min_samples_per_class:
            per_class_feats[ch] = feats

    if len(per_class_feats) < min_classes:
        return (
            False,
            f"Need at least {min_samples_per_class} samples in at least {min_classes} letter folders "
            f"(currently {len(per_class_feats)} letters qualify).",
            counts,
        )

    for ch, feats in per_class_feats.items():
        for f in feats:
            X_list.append(f)
            y_list.append(ch)

    clf = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=5.0, probability=True, random_state=42))
    clf.fit(np.array(X_list, dtype=np.float32), np.array(y_list))

    model_path = get_letter_model_path()
    tmp_path = model_path.with_suffix(".tmp")
    with open(tmp_path, "wb") as f:
        pickle.dump({"model": clf, "classes": sorted(per_class_feats.keys()), "counts": counts}, f)
    os.replace(tmp_path, model_path)
    _LETTER_MODEL_CACHE["mtime"] = None
    _LETTER_MODEL_CACHE["payload"] = None

    return (
        True,
        f"Trained custom letter model on {len(y_list)} samples across {len(per_class_feats)} letters.",
        counts,
    )


def predict_letter(box_bgr: np.ndarray) -> Tuple[str, float]:
    """Predicts a letter (A-Z) and probability using the custom trained letter model if available."""
    model_path = get_letter_model_path()
    if not model_path.exists():
        model_path = get_bundled_letter_model_path()
    if not model_path.exists():
        return "", 0.0

    try:
        mtime = model_path.stat().st_mtime
        if _LETTER_MODEL_CACHE["mtime"] != mtime or _LETTER_MODEL_CACHE["payload"] is None:
            with open(model_path, "rb") as f:
                _LETTER_MODEL_CACHE["payload"] = pickle.load(f)
                _LETTER_MODEL_CACHE["mtime"] = mtime
        payload = _LETTER_MODEL_CACHE["payload"]
        feat = extract_digit_features(box_bgr, allow_blank=True)
        if feat is None:
            return "", 0.0
        probs = payload["model"].predict_proba([feat])[0]
        best_idx = int(np.argmax(probs))
        cls_name = str(payload["model"].classes_[best_idx])
        return (" " if cls_name == "SPACE" else cls_name), float(probs[best_idx])
    except Exception:
        return "", 0.0

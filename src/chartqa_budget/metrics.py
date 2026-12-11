"""Exact-match metric and frozen image/question features. No model inference."""

import re
import unicodedata
from decimal import Decimal, InvalidOperation

import numpy as np
from PIL import Image


def normalize_answer(value):
    return " ".join(
        unicodedata.normalize("NFKC", str(value))
        .casefold()
        .translate(str.maketrans({"−": "-", "–": "-", "—": "-", "’": "'", "‘": "'"}))
        .split()
    )


def exact_numeric(value):
    s = normalize_answer(value)
    # Accept valid thousands grouping only, not arbitrary spaces.
    pattern = r"[+-]?\d{1,3}(?:([ ,])\d{3})(?:\1\d{3})*(?:\.\d+)?(?:\s*%)?"
    if re.fullmatch(pattern, s):
        s = s.replace(",", "").replace(" ", "")
    m = re.fullmatch(r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?)\s*(%)?", s)
    if not m:
        return None
    try:
        value = Decimal(m[1])
        if not value.is_finite():
            return None
        return value, m[2] or ""
    except InvalidOperation:
        return None


def exact_pair(label, prediction):
    a, b = normalize_answer(label), normalize_answer(prediction)
    invalid = {"", "nan", "inf", "infinity", "-inf", "+inf", "none", "null"}
    if a in invalid or b in invalid:
        return False
    if a == b:
        return True
    x, y = exact_numeric(a), exact_numeric(b)
    return x is not None and y is not None and x == y


def exact_score(labels, prediction):
    assert isinstance(labels, list) and labels
    return int(any(exact_pair(label, prediction) for label in labels))


def extract_features(image, question):
    q = str(question).lower()
    words = re.findall("\\b\\w+\\b", q)
    count = bool(re.search("\\bhow many\\b|\\bnumber of\\b", q))
    calc = bool(
        re.search(
            "\\bsum\\b|\\btotal\\b|\\bdifference\\b|\\bratio\\b|\\baverage\\b|\\bmean\\b|\\bmore than\\b|\\bless than\\b|\\bcombined\\b",
            q,
        )
    )
    comparison = bool(
        re.search(
            "\\bhighest\\b|\\blowest\\b|\\blargest\\b|\\bsmallest\\b|\\bmaximum\\b|\\bminimum\\b|\\bmost\\b|\\bleast\\b",
            q,
        )
    )
    reading = not (count or calc or comparison)
    w, h = image.size
    assert w > 0 and h > 0
    a = (
        np.asarray(
            image.convert("L").resize((256, 256), Image.Resampling.BILINEAR), dtype=np.float64
        )
        / 255.0
    )
    dy, dx = np.gradient(a)
    grad = np.hypot(dx, dy)
    lap = a[1:-1, :-2] + a[1:-1, 2:] + a[:-2, 1:-1] + a[2:, 1:-1] - 4 * a[1:-1, 1:-1]
    hist = np.histogram(a, bins=32, range=(0, 1))[0].astype(float)
    p = hist[hist > 0] / hist.sum()
    entropy = -(p * np.log2(p)).sum()
    return np.array(
        [
            len(q),
            len(words),
            len(re.findall("\\d+(?:\\.\\d+)?", q)),
            count,
            calc,
            reading,
            comparison,
            np.log1p(w),
            np.log1p(h),
            np.log1p(w * h),
            w / h,
            a.std(),
            entropy,
            (grad > 0.08).mean(),
            lap.var(),
            (a < 0.25).mean(),
        ],
        dtype=np.float64,
    )

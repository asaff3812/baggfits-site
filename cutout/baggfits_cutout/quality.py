"""Automatic quality score for a cut-out, 0..100, with human-readable flags."""
from __future__ import annotations
import numpy as np, cv2


def iou(a: np.ndarray, b: np.ndarray, t=0.5) -> float:
    a, b = a > t, b > t
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 1.0


def score(alpha: np.ndarray, votes: list[np.ndarray]) -> tuple[float, list[str]]:
    flags: list[str] = []
    m = (alpha > 0.5).astype(np.uint8)
    area = m.mean()
    pts = 100.0

    # 1. agreement between independent models: the strongest signal we have
    if len(votes) > 1:
        ag = np.mean([iou(alpha, v) for v in votes])
        pts -= (1 - ag) * 60
        if ag < 0.85: flags.append(f"models disagree (agreement {ag:.2f})")

    # 2. size sanity
    if area < 0.03: pts -= 30; flags.append("object is tiny or missing")
    if area > 0.92: pts -= 25; flags.append("almost whole frame selected: background probably kept")

    # 3. fragments and holes
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    big = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] > 0.01 * m.size]
    if len(big) > 1: pts -= 8 * (len(big) - 1); flags.append(f"{len(big)} separate pieces")
    inv = (1 - m).astype(np.uint8)
    n2, _, st2, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    holes = [i for i in range(1, n2) if st2[i, cv2.CC_STAT_AREA] > 0.002 * m.size
             and st2[i, 0] > 0 and st2[i, 1] > 0
             and st2[i, 0] + st2[i, 2] < m.shape[1] and st2[i, 1] + st2[i, 3] < m.shape[0]]
    if holes: pts -= min(20, 5 * len(holes)); flags.append(f"{len(holes)} holes inside")

    # 4. rough edge: perimeter vs. a smoothed version of the same shape
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if cnts:
        c = max(cnts, key=cv2.contourArea)
        per, hull = cv2.arcLength(c, True), cv2.arcLength(cv2.convexHull(c), True)
        rough = per / max(hull, 1)
        if rough > 3.0: pts -= 10; flags.append("jagged edge")

    # 5. soft, undecided pixels = model unsure
    unsure = ((alpha > 0.1) & (alpha < 0.9)).sum() / max(m.sum(), 1)
    if unsure > 0.08: pts -= 10; flags.append("lots of semi-transparent pixels")
    return float(max(0.0, min(100.0, pts))), flags

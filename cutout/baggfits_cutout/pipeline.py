from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np, cv2
from PIL import Image, ImageOps
from . import backends as B
from .quality import score, iou


@dataclass
class CutoutResult:
    image: Image.Image            # RGBA, cropped to the garment
    score: float                  # 0..100
    flags: list[str]
    needs_review: bool            # True -> ask the user to touch up
    parts: dict[str, Image.Image] = field(default_factory=dict)   # worn mode: upper/lower/full
    used: list[str] = field(default_factory=list)


def strip_screenshot_ui(img: Image.Image) -> Image.Image:
    """If this is a phone screenshot of a social-media post, keep only the photo.
    UI chrome has a white/near-white background; the photo is the longest run of rows that are almost
    entirely non-white. Does nothing for ordinary photos."""
    a = np.asarray(img)
    nonwhite = (a.min(axis=2) < 235).mean(axis=1) > 0.9
    best, cur, start, bs = 0, 0, 0, 0
    for i, v in enumerate(nonwhite):
        if v:
            if cur == 0: start = i
            cur += 1
            if cur > best: best, bs = cur, start
        else:
            cur = 0
    h = a.shape[0]
    whitish_rows = 1 - nonwhite.mean()
    if best > 0.25 * h and whitish_rows > 0.2 and img.height / img.width > 1.5:   # tall + plenty of white UI = screenshot
        return img.crop((0, bs, img.width, bs + best))
    return img


def _load(img) -> Image.Image:
    img = ImageOps.exif_transpose(img if isinstance(img, Image.Image) else Image.open(img)).convert("RGB")
    img = strip_screenshot_ui(img)
    s = 1024 / max(img.size)
    return img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS) if s < 1 else img


def _clean(a: np.ndarray, keep_pieces: int = 1) -> np.ndarray:
    """Keep the largest piece(s), fill small holes, drop dust."""
    m = (a > 0.5).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n > 1:
        order = sorted(range(1, n), key=lambda i: -st[i, cv2.CC_STAT_AREA])
        keep = [i for i in order[:keep_pieces] if st[i, cv2.CC_STAT_AREA] > 0.002 * m.size] or order[:1]
        m = np.isin(lab, keep).astype(np.uint8)
    inv = 1 - m
    n, lab, st, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    for i in range(1, n):
        x, y, w, h = st[i, :4]
        if st[i, cv2.CC_STAT_AREA] < 0.004 * m.size and x > 0 and y > 0 and x + w < m.shape[1] and y + h < m.shape[0]:
            m[lab == i] = 1
    return a * cv2.dilate(m, np.ones((5, 5), np.uint8))   # zero outside kept pieces


def _skin_fraction(rgb: np.ndarray, mask: np.ndarray) -> float:
    """Share of masked pixels that look like skin (YCrCb range). A garment mask full of skin = wrong mask."""
    ycc = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
    skin = (ycc[..., 1] > 135) & (ycc[..., 1] < 175) & (ycc[..., 2] > 85) & (ycc[..., 2] < 130) & (ycc[..., 0] > 60)
    sel = mask > 0.5
    return float((skin & sel).sum() / max(sel.sum(), 1))


def _best_cloth(full_img, crop_img, box):
    """Garment model on the person-crop AND on the whole frame; keep whichever picks less skin."""
    cands = [B.cloth_masks(crop_img)]
    if box is not None:
        full = B.cloth_masks(full_img)
        cands.append({k: np.asarray(Image.fromarray((v * 255).astype(np.uint8)).crop(box), np.float32) / 255 for k, v in full.items()})
    rgb = np.asarray(crop_img)
    def bad(c):
        m = np.clip(sum(c.values()), 0, 1)
        return _skin_fraction(rgb, m) + (1.0 if (m > 0.5).mean() < 0.01 else 0.0)
    return min(cands, key=bad)


def _smooth(a: np.ndarray) -> np.ndarray:
    """Round off jagged mask edges: blur then re-threshold, keeping a soft 1px ramp."""
    s = max(3, int(max(a.shape) / 200)) | 1
    b = cv2.GaussianBlur(a.astype(np.float32), (0, 0), s / 2)
    return np.clip((b - 0.5) * 6 + 0.5, 0, 1)


def _refine(rgb: np.ndarray, soft: np.ndarray, hard: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Closed-form matting in a narrow band around the edge, then colour de-fringing."""
    from pymatting import estimate_alpha_cf, estimate_foreground_ml
    k = max(3, int(max(hard.shape) / 250)) | 1
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    fg = cv2.erode(hard, ker, iterations=2); bg = cv2.dilate(hard, ker, iterations=2)
    tri = np.full(hard.shape, 0.5, np.float64); tri[fg == 1] = 1.0; tri[bg == 0] = 0.0
    img = rgb.astype(np.float64) / 255
    ys, xs = np.where(bg > 0)
    if len(ys) == 0:
        return soft.astype(np.float64), img
    m = 8; y0, y1, x0, x1 = max(0, ys.min() - m), ys.max() + m, max(0, xs.min() - m), xs.max() + m
    alpha = np.zeros(hard.shape, np.float64); foreground = img.copy()
    try:
        a = np.clip(estimate_alpha_cf(img[y0:y1, x0:x1], tri[y0:y1, x0:x1]), 0, 1)
        alpha[y0:y1, x0:x1] = a
        foreground[y0:y1, x0:x1] = estimate_foreground_ml(img[y0:y1, x0:x1], a)
        # guard: matting must stay close to the mask it was seeded from, otherwise ignore it
        if iou(alpha, hard) < 0.9:
            alpha, foreground = _smooth(hard).astype(np.float64), img
    except Exception:
        alpha, foreground = soft.astype(np.float64), img
    return alpha, foreground


def cut_out(image, mode: str = "item", use_external: bool = True, review_below: float = 70.0,
            pad: float = 0.03) -> CutoutResult:
    """mode='item'  : a photo of a garment alone (flat-lay, hanger, floor).
       mode='worn'  : a photo of a person; returns each worn garment separately."""
    img = _load(image)
    used, votes = [], []
    box = None
    full_img = img
    if mode == "worn":
        # Stage 1: find the person and crop to them, so the garment model sees a big, well-framed subject.
        # (It fails on small people in wide shots; this fixes most of those.)
        p = B.isnet(img) > 0.5
        ys, xs = np.where(p)
        if len(ys) and p.mean() < 0.85:
            h, w = p.shape; my, mx = int(0.08 * (ys.max() - ys.min())), int(0.08 * (xs.max() - xs.min()))
            box = (max(0, xs.min() - mx), max(0, ys.min() - my), min(w, xs.max() + mx), min(h, ys.max() + my))
            img = img.crop(box)
            used.append("person-crop")
    rgb = np.asarray(img)

    for name, fn in (("birefnet", B.birefnet), ("isnet", B.isnet)):
        a = fn(img); votes.append(a); used.append(name)

    cloth = _best_cloth(full_img, img, box) if mode == "worn" else {}
    if mode == "worn":
        used.append("u2net_cloth_seg")
        # birefnet decides *where the person is*; the cloth model decides *which part is clothing*.
        garment = np.clip(sum(cloth.values()), 0, 1)
        person = np.mean(votes, axis=0)
        votes = [np.minimum(v, np.maximum(garment, 0.0)) for v in votes] + [garment]
        fused = np.minimum(garment, np.maximum(person, 0.6 * garment))
    else:
        # weight BiRefNet higher: far better on fine edges
        fused = 0.65 * votes[0] + 0.35 * votes[1]

    fused = _smooth(_clean(fused))
    alpha_final, fg = _refine(rgb, fused, (fused > 0.5).astype(np.uint8))
    s, flags = score(alpha_final, votes)
    if mode == "worn":
        sk = _skin_fraction(rgb, alpha_final)
        if sk > 0.35: s -= 30 * min(1, sk); flags.append(f"{sk:.0%} of the cut-out looks like skin")

    if use_external and s < review_below:
        for name, fn in (("photoroom", B.photoroom), ("removebg", B.removebg)):
            try:
                ext = fn(img)
            except Exception as e:
                flags.append(f"{name} failed: {e}"); continue
            if ext is None: continue
            used.append(name)
            cand = _clean(0.7 * ext + 0.3 * fused) if mode == "item" else _clean(np.minimum(ext, np.maximum(fused, 0.2)))
            a2, fg2 = _refine(rgb, cand, (cand > 0.5).astype(np.uint8))
            s2, f2 = score(a2, votes + [ext])
            if s2 > s: s, flags, alpha_final, fg = s2, f2, a2, fg2
            if s >= review_below: break

    out = np.dstack([(np.clip(fg, 0, 1) * 255).astype(np.uint8), (alpha_final * 255).astype(np.uint8)])
    pil = Image.fromarray(out, "RGBA")
    pil = _crop(pil, pad)
    parts = {}
    if mode == "worn":
        for k, m in cloth.items():
            mm = _clean(m * (alpha_final > 0.3))
            if (mm > 0.5).mean() < 0.01: continue
            if _skin_fraction(rgb, mm) > 0.5:      # the model marked skin as clothing: drop the part
                flags.append(f"dropped '{k}' part: mostly skin"); continue
            o = np.dstack([rgb, (np.clip(alpha_final * (cv2.GaussianBlur(mm, (0, 0), 1.2) > 0.4), 0, 1) * 255).astype(np.uint8)])
            parts[k] = _crop(Image.fromarray(o, "RGBA"), pad)
    return CutoutResult(pil, round(s, 1), flags, s < review_below, parts, used)


def _crop(im: Image.Image, pad: float) -> Image.Image:
    bb = im.split()[-1].point(lambda v: 255 if v > 20 else 0).getbbox()
    if not bb: return im
    p = int(pad * max(im.size))
    return im.crop((max(0, bb[0] - p), max(0, bb[1] - p), min(im.width, bb[2] + p), min(im.height, bb[3] + p)))

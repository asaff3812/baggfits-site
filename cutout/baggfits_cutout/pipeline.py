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


def _skin_mask(rgb: np.ndarray) -> np.ndarray:
    ycc = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
    return (ycc[..., 1] > 135) & (ycc[..., 1] < 175) & (ycc[..., 2] > 85) & (ycc[..., 2] < 130) & (ycc[..., 0] > 60)


def _skin_fraction(rgb: np.ndarray, mask: np.ndarray) -> float:
    """Share of masked pixels that look like skin (YCrCb range). A garment mask full of skin = wrong mask."""
    skin = _skin_mask(rgb)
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


def _vet_and_complete(rgb, cloth: dict, person: np.ndarray) -> tuple[dict, list[str], bool]:
    """1) drop garment masks that are mostly skin or tiny;
       2) if the model found no upper (or no lower) garment although a person is there, recover it as
          'person minus skin minus the other garment' in the right body band. Dark tops on dark backgrounds
          are the usual case. Recovered parts are low confidence: the caller caps the score."""
    flags, recovered = [], False
    out = {}
    for k, m in cloth.items():
        if (m > 0.5).mean() < 0.004: continue
        if _skin_fraction(rgb, m) > 0.5: flags.append(f"dropped '{k}' mask: mostly skin"); continue
        out[k] = m
    pb = person > 0.5
    ys, xs = np.where(pb)
    if len(ys) < 0.01 * pb.size: return out, flags, recovered
    y0, h = ys.min(), ys.max() - ys.min()
    have_full = "full" in out
    skin = _skin_mask(rgb)
    taken = cv2.dilate((np.clip(sum(out.values()), 0, 1) > 0.5).astype(np.uint8), np.ones((9, 9), np.uint8)) if out else np.zeros(pb.shape, np.uint8)
    for name, (a, b) in (("upper", (0.18, 0.55)), ("lower", (0.45, 1.0))):
        if name in out or have_full: continue
        band = np.zeros(pb.shape, bool); band[int(y0 + a * h):int(y0 + b * h)] = True
        res = pb & band & ~skin & (taken == 0)
        res = cv2.morphologyEx(res.astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(res, connectivity=8)
        if n > 1:
            i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
            if st[i, cv2.CC_STAT_AREA] > 0.02 * pb.sum():
                out[name] = (lab == i).astype(np.float32); recovered = True
                flags.append(f"'{name}' recovered by fallback (low confidence)")
                continue
        flags.append(f"no '{name}' garment found")
    return out, flags, recovered


def _refine_part(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Matting for ONE garment on a tight window around it, so the edge band scales with the garment's own
    size (a belt needs a 2px band, a sweater 8px). Falls back to a smoothed mask if matting drifts."""
    hard = (_smooth(mask) > 0.5).astype(np.uint8)
    ys, xs = np.where(hard)
    if len(ys) == 0: return np.zeros(mask.shape, np.float32)
    m = max(6, int(0.06 * max(ys.max() - ys.min(), xs.max() - xs.min())))
    y0, y1, x0, x1 = max(0, ys.min() - m), min(hard.shape[0], ys.max() + m), max(0, xs.min() - m), min(hard.shape[1], xs.max() + m)
    sub_rgb, sub_hard = rgb[y0:y1, x0:x1], hard[y0:y1, x0:x1]
    # upscale small windows so the band has enough pixels to matte
    f = max(1.0, 320 / max(sub_hard.shape))
    if f > 1:
        sub_rgb = cv2.resize(sub_rgb, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
        sub_hard = cv2.resize(sub_hard, (sub_rgb.shape[1], sub_rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
    a, _ = _refine(sub_rgb, sub_hard.astype(np.float32), sub_hard)
    a = np.clip(a, 0, 1).astype(np.float32)
    if f > 1: a = cv2.resize(a, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
    out = np.zeros(mask.shape, np.float32); out[y0:y1, x0:x1] = a
    return out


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
            pad: float = 0.03, sharpen: bool = True) -> CutoutResult:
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

    cloth, pre_flags, recovered = {}, [], False
    if mode == "worn":
        try:                                   # preferred: SegFormer (knows hair, skin, scarf, bag, skirt ...)
            cloth = B.segformer_parts(img); used.append("segformer_b2_clothes")
            cloth = {k: v for k, v in cloth.items() if (v > 0.5).mean() > 0.002}
            top, bottom = "top" in cloth or "dress" in cloth, any(k in cloth for k in ("pants", "skirt", "dress"))
            if not top: pre_flags.append("no 'upper' garment found")
            if not bottom: pre_flags.append("no 'lower' garment found")
        except Exception as e:                 # model not downloadable: fall back to u2net_cloth_seg
            pre_flags.append(f"segformer unavailable ({type(e).__name__}); used fallback model")
            cloth = _best_cloth(full_img, img, box)
            cloth, f2, recovered = _vet_and_complete(rgb, cloth, np.mean(votes, axis=0))
            pre_flags += f2
    if mode == "worn" and cloth:
        used.append("u2net_cloth_seg")
        # birefnet decides *where the person is*; the cloth model decides *which part is clothing*.
        garment = np.clip(sum(v for k, v in cloth.items() if k != "bag"), 0, 1)
        person = np.mean(votes, axis=0)
        votes = [np.minimum(v, np.maximum(garment, 0.0)) for v in votes] + [garment]
        fused = np.minimum(garment, np.maximum(person, 0.6 * garment))
    else:
        # weight BiRefNet higher: far better on fine edges
        fused = 0.65 * votes[0] + 0.35 * votes[1]

    fused = _smooth(_clean(fused, keep_pieces=4 if mode == "worn" else 1))
    alpha_final, fg = _refine(rgb, fused, (fused > 0.5).astype(np.uint8))
    s, flags = score(alpha_final, votes)
    flags = pre_flags + flags
    if recovered: s = min(s, 65.0)
    if any(f.startswith("no '") for f in flags): s = min(s, 55.0)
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
            mm = _clean(cv2.morphologyEx(m.astype(np.float32), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)), keep_pieces=2)
            if (mm > 0.5).mean() < 0.002: continue
            a_part = _refine_part(rgb, mm)
            o = np.dstack([rgb, (a_part * 255).astype(np.uint8)])
            parts[k] = _crop(Image.fromarray(o, "RGBA"), pad)
    if sharpen:   # x4 detail recovery on small cut-outs, colour kept from the original (see upscale.py)
        try:
            from .upscale import upscale_rgba
            pil = upscale_rgba(pil); parts = {k: upscale_rgba(v) for k, v in parts.items()}
        except Exception as e:
            flags.append(f"sharpen skipped ({type(e).__name__})")
    return CutoutResult(pil, round(s, 1), flags, s < review_below, parts, used)


def _crop(im: Image.Image, pad: float) -> Image.Image:
    bb = im.split()[-1].point(lambda v: 255 if v > 20 else 0).getbbox()
    if not bb: return im
    p = int(pad * max(im.size))
    return im.crop((max(0, bb[0] - p), max(0, bb[1] - p), min(im.width, bb[2] + p), min(im.height, bb[3] + p)))

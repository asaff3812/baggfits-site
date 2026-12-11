"""Segmentation backends. Each returns a float alpha in [0,1], HxW, for a PIL RGB image.

Local models come from rembg (weights are fetched from GitHub releases).
External services are optional fallbacks, enabled only when an API key is set:
  REMOVEBG_API_KEY   -> remove.bg
  PHOTOROOM_API_KEY  -> Photoroom
"""
from __future__ import annotations
import io, os, functools
import numpy as np
from PIL import Image

_CLOTH_CLASSES = {"upper": 0, "lower": 1, "full": 2}


@functools.lru_cache(maxsize=1)   # one model in memory at a time (BiRefNet alone is ~1 GB)
def _session(name: str):
    from rembg import new_session
    return new_session(name)


def _alpha_from_rembg(img: Image.Image, model: str) -> np.ndarray:
    from rembg import remove
    mask = remove(img, session=_session(model), only_mask=True)
    return np.asarray(mask.convert("L"), dtype=np.float32) / 255.0


def birefnet(img): return _alpha_from_rembg(img, "birefnet-general-lite")   # full birefnet-general needs ~10 GB RAM
def isnet(img): return _alpha_from_rembg(img, "isnet-general-use")
def birefnet_portrait(img): return _alpha_from_rembg(img, "birefnet-portrait")


def cloth_masks(img: Image.Image) -> dict[str, np.ndarray]:
    """Garment-specific masks (upper body / lower body / full body) from u2net_cloth_seg."""
    masks = _session("u2net_cloth_seg").predict(img)
    return {k: np.asarray(masks[i].convert("L").resize(img.size), dtype=np.float32) / 255.0
            for k, i in _CLOTH_CLASSES.items() if i < len(masks)}


def _external(img: Image.Image, which: str) -> np.ndarray | None:
    import urllib.request, uuid
    key = os.environ.get("REMOVEBG_API_KEY" if which == "removebg" else "PHOTOROOM_API_KEY")
    if not key:
        return None
    buf = io.BytesIO(); img.save(buf, "PNG"); data = buf.getvalue()
    b = uuid.uuid4().hex
    def part(n, v, fn=None, ct=None):
        h = f'--{b}\r\nContent-Disposition: form-data; name="{n}"' + (f'; filename="{fn}"' if fn else "") + "\r\n"
        if ct: h += f"Content-Type: {ct}\r\n"
        return h.encode() + b"\r\n" + (v if isinstance(v, bytes) else v.encode()) + b"\r\n"
    if which == "removebg":
        url, hdr = "https://api.remove.bg/v1.0/removebg", {"X-Api-Key": key}
        body = part("image_file", data, "i.png", "image/png") + part("size", "auto") + part("format", "png")
    else:
        url, hdr = "https://sdk.photoroom.com/v1/segment", {"x-api-key": key}
        body = part("image_file", data, "i.png", "image/png")
    body += f"--{b}--\r\n".encode()
    req = urllib.request.Request(url, body, {**hdr, "Content-Type": f"multipart/form-data; boundary={b}"})
    with urllib.request.urlopen(req, timeout=60) as r:
        out = Image.open(io.BytesIO(r.read())).convert("RGBA").resize(img.size)
    return np.asarray(out.split()[-1], dtype=np.float32) / 255.0


def removebg(img): return _external(img, "removebg")
def photoroom(img): return _external(img, "photoroom")


# ---- SegFormer b2 clothes (18 classes: hair, skin parts, tops, pants, skirt, dress, belt, shoes, scarf, bag, hat) ----
_SEGFORMER_URL = "https://huggingface.co/mattmdjaga/segformer_b2_clothes/resolve/main/onnx/model.onnx"
_SEG_LABELS = {1: "hat", 4: "top", 5: "skirt", 6: "pants", 7: "dress", 8: "belt", 9: "shoes", 10: "shoes", 16: "bag", 17: "scarf"}


@functools.lru_cache(maxsize=1)
def _segformer():
    import pathlib, urllib.request, onnxruntime as ort
    p = pathlib.Path(os.environ.get("BAGGFITS_MODELS", pathlib.Path.home() / ".cache" / "baggfits")) / "segformer_b2_clothes.onnx"
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(_SEGFORMER_URL, p.with_suffix(".part")); p.with_suffix(".part").rename(p)
    return ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])


def segformer_parts(img: Image.Image, long_side: int = 896) -> dict[str, np.ndarray]:
    """Garment masks by name: top, skirt, pants, dress, belt, shoes, scarf, bag, hat (float 0/1, image size)."""
    import cv2
    s = _segformer()
    # higher input than the 512 it was trained on: the model is fully convolutional, and small items
    # (shoes, belt, straps) get much cleaner edges. Aspect ratio kept, sides multiples of 32.
    sc = long_side / max(img.size)
    w, h = max(32, round(img.width * sc / 32) * 32), max(32, round(img.height * sc / 32) * 32)
    x = np.asarray(img.resize((w, h), Image.BICUBIC), np.float32) / 255
    x = ((x - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]).transpose(2, 0, 1)[None].astype(np.float32)
    logits = s.run(None, {s.get_inputs()[0].name: x})[0][0]                       # (18, h/4, w/4)
    up = np.stack([cv2.resize(c, img.size, interpolation=cv2.INTER_LINEAR) for c in logits])
    cls = up.argmax(0)
    out: dict[str, np.ndarray] = {}
    for i, name in _SEG_LABELS.items():
        out[name] = np.maximum(out.get(name, 0), (cls == i).astype(np.float32))
    return out

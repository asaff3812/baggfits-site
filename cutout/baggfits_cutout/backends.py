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

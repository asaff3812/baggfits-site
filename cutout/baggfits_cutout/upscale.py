"""Optional x4 detail recovery for small cut-outs (Swin2SR 'compressed' model, built for JPEG/screenshot artefacts).

Colour safety: the model alone shifts hues (tested: sandals turned skin-coloured, stripes more magenta). So only the
lightness (L in Lab) comes from the model; colour (a,b) comes from a plain bicubic upscale of the original.
"""
from __future__ import annotations
import functools, os, pathlib, urllib.request
import numpy as np, cv2
from PIL import Image

_URL = "https://huggingface.co/Xenova/swin2SR-compressed-sr-x4-48/resolve/main/onnx/model.onnx"


@functools.lru_cache(maxsize=1)
def _session():
    import onnxruntime as ort
    p = pathlib.Path(os.environ.get("BAGGFITS_MODELS", pathlib.Path.home() / ".cache" / "baggfits")) / "swin2sr_compressed_x4.onnx"
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(_URL, p.with_suffix(".part")); p.with_suffix(".part").rename(p)
    return ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])


def upscale_rgba(im: Image.Image, max_side: int = 400) -> Image.Image:
    """x4 for RGBA cut-outs whose longest side is below max_side; larger ones are returned unchanged."""
    if max(im.size) > max_side:
        return im
    rgb, a = im.convert("RGB"), im.split()[-1]
    w, h = rgb.size; W, H = (w + 7) // 8 * 8, (h + 7) // 8 * 8
    x = np.asarray(rgb.resize((W, H), Image.BICUBIC), np.float32) / 255
    s = _session()
    y = s.run(None, {s.get_inputs()[0].name: x.transpose(2, 0, 1)[None]})[0][0].transpose(1, 2, 0)
    sr = (np.clip(y, 0, 1) * 255).astype(np.uint8)
    sr = cv2.resize(sr, (w * 4, h * 4), interpolation=cv2.INTER_AREA) if (W, H) != (w, h) else sr
    bic = np.asarray(rgb.resize((w * 4, h * 4), Image.BICUBIC))
    lab_sr, lab_b = cv2.cvtColor(sr, cv2.COLOR_RGB2LAB), cv2.cvtColor(bic, cv2.COLOR_RGB2LAB)
    lab = np.dstack([lab_sr[..., 0], lab_b[..., 1], lab_b[..., 2]])
    out = Image.fromarray(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB))
    out.putalpha(a.resize(out.size, Image.BICUBIC))
    return out

"""python -m baggfits_cutout.cli photo.jpg [more.jpg ...] -o out/ [--mode item|worn]"""
import argparse, json, pathlib
from PIL import Image
from .pipeline import cut_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+"); ap.add_argument("-o", "--out", default="out")
    ap.add_argument("--mode", choices=["item", "worn"], default="item")
    ap.add_argument("--no-external", action="store_true")
    ap.add_argument("--no-sharpen", action="store_true")
    a = ap.parse_args()
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows = []
    for p in a.images:
        r = cut_out(p, a.mode, use_external=not a.no_external, sharpen=not a.no_sharpen)
        stem = pathlib.Path(p).stem
        r.image.save(out / f"{stem}.png")
        for k, im in r.parts.items(): im.save(out / f"{stem}.{k}.png")
        rows.append({"file": p, "score": r.score, "needs_review": r.needs_review, "flags": r.flags, "used": r.used})
        print(f"{p}: {r.score:5.1f} {'REVIEW' if r.needs_review else 'ok'} {r.flags}")
    (out / "report.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

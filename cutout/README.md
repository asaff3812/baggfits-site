# baggfits_cutout — garment cut-out pipeline

Standalone Python module for the BAGGFITS app ("your clothes are cut out"). Not part of the website.
It is meant to be moved into the app's backend repo.

## How it works
1. **Person crop** (worn mode): isnet finds the person; everything else runs on a tight crop.
2. **SegFormer b2 clothes** (Hugging Face, ONNX, 110 MB, downloaded on first run to ~/.cache/baggfits) names each garment:
   top, pants, skirt, dress, belt, shoes, scarf, bag, hat, and knows hair and skin. It replaces u2net_cloth_seg, which is only the fallback.
   Needs huggingface.co + us.aws.cdn.hf.co reachable.
2b. **Several models vote**: BiRefNet-lite (fine edges), isnet (general), u2net_cloth_seg (upper / lower / full garment).
   The garment model runs on both the crop and the full frame; the one that picks less skin wins.
3. **Fuse + clean**: largest piece, filled holes, smoothed edge.
4. **Closed-form matting** in a narrow edge band (hair, fringe, soft fabric) + colour de-fringing, with a guard that
   ignores matting if it drifts from the mask.
5. **Quality score 0-100** with flags (model disagreement, holes, fragments, skin in the garment, jagged edge).
6. **Fallback**: below the threshold, and only if `PHOTOROOM_API_KEY` / `REMOVEBG_API_KEY` is set, the external
   service is called and the better-scoring result is kept. Still low -> `needs_review=True`: ask the user to touch up.

## Use
    pip install -r requirements.txt
    python -m baggfits_cutout.cli photo.jpg -o out/ --mode worn     # a photo of a person
    python -m baggfits_cutout.cli shirt.jpg -o out/ --mode item     # a photo of a single garment

    from baggfits_cutout import cut_out
    r = cut_out("photo.jpg", mode="worn"); r.image, r.parts, r.score, r.needs_review

## Sharpening
Small cut-outs (<=400 px) get x4 detail recovery (Swin2SR compressed, ONNX, 55 MB). Only lightness comes from the model, colour
stays from the original: the raw model shifted hues. Disable with `--no-sharpen`.

## Known limits (measured on 3 stock photos only, not on real app photos)
- SegFormer masks are low-res (1/4) so small items (shoes, belt) have blocky edges; matting only fixes the combined cut-out.
- The score is a heuristic; calibrate the 70 threshold on real photos.
- BiRefNet-lite instead of full BiRefNet: the full model needs ~10 GB RAM on CPU. Use a GPU to run it.
- Models download from GitHub releases on first run (~1.5 GB total).

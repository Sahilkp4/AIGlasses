# AIGlasses

# AIGlasses: Sidewalk Focus Area

Finds the walkable sidewalk ahead in each camera frame for AI glasses, then rejects parts of it that look like hazards.

## How it works
1. **Segmentation:** SegFormer-B2 trained on ADE20K (`nvidia/segformer-b2-finetuned-ade-512-512`), run in FP16 on a GPU at 512x512, labels walkable pixels (ADE20K `sidewalk` and `path`): only pixels whose summed sidewalk + path probability is above 0.8 count (`--min-walk-prob`, 0 for the earlier top-class rule). It replaced SegFormer-B0 (`tobiasc/segformer-b0-finetuned-segments-sidewalk`, still available with `--model`); see the `sidewalk_system.py` docstring for the test results. The largest connected sidewalk region becomes the **focus area**.
   **YOLOE expansion** (`yoloe_expand.py`, on by default, `--no-yoloe` turns it off) recovers sidewalk SegFormer missed. YOLOE-v8-S (`yoloe-v8s-seg.pt`, ultralytics) is given the focus area's bounding box as a visual prompt and segments every region in the frame that matches it (instances with confidence ≥ 0.25). YOLOE pixels may be added in any part of the frame, but only those 4-connected to the focus area; after the checks and feature tracking run, pixels inside a confirmed obstacle box cannot link YOLOE pixels to it (`--yoloe-cut`). Every later step runs on the expanded focus area. YOLOE-added pixels are scored by the checks and navigation may route over them, but the checks learn their reference only from SegFormer-labelled sidewalk. YOLOE replaced the SAM 2 expansion (`sam_expand_RETIRED.py`) after the focus model tests (`Test Results/Focus Model Test Summary.md`).
2. **Texture check:** flags pixels with stronger-than-normal edge texture, such as potholes, cracks and manhole rims.
3. **Colour check:** flags pixels whose colour differs from the frame's typical pavement colour, such as cones and bike racks.
4. **Refined focus area:** the focus area minus everything either check rejected. This is what the system treats as walkable.

## Key files
| File | Goal |
|---|---|
| `sidewalk_system.py` | Main pipeline: runs SegFormer, builds the focus area, applies both checks and outputs JSON per frame. Works on a video file or webcam (`--source`) |
| `yoloe_expand.py` | YOLOE expansion of the focus area: bounding-box visual prompt, 4-connected growth and the confirmed-obstacle-box cut-off |
| `focus_models.py`, `eval_focus_models.py`, `render_focus_models.py` | Models tested as the focus-area expansion (DINOv3 seed matching, YOLOE, EfficientSAM3, against SAM 2): scores on dataset_flip frames 1–600 and side-by-side overlays. EfficientSAM3 needs Python ≥ 3.12 |
| `sobel_texture.py` | Texture check: Sobel edge strength on log brightness, compared with a per-row reference learned from the focus area |
| `color_difference.py` | Colour check: Lab colour distance from the frame's median sidewalk colour |
| `simulate_sidewalk.py` | Replays the labelled dataset as a live 2 FPS camera and scores the full model (IoU, latency, per-stage timing) |
| `eval_sidewalk.py` | Scores the raw SegFormer model against the hand-drawn sidewalk labels |
| `eval_color_difference.py`, `eval_targets.py` | Tuning and evaluation of the colour check against hand-outlined hazards |
| `eval_segformer_input.py`, `eval_segformer_pipeline.py`, `render_segformer_compare.py` | Tests of SegFormer preprocessing, input size and post-processing, and their effect on the full model |
| `Test Results/` | Write-ups of each round of testing: what was tried, the results and what was adopted |
| `Test Results/YOLOE System Summary.md` | How the current focus-area system works (confidence gate + YOLOE expansion), its options, outputs and test results |
| `*_RETIRED.*` | Earlier GMM colour check and SAM 2 expansion (`sam_expand_RETIRED.py`, `eval_sam_prompts_RETIRED.py`), kept only to reproduce past results |

## Quick start
python3 simulate_sidewalk.py --walks A                             # score the full model on the dataset (Dataset is avaliable here https://zenodo.org/records/19937098)


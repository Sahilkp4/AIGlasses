# Presentation videos, Dec 8

Models (each replaces only the segmentation front end, as in compare_models_overlay.py):
  mine               the full model (simulate_sidewalk.build_navigator defaults: SegFormer-B2 ADE20K fp16, cutoff
                     0.8, YOLOE expansion, Sobel / colour checks, tracking, navigation)
  segformer_b2_ade   NVIDIA SegFormer-B2 ADE20K alone: the same checkpoint my model starts from, out of the box
                     (processor defaults, fp32, argmax sidewalk + path, no cutoff, no YOLOE)
  dinov2_s           Meta DINOv2 ViT-S/14 + Meta's ADE20K head: Meta's best stand-alone model in the front-end
                     comparison (Test Results/Front-End Comparison Test Summary.md)
The NVIDIA and Meta front ends feed the same checks, tracker and navigation as mine.

## walk A frames 1-600



| | My model | NVIDIA SegFormer-B2 ADE20K (alone) | Meta DINOv2 ViT-S/14 ADE20K |
|---|---|---|---|
| Live IoU / P / R / F1 | 0.811 / 0.955 / 0.844 / 0.896 | 0.729 / 0.870 / 0.818 / 0.843 | 0.601 / 0.791 / 0.714 / 0.751 |
| Front end only IoU | 0.786 | 0.851 | 0.789 |
| Frames processed | 598/600 (0.3% dropped) | 460/600 (23.3% dropped) | 165/600 (72.5% dropped) |
| Latency mean / p95 | 74 / 103 ms | 131 / 135 ms | 365 / 369 ms |
| Route status | ok 415, no_path 114, no_destination 69 | ok 314, no_path 112, no_destination 34 | ok 107, no_path 47, no_destination 11 |
| Fixed bench settings | True | True | True |
| Model run | `model_runs/mine/` | `model_runs/segformer_b2_ade/` | `model_runs/dinov2_s/` |

## WalkingTours Singapore 8:07-10:00



| | My model | NVIDIA SegFormer-B2 ADE20K (alone) | Meta DINOv2 ViT-S/14 ADE20K |
|---|---|---|---|
| Frames processed | 1119/1129 (0.9% dropped) | 867/1129 (23.2% dropped) | 301/1129 (73.3% dropped) |
| Latency mean / p95 | 74 / 107 ms | 130 / 134 ms | 376 / 384 ms |
| Route status | ok 742, no_path 218, no_destination 159 | ok 565, no_path 180, no_destination 122 | ok 205, no_path 56, no_destination 40 |
| Fixed bench settings | True | True | True |
| Model run | `model_runs/mine/` | `model_runs/segformer_b2_ade/` | `model_runs/dinov2_s/` |

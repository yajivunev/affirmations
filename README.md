# affirmations

_affirmations builds connectomes_

## Setup

```bash
git clone https://github.com/AI-HHMI/mia-train models/mia-train
git -C models/mia-train checkout 0fe38721d1e7a72c9116e333fab3e387ae45ae54
uv sync --locked
source .venv/bin/activate
```

Download the [mouse cortex volume](https://huggingface.co/datasets/ai-hhmi/mouse_cortex) and the [pretrained model](https://huggingface.co/ai-hhmi/lmd-vitl-p8-affinity-lvd):

```bash
hf download ai-hhmi/mouse_cortex --repo-type dataset --revision feb3423904de67b09a991bef54ed1031df07b36b --local-dir data
hf download ai-hhmi/lmd-vitl-p8-affinity-lvd --revision 023b244309a47fd2d93451cb0eaf92fb4426bd4b --local-dir models/lmd-vitl-p8-affinity-lvd
```

## Run the pipeline

Run each command from the repository root. Pass `--help` to any script to see its options and defaults.

```bash
# 0. Activate environment
source .venv/bin/activate

# 1. Resample raw to isotropic 8 nm uint8
python scripts/00_resample.py data/ExM_Mouse_Cortex.zarr/raw/s0 data/raw_8nm.zarr

# 2. Predict affinities across 4 GPUs
CUDA_VISIBLE_DEVICES=0,1,2,3 python scripts/01_predict.py data/raw_8nm.zarr outputs/affs.zarr

# 3. Run blockwise Volara mutex watershed
python scripts/02_segment_mws.py outputs/affs.zarr outputs/seg_mws.zarr

# 4. Evaluate segmentation against ground truth
python evaluate.py data/ExM_Mouse_Cortex.zarr/labels/gt/s0 outputs/seg_mws.zarr

# 5. View arrays in Neuroglancer
python view.py data/raw_8nm.zarr outputs/affs.zarr outputs/seg_mws.zarr
```

## Visual overview

![Neuroglancer view with raw, predicted affinities, and raw overlaid with MWS segmentation at z = 433](docs/view_overview.png)

_Full volume at `z = 433`: raw, predicted affinities, and raw overlaid with MWS segmentation._

![Ground-truth cube comparison in Neuroglancer with raw, predicted affinities, ground truth, and MWS segmentation at z = 356](docs/view_gt_compare.png)

_Ground-truth cube at `z = 356`: raw, predicted affinities, ground truth, and MWS segmentation._

## Results and throughput

Evaluation covers the `194 x 482 x 482` ground-truth box. Instance metrics ignore `gt == 0`, and foreground IoU penalizes predicted foreground on `gt == 0`:

| Run | VOI (split / merge) | NVI (split / merge) | ARAND | ARI | PQ@0.5 (SQ / RQ) | FG IoU |
| --- | --- | --- | --- | --- | --- | --- |
| [`mws_b-0.4_-0.9_gw-0.4_-0.6_min25k`](runs.tsv) | 2.1158 (0.9884 / 1.1274) | 0.3443 (0.1608 / 0.1834) | 0.2089 | 0.7588 | 0.5166 (0.8229 / 0.6278) | 0.8130 |

Full segmentation parameters used per run sit in [`runs.tsv`](runs.tsv). Mutex watershed uses `randomized_strides` and `noise_eps`, so scores may vary slightly across runs.

The table below lists end-to-end whole-volume wall time, throughput, and peak concurrent process-tree RAM measured externally for `1,531.87 MVx` (`866 x 1330 x 1330` at `8 nm`). One full run takes `15.6` minutes on 4 RTX 4090 GPUs and 96 CPU threads:

| Pipeline step | Workers | Work units | Wall time (s) | Throughput (MVx/s) | Peak RAM | Output on disk |
| --- | --- | --- | --- | --- | --- | --- |
| `00_resample.py` | 8 CPUs | 847 blocks | 33.55 | 45.66 | 5.65 GiB | 1.25 GB (`uint8`) |
| `01_predict.py` | 4 GPUs | 18 blocks | 568.40 | 2.695 | 22.48 GiB (13.2 GiB VRAM per GPU) | 7.21 GB (`uint8`) |
| `02_segment_mws.py` | 24 CPUs | 847 blocks | 333.69 | 4.591 | 37.79 GiB | 134.91 MB (`uint64`) |

## How the pipeline works

1. `scripts/00_resample.py` rescales the raw volume to isotropic 8nm voxel size and normalizes intensity to 8-bit OME-Zarr.
2. `scripts/01_predict.py` runs the pretrained model blockwise to predict affinities.
3. `scripts/02_segment_mws.py` segments affinities into instances using Volara's blockwise mutex watershed. It extracts local supervoxels in each block and builds a region adjacency graph across neighboring supervoxels. It then clusters the global graph into neuron IDs, drops small segments, and relabels the volume.

## Limitations and scaling

Current limitations:

- Seams (split errors along block faces).
- No refinement step yet for rough edges, holes, bays, divots, and streaks. 
- No skeleton metrics (ERL, MCM).
- Resumability, failure handling, and block checks.
- Consistency checks for quality control.

Scaling to large cluster volumes:

- Uncertainty quantification.
- Self-consistency checks for quality control.
- Targeted proofreading.
- Infrastructure and throughput optimization.

## AI assistants

- Antigravity CLI (`gemini-4-neon`, Gemini 4 Carbon, and `gemini-4-neon-xhigh`) assisted with pipeline code writing, environment locking, blended affinity prediction, Neuroglancer capture, and documentation.
- Claude Code CLI (`claude-opus-5-5`, `claude-fable-5-2`, and OpenAI `astra`) assisted with mutex watershed diagnostics, environment benchmarks, and verification.

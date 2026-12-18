# MDMT inference and evaluation code

This package contains the inference, component ablation, detector-cache control, and evaluation code used in the revision. The supported inference seeds are 0, 3, and 4. The supplied code completed an end-to-end seed-0 validation with all 28 prediction files and metrics matching the controlled experiment.

## Release files

The reproducibility bundle and selected detector checkpoints are attached to the [R2 revision release](https://github.com/aJanm/mdmt_tracking/releases/tag/r2-revision-2026-12-18). The MDMT benchmark data are not redistributed.

## Environment

The verified inference environment uses Python 3.9.25, PyTorch 1.11.0+cu113, torchvision 0.12.0+cu113, MMCV 1.5.0, MMDetection 2.22.0, NumPy 1.26.4, and OpenCV 4.9.0. Install a matching CUDA 11.3 PyTorch/MMCV stack, then install the remaining dependencies from `requirements.txt`. Supplementary Material S1 supplies `metadata/pip_freeze.txt`, which records the captured environment. The supplied `runtime_overlay/mmtrack` contains the custom tracker and inference API used for first-frame identity initialization. Put this version first on the Python module path through the supplied launcher.

## External inputs

Provide the MDMT test images and annotations in the following layout.

```text
MDMT/
  test/1/26-1/*.jpg
  test/2/26-2/*.jpg
  new_xml/1/26-1.xml
  new_xml/2/26-2.xml
  ... other test pairs ...
MOT_GT/26-1.txt ... 73-2.txt
MDA_GT/26-1.txt ... 73-2.txt
```

The test pairs are 26, 31, 34, 48, 52, 55, 56, 57, 59, 61, 62, 68, 71, and 73. `MOT_GT` and `MDA_GT` are the corresponding benchmark annotation formats. The first frame initializes identities from the supplied XML annotations. This supervision is part of the evaluated protocol and should be retained in comparisons.

The selected detector checkpoints are supplied separately in Supplementary Checkpoints S2. Extract that archive and pass the two files to the launcher. The MDMT benchmark data remain external inputs.

| View | Selected checkpoint | SHA-256 |
| --- | --- | --- |
| 1 | view1_COCO_1_epoch9.pth | b1f6e9507f73d1ca1acc01aabd37c6cdebdafee4245bc26f3df1d5660439d998 |
| 2 | view2_COCO_2_epoch6.pth | 93740dbe26f714256750902e28bfbe8fa064b463a63b9640e21a1db465d0ca9a |

`configs/training` contains recovered training configurations. Supplementary Material S1 supplies `metadata/checkpoint_training_metadata.json`, which records training seeds 300334722 and 2134528262, and epoch selection. `configs/inference/view1.py` and `view2.py` are fully expanded and require no parent config files. The launcher inserts the selected checkpoint paths before model initialization.

## Verify and run

Set the following variables to your local paths in a Linux shell.

```bash
DATA=/path/to/MDMT
MOT_GT=/path/to/MOT_GT
MDA_GT=/path/to/MDA_GT
CKPT1=/path/to/Supplementary_Checkpoints_S2/view1_COCO_1_epoch9.pth
CKPT2=/path/to/Supplementary_Checkpoints_S2/view2_COCO_2_epoch6.pth
```

Check inputs, exact checkpoint hashes, resolved configs and custom runtime imports.

```bash
python reproduce.py --data-root "$DATA" --mot-gt "$MOT_GT" --mda-gt "$MDA_GT" \
  --checkpoint1 "$CKPT1" --checkpoint2 "$CKPT2" --out checks \
  --cache shared_detector_outputs --cache-mode replay --check-only
```

Record raw detector arrays once immediately before ByteTrack.

```bash
python reproduce.py --data-root "$DATA" --mot-gt "$MOT_GT" --mda-gt "$MDA_GT" \
  --checkpoint1 "$CKPT1" --checkpoint2 "$CKPT2" --out results/seed0_Full \
  --cache shared_detector_outputs --cache-mode record --seed 0 --variant Full --device cuda:0
```

Replay these same arrays for the original association pipeline, then the component ablations.

```bash
for variant in MAPA-original wo-CIP wo-PMCP wo-TSG; do
  python reproduce.py --data-root "$DATA" --mot-gt "$MOT_GT" --mda-gt "$MDA_GT" \
    --checkpoint1 "$CKPT1" --checkpoint2 "$CKPT2" --out "results/seed0_$variant" \
    --cache shared_detector_outputs --cache-mode replay --seed 0 --variant "$variant" --device cuda:0
done
for seed in 3 4; do
  for variant in Full MAPA-original; do
    python reproduce.py --data-root "$DATA" --mot-gt "$MOT_GT" --mda-gt "$MDA_GT" \
      --checkpoint1 "$CKPT1" --checkpoint2 "$CKPT2" --out "results/seed${seed}_$variant" \
      --cache shared_detector_outputs --cache-mode replay --seed "$seed" --variant "$variant" --device cuda:0
  done
done
```

Each completed run contains predictions, exact commands, MOT/MDA evaluation logs and summaries, and `detection_identity.json`. Matching frame counts and transcript SHA-256 values verify identical detection inputs. The detector cache refuses to overwrite recorded arrays. Use the same cache directory for every comparison. The final track NMS threshold is 0.35 in all these runs. PMCP additionally applies NMS before cross-view matching, so disabling PMCP intentionally changes the track hypotheses passed to matching while preserving raw detector arrays.


## Association configurations

MAPA-only is a complete two-view tracking configuration. It uses MAPA detection, within-view ByteTrack, and the original cross-view association pipeline. The name identifies the proposed detector module enabled in that configuration.

| Configuration | Cross-view association |
| --- | --- |
| MAPA-only (launcher variant MAPA-original) | Original matching, identity recovery, and supplementation |
| Full | TF-CVAR with PMCP, TSG, and CIP |
| w/o CIP | TF-CVAR candidate collection and geometric estimation, with CIP identity refresh and supplementation disabled. The original association is not restored. |

The shared-cache seed-0 MDA values are 45.208%, 45.918%, and 19.612%, respectively. Full versus MAPA-only measures a 0.711 percentage-point improvement over the original association. Full versus w/o CIP measures a 26.306 percentage-point deletion effect within TF-CVAR. The same raw detector arrays are replayed immediately before ByteTrack, and final NMS is 0.35 in all three configurations.

## Supplementary evidence

Extract Supplementary Material S1 for saved predictions, the shared raw detection cache, evaluation records, nighttime diagnostics, geometry records, and Supplementary_Results.pdf. Extract Supplementary Checkpoints S2 for the two selected detector weights. The main experiment commands above run directly from this code directory.

The scripts in `scripts/geometry` reproduce the geometric diagnostics. When running the statistics script from this standalone code directory, pass `--metadata /path/to/Supplementary_Material_S1/metadata/geometry`. For detailed analysis commands and the historical versus shared-cache protocols, use the README supplied with S1.

The original filenames of the executed inference implementations are retained so that commands and manifests remain traceable. Both association implementations are required for the controlled comparison. Compiled Python caches, paused jobs, experimental launch wrappers, and unused local preview files are excluded.

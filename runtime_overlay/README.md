# Inference-only runtime overlay

This is a copy of `mmtrack` from the server's existing MDMT checkout, not a
replacement with stock MMTracking. Its custom inference and ByteTrack code
is retained byte for byte. Only these two package entry points differ:

- `mmtrack/models/__init__.py`: omit imports of `sot`, `vid`, and `vis`, which
  are absent from the supplied checkout and unused in this MOT experiment.
- `mmtrack/apis/__init__.py`: omit the training API import, which otherwise
  imports absent training dataset modules. The inference functions are intact.

The original server checkout and Conda environments were not edited.
The runner puts this directory first on its inference subprocess import path
and records SHA-256 hashes of every overlay Python file in the run manifest.
Do not use this reduced API overlay for training or other tracking tasks.

Verified runtime: Python 3.9.25, torch 1.11.0+cu113, mmcv-full 1.5.0,
mmdet 2.22.0, numpy 1.26.4, scipy 1.13.1, OpenCV 4.9.0.80. Additional
packages are installed separately in `../runtime_deps`, using the exact
interpreter above and the pins in `../requirements_runtime_target.txt`.

Original source SHA-256 hashes:

- `models/__init__.py`: `40969f056ae24f6fbe7180bd166cfff32b388778fe71abdad7593219e0af7271`
- `apis/__init__.py`: `f0d93787a54add389952d42af9868e4e21d47048275328db4492e623cbf74cb0`

A server-side comparison of all original `.py` files against the overlay
confirmed that these are the only two changed Python files.

Checkpoint verification on the server additionally initialized both models
through the original `init_model` function and compared every detector tensor
against its specified training checkpoint. Both views matched all 368/368
tensors exactly (no missing, unequal, or additional tensors). The subsequent
full-tracker load emits a prefix mismatch warning because these are detector
checkpoints, but it does not undo the detector's successful `init_cfg` load.

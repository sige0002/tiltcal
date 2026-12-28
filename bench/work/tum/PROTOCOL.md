# TUM RGB-D self-calibration transfer protocol

Fixed before downloading the image archives. Use only the original RGB PNGs from TUM's TGZ exports, in chronological order. For a sequence containing N images, take exactly 32 frames at zero-based indices floor((i × (N − 1) + 15) / 31), for i = 0 through 31. Include the first and last images. Keep each RGB image at the supplied 640 × 480 resolution, without cropping, rescaling or further lens correction. Do not provide calibration, timestamps, depth, poses or IR to the estimator.

The development sequence is `freiburg1_desk`. The test sequences are `freiburg2_desk`, `freiburg2_desk_with_person`, `freiburg3_long_office_household` and `freiburg3_sitting_halfsphere`. Keep all results including rejection and failure. The four test sequences share two calibration profiles. Report each sequence individually. Any unavailable archive is documented and excluded before running the corresponding evaluation.

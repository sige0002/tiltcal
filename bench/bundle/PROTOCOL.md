# Evaluation plan for bundle calibration

Set before the first TiltCal bundle run on the additional recordings. This is an internal freeze, without external preregistration. The original and repeat DROID recordings, original TUM recordings and simulations are development data. Their earlier test labels do not make them new tests here. The earlier camera references, families, video characteristics and baseline errors were known during development. This includes use of the original external cameras to develop the stationary gate.

## New recordings

* **DROID** uses all [13 additional episodes](../work/DROID_EXTRA.md). Report by episode and by serial. One wrist serial is new. For focal error keep every episode. Omit RAD only from principal point and ray metrics due to orientation ambiguity. Include GuptaLab in this new set.
* **TUM RGB-D** uses all [six additional recordings](../work/tum/EXTRA.md), two per previously seen camera profile. Keep the axial motion and moving people cases.
* **EuRoC MAV** is a separate hardware and distortion transfer test. Use both gray cameras in MH_01_easy, V1_01_easy and V2_01_easy, separately, over the whole recording. Keep every attempted input. These are six streams from three synchronized flights with two cameras. Report separately from the 19 additional DROID and TUM recordings. If downloads fail, report missing inputs explicitly.
* No grouping or picking the better view of a stereo pair. Each stream gets 32 uniformly sampled full-resolution PNGs. No sequence name, companion camera, metadata, calibration, depth, pose or timestamp as input to the fit. Each method has one fixed setting across the cohorts.

## Methods

Run [predict.py](predict.py) once per method and camera in a fresh process. Use OpenCV, BLAS and OpenMP with one thread each. For TiltCal call the public RGB path, depth 500 mm, no budget, no reference. Save JSON before scoring. Freeze [source hashes](frozen.sha256) now. No tuning from results. Additional COLMAP settings were chosen before reading the new scores. A separate worker ran controls without feeding their estimates back to development.

* Compare `bundle` against the existing `scene` and `plane` modes. Standard COLMAP 4.2.1 CPU controls use shared SIMPLE_RADIAL and shared SIMPLE_PINHOLE as in [the original experiment](../work/COLMAP.md). Add a stronger comparison for all three new cohorts with shared RADIAL, initial focal 0.8 times the long edge and separate final global bundle adjustment including the principal point. No model selection by ground truth.
* Reuse the original [no-image priors](../work/PROTOCOL.md) for DROID (original AUTOLab focal scaled by width) and TUM (525 px). These have camera family knowledge. No family prior for EuRoC.
* Secondary checks on the new DROID wrists use the original MP4s and a separate one-bit perturbation (gray AND 254). Keep the PNG run primary. Inspect the three focal initializations before final model fitting. Do not change returned results based on these comparisons.
* Supplemental development checks cover 13 original DROID wrists, 26 original fixed external streams, 13 repeat wrist takes and five original TUM recordings. Report refusals on fixed cameras. For old DROID omit GuptaLab from original and repeat center and ray metrics following the old scorer. Reuse the old published controls where applicable.

## Measures

* Primary per-cohort measure is the number with focal error strictly below 5% divided by **all inputs**. Use 100 times absolute relative error of the mean of fx and fy against the reference mean. A returned estimate includes warnings. A refusal or failed reconstruction misses the threshold. Also show median error over returns, paired wins and joint availability, separately count unflagged bundle candidates and their errors. Standard COLMAP controls do not provide the same status gate. Never compare only unflagged predictions against all competitor outputs.
* Compute Euclidean principal point error at native resolution. Compare rays on a 9 × 7 grid spanning 10–90% of both axes at 500 mm axial depth. Summarize the per-clip maximum XY disagreement, count invalid grids, and show independent candidate-only coverage at 10 mm. Use the original DROID SVO references, TUM table parameters and EuRoC sensor YAML. These are calibration records, with their own errors.
* Timing is descriptive only. Streams and methods can run concurrently on the same machine. No speedup claim. Small cohorts and repeated hardware limit generalization. Geometric diagnostics cannot certify metric accuracy or robot task performance.

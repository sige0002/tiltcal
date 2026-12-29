# Separate fisheye option

Written after the 18 TUM VI windows in [VI.md](VI.md), before estimating intrinsics on rooms 4–6. The same two cameras and the same published calibration recur. This is an internal scene split, with known lens family. Keep the adaptive default fixed and measure it too.

## What changed on rooms 1–3

On full grids the default passed the 10 mm threshold zero times. Its median angular error was 0.219° against 0.149° for COLMAP FISH4 with final bundle adjustment. We used these rooms to prototype the following changes. Those results are development data.

* Start with the FOV reconstruction, then switch to angular polynomial projection, a shared focal length and a free principal point. Consider two, three and four nonzero radial coefficients. Fix the fourth at zero for release.
* Rebuild tracks from the original matches, including links outside the conservative initial angular gate. Retriangulate with forward unit bearings and test reprojection in the original pixels. Use two rounds, 2.0 and 1.2 working pixels. Skip the last 0.021 rad before grazing incidence when admitting observations.
* We tried several strengths of priors on high-order terms and robust scales of 0.18–0.7 px. Choose three coefficients, the stronger of the two nonzero regularizers tested with re-admission, and a final robust scale of 0.38 px. In prototyping this gave a median of maxima near 875 mm and a median angular error of 0.124° on rooms 1–3. Preserving the initial matches alone left the median of maxima above 1.5 m. These values guided development.

## Follow-up

Use rooms 4, 5 and 6 with the same extraction and reference as rooms 1–3. Each group has 18 windows. Run the opt-in solver, unchanged adaptive solver and four COLMAP settings in [VI.md](VI.md), including the adjusted and unadjusted outputs. No per-clip selection. Primary comparison for this follow-up is angular error against FISH4 with final adjustment. Include paired wins, full-grid failures, max distance, 10 mm counts, focal errors, warnings and invalid returns. Report center-only results separately as exploratory.

This is a test of an explicit model choice supplied by the user. A corner on or behind the forward horizon is a reason to review the result. Do not silently switch to the new model or unflag the existing estimates.

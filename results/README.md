# Recorded experiments

These reports and figures retain the measured experiment used for the revised manuscript. The measurement date is 2026-12-03. They are separate from fresh runs, which write to `output/`.

`publication_validation.json` records checks of the portable repository on 2026-12-05. The relocated modules reproduced all nine baseline kernel-error metrics exactly and the delay-sensitivity metrics within numerical tolerance. The three released checkpoint files are unchanged. The historical solver definitions match the five functions extracted from upstream commit `a35f3124c498f8796ab6b877f6ef2960862a0295`; its full original notebook is available in Git history.

Source hashes in the recorded experiment reports refer to the pre-packaging module layout. The publication-validation source hashes refer to this cleaned layout. Absolute local model-directory metadata was omitted during publication. No new hardware timing measurements are claimed from the relocation checks.

The reports include finite-grid diagnostics and refinement limitations. They do not certify a uniform continuous approximation bound or the theorem's numerical accuracy threshold.

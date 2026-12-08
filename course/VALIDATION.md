# Airfoil practice and exam validation

Validated on December 8, 2026, from course branch base `0ec1dfa` with the
source corrections in this revision. The solver implementation was unchanged.

## Completed runs

- The practice launcher completed the four-angle polar, three JAX incidence
  updates, and a final forward check. The final incidence was 4.478930 degrees
  and lift coefficient 0.751006 for a target of 0.75. All calculations used
  the same mesh. The final target tolerance was 0.002.
- The exam launcher completed all 16 grid points, both five-step JAX searches,
  and their final candidate evaluations. The final full run took 4 minutes
  15 seconds on this environment. Completed paths and grid data are saved.
- After print-label and font changes, the maps were rendered from the saved
  sweep and paths. The two selected dash fields were solved again at their
  saved trim incidences. Their lift coefficients were 0.550049 and 0.550725
  for a target of 0.55. Residuals were below 1e-5. Their pitching moments agreed
  with the candidate CSV to numerical roundoff.
- The candidate drag, Mach, and moment values in the exam matched the CSV
  after rounding. The selected grid minimum remained 0.0919, 1.551, and
  -0.288. The balanced candidate remained 0.1022, 1.452, and -0.204.
- A centered finite-difference check at 4 degrees, using offsets of 0.02
  degrees, gave dCL/dalpha = 0.108497 per degree. The practice adjoint gave
  0.108339 per degree. The difference was about 0.15%. This checks one local
  sensitivity; it does not validate every geometry derivative near shocks.

Successful progress output is retained in `build_logs/`. Earlier failed runs
were diagnosed before these outputs were accepted. The initial practice mesh
could not reach its outer boundary. A subsequent plot failed because a Python
string interpreted the LaTeX alpha command as an escape sequence. Both causes
were corrected. A final forward point was also added to the trim history, since
three pre-update states alone did not show the result of the third update.

## Document and code checks

Both PDFs were rebuilt with two pdfLaTeX passes and visually reviewed. Each
contains three student pages and one instructor-key page. No overfull boxes,
underfull boxes, or LaTeX warnings remained. Extracted text stayed inside each
page. All 11 current PNG figures passed an RGB-channel equality check for
strict grayscale. The Mach comparison uses the same scale in both fields.

Both TeX files also compiled from an isolated folder containing only the TeX
files and their corresponding figure folders. This checks the file layout for
an Overleaf move. The Overleaf service itself was not tested.

The two current study scripts passed Ruff lint and formatting checks, Python
compilation with warnings treated as errors, and Bash launcher syntax checks.
The CSV, sweep, paths, and practice trim history passed finite-data and
completion checks. The last practice sensitivity is intentionally NaN because
no derivative is computed at the final forward-check point.

The environment used Python 3.12, JAX 0.12.1, Numba 0.68.1, NumPy 2.3.5,
and Matplotlib 3.10.8. These are the tested versions, not dependency pins.

## Limits and instructor review

No mesh-refinement study, experimental validation, or uncertainty analysis was
performed. This coarse, two-dimensional Euler calculation is a teaching screen.
It does not predict skin friction, finite-wing induced drag, separation, or
shock–boundary-layer interaction. The subcritical practice drag is strongly
contaminated by numerical error. The exam's coarse contours and local JAX paths
do not establish a global or robust optimum.

The 30-minute duration is the intended exam limit. Student completion time has
not been tested. Both nominal candidates satisfy the stated constraints. The
key accepts either when the student supports the tradeoff and identifies the
need for further validation. No pull request was opened or merged.

# Airfoil CFD course materials

This directory contains an open-tool Airfoil Exam Practice and a 30-minute, proctored Airfoil Exam.

- `week1_airfoil_practice.tex`: open-tool JAX lift-trim exam practice.
- `week2_airfoil_practical.tex`: proctored trimmed two-condition Airfoil Exam.
- `build_week1_practice_exam.py`: fixed-geometry NACA 2412 polar and JAX lift-trim study.
- `week1_practice_figures/`: outputs for the Airfoil Exam Practice.
- `build_week2_trimmed_optimization.py`: payload-trimmed, two-condition JAX-adjoint optimization study for Week 2.
- `airfoil_ractice_exam.sh`: one-command Week 1 figure launcher (the filename follows the handout command).
- `airfoil_exam.sh`: one-command Week 2 figure launcher.
- `week2_exam_*.fv`: legacy case decks retained for reference; the current course launchers do not use them.
- `figures/`, `week1_figures/`, and `week2_figures/`: legacy figures, not inputs to the current handouts.

The TeX files are self-contained `article` documents and can be compiled from the repository root with:

```bash
pdflatex -output-directory=course course/week1_airfoil_practice.tex
pdflatex -output-directory=course course/week2_airfoil_practical.tex
```

To regenerate the two studies, use Python 3.10 or newer and install the full
course dependencies in a virtual environment. JAX alone does not install Numba
or Matplotlib.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[all]"
```

Then run:

```bash
./course/airfoil_ractice_exam.sh
./course/airfoil_exam.sh
```

The JAX maps are deliberately coarse design-region maps at fixed thickness while varying camber and camber-crest location. They support interpretation of competing lift, drag, and shock constraints; they are not a high-fidelity optimum or a certification analysis.

Week 1 deliberately uses a separate, subcritical NACA 2412 lift-trim study. It uses JAX only to update incidence for a fixed shape; the Airfoil Exam uses JAX to explore shape variables after each shape is trimmed. The light grayscale figures are intended for projection and photocopying.

`build_week2_trimmed_optimization.py` writes its outputs to
`course/week2_trimmed_figures/`. It trims each geometry at cruise and dash,
runs two JAX-adjoint drag optimizations, and writes the design maps, dash fields,
and `candidate_summary.csv`. Inspect the results before compiling the Week 2 PDF.

## Instructor review and distribution

Each handout has three student pages followed by a solution key. Give students
pages 1–3 of the exam only. Keep page 4 for grading. The practice key may be
released after students attempt the practice. Both PDFs include the key for
instructor review.

Students can use the supplied figures without installing Python, reading the
code, or running a solver. The optional practice submission can receive
feedback or extra credit at the instructor's discretion. The exam is a separate,
30-minute individual activity completed in an examination booklet.

The practice uses one mesh for the polar, JAX updates, and final pressure plot.
The final plotted point is a forward check after three incidence updates.
`practice_trim_history.csv` records each state and its sensitivity per degree.
The final sensitivity is `nan` because the last point is checked without another
adjoint solve. `practice_polar.csv` records the polar values.

The exam uses a 4-by-4 screening grid and two short projected-gradient searches.
The candidate called the lowest-drag grid point is the minimum **on that grid**,
not a global optimum. The JAX paths can find lower drag between grid points.
Their steps attempt to reduce cruise drag at constant lift. They do not enforce
the dash constraints. Check all candidate limits separately.

The balanced candidate uses the script's stated normalized-margin rule. It is
not a proven robust optimum. No uncertainty distribution or minimum reserve
margin is supplied. Grade a recommendation by its evidence and stated tradeoff;
either nominally feasible candidate can be justified.

Grid results are saved after each completed point. A nonzero exit status means
the study is incomplete. A partial NPZ file can contain `nan` values and must not
be used to create an exam. These checkpoints preserve diagnostic progress;
the launcher reruns the full study. The completed study also saves `jax_paths.npz`.

Both current course launchers produce grayscale figures.
Legacy figure directories retain their earlier styles. The two search paths use different
line styles and markers. Both dash Mach fields use the same 0–1.8 scale. Mach
contours interpolate cell values; the printed maximum is the raw cell maximum.
The grid and constraint contours are coarse interpolations, not precise design
boundaries. Convergence of the solver does not establish mesh independence.

For Overleaf, copy each TeX file **and its matching figure directory** into one
project folder. The files support compilation from that folder or from the
repository root. No Python execution is needed in Overleaf. Compile twice after
any source or figure change. Rebuild the PDFs after running either study and
check the figures and numerical values in each solution key before release.

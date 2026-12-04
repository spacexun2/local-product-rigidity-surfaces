# Numerical comparisons for local product rigidity

These files accompany the preprint. The computations sample smooth
tensors on specified surfaces. The analytic proof is in the manuscript.

| Files | What the computation checks |
| --- | --- |
| `check_spheroids.py` and `check_spheroids.out` | Fixed second jets on the product of a unit round sphere and prolate or oblate spheroids. The script expands the coordinate metric and curvature through second order, then compares the tilted coefficients and the weighted curl expression. It includes a nonzero second coefficient, a rotational equality control and the rank-one equator test. |
| `check_neighbourhood.py` and `check_neighbourhood.out` | A nonround moving product with polar-to-equatorial ratios 1.05 and 1.3. The script constructs the moving coclosed basis, contrasts it with the fixed round basis for the cross term, checks the averaged deficit term by term on two grids, and estimates the order of the tilted-plane remainder at three perturbation sizes. |

The second script imports the coordinate-curvature helpers from the first.
It reports the Hodge projection residual and a grid-refinement difference.
The pointwise differences between formulas on a grid and the change of
the integrated values under grid refinement measure different errors.
The spheroids in these examples are symmetric. The checks test the
identities on those samples.

Run with Python, NumPy and SymPy from this directory. The moving-product
output records the versions used for that run (NumPy 2.5.3, SymPy 1.14.0).
The scripts print their tables to standard output.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B check_spheroids.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B check_neighbourhood.py
sha256sum -c SHA256SUMS
```

On PowerShell assign the three environment variables with `$env:NAME='1'`
before running the Python commands. The saved output files are from the
original runs. Floating-point diagnostics can vary with the platform.

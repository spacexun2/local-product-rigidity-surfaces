# Local product rigidity for positively curved surfaces

Xiang Qiu, independent researcher · v1.1.1, 4 December 2026

The product of two closed connected positively curved surfaces is locally product rigid among smooth metrics of nonnegative sectional curvature in \(C^{2,\alpha}\) for every fixed \(0<\alpha<1\), and in \(C^k\) for \(k\ge3\) or \(k=\infty\), if and only if at least one factor has no nonzero Killing field. When both factors have Killing fields, a diagonal Cheeger deformation gives arbitrarily close nonnegatively curved metrics whose curvature operators rule out a product of two surfaces.

Version 1.1 strengthens the \(C^{14}\) neighborhood theorem of v1.0, which remains valid. Version 1.1.1 corrects the scope of the discussion of strictly positive approximation in Section 7. The bare \(C^2\) endpoint remains open.

The manuscript contains a written proof. AI sessions generated and independently checked the arguments. No human expert has reviewed the proof line by line, and it has not been formalized. The numerical scripts compare curvature formulas on selected spheroids. Version 1.1 reuses the numerical evidence from v1.0 without rerunning it. The manuscript describes the role of each AI tool and identifies older references whose relevant sections could not be consulted.

## Files and reproduction

- [Manuscript source](paper/main.tex)
- [Versioned PDF and evidence archive](https://github.com/spacexun2/local-product-rigidity-surfaces/releases/tag/v1.1.1)
- [Numerical comparisons and commands](evidence/README.md)

To build the manuscript, run the following from the repository root.

```sh
cd paper
pdflatex -no-shell-escape -halt-on-error -interaction=nonstopmode main.tex
pdflatex -no-shell-escape -halt-on-error -interaction=nonstopmode main.tex
```

## Citation and license

Xiang Qiu, *Local product rigidity for positively curved surfaces*, v1.1.1, 2026.

The code and data are available under Apache-2.0. The manuscript is available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

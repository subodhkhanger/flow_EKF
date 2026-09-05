# Technical report

[Read the report](technical_report.pdf) and [inspect the recorded benchmark](benchmark_2026-09-05/README.md).

The report distinguishes an analytic scalar bimodality example from a held-out tracking benchmark. Its numerical results refer to code revision `f279f3d`; the documentation was added afterward.

## Build the LaTeX source

Use XeLaTeX (or Tectonic) with the usual packages listed in `technical_report.tex`. The report preserves the author's Lato and Raleway typography. Provide a font root containing:

- `lato/Lato-Reg.ttf`, `lato/Lato-Bol.ttf`, `lato/Lato-RegIta.ttf`
- `raleway/Raleway-Medium.otf`, `raleway/Raleway-SemiBold.otf`

Fonts are external dependencies and are not bundled here. The default font root is `docs/fonts`. To use another root, run from `docs`:

```bash
xelatex -jobname=technical_report '\def\ReportFontRoot{/absolute/path/to/fonts}\input{technical_report.tex}'
```

Run twice to resolve links. The supplied `scalar_posterior.pdf` is the analytically defined, numerically normalised example described in section 3, not a trained flow output.

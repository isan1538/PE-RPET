# Repository conversion notes

The original RPET archive was converted into a GitHub-ready source repository on 2026-07-31.

## Canonical implementation

- `RPET_PE_0622.py` became `src/rpet/train_rpet.py`.
- `PINN_NS.py` became `src/rpet/train_pinn.py`.
- Core model and utility modules were moved into the installable `rpet` package.
- Imports were changed to package-relative imports; the training logic and defaults were otherwise preserved.

## Preserved history

Earlier experimental scripts are retained in `legacy/` for provenance. They are not part of the maintained package or CI test path.

## Excluded generated content

The original archive contained approximately 478 MB of generated results, including model checkpoints, NumPy metric files, caches, repeated plots, and a nested archive. These files were not copied into the GitHub-ready repository because they are reproducible outputs and would unnecessarily enlarge Git history.

Three representative prediction figures, the architecture diagrams, and the LaTeX results table were retained under `docs/`.

The untouched original upload remains separate from this converted repository.

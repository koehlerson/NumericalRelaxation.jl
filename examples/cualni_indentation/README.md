# Spherical indentation of Cu-Al-Ni with shared-line plane relaxation

Finite-element simulation (Ferrite.jl) of the quasistatic normal indentation of a Cu-Al-Ni single crystal by a
rigid sphere, set up after the example of Aubry, Fago & Ortiz, *A constrained sequential-lamination algorithm for
the simulation of sub-grid microstructure in martensitic materials*, CMAME 192 (2003), Sec. 6.

| | this example | Aubry, Fago & Ortiz |
| --- | --- | --- |
| domain | quarter of the specimen, 20 mm cube, symmetry on x = 0 and y = 0 | quarter, 20 mm cube |
| indenter | rigid sphere, R = 15 mm, frictionless penalty contact on the top-face nodes | R = 15 mm, frictionless penalty contact |
| support | base fully fixed | base fully supported |
| mesh | 10 × 10 × 10 trilinear hexahedra graded towards the indenter, 2 × 2 × 2 Gauss points | 105 ten-node tetrahedra |
| material | six orthorhombic variants + austenite, Δw = 0, volumetric penalty for J < 1 (their eq. 64) | same model |
| relaxation | `SharedLinePlanes` with the Ball–James microstructure catalogue (twin and habit planes) | constrained sequential lamination |
| loading | depth 0.025 → 0.4 mm in 16 steps, unloading to 0 in 8 steps | depths up to 0.375 mm, loading and unloading |

Differences to the original: no twin-boundary energy and no length scale (the laminates are not limited by
the element size), no continuity constraint (the microstructure is recomputed by a catalogue search at every
load step, so the response is path independent up to the active-plane reuse during Newton iterations), and
trilinear hexahedra instead of quadratic tetrahedra.

## Relaxation at the Gauss points

At every Gauss point `W` is replaced by the energy of the laminate returned by
`convexify(SharedLinePlanes(...; planes=microstructure_catalogue(Us)), buffer, W, F)`. A full search over the
256 catalogue planes runs at the start of every load step and again at the converged state (up to two
verification rounds); Newton iterations in between only relax the planes of the current laminate
(`planes = buffer.active`), which costs well under a millisecond per point. Stress and tangent come from
`eval(tree, W)` (leaf averages).

## Running

```
julia --project=examples/cualni_indentation --threads=auto examples/cualni_indentation/run.jl
```

`CUALNI_NEL` sets the number of elements per direction (default 10), `CUALNI_OUT` the output directory
(default `examples/cualni_indentation/output`).

## Output

Per run (`relaxed`, `unrelaxed`) and load step:

- `<run>_stepNNN.vtu` and the collection `<run>.pvd`: displacement, and per cell (averaged over its Gauss points)
  relaxed and unrelaxed energy, Cauchy stress (9 components), von Mises stress, σ_zz, deformation gradient,
  laminate order, martensite fraction and the volume fraction of austenite and of each variant.
- `<run>_stepNNN.jld2`: depth, force, nodal coordinates and connectivity, displacements, Gauss-point positions,
  `F`, `P`, Cauchy stress, relaxed and unrelaxed energy, phase fractions, laminate order and the full laminate
  of every Gauss point (`laminate`: heap indices, `F`, relative weight `ξ`, leaf flag, active well and energy
  per node; Gauss point `q` owns the entries `offsets[q]:offsets[q+1]-1`).
- `<run>_history.jld2`: force, energy, iterations, residual and convergence status per load step.

`postprocess.jl` writes `force_depth.pdf/.tex` (force and energy normalized by `E₀ = V₀ C₁₁`, `F₀ = E₀/R` as in
Fig. 9 of the paper) and `microstructure_section.pdf/.tex` (martensite fraction, laminate order and the active
well of the unrelaxed run on the symmetry plane at maximum depth).

`compare_afo.jl` compares with the paper: `afo_fig9.pdf/.tex` (energy and force against depth, each normalized by
its own unrelaxed value at 0.375 mm, with the AFO curves digitized from their Fig. 9) and `afo_fig78.pdf/.tex`
(deformed symmetry section at 0.15 and 0.375 mm with energy density, active well and laminate rank, as in their
Figs. 7 and 8). It also prints the relaxed/unrelaxed ratios and the laminates next to the contact axis.

`laminate_insets.jl` draws the laminates at the Gauss points closest to the insets of the paper's Fig. 8
(`afo_fig8_insets.pdf/.tex`). Each laminate tree is laid out on a unit-cube RVE (period half the edge at the root,
a quarter of that per level), and the leaf deformation gradients are L2-projected onto a continuous displacement
with one corner fixed. The RVEs are also written as VTU files (displacement, well, F) to `output/laminate_insets`.

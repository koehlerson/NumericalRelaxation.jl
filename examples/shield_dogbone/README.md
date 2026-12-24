# Cu-Al-Ni single-crystal dog bones of Shield (1995)

Tension tests of T. W. Shield, *Orientation dependence of the pseudoelastic behavior of single crystals of Cu-Al-Ni in
tension*, JMPS 43 (1995) 869–895: Cu-13.95Al-3.93Ni, 40 °C, 0.1 mm/min, three tension axes. The curves of the
published figure (https://dept.aem.umn.edu/~shield/orient/tbs-40.gif) are digitized in
`data/shield1995_fig_tbs40.csv`.

| test | tension axis | flat face (assumed) | measured |
| --- | --- | --- | --- |
| T-1b | [2.43 1 0] | (001) | plateau ≈ 100 MPa, no hysteresis |
| T-2b | [1 1 1.73] | (1-10) | plateau ≈ 205–225 MPa, single interface |
| T-3b | [1 1 1] | (1-10) | loading 430–560 MPa, unloading 230–450 MPa |

The material is the AFO Cu-Al-Ni energy of `../cualni_indentation/material.jl` with `Cscale = 1/4` (AFO's eq. (40)
uses (C - I) = 2E, i.e. four times the listed moduli), relaxed with `SharedLinePlanes` on the Ball–James catalogue.
Only the chemical energy Δw is calibrated, on the T-1b plateau of the dog bone.

- `relaxation.jl`: relaxed energy at a material point. Shared-line planes, continuous polish of the laminate,
  habit-plane templates as seeds (the onset of transformation is then exact), continuation of the laminate of the
  previous load step, and the relaxed tangent by implicit differentiation of the polished laminate (parameters at a
  bound of the admissible set, e.g. a vanishing volume fraction, are active constraints and stay fixed).
- `uniaxial.jl`: partial stress constraints at a material point (plane stress, uniaxial stress) and the homogeneous
  uniaxial curve.
- `dogbone.jl`: the 2D plane-stress dog bone (Ferrite). Grip-displacement control with step cutting; Newton on
  K + μM with M the H¹ metric and the smallest μ that makes it positive definite (the approximated relaxed energy
  softens locally, μ → ∞ is the H¹-preconditioned gradient descent), a weak selection term against the non-unique
  equilibria of the transformation plateau, and an Armijo line search on the energy in which every trial starts from
  the laminates of the current iterate. `solver = :gradient` / `:fallback` select the pure H¹ descent (as in
  convexified-damage) or Newton with the descent where K is indefinite; both converge much slower here. The strain is
  taken over the parallel gauge length: transformation runs in fronts that a shorter extensometer only sees once they
  cross it.
  `material = :elliptic` (3D) uses the package's `EllipticRelaxation` instead: laminates with free volume fractions and jumps and further
  lamination levels where the relaxed tangent fails the Legendre–Hadamard condition. With `maxrounds` large enough (e.g. 60) an increment
  ends only when neither the habit-plane seeds nor the plane search change the state. The default `maxrounds = 2` of the other materials
  stops earlier: on a coarse T-2b dog bone (12 × 2 × 1 quadratic elements, δ = 0.164 mm) its energy is 5 % higher and its stress
  135 MPa instead of 123 MPa. The equilibrium still depends on the load path (123 MPa with four increments, 130 MPa with eight).
  `run_dogbone(s; start = (; u, δ))` begins at the field of another run.
- `compare.jl`: the digitized data and the comparison plots.
- `run.jl`: calibration of Δw on the T-1b dog bone and the three tests; writes `output/` (VTU per step,
  `shield_comparison.jld2`, `shield_comparison.pdf/.tex`).

```
julia --project=examples/cualni_indentation --threads=auto examples/shield_dogbone/run.jl
```

## Results (36 × 4 elements, nominal strain steps 5e-4)

Δw calibrated on the T-1b dog bone: 4.609 → 4.883 → 4.675 MPa (plateau 93.5, 104.0, 99.3 MPa against 99.5 MPa
measured). With Δw = 4.675 MPa:

| test | dog-bone plateau (gauge 0.8–1.6 %) | measured | steps (not converged) |
| --- | --- | --- | --- |
| T-1b | 100.2 MPa | ≈ 100 MPa | 69 (0) |
| T-2b | 197.9 MPa (peak 250 MPa at nucleation) | ≈ 205–225 MPa | 87 (7) |
| T-3b | 303.8 MPa | 430–560 MPa | 88 (10) |

The homogeneous material point gives the same ranking, so the T-3b discrepancy is the model's orientation dependence
(roughly σ ε_t ≈ Δw, so at the same Δw the model resolves a larger transformation strain along [111] than the
measured stresses imply) and not the dog bone; Δw alone cannot fit all
three orientations. On unloading T-2b and T-3b run into compression (down to -175 and -115 MPa) before the martensite
reverts in bursts, and T-3b keeps 12 % martensite at zero grip displacement. The approximated relaxed energy is not
rank-one convex at many transformed points (negative acoustic curvature, confirmed by second differences of W), which
puts energy barriers in front of the reverse motion of the fronts that the rank-one convex envelope does not have.

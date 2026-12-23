# Three-well phase transformation of Kumar, Vidyasagar & Kochmann (2020)

Case (ii) of Sec. 5.3 of S. Kumar, A. Vidyasagar, D. M. Kochmann, *An assessment of numerical techniques to find
energy-minimizing microstructures associated with nonconvex potentials*, IJNME 121 (2020) 1595–1628, Fig. 10.
Of the paper's examples, this one is where FEM, FFT and max-ent RVE computations are furthest from the relaxed energy. The
relaxed energy is zero for ε ∈ [0, 0.4], while the RVE energies stay at 2–5·10⁻³ and FEM diverges.

- `model.jl`: wells U₁ = I, U₂ = diag(1.2, 1/1.2, 1), U₃ = diag(1.4, 1/1.4, 1), Ψ = (0, 4.5·10⁻³, 0), compressible
  Neo-Hooke (μ = 1, κ = 3), sharp energy W = min_α W_α (eq. 34) and the smoothed F* with kT = 0.01 (eq. 40). The
  load path is F⁰(ε) = diag(1+ε, 1/(1+ε), 1).
- `kvk_threewell.jl`: relaxes F* along the path with HROC (N = 1000), `SharedLinePlanes` with the generic
  SVD+Cartesian planes, and `SharedLinePlanes` with the twin catalogue. The twin catalogue consists of all pairs of the 12 twin jumps
  Q U_j − U_i = a ⊗ n from `twin_solutions`. The script writes the following to `output/`:
  - `kvk_fig10.pdf/.tex`: energies with the digitized max-ent and FFT curves of the paper, the distance to QW on a
    log scale, and the phase fractions;
  - `kvk_microstructure.pdf/.tex` and `kvk_rve_{A,B}.vtu`: the laminates at the paper's strain levels A (ε = 0.125)
    and B (ε = 0.25), drawn as unit-cube RVEs as in `../cualni_indentation/laminate_insets.jl`;
  - `kvk_threewell.jld2`: the curves.

```
julia --project=examples/cualni_indentation --threads=auto examples/kvk_threewell/kvk_threewell.jl
```

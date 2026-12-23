# Three-well phase-transformation model of Kumar, Vidyasagar & Kochmann, IJNME 121 (2020), Sec. 5:
#   W_α(F) = W_e(F U_α⁻¹) + Ψ_α,  W_e compressible Neo-Hooke (eq. 47, μ = 1, κ = 3)
#   W(F) = min_α W_α(F)  (sharp, eq. 34),  F*(F) = -kT log Σ_α exp(-W_α(F)/kT)  (smoothed, eq. 40, kT = 0.01)
# Case (ii) of Sec. 5.3: U₁ = I, U₂ = diag(1.2, 1/1.2, 1), U₃ = diag(1.4, 1/1.4, 1), Ψ = (0, 4.5e-3, 0),
# loaded along F⁰(ε) = diag(1+ε, 1/(1+ε), 1) (eq. 48). Wells 1 and 3 have zero energy and are compatible, so QW = 0
# for ε ∈ [0, 0.4].
using NumericalRelaxation, Tensors, LinearAlgebra

const kvk_μ, kvk_κ, kvk_kT = 1.0, 3.0, 0.01
const kvk_U = (one(Tensor{2,3}), Tensor{2,3}((1.2, 0, 0, 0, 1/1.2, 0, 0, 0, 1.0)), Tensor{2,3}((1.4, 0, 0, 0, 1/1.4, 0, 0, 0, 1.0)))
const kvk_Uinv = inv.(kvk_U)
const kvk_Ψ = (0.0, 4.5e-3, 0.0)

function W_neohooke(F)
    J = det(F)
    return kvk_μ/2*(tr(tdot(F))/cbrt(J)^2 - 3) + kvk_κ/2*(J - 1)^2
end
well_energy(F, α) = W_neohooke(F ⋅ kvk_Uinv[α]) + kvk_Ψ[α]
W_sharp(F) = minimum(α -> well_energy(F, α), 1:3)
function W_kvk(F)    # F*, eq. (40), evaluated stably around the smallest well
    w = ntuple(α -> well_energy(F, α), 3); wmin = minimum(w)
    return wmin - kvk_kT*log(sum(exp(-(wα - wmin)/kvk_kT) for wα in w))
end
# phase fractions λ*_α of eq. (39)
function phase_fractions(F)
    w = ntuple(α -> well_energy(F, α), 3); wmin = minimum(w)
    e = map(wα -> exp(-(wα - wmin)/kvk_kT), w)
    return e ./ sum(e)
end
F0(ε) = Tensor{2,3}((1 + ε, 0, 0, 0, 1/(1 + ε), 0, 0, 0, 1.0))

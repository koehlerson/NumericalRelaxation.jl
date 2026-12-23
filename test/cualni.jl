# Cu-Al-Ni six-well model of Aubry, Fago & Ortiz (CMAME 2003, Sec. 4.1), Float64 port of
# ~/repos/deepmaterialnetworks/Examples/src/relaxation_phase_transformation.jl with Δw = 0:
#   W(F) = min(W₀(F), min_m W_m(F)),  W_m(F) = ½ (C_m − I) : ℂ_m : (C_m − I),  C_m = (F U_m⁻¹)ᵀ(F U_m⁻¹)
# Reference laminates (zero energy, hence RW = 0) come from the Ball–James twinning equation.
import LinearAlgebra

const CuAlNi_ξ, CuAlNi_η, CuAlNi_ζ = 1.0425, 0.0194, 0.9178

function rotate4(C::SymmetricTensor{4,3}, R::Tensor{2,3})
    SymmetricTensor{4,3}((i,j,k,l) -> sum(R[i,a]*R[j,b]*R[k,c]*R[l,d]*C[a,b,c,d]
                                          for a in 1:3, b in 1:3, c in 1:3, d in 1:3))
end

function variant_stretch_and_frame(i, j, k, s)
    eᵢ, eⱼ, eₖ = basevec(Vec{3}, i), basevec(Vec{3}, j), basevec(Vec{3}, k)
    a = (eᵢ + s*eⱼ)/√2; b = eₖ; c = (eᵢ - s*eⱼ)/√2
    U = (CuAlNi_ξ + CuAlNi_η)*(a ⊗ a) + CuAlNi_ζ*(b ⊗ b) + (CuAlNi_ξ - CuAlNi_η)*(c ⊗ c)
    return U, Tensor{2,3}((a..., b..., c...))
end

const CuAlNi_frames = ((1,2,3,+1), (1,2,3,-1), (2,3,1,+1), (2,3,1,-1), (3,1,2,+1), (3,1,2,-1))

const CuAlNi_ℂ₀ = fromvoigt(SymmetricTensor{4,3}, [
    141.76 126.24 126.24  0.0  0.0  0.0;
    126.24 141.76 126.24  0.0  0.0  0.0;
    126.24 126.24 141.76  0.0  0.0  0.0;
      0.0    0.0    0.0  97.0  0.0  0.0;
      0.0    0.0    0.0   0.0 97.0  0.0;
      0.0    0.0    0.0   0.0  0.0 97.0])
const CuAlNi_ℂortho = fromvoigt(SymmetricTensor{4,3}, [
    189.0 124.0  45.5  0.0  0.0  0.0;
    124.0 141.0 115.0  0.0  0.0  0.0;
     45.5 115.0 205.0  0.0  0.0  0.0;
      0.0   0.0   0.0 54.9  0.0  0.0;
      0.0   0.0   0.0  0.0 19.7  0.0;
      0.0   0.0   0.0  0.0  0.0 62.6])

const CuAlNi_UR = ntuple(m -> variant_stretch_and_frame(CuAlNi_frames[m]...), 6)
const CuAlNi_U = ntuple(m -> CuAlNi_UR[m][1], 6)
const CuAlNi_Uinv = ntuple(m -> inv(CuAlNi_UR[m][1]), 6)
const CuAlNi_ℂ = ntuple(m -> rotate4(CuAlNi_ℂortho, CuAlNi_UR[m][2]), 6)

_well(ℂ, C) = (G = C - one(C); (G ⊡ ℂ ⊡ G)/2)

function W_CuAlNi(F::Tensor{2,3})
    w = _well(CuAlNi_ℂ₀, tdot(F))
    for m in 1:6
        w = min(w, _well(CuAlNi_ℂ[m], tdot(F ⋅ CuAlNi_Uinv[m])))
    end
    return w
end

"""
    twin_solutions(Fm, G)

Ball–James (1987, Prop. 4): all (Q, a, n) with Q G − Fm = a ⊗ n, Q ∈ SO(3), |n| = 1.
"""
function twin_solutions(Fm::AbstractMatrix, G::AbstractMatrix; tol=1e-8)
    Fi = inv(Fm)
    E = LinearAlgebra.eigen(LinearAlgebra.Symmetric(Fi' * G' * G * Fi))
    λ₁, λ₂, λ₃ = E.values
    abs(λ₂ - 1) < tol || error("middle eigenvalue $λ₂ ≠ 1: no rank-one connection")
    e₁, e₃ = E.vectors[:,1], E.vectors[:,3]
    sols = map((-1, 1)) do κ
        a = sqrt(λ₃*(1-λ₁)/(λ₃-λ₁))*e₁ + κ*sqrt(λ₁*(λ₃-1)/(λ₃-λ₁))*e₃
        n = (sqrt(λ₃)-sqrt(λ₁))/sqrt(λ₃-λ₁) * (-sqrt(1-λ₁)*Fm'*e₁ + κ*sqrt(λ₃-1)*Fm'*e₃)
        ρ = LinearAlgebra.norm(n); n /= ρ; a *= ρ
        Q = (Fm + a*n') * inv(G)
        @assert LinearAlgebra.norm(Q'Q - LinearAlgebra.I) < 1e-8 && LinearAlgebra.det(Q) > 0
        (Q, a, n)
    end
    return sols
end

"""
    habit_laminate(; i=1, j=5)

Second-order zero-energy laminate austenite | (U_i, Q U_j twins): returns the twin data
(Q, a, n), the twin fraction λ with λ₂(MᵀM) = 1 for M = U_i + λ a⊗n, and the habit-plane data
(R, b, m) with R M − I = b ⊗ m.
"""
function habit_laminate(; i=1, j=5)
    Ui, Uj = Matrix(CuAlNi_U[i]), Matrix(CuAlNi_U[j])
    # make λ₂ exactly one: the stretches are rank-one compatible only up to roundoff
    Q, a, n = first(twin_solutions(Ui, Uj; tol=1e-6))
    λ₂(λ) = LinearAlgebra.eigvals(LinearAlgebra.Symmetric((Ui + λ*a*n')' * (Ui + λ*a*n')))[2] - 1
    lo, hi = 0.0, 0.5
    sign(λ₂(lo)) == sign(λ₂(hi)) && error("no habit plane for λ ∈ [0, ½]")
    for _ in 1:200
        mid = (lo+hi)/2
        sign(λ₂(mid)) == sign(λ₂(lo)) ? (lo = mid) : (hi = mid)
    end
    λ = (lo+hi)/2
    M = Ui + λ*a*n'
    R, b, m = first(twin_solutions(Matrix(1.0LinearAlgebra.I, 3, 3), M; tol=1e-8))
    return (; Q, a, n, λ, M, R, b, m)
end

# F-independent microstructure catalogue of a multiwell energy: rank-one planes (habit jump, rotated twin jump)
# and (twin jump, habit jump) from all compatible twin systems and their habit-plane solutions
function microstructure_catalogue(Us)
    I3m = Matrix(1.0LinearAlgebra.I, 3, 3); planes = Tuple{Tensor{2,3},Tensor{2,3}}[]
    for i in eachindex(Us), j in eachindex(Us)
        i == j && continue
        Ui, Uj = Matrix(Us[i]), Matrix(Us[j])
        ev = LinearAlgebra.eigvals(LinearAlgebra.Symmetric(inv(Ui)'*Uj'*Uj*inv(Ui)))
        abs(ev[2]-1) < 1e-6 || continue
        for (Q, a, n) in twin_solutions(Ui, Uj; tol=1e-6)
            f(λ) = LinearAlgebra.eigvals(LinearAlgebra.Symmetric((Ui + λ*a*n')' * (Ui + λ*a*n')))[2] - 1
            for (lo, hi) in ((0.0, 0.5), (0.5, 1.0))
                sign(f(lo)) == sign(f(hi)) && continue
                for _ in 1:100; mid = (lo+hi)/2; sign(f(mid)) == sign(f(lo)) ? (lo = mid) : (hi = mid); end
                M = Ui + (lo+hi)/2*a*n'
                for (R, b, m) in twin_solutions(I3m, M; tol=1e-8)
                    B = Tensor{2,3}(b*m'); A = Tensor{2,3}(R*a*n'); T = Tensor{2,3}(a*n')
                    push!(planes, (B/norm(B), A/norm(A)), (T/norm(T), B/norm(B)))
                end
            end
        end
    end
    planes
end
# rotate the catalogue into the frame of F (frame indifference: F = R U)
function catalogue_planes(cat, F::Tensor{2,3})
    S = LinearAlgebra.svd(Matrix(F)); R = Tensor{2,3}(S.U*S.Vt)
    [(R⋅A, R⋅B) for (A, B) in cat]
end

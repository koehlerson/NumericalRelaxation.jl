# Cu-Al-Ni six-variant martensite + austenite, Aubry, Fago & Ortiz, CMAME 192 (2003), Sec. 4.1/6:
#   W(F) = min(W₀(F), min_m W_m(F) + Δw) + W_vol(det F)
#   W_m(F) = ½ (C_m − I) : ℂ_m : (C_m − I),  C_m = (F U_m⁻¹)ᵀ(F U_m⁻¹),  U₀ = I
# Elastic constants in GPa (lengths in mm, forces in kN). The volumetric term keeps det F > 0 in every well (AFO eq. 64).
using Tensors

const CuAlNi_ξ, CuAlNi_η, CuAlNi_ζ = 1.0425, 0.0194, 0.9178

function rotate4(C::SymmetricTensor{4,3}, R::Tensor{2,3})
    SymmetricTensor{4,3}((i,j,k,l) -> sum(R[i,a]*R[j,b]*R[k,c]*R[l,d]*C[a,b,c,d] for a in 1:3, b in 1:3, c in 1:3, d in 1:3))
end

# variant frames: cube axis e_k carries ζ, the pair (i, j) transforms with twin shear sign s
const CuAlNi_frames = ((1,2,3,+1), (1,2,3,-1), (2,3,1,+1), (2,3,1,-1), (3,1,2,+1), (3,1,2,-1))

function variant_stretch_and_frame(i, j, k, s)
    eᵢ, eⱼ, eₖ = basevec(Vec{3}, i), basevec(Vec{3}, j), basevec(Vec{3}, k)
    a = (eᵢ + s*eⱼ)/√2; b = eₖ; c = (eᵢ - s*eⱼ)/√2
    U = (CuAlNi_ξ + CuAlNi_η)*(a ⊗ a) + CuAlNi_ζ*(b ⊗ b) + (CuAlNi_ξ - CuAlNi_η)*(c ⊗ c)
    return U, Tensor{2,3}((a..., b..., c...))
end

const ℂ_austenite = fromvoigt(SymmetricTensor{4,3}, [
    141.76 126.24 126.24  0.0  0.0  0.0;
    126.24 141.76 126.24  0.0  0.0  0.0;
    126.24 126.24 141.76  0.0  0.0  0.0;
      0.0    0.0    0.0  97.0  0.0  0.0;
      0.0    0.0    0.0   0.0 97.0  0.0;
      0.0    0.0    0.0   0.0  0.0 97.0])
const ℂ_ortho = fromvoigt(SymmetricTensor{4,3}, [
    189.0 124.0  45.5  0.0  0.0  0.0;
    124.0 141.0 115.0  0.0  0.0  0.0;
     45.5 115.0 205.0  0.0  0.0  0.0;
      0.0   0.0   0.0 54.9  0.0  0.0;
      0.0   0.0   0.0  0.0 19.7  0.0;
      0.0   0.0   0.0  0.0  0.0 62.6])

const CuAlNi_UR = ntuple(m -> variant_stretch_and_frame(CuAlNi_frames[m]...), 6)
const CuAlNi_U = ntuple(m -> CuAlNi_UR[m][1], 6)
const CuAlNi_Uinv = ntuple(m -> inv(CuAlNi_UR[m][1]), 6)
const CuAlNi_ℂ = ntuple(m -> rotate4(ℂ_ortho, CuAlNi_UR[m][2]), 6)

Base.@kwdef struct CuAlNiParameters
    Δw::Float64 = 0.0      # chemical energy of martensite relative to austenite (GPa); 0 = transformation temperature
    Cvol::Float64 = 1.0    # volumetric penalty constant (GPa)
    Cscale::Float64 = 1.0  # factor on the well moduli; AFO's eq. (40) uses (C - I) = 2E, i.e. 4x the listed moduli,
                           # Cscale = 1/4 gives W = ½ E:ℂ:E with the listed (physical) moduli
end

_well(ℂ, C) = (G = C - one(C); (G ⊡ ℂ ⊡ G)/2)
W_vol(J, Cvol) = J < 1 ? Cvol*(J^2 + J^-2 - 2)^2 : zero(J)

well_energy(F, m::Int, p::CuAlNiParameters) =
    m == 0 ? p.Cscale*_well(ℂ_austenite, tdot(F)) : p.Cscale*_well(CuAlNi_ℂ[m], tdot(F ⋅ CuAlNi_Uinv[m])) + p.Δw

function W_CuAlNi(F::Tensor{2,3}, p::CuAlNiParameters)
    w = well_energy(F, 0, p)
    for m in 1:6
        w = min(w, well_energy(F, m, p))
    end
    return w + W_vol(det(F), p.Cvol)
end

# active well of a deformation gradient: 0 = austenite, 1…6 = martensite variants
well_index(F::Tensor{2,3}, p::CuAlNiParameters) = argmin(m -> well_energy(F, m, p), 0:6)

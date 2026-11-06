# Partial constraints of F at a material point and the homogeneous uniaxial test.
#  - `lateral_equilibrium` solves P Q[:, j] = 0 for the columns j ∈ free of F Q (specimen frame, Q = [t w n] in cubic
#    coordinates) with the remaining columns fixed; the 2D dog bone uses it for plane stress (free = (3,)).
#  - `uniaxial_curve` holds the axial fibre by the grips, F t = (1 + ε) t, with traction-free lateral faces
#    (free = (2, 3)), i.e. the homogeneous gauge section of a tension test.
include(joinpath(@__DIR__, "relaxation.jl"))

# orthonormal specimen frame [t w n] in cubic coordinates; w completes the frame in the plane of t and `wdir`
function specimen_frame(axis, wdir)
    t = normalize(Vec{3}(Float64.(Tuple(axis))))
    w = Vec{3}(Float64.(Tuple(wdir))); w = normalize(w - (w ⋅ t)*t)
    return Tensor{2,3}((t..., w..., (t × w)...))   # columns t, w, n
end
# specimen frame from the tension axis and the normal of the flat specimen faces
specimen_frame_face(axis, face) = specimen_frame(axis, Vec{3}(Float64.(Tuple(face))) × Vec{3}(Float64.(Tuple(axis))))

to_specimen(𝔸, Q) = otimesu(Q', Q') ⊡ 𝔸 ⊡ otimesu(Q, Q)   # A'_{ijkl} = Q_ai Q_bj Q_ck Q_dl A_abcd

# Newton with the laminate tangent and backtracking on |r|; `ev(Fcrystal) -> (W, P, 𝔸, tree)`
function lateral_equilibrium(Fs::Tensor{2,3}, Q, free, ev; tol=1e-7, maxit=60)
    idx = [(i, j) for j in free for i in 1:3]
    residual(P) = (Ps = Q' ⋅ P ⋅ Q; [Ps[i, j] for (i, j) in idx])
    W, P, 𝔸, bt = ev(Q ⋅ Fs ⋅ Q')
    r = residual(P); it = 0
    while norm(r) > tol && it < maxit
        it += 1
        𝔸s = to_specimen(𝔸, Q)
        K = [𝔸s[i, j, k, l] for (i, j) in idx, (k, l) in idx]
        δ = -(pinv(K; rtol=1e-10) * r)   # the relaxed tangent is singular along the transformation mode
        Δ = zeros(3, 3); for (m, (i, j)) in enumerate(idx); Δ[i, j] = δ[m]; end
        α = 1.0
        while true
            Ft = Fs + α*Tensor{2,3}(Δ)
            Wt, Pt, 𝔸t, btt = ev(Q ⋅ Ft ⋅ Q')
            rt = residual(Pt)
            if norm(rt) < norm(r) || α < 1/256
                Fs, W, P, 𝔸, bt, r = Ft, Wt, Pt, 𝔸t, btt, rt
                break
            end
            α /= 2
        end
    end
    return Fs, W, P, 𝔸, bt, norm(r), it
end

# uniaxial curve: nominal axial stress t·P t over the axial strain
function uniaxial_curve(axis, wdir, εs, p::CuAlNiParameters; slp=cualni_planes())
    Q = specimen_frame(axis, wdir); buf = build_buffer(slp)
    Wfun = F -> W_CuAlNi(F, p)
    ev = Fc -> relaxed(slp, buf, Wfun, Fc)
    Fs = one(Tensor{2,3}); out = (; ε = Float64[], σ = Float64[], W = Float64[], trees = Any[], F = Tensor{2,3,Float64,9}[], res = Float64[])
    for ε in εs
        Fs = Tensor{2,3}((a, b) -> b == 1 ? (a == 1 ? 1 + ε : 0.0) : Fs[a, b])
        Fs, W, P, 𝔸, bt, res, _ = lateral_equilibrium(Fs, Q, (2, 3), ev)
        push!(out.res, res); push!(out.ε, ε); push!(out.σ, (Q' ⋅ P ⋅ Q)[1, 1]); push!(out.W, W); push!(out.trees, deepcopy(bt)); push!(out.F, Q ⋅ Fs ⋅ Q')
    end
    return out
end

# directional Young's modulus of the austenite (small strain, listed moduli)
function youngs_modulus(axis)
    t = normalize(Vec{3}(Float64.(Tuple(axis))))
    return 1/((t ⊗ t) ⊡ inv(ℂ_austenite) ⊡ (t ⊗ t))
end

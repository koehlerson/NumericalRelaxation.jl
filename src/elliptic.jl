############################################################
# Relaxation with an elliptic tangent
#
# Tangent of the relaxed energy of a laminate whose volume fractions and jumps follow F, its Legendre–Hadamard test, and further lamination
# levels along the direction that fails the test.
############################################################

# symmetric Hessian of the laminate energy in (parameters, F) by central differences of the gradient, and the gradient; `nothing` next to the
# boundary of the admissible set
function _laminate_hessian(e::_Energy, L::_FreeLaminate{T}, F::Tensor{2,dim,T,N}; h=T(1e-6)) where {dim,T,N}
    np = length(L.x); n = np + N; work = _LaminateWork(F); z = [L.x; collect(F.data)]
    function G(z)
        gz = zeros(T, n)
        v = _laminate_energy!(work, e, L, view(z, 1:np), Tensor{2,dim,T}(ntuple(i -> z[np+i], Val(N))), gz)
        isfinite(v) || return nothing
        gz[np+1:end] .= work.P[1].data
        return gz
    end
    g = G(z); g === nothing && return nothing
    H = zeros(T, n, n)
    for k in 1:n
        zk = z[k]
        z[k] = zk + h; a = G(z); z[k] = zk - h; b = G(z); z[k] = zk
        (a === nothing || b === nothing) && return nothing
        @views H[:, k] .= (a .- b) ./ 2h
    end
    return (H .+ H') ./ 2, g[1:np]
end

# Newton iteration to the stationary point of the laminate t at F and the tangent of the relaxed energy, the Schur complement
# E_FF - E_Fp E_pp⁺ E_pF of the parameters p. Modes without curvature (degenerate laminates) carry no information and are left out.
function _laminate_tangent(e::_Energy, t, F::D; maxit=8, gtol=1e-10, rtol=1e-7) where {dim,T,D<:Tensor{2,dim,T}}
    L = _free(D, t); np = length(L.x); work = _LaminateWork(F); E(x) = _laminate_energy!(work, e, L, x, F)
    Hg = _laminate_hessian(e, L, F); Hg === nothing && return nothing
    H, g = Hg
    np > 0 && for _ in 1:maxit
        maximum(abs, g) < gtol && break
        λ, V = eigen(Symmetric(H[1:np, 1:np])); k = abs.(λ) .> rtol * maximum(abs, λ)
        d = -V[:, k] * ((V[:, k]' * g) ./ abs.(λ[k])); d .*= min(1, T(0.1) / maximum(abs, d)); E0 = E(L.x); α = one(T)
        while α > 1e-4 && !(E(L.x .+ α .* d) ≤ E0 + 1e-16)
            α /= 2
        end
        α > 1e-4 || break
        x0 = copy(L.x); L.x .+= α .* d; Hg = _laminate_hessian(e, L, F)
        Hg === nothing && (L.x .= x0; break)
        H, g = Hg
    end
    A = H[np+1:end, np+1:end]
    if np > 0
        λ, V = eigen(Symmetric(H[1:np, 1:np])); m = maximum(abs, λ)
        for q in eachindex(λ)
            abs(λ[q]) > rtol * m || continue
            B = H[np+1:end, 1:np] * V[:, q]; A .-= (B * B') ./ λ[q]
        end
    end
    return Tensor{4,dim,T}((i, j, k, l) -> A[i+dim*(j-1), k+dim*(l-1)]), _nested(D, L)
end

_acoustic(𝔸::Tensor{4,dim}, n) where dim = Symmetric([sum(n[j] * 𝔸[i, j, k, l] * n[l] for j in 1:dim, l in 1:dim) for i in 1:dim, k in 1:dim])
_hemisphere(::Val{2}, N) = [Vec{2}((cos(θ), sin(θ))) for θ in range(0, π, length=N + 1)[1:end-1]]
_hemisphere(::Val{3}, N) = [(z = (k - 0.5) / N; r = sqrt(1 - z^2); φ = k * π * (1 + sqrt(5)); Vec{3}((r * cos(φ), r * sin(φ), z))) for k in 1:N]
_tangents(n::Vec{2}) = (Vec{2}((-n[2], n[1])),)
function _tangents(n::Vec{3})
    t = (abs(n[1]) < 0.9 ? Vec{3}((1.0, 0.0, 0.0)) : Vec{3}((0.0, 1.0, 0.0))) × n; t /= norm(t)
    return t, n × t
end

"""
    acoustic_minimum(𝔸::Tensor{4,dim}; N=3000, nrefine=12, htol=1e-4) -> (λ, a, n)

Legendre–Hadamard test of the tangent `𝔸` in two or three dimensions: smallest eigenvalue `λ` of the acoustic tensor `n ⋅ 𝔸 ⋅ n` over all unit normals `n`, with its
eigenvector `a`. `λ < 0` means that the energy is concave along `a ⊗ n`. The unstable directions of laminates are narrow, so the `nrefine` lowest of the `N` sampled
normals are refined by a pattern search down to the step `htol`.
"""
function acoustic_minimum(𝔸::Tensor{4,dim,T}; N=3000, nrefine=12, htol=1e-4) where {dim,T}
    λmin(n) = eigvals(_acoustic(𝔸, n))[1]
    ns = _hemisphere(Val(dim), N); λs = λmin.(ns); λ = T(Inf); nb = ns[1]
    for q in partialsortperm(λs, 1:min(nrefine, N))
        n, λn, h = ns[q], λs[q], T(0.05)
        while h > htol
            moved = false
            for t in _tangents(n), s in (h, -h)
                m = n + s * t; m /= norm(m); λm = λmin(m)
                λm < λn && ((n, λn, moved) = (m, λm, true); break)
            end
            moved || (h /= 2)
        end
        λn < λ && ((λ, nb) = (λn, n))
    end
    return λ, Vec{dim,T}(Tuple(eigen(_acoustic(𝔸, nb)).vectors[:, 1])), nb
end

@doc raw"""
    EllipticRelaxation(planes::FlatK; branches=nothing, tol=1e-5, branchtol=1e-3, maxsplits=(2, 6), maxleaves=(20, 40), maxlevel=9,
                       steps=(3e-4, 1e-3, 3e-3, 1e-2, 3e-2), polish=LaminateBFGS(maxiter=1000, gtol=1e-11))

Relaxation for boundary value problems, evaluated by [`relax`](@ref): the laminate of `planes`, or the laminate of a nearby deformation gradient, is minimized over all its volume fractions and jumps.
Where the tangent ``\mathbb{A}`` of the relaxed energy fails the Legendre–Hadamard condition along ``\boldsymbol{a} \otimes \boldsymbol{n}``, the energy is concave there and one further lamination
level lowers it: two copies of the laminate at ``\boldsymbol{F} \pm h\, \boldsymbol{a} \otimes \boldsymbol{n}`` become the branches of a new laminate, which is minimized jointly. This is repeated until the
smallest eigenvalue of the acoustic tensor exceeds `-tol`.

The result is an upper bound of the rank-one convex envelope. Ellipticity is a local property, it does not imply that the envelope is attained.

# Keyword arguments
- `branches`: a [`BranchSearch`](@ref) for the points that stay below `-branchtol` in a search
- `tol`, `branchtol`: in the units of the tangent
- `maxsplits`, `maxleaves`: limits for a continued laminate and for a search
- `steps`: the trial distances `h`
"""
struct EllipticRelaxation{PL<:FlatK,B<:Union{Nothing,BranchSearch}} <: AbstractConvexification
    planes::PL
    branches::B
    tol::Float64
    branchtol::Float64
    maxsplits::NTuple{2,Int}
    maxleaves::NTuple{2,Int}
    maxlevel::Int
    steps::Vector{Float64}
    polish::LaminateBFGS
end
EllipticRelaxation(planes::FlatK; branches=nothing, tol=1e-5, branchtol=1e-3, maxsplits=(2, 6), maxleaves=(20, 40), maxlevel=9, steps=(3e-4, 1e-3, 3e-3, 1e-2, 3e-2),
                   polish=LaminateBFGS(maxiter=1000, gtol=1e-11)) =
    EllipticRelaxation(planes, branches, float(tol), float(branchtol), maxsplits, maxleaves, maxlevel, collect(Float64, steps), polish)

"Buffer of [`EllipticRelaxation`](@ref)."
struct EllipticRelaxationBuffer{P,B} <: AbstractConvexificationBuffer
    planes::P
    branches::B
end
build_buffer(er::EllipticRelaxation) = EllipticRelaxationBuffer(build_buffer(er.planes), er.branches === nothing ? nothing : build_buffer(er.branches))
_admissible(er::EllipticRelaxation) = _admissible(er.planes)

# polished laminate with energy, tangent and its Legendre–Hadamard test, or nothing
function _tested(er::EllipticRelaxation, e, t, F)
    v, t = _polish_nested(e, t, F, er.polish); isfinite(v) || return nothing
    At = _laminate_tangent(e, t, F); At === nothing && return nothing
    λ, a, n = acoustic_minimum(At[1])
    return (; E=_energy(e, At[2], F), t=At[2], 𝔸=At[1], λ, D=a ⊗ n)
end

function _split_levels(er::EllipticRelaxation, e, r, F::D, search) where D
    for _ in 1:er.maxsplits[1+search]
        (r.λ < -er.tol && _order(r.t) < er.maxlevel && _leaves(r.t) ≤ er.maxleaves[1+search]) || break
        v, t = r.E, r.t
        for h in er.steps
            vm, m = _polish_nested(e, r.t, F - h * r.D, er.polish); vp, p = _polish_nested(e, r.t, F + h * r.D, er.polish)
            isfinite(vm) && isfinite(vp) || continue
            vn, tn = _polish_nested(e, _Split{D}(0.5, 2h * r.D, m, p), F, er.polish)
            vn < v - 1e-12 && _order(tn) ≤ er.maxlevel && ((v, t) = (vn, tn))
        end
        v < r.E - 1e-12 || break
        rn = _tested(er, e, t, F); rn === nothing && break
        r = rn
    end
    return r
end

@doc raw"""
    relax(er::EllipticRelaxation, buffer::EllipticRelaxationBuffer, W::FUN, F, xargs...; start=nothing, seeds=(), search=true) -> (; W, P, 𝔸, λ, laminate)

Relaxed energy, first Piola–Kirchhoff stress, tangent, smallest eigenvalue of the acoustic tensor and laminate at `F`, see [`EllipticRelaxation`](@ref). `start` is the laminate at a nearby
deformation gradient (e.g. the last iterate) and `seeds` are further laminates to start from. With `search=false` only these are minimized, without the flats of `er.planes`; without any laminate the result
is then the energy itself, untested.
"""
function relax(er::EllipticRelaxation, buffer::EllipticRelaxationBuffer, W::FUN, F::Tensor{2,dim,T,N}, xargs::Vararg{Any,XN}; start=nothing, seeds=(), search=true) where {FUN,dim,T,N,XN}
    D = Tensor{2,dim,T,N}; e = _Energy(_admissible(er), W, nothing, xargs); W0 = T(W(F, xargs...))
    unrelaxed() = (; W=W0, P=Tensors.gradient(G -> W(G, xargs...), F), 𝔸=Tensors.hessian(G -> W(G, xargs...), F), λ=T(NaN), laminate=BinaryLaminationTree(F, W0, one(T), 1))
    cands = Tuple{T,_Split{D}}[]
    function add!(bt, tol)
        (bt === nothing || !haschildren(bt, 1)) && return
        t = _prune(_nested(bt), tol); t === nothing && return
        v, t = _polish_nested(e, t, F, er.polish)
        isfinite(v) && t !== nothing && push!(cands, (v, t))
    end
    add!(start, 1e-7); foreach(s -> add!(s, 1e-9), seeds)
    search && foreach(b -> add!(b, 1e-9), laminates(er.planes, buffer.planes, W, F, xargs...; n=1))
    sort!(cands; by=first); r = nothing
    for (v, t) in cands
        v < W0 - 1e-14 || break
        r = _tested(er, e, t, F); r === nothing || break
    end
    if r === nothing
        search || return unrelaxed()
        r = _tested(er, e, nothing, F); r === nothing && return unrelaxed()
    end
    r = _split_levels(er, e, r, F, search)
    if search && er.branches !== nothing && r.λ < -er.branchtol
        b = convexify(er.branches, buffer.branches, W, F, xargs...; start=_binarytree(r.t, F, W, xargs, er.maxlevel + 1)); t = _prune(_nested(b), 1e-7)
        if _order(t) ≤ er.maxlevel
            rb = _tested(er, e, t, F); rb === nothing || (rb = _split_levels(er, e, rb, F, search))
            rb !== nothing && rb.E ≤ r.E + 1e-9 && (rb.λ > r.λ || rb.E < r.E - 1e-9) && (r = rb)
        end
    end
    L = _free(D, r.t); work = _LaminateWork(F); E = _laminate_energy!(work, e, L, L.x, F, similar(L.x))
    return (; W=E, P=work.P[1], r.𝔸, r.λ, laminate=_binarytree(r.t, F, W, xargs, er.maxlevel + 1))
end

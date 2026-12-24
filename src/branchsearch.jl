############################################################
# Laminates with free directions in every branch
#
# Joint minimization of the energy of a laminate over all volume fractions and rank-one jumps (`LaminateBFGS`), and a search
# (`BranchSearch`) that inserts new branches where the Weierstrass condition is violated, instead of sampling flats on a grid.
############################################################

"""
    LaminateBFGS(; maxiter=400, gtol=1e-9, ftol=1e-13, H0=1e-3, prune=(1e-5, 1e-3), alternative=BFGS(fallback=CompassSearch(maxsweeps=500)))

Polish of a laminate at fixed topology over the volume fraction and the rank-one jump `b ⊗ n` of every split, the default of
[`FlatK`](@ref) with `polish=true`. In contrast to [`BFGS`](@ref), whose offsets end in an infinite wall at zero, the volume fraction is
parametrized as `ξ = sin²θ`, so that a vanishing branch does not block the other parameters. Branches with a volume fraction below the
tolerances `prune` are removed if the energy does not increase after a further minimization. `H0` is the initial inverse Hessian.
A grid laminate is also polished with the optimizer `alternative` (or `nothing`), whose result is a second starting point: its fallback to a
compass search passes kinks of `W` at which a gradient method stops. The lower laminate is kept.
"""
Base.@kwdef struct LaminateBFGS <: AbstractPolishOptimizer
    maxiter::Int = 400
    gtol::Float64 = 1e-9
    ftol::Float64 = 1e-13
    H0::Float64 = 1e-3
    prune::NTuple{2,Float64} = (1e-5, 1e-3)
    alternative::Union{Nothing,BFGS} = BFGS(fallback=CompassSearch(maxsweeps=500))
end

# Laminate in topological order (children after their parent). The parameters of inner node i start at x[k[i]]: (θ, b, n), where ξ = sin²θ is the
# weight of the plus child r[i] and F⁺ - F⁻ = b ⊗ n/|n|.
struct _FreeLaminate{T}
    l::Vector{Int}
    r::Vector{Int}
    k::Vector{Int}
    x::Vector{T}
end
_isleaf(L::_FreeLaminate, i) = L.l[i] == 0
_nleaves(L::_FreeLaminate) = count(iszero, L.l)
_FreeLaminate{T}() where T = _FreeLaminate{T}([0], [0], [0], T[])

struct _LaminateWork{dim,T,N}
    F::Vector{Tensor{2,dim,T,N}}
    P::Vector{Tensor{2,dim,T,N}}
    E::Vector{T}
    w::Vector{T}
end
_LaminateWork(::Tensor{2,dim,T,N}) where {dim,T,N} = _LaminateWork{dim,T,N}(Tensor{2,dim,T,N}[], Tensor{2,dim,T,N}[], T[], T[])

@inline _vec(::Val{dim}, x, o) where dim = Vec{dim}(ntuple(i -> @inbounds(x[o+i-1]), Val(dim)))

# energy and stress of W; `admissible` returns false outside of the admissible set
struct _Energy{A,FUN,S,X}
    admissible::A
    W::FUN
    stress::S       # stress(F, xargs...) or nothing: automatic differentiation
    xargs::X
end
@inline _value(e::_Energy, F::Tensor{2,dim,T}) where {dim,T} = e.admissible(F) ? T(e.W(F, e.xargs...)) : T(Inf)
@inline _stress(e::_Energy{A,FUN,Nothing}, F) where {A,FUN} = Tensors.gradient(G -> e.W(G, e.xargs...), F)
@inline _stress(e::_Energy, F) = e.stress(F, e.xargs...)

# energy of the laminate L with the parameters x at F, and with `g` its gradient (g[off+q] belongs to x[off+q]); work.P[1] is then the stress
function _laminate_energy!(work::_LaminateWork{dim,T}, e::_Energy, L::_FreeLaminate, x, F::Tensor{2,dim,T}, g=nothing, off=0) where {dim,T}
    n = length(L.l); vd = Val(dim)
    foreach(v -> resize!(v, n), (work.F, work.P, work.E, work.w))
    work.F[1] = F; work.w[1] = one(T)
    @inbounds for i in 1:n
        if _isleaf(L, i)
            work.E[i] = _value(e, work.F[i])
            isfinite(work.E[i]) || return T(Inf)
        else
            o = off + L.k[i]; ξ = sin(x[o])^2; ν = _vec(vd, x, o + 1 + dim)
            D = _vec(vd, x, o + 1) ⊗ (ν / norm(ν)); l, r = L.l[i], L.r[i]
            work.F[l] = work.F[i] - ξ * D; work.F[r] = work.F[i] + (1 - ξ) * D
            work.w[l] = work.w[i] * (1 - ξ); work.w[r] = work.w[i] * ξ
        end
    end
    @inbounds for i in n:-1:1
        if _isleaf(L, i)
            g === nothing || (work.P[i] = _stress(e, work.F[i]))
        else
            o = off + L.k[i]; s, c = sincos(x[o]); ξ = s^2; l, r = L.l[i], L.r[i]
            work.E[i] = (1 - ξ) * work.E[l] + ξ * work.E[r]
            g === nothing && continue
            b = _vec(vd, x, o + 1); ν = _vec(vd, x, o + 1 + dim); nν = norm(ν); m = ν / nν
            work.P[i] = (1 - ξ) * work.P[l] + ξ * work.P[r]; ΔP = work.P[r] - work.P[l]
            g[o] = work.w[i] * 2s * c * (work.E[r] - work.E[l] - b ⋅ work.P[i] ⋅ m)
            f = work.w[i] * ξ * (1 - ξ); gb = f * (ΔP ⋅ m); t = f * (b ⋅ ΔP) / nν; gn = t - (t ⋅ m) * m
            for j in 1:dim
                g[o+j] = gb[j]; g[o+dim+j] = gn[j]
            end
        end
    end
    return work.E[1]
end

# dense BFGS with backtracking. fg!(x, g) returns the value and fills the gradient; Inf marks inadmissible points.
function _minimize!(fg!::FG, x::Vector{T}; maxiter=400, gtol=1e-9, ftol=1e-13, H0=1e-3) where {FG,T}
    n = length(x); g = zeros(T, n); gn = zeros(T, n); d = zeros(T, n); xn = copy(x); u = zeros(T, n); s = zeros(T, n); y = zeros(T, n)
    H = Matrix{T}(H0 * I, n, n)
    reset!(γ) = (Base.fill!(H, zero(T)); foreach(i -> H[i, i] = γ, 1:n))
    fx = fg!(x, g); (isfinite(fx) && n > 0) || return fx
    stall = 0; fresh = true
    for _ in 1:maxiter
        maximum(abs, g) < gtol && break
        mul!(d, H, g, -one(T), zero(T)); slope = dot(d, g)
        if !(slope < 0)
            reset!(T(H0)); fresh = true; d .= .-T(H0) .* g; slope = dot(d, g)
        end
        dmax = maximum(abs, d); α = dmax > 0.3 ? T(0.3) / dmax : one(T); fn = T(Inf); accepted = false
        for _ in 1:30
            xn .= x .+ α .* d; fn = fg!(xn, gn)
            if fn ≤ fx + T(1e-4) * α * slope
                accepted = true; break
            end
            α *= isfinite(fn) ? clamp(-α * slope / (2 * (fn - fx - α * slope)), T(0.1), T(0.5)) : T(0.3)
        end
        if !accepted
            fresh && break              # not even along the gradient
            reset!(T(H0)); fresh = true; fg!(x, g)
            continue
        end
        s .= xn .- x; y .= gn .- g; sy = dot(s, y)
        if sy > 1e-10 * norm(s) * norm(y)
            fresh && (reset!(sy / dot(y, y)); fresh = false)
            mul!(u, H, y); ρ = 1 / sy; c = ρ^2 * dot(y, u) + ρ
            @inbounds for j in 1:n, i in 1:n
                H[i, j] += -ρ * (s[i] * u[j] + u[i] * s[j]) + c * s[i] * s[j]
            end
        end
        stall = fx - fn < ftol * max(T(1e-3), abs(fx)) + 1e-17 ? stall + 1 : 0
        copyto!(x, xn); copyto!(g, gn); fx = fn
        stall ≥ 5 && break
    end
    return fx
end

############################################################
# Topology changes, on a nested form of the laminate
############################################################

struct _Split{D}
    ξ::Float64
    D::D            # F⁺ - F⁻
    l::Union{Nothing,_Split{D}}
    r::Union{Nothing,_Split{D}}
end

function _nested(::Type{D}, L::_FreeLaminate, x=L.x, i=1, off=0) where {dim,D<:Tensor{2,dim}}
    _isleaf(L, i) && return nothing
    o = off + L.k[i]; ν = _vec(Val(dim), x, o + 1 + dim)
    return _Split{D}(sin(x[o])^2, _vec(Val(dim), x, o + 1) ⊗ (ν / norm(ν)), _nested(D, L, x, L.l[i], off), _nested(D, L, x, L.r[i], off))
end
function _nested(bt::BinaryLaminationTree{dim,T,N}, i=1) where {dim,T,N}
    haschildren(bt, i) || return nothing
    m, p = bt.nodes[minus_idx(i)], bt.nodes[plus_idx(i)]
    D = p.F - m.F
    # the weights follow from the points; ξ of the nodes may have been rounded
    ξ = norm(D) < 1e-12 ? p.ξ : clamp(((bt.nodes[i].F - m.F) ⊡ D) / (D ⊡ D), zero(T), one(T))
    return _Split{Tensor{2,dim,T,N}}(ξ, D, _nested(bt, minus_idx(i)), _nested(bt, plus_idx(i)))
end

function _free(::Type{D}, t) where {dim,T,D<:Tensor{2,dim,T}}
    L = _FreeLaminate{T}(Int[], Int[], Int[], T[])
    function add!(t)
        push!(L.l, 0); push!(L.r, 0); push!(L.k, 0); i = length(L.l)
        t === nothing && return i
        L.k[i] = length(L.x) + 1; S = svd(Matrix(t.D))
        push!(L.x, asin(sqrt(clamp(t.ξ, 0, 1)))); append!(L.x, S.S[1] * S.U[:, 1]); append!(L.x, S.V[:, 1])
        L.l[i] = add!(t.l); L.r[i] = add!(t.r)
        return i
    end
    add!(t)
    return L
end

_prune(::Nothing, tol) = nothing
function _prune(t::_Split{D}, tol) where D
    (t.ξ < tol || norm(t.D) < 1e-6) && return _prune(t.l, tol)
    t.ξ > 1 - tol && return _prune(t.r, tol)
    return _Split{D}(t.ξ, t.D, _prune(t.l, tol), _prune(t.r, tol))
end
_leaves(::Nothing) = 1
_leaves(t::_Split) = _leaves(t.l) + _leaves(t.r)
_order(::Nothing) = 0
_order(t::_Split) = 1 + max(_order(t.l), _order(t.r))

# replace the subtree at the node with number k in the order of _free (preorder) by f(subtree)
_replace(f, t, k) = _replace(f, t, k, Ref(0))
function _replace(f::FUN, t, k, counter) where FUN
    counter[] += 1
    counter[] == k && (s = f(t); counter[] = typemax(Int) ÷ 2; return s)
    t === nothing && return nothing
    l = _replace(f, t.l, k, counter); r = _replace(f, t.r, k, counter)
    return typeof(t)(t.ξ, t.D, l, r)
end

function _binarytree(t, F::Tensor{2,dim,T,N}, W::FUN, xargs, level) where {dim,T,N,FUN}
    bt = _make_tree(Tensor{2,dim,T,N}, level)
    function add!(i, t, G, w, level)
        _setnode!(bt, i, BinaryLaminationTreeNode(G, T(W(G, xargs...)), w, level))
        t === nothing && return
        add!(minus_idx(i), t.l, G - t.ξ * t.D, 1 - t.ξ, max(level - 1, 0)); add!(plus_idx(i), t.r, G + (1 - t.ξ) * t.D, t.ξ, max(level - 1, 0))
    end
    add!(1, t, F, one(T), level + 1)
    return bt
end

_energy(e, t, F::D) where {D<:Tensor{2}} = (L = _free(D, t); _laminate_energy!(_LaminateWork(F), e, L, L.x, F))

# joint minimization at fixed topology, without the branches of negligible volume fraction
function _polish_nested(e::_Energy, t, F::D, opt::LaminateBFGS) where {D<:Tensor{2}}
    run(t) = begin
        L = _free(D, t); work = _LaminateWork(F)
        v = _minimize!((x, g) -> _laminate_energy!(work, e, L, x, F, g), L.x; opt.maxiter, opt.gtol, opt.ftol, opt.H0)
        (v, _nested(D, L))
    end
    v, t = run(t); isfinite(v) || return v, t
    for tol in opt.prune
        q = _prune(t, tol); _leaves(q) == _leaves(t) && continue
        vq, tq = run(q)
        vq ≤ v + 1e-9 * max(1e-3, abs(v)) && ((v, t) = (vq, tq))
    end
    return v, t
end

# polish of a laminate given as BinaryLaminationTree (FlatK, FlatSearch)
function _polished(bt, polish::LaminateBFGS, admissible::_AdmissibleBox, W::FUN, F::Tensor{2,dim,T}, xargs::Vararg{Any,XN}) where {FUN,XN,dim,T}
    haschildren(bt, 1) || return bt
    e = _Energy(admissible, W, nothing, xargs); best = bt; Ebest = _subtree_energy(bt, 1, W, xargs...)
    function accept!(b)
        E = _subtree_energy(b, 1, W, xargs...)
        E < Ebest && ((best, Ebest) = (b, E))
    end
    free(b) = ((v, t) = _polish_nested(e, _prune(_nested(b), 1e-9), F, polish); isfinite(v) && accept!(_binarytree(t, F, W, xargs, bt.nodes[1].level - 1)))
    free(bt)
    if polish.alternative !== nothing
        b = _polished(bt, polish.alternative, admissible, W, F, xargs...)
        b === bt || (accept!(b); free(b))
    end
    return best
end

############################################################
# Search
############################################################

@doc raw"""
    BranchSearch(start::Tensor{2,3}, stop::Tensor{2,3}; wells, GLcheck=true, maxlevel=12, maxleaves=16, maxinsert=40, tol=1e-8, rtol=1e-4, nstart=0,
                 stress=nothing, polish=LaminateBFGS(), planes=nothing)

Rank-one convexification of a frame indifferent multiwell energy without a grid. For a laminate that attains the envelope, the Weierstrass condition
```math
W(\boldsymbol{G} + \boldsymbol{b} \otimes \boldsymbol{n}) \geq W_{\boldsymbol{G}} + \boldsymbol{P}_{\boldsymbol{G}} : \boldsymbol{b} \otimes \boldsymbol{n}
```
holds at each of its nodes ``\boldsymbol{G}`` with relaxed energy ``W_{\boldsymbol{G}}`` and stress ``\boldsymbol{P}_{\boldsymbol{G}}``. Starting at ``\boldsymbol{F}``, the search looks at every node for the jump with
the most negative excess, inserts it as a new branch, minimizes over all volume fractions and jumps of the laminate ([`LaminateBFGS`](@ref)) and
repeats until the condition holds or the energy decreases by less than the fraction `rtol`. The jumps lead from ``\boldsymbol{G}`` to a well or to a twinned pair of wells
(order-2 nuclei) and are computed for the deformation gradient of the node itself, so every branch has directions of its own.

The condition is necessary but not sufficient: the result is an upper bound of the envelope and may be a local minimum.

# Keyword arguments
- `wells`: stretches of the wells, including the identity for austenite
- `maxlevel`, `maxleaves`, `maxinsert`: limits of the laminate and of the number of insertions
- `tol`: smallest weighted excess that leads to an insertion
- `nstart`: if positive, the `nstart` lowest different first branches at ``\boldsymbol{F}`` are also continued separately (several times the cost)
- `stress`: function `(F, xargs...) -> P`, automatic differentiation of ``W`` by default
- `planes`: a [`FlatK`](@ref) whose laminate is a further starting point
- `start`, `stop`, `GLcheck`: admissible set as for [`FlatK`](@ref)
"""
struct BranchSearch{T,N,S,P<:Union{Nothing,FlatK}} <: AbstractConvexification
    admissible::_AdmissibleBox{N,T}
    wells::Vector{Tensor{2,3,T,N}}
    twins::Vector{Tuple{Int,Tensor{2,3,T,N}}}    # (i, a ⊗ n) with Q Uⱼ = Uᵢ + a ⊗ n
    maxlevel::Int
    maxleaves::Int
    maxinsert::Int
    tol::T
    rtol::T
    nstart::Int
    stress::S
    polish::LaminateBFGS
    planes::P
end
function BranchSearch(start::Tensor{2,3,T}, stop::Tensor{2,3,T}; wells, GLcheck=true, maxlevel=12, maxleaves=16, maxinsert=40, tol=1e-8, rtol=1e-4, nstart=0,
                      stress=nothing, polish=LaminateBFGS(), planes=nothing) where T
    Us = [Tensor{2,3,T,9}(Tuple(collect(Tensor{2,3}(U).data))) for U in wells]
    twins = [(i, a ⊗ n) for i in eachindex(Us) for j in i+1:length(Us) for (_, a, n) in twin_solutions(Us[i], Us[j]; tol=1e-6)]
    return BranchSearch(_AdmissibleBox{9,T}(start.data, stop.data, GLcheck), Us, twins, maxlevel, maxleaves, maxinsert, T(tol), T(rtol), nstart, stress, polish, planes)
end

"""
    BranchSearchBuffer

Buffer of [`BranchSearch`](@ref). `status` is the reason why the last search stopped (`:optimal`: no violation of the Weierstrass condition found,
`:stalled`, `:maxleaves`, `:maxinsert`) and `excess` the most negative weighted excess left.
"""
mutable struct BranchSearchBuffer{T,B} <: AbstractConvexificationBuffer
    status::Symbol
    excess::T
    planes::B
end
build_buffer(bs::BranchSearch{T}) where T = BranchSearchBuffer(:none, zero(T), bs.planes === nothing ? nothing : build_buffer(bs.planes))
_admissible(bs::BranchSearch) = bs.admissible

# rank-one jumps b ⊗ n from G to R M; exact if the middle eigenvalue of G⁻ᵀMᵀMG⁻¹ is one, otherwise a good starting point
function _jumps(G::Tensor{2,3,T}, M) where T
    E = eigen(Symmetric(Matrix(tdot(M ⋅ inv(G))))); λ₁, _, λ₃ = E.values
    out = NTuple{2,Vec{3,T}}[]
    (λ₁ < 1 - 1e-9 && λ₃ > 1 + 1e-9) || return out
    e₁, e₃ = Vec{3}(Tuple(E.vectors[:, 1])), Vec{3}(Tuple(E.vectors[:, 3]))
    for κ in (-1, 1)
        b = sqrt(λ₃ * (1 - λ₁) / (λ₃ - λ₁)) * e₁ + κ * sqrt(λ₁ * (λ₃ - 1) / (λ₃ - λ₁)) * e₃
        n = (sqrt(λ₃) - sqrt(λ₁)) / sqrt(λ₃ - λ₁) * (-sqrt(1 - λ₁) * (G' ⋅ e₁) + κ * sqrt(λ₃ - 1) * (G' ⋅ e₃))
        push!(out, (norm(n) * b, n / norm(n)))
    end
    return out
end
_rotation(A::Tensor{2,3,T}) where T = (S = svd(Matrix(A)); Tensor{2,3,T}(S.U * Diagonal([1, 1, sign(det(S.U * S.Vt))]) * S.Vt))

# volume fractions of the twin U + λT that are compatible with G, or the closest one
function _twin_fractions(G, U, T)
    f(λ) = eigvals(Symmetric(Matrix(tdot((U + λ * T) ⋅ inv(G)))))[2] - 1
    λs = 0.0:0.125:1.0; fs = f.(λs); out = Float64[]
    for q in 1:length(λs)-1
        fs[q] * fs[q+1] < 0 || continue
        lo, hi = λs[q], λs[q+1]
        for _ in 1:12
            mid = (lo + hi) / 2
            f(mid) * fs[q] > 0 ? (lo = mid) : (hi = mid)
        end
        push!(out, (lo + hi) / 2)
    end
    isempty(out) && push!(out, clamp(λs[argmin(abs.(fs))], 0.05, 0.95))
    return out
end

struct _Nucleus{D}
    excess::Float64     # weighted by the volume fraction of the node
    node::Int
    D::D
    sub::Union{Nothing,_Split{D}}
end

# excess of the nucleus x = (b, n, parameters of the laminate S at G + b ⊗ n) at a node with energy E and stress P
function _excess!(work, e, S, x, G, E, P, g)
    b = _vec(Val(3), x, 1); ν = _vec(Val(3), x, 4); nν = norm(ν); m = ν / nν; D = b ⊗ m
    v = _laminate_energy!(work, e, S, x, G + D, g, 6)
    isfinite(v) || return v
    if g !== nothing
        ΔP = work.P[1] - P; gb = ΔP ⋅ m; t = (b ⋅ ΔP) / nν; gn = t - (t ⋅ m) * m
        for j in 1:3
            g[j] = gb[j]; g[3+j] = gn[j]
        end
    end
    return v - E - P ⊡ D
end

# nuclei with negative excess at one node of volume fraction w
function _nuclei!(out, bs::BranchSearch, e, G::D, E, P, node, w, work; nloc=(8, 10)) where D
    well = _FreeLaminate{Float64}(); twin = _FreeLaminate{Float64}([2, 0, 0], [3, 0, 0], [1, 0, 0], zeros(7))
    starts = (Tuple{Float64,Vector{Float64}}[], Tuple{Float64,Vector{Float64}}[])
    for U in bs.wells, (b, n) in _jumps(G, U)
        x = [b...; n...]; push!(starts[1], (_excess!(work, e, well, x, G, E, P, nothing), x))
    end
    for (i, T) in bs.twins, λ in _twin_fractions(G, bs.wells[i], T)
        M = bs.wells[i] + λ * T
        for (b, n) in _jumps(G, M)
            S = svd(Matrix(T)); c = S.S[1] * (_rotation((G + b ⊗ n) ⋅ inv(M)) ⋅ Vec{3}(Tuple(S.U[:, 1])))
            x = [b...; n...; asin(sqrt(λ)); c...; S.V[:, 1]]; push!(starts[2], (_excess!(work, e, twin, x, G, E, P, nothing), x))
        end
    end
    for (S, st, nl) in zip((well, twin), starts, nloc)
        sort!(st; by=first); found = Float64[]
        for (v0, x) in st[1:min(end, nl)]
            isfinite(v0) || continue
            v = _minimize!((x, g) -> _excess!(work, e, S, x, G, E, P, g), x; maxiter=80, gtol=1e-8, ftol=1e-8, H0=bs.polish.H0)
            (w * v < -bs.tol && norm(_vec(Val(3), x, 1)) > 1e-4) || continue
            any(u -> abs(u - v) < 1e-9 + 1e-5abs(v), found) && continue
            ν = _vec(Val(3), x, 4)
            push!(found, v); push!(out, _Nucleus{D}(w * v, node, _vec(Val(3), x, 1) ⊗ (ν / norm(ν)), _nested(D, S, x, 1, 6)))
        end
    end
    return out
end

# violations of the Weierstrass condition at all nodes, most negative weighted excess first
function _violations(bs::BranchSearch, e, t, F::D; inner=true, minweight=1e-3) where D
    L = _free(D, t); work = _LaminateWork(F); _laminate_energy!(work, e, L, L.x, F, similar(L.x)); w2 = _LaminateWork(F); out = _Nucleus{D}[]
    for i in eachindex(L.l)
        (work.w[i] < minweight || !(inner || _isleaf(L, i))) && continue
        _nuclei!(out, bs, e, work.F[i], work.E[i], work.P[i], i, work.w[i], w2)
    end
    return sort!(out; by=c -> c.excess)
end

# insert one nucleus: volume fraction from a scan, then the polish of the enlarged laminate
function _insert(bs, e, t, F::D, c::_Nucleus) where D
    best = Inf; tb = t
    for ξ in (1e-3, 5e-3, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.95)
        q = _replace(s -> _Split{D}(ξ, c.D, s, c.sub), t, c.node); v = _energy(e, q, F)
        v < best && ((best, tb) = (v, q))
    end
    isfinite(best) || return best, t
    return _polish_nested(e, tb, F, bs.polish)
end
# insert nuclei at different nodes together; descending node numbers keep the others valid
function _insert(bs, e, t, F::D, cs::Vector{_Nucleus{D}}) where D
    for c in sort(cs; by=c -> -c.node)
        t = _replace(s -> _Split{D}(0.02, c.D, s, c.sub), t, c.node)
    end
    return _polish_nested(e, t, F, bs.polish)
end

function _improve(bs::BranchSearch, e, t, F; ntry=8, inner=true)
    v, t = _polish_nested(e, t, F, bs.polish)
    isfinite(v) || ((v, t) = (_value(e, F), nothing))
    ninsert = 0
    while true
        cs = _violations(bs, e, t, F; inner)
        isempty(cs) && return v, t, :optimal, 0.0
        x = first(cs).excess
        ninsert ≥ bs.maxinsert && return v, t, :maxinsert, x
        _leaves(t) ≥ bs.maxleaves && return v, t, :maxleaves, x
        vb, tb = v, t
        accept((vn, tn)) = vn < vb - 1e-11 && _order(tn) ≤ bs.maxlevel && ((vb, tb) = (vn, tn))
        foreach(c -> accept(_insert(bs, e, t, F, c)), cs[1:min(ntry, end)])
        pernode = [cs[findfirst(c -> c.node == i, cs)] for i in unique(c.node for c in cs)]
        for m in unique((2, length(pernode)))
            2 ≤ m ≤ length(pernode) && accept(_insert(bs, e, t, F, pernode[1:m]))
        end
        vb < v - max(1e-9, bs.rtol * abs(v)) || return min(v, vb), vb < v ? tb : t, :stalled, x
        v, t = vb, tb; ninsert += 1
    end
end

@doc raw"""
    convexify(bs::BranchSearch, buffer::BranchSearchBuffer, W::FUN, F, xargs...; start=nothing) -> bt::BinaryLaminationTree

Laminate of the search described in [`BranchSearch`](@ref). `start` is a laminate, or a vector of laminates, that serves as additional starting point, e.g. the result
at a nearby deformation gradient. The search from ``\boldsymbol{F}`` itself is always done, the lowest laminate is returned.
"""
function convexify(bs::BranchSearch, buffer::BranchSearchBuffer, W::FUN, F::Tensor{2,3,T,N}, xargs::Vararg{Any,XN}; start=nothing) where {FUN,T,N,XN}
    e = _Energy(bs.admissible, W, bs.stress, xargs); D = Tensor{2,3,T,N}
    starts = Union{Nothing,_Split{D}}[nothing]
    start isa BinaryLaminationTree && push!(starts, _prune(_nested(start), 1e-7))
    start isa AbstractVector && append!(starts, [_prune(_nested(b), 1e-7) for b in start])
    bs.planes === nothing || push!(starts, _prune(_nested(convexify(bs.planes, buffer.planes, W, F, xargs...)), 1e-7))
    if bs.nstart > 0
        first_branches = Tuple{Float64,_Split{D}}[]
        for c in _nuclei!(_Nucleus{D}[], bs, e, F, _value(e, F), _stress(e, F), 1, 1.0, _LaminateWork(F); nloc=(14, 24))
            v, t = _insert(bs, e, nothing, F, c)
            (t === nothing || any(p -> abs(p[1] - v) < 1e-6abs(v) + 1e-11, first_branches)) || push!(first_branches, (v, t))
        end
        append!(starts, last.(sort!(first_branches; by=first)[1:min(bs.nstart, end)]))
    end
    v = Inf; best = nothing; buffer.status = :none; buffer.excess = 0
    for (q, t) in enumerate(starts)
        q > 1 && t === nothing && continue
        vn, tn, status, x = _improve(bs, e, t, F)
        vn < v && ((v, best, buffer.status, buffer.excess) = (vn, tn, status, x))
        q == 1 && status == :optimal && tn === nothing && length(starts) == 1 && break
    end
    return _binarytree(best, F, W, xargs, bs.maxlevel)
end

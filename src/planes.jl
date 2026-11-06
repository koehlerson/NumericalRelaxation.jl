############################################################
# Shared-line plane convexification
#
# For rank-one directions A, B the plane kernel samples W on the slice F + s A + t B and alternately
# replaces every s-line and every t-line by its lower convex hull until nothing changes (the line-hull
# iteration of the grid scheme restricted to one 2D slice). Planes that share a direction intersect in
# a line through F; along such a shared line the pointwise minimum of their relaxed values is hulled
# once more, so that every point of the line may use its own inner direction. With `recursion` the
# search is repeated at the nodes of the laminate with the planes centred there, so that inner
# laminates may leave the planes through F at any level. Every value is the energy of an explicit
# laminate, hence an upper bound of the rank-one convex envelope.
############################################################

abstract type AbstractPlaneSet end

@doc raw"""
    SVDCartesianPlanes(; cartesian=true)

Candidate planes of [`SharedLinePlanes`](@ref) built from the direction pool ``\{\boldsymbol{u}_i \otimes \boldsymbol{v}_i\} \cup \{\boldsymbol{e}_i \otimes \boldsymbol{e}_j\}``:
the SVD directions of the evaluation point ``\boldsymbol{F} = \boldsymbol{U} \operatorname{diag}(\boldsymbol{\sigma}) \boldsymbol{V}^T`` and, if `cartesian`, the Cartesian stencil.
Every pair of different directions spans one plane, i.e. 15 planes in 2D and 66 in 3D.
"""
Base.@kwdef struct SVDCartesianPlanes <: AbstractPlaneSet
    cartesian::Bool = true
end

@doc raw"""
    DirectionPoolPlanes(dirs)

Candidate planes of [`SharedLinePlanes`](@ref) spanned by every pair of different rank-one directions of a fixed pool,
e.g. `DirectionPoolPlanes(ParametrizedR1Directions(2))`. Directions are normalized and `A`, `-A` describe the same line.
"""
struct DirectionPoolPlanes{dim,T,N} <: AbstractPlaneSet
    dirs::Vector{Tensor{2,dim,T,N}}
end
DirectionPoolPlanes(dirs::AbstractVector{<:Tensor{2}}) = DirectionPoolPlanes(_unique_lines(dirs))
DirectionPoolPlanes(dirs::ParametrizedR1Directions) = DirectionPoolPlanes(_unique_lines(dirs.dirs))

@doc raw"""
    CataloguePlanes(planes; reference=true, rotated=true)

Candidate planes of [`SharedLinePlanes`](@ref) that do not depend on the evaluation point, e.g. the twin and habit-plane jumps
of a multiwell energy computed by [`microstructure_catalogue`](@ref). With `reference` the planes are used as stored, with
`rotated` they are additionally rotated by the rotation part ``\boldsymbol{R}`` of the polar decomposition ``\boldsymbol{F} = \boldsymbol{R}\boldsymbol{U}``,
which accounts for frame indifference of the energy.
"""
struct CataloguePlanes{dim,T,N} <: AbstractPlaneSet
    planes::Vector{NTuple{2,Tensor{2,dim,T,N}}}
    reference::Bool
    rotated::Bool
end
CataloguePlanes(planes::Vector{NTuple{2,Tensor{2,dim,T,N}}}; reference=true, rotated=true) where {dim,T,N} =
    CataloguePlanes([(A/norm(A), B/norm(B)) for (A, B) in planes], reference, rotated)

function _unique_lines(dirs)
    lines = [first(dirs) / norm(first(dirs))]
    for A in dirs
        Â = A / norm(A)
        any(L -> norm(L - Â) < 1e-12 || norm(L + Â) < 1e-12, lines) || push!(lines, Â)
    end
    return lines
end

function _svd_directions(F::Tensor{2,dim,T}) where {dim,T}
    S = svd(Matrix(F))
    return [Tensor{2,dim,T}(S.U[:, i] * S.Vt[i, :]') for i in 1:dim]
end

function _pairs!(out, pool)
    for i in eachindex(pool), j in (i+1):length(pool)
        push!(out, (pool[i], pool[j]))
    end
    return out
end

function candidate_planes!(out::Vector{NTuple{2,Tensor{2,dim,T,N}}}, set::SVDCartesianPlanes, F::Tensor{2,dim,T,N}) where {dim,T,N}
    empty!(out)
    pool = _svd_directions(F)
    set.cartesian && append!(pool, [Tensor{2,dim,T}(basevec(Vec{dim,T}, i) ⊗ basevec(Vec{dim,T}, j)) for i in 1:dim for j in 1:dim])
    return _pairs!(out, pool)
end

function candidate_planes!(out::Vector{NTuple{2,Tensor{2,dim,T,N}}}, set::DirectionPoolPlanes, F::Tensor{2,dim,T,N}) where {dim,T,N}
    empty!(out)
    return _pairs!(out, set.dirs)
end

function candidate_planes!(out::Vector{NTuple{2,Tensor{2,dim,T,N}}}, set::CataloguePlanes, F::Tensor{2,dim,T,N}) where {dim,T,N}
    empty!(out)
    set.reference && append!(out, set.planes)
    if set.rotated
        S = svd(Matrix(F))
        R = Tensor{2,dim,T}(S.U * S.Vt)
        append!(out, [(R ⋅ A, R ⋅ B) for (A, B) in set.planes])
    end
    return out
end

@doc raw"""
    SharedLinePlanes(start::Tensor{2,dim}, stop::Tensor{2,dim}; planes=SVDCartesianPlanes(), L, h=0.05, maxlevel=10, GLcheck=true, maxsweeps=200, tol=1e-10, recursion=0)

Shared-line plane convexification. Every candidate plane ``\boldsymbol{F} + s\boldsymbol{A} + t\boldsymbol{B}`` (rank-one ``\boldsymbol{A}, \boldsymbol{B}``, ``|\boldsymbol{A}| = |\boldsymbol{B}| = 1``)
is sampled on the grid ``s, t \in [-L, L]`` with spacing `h` and relaxed by alternating 1D lower convex hulls along ``s`` and ``t`` to a fixed point.
Planes sharing a direction are combined along their common line through ``\boldsymbol{F}`` by the pointwise minimum and one further hull,
so that the branches of a laminate may use different inner directions. The candidate planes are given by `planes`
([`SVDCartesianPlanes`](@ref), [`DirectionPoolPlanes`](@ref) or [`CataloguePlanes`](@ref)).

The planes all pass through ``\boldsymbol{F}``, so below the shared line every branch stays in one plane. With `recursion` ``> 0`` the search
is repeated at the nodes ``\boldsymbol{G}`` of the laminate with the candidate planes centred at ``\boldsymbol{G}``; a lower energy replaces the
subtree of the node (which is itself refined with `recursion - 1`). The laminate energy only decreases, at the cost of one search per node.

Plane points outside the box `[start, stop]` (entrywise) and, with `GLcheck`, points with ``\det \boldsymbol{F} \leq 10^{-6}`` are inadmissible.
`L` defaults to the largest box width, so that the whole box can be reached from any point inside it.
The result is an explicit laminate (a [`BinaryLaminationTree`](@ref) with at most `maxlevel` levels) and therefore an upper bound of the rank-one convex envelope.

# Fields
- `planes::P`
- `L::T`
- `h::T`
- `maxlevel::Int`
- `GLcheck::Bool`
- `startF::Vector{T}`
- `endF::Vector{T}`
- `maxsweeps::Int`
- `tol::T`
- `recursion::Int`
"""
struct SharedLinePlanes{dimp,T,P<:AbstractPlaneSet} <: AbstractConvexification
    planes::P
    L::T
    h::T
    maxlevel::Int
    GLcheck::Bool
    startF::Vector{T}
    endF::Vector{T}
    maxsweeps::Int
    tol::T
    recursion::Int
end

function SharedLinePlanes(start::Tensor{2,dimp,T}, stop::Tensor{2,dimp,T}; planes=SVDCartesianPlanes(), L=maximum((stop - start).data),
                          h=0.05, maxlevel=10, GLcheck=true, maxsweeps=200, tol=1e-10, recursion=0) where {dimp,T}
    return SharedLinePlanes{dimp,T,typeof(planes)}(planes, T(L), T(h), maxlevel, GLcheck, collect(start.data), collect(stop.data), maxsweeps, T(tol),
                                                   recursion)
end

@doc raw"""
    SharedLinePlanesBuffer

Work arrays of [`SharedLinePlanes`](@ref): the plane grids (unrelaxed and relaxed values per candidate plane), the shared lines
with the plane that attains the minimum at every grid point, and `active`, the indices of the candidate planes used by the last
laminate. Construct with `build_buffer`; one buffer per thread.
"""
struct SharedLinePlanesBuffer{dim,T,N} <: AbstractConvexificationBuffer
    s::Vector{T}
    planes::Vector{NTuple{2,Tensor{2,dim,T,N}}}
    planeids::Vector{Int}
    U::Vector{Matrix{T}}
    W0::Vector{Matrix{T}}
    row::Vector{T}
    idx::Vector{Int}
    linedirs::Vector{Tensor{2,dim,T,N}}
    linevals::Vector{Vector{T}}
    linehull::Vector{Vector{T}}
    lineplane::Vector{Vector{Int}}
    lineaxis::Vector{Vector{Int}}
    linesign::Vector{Vector{Int}}
    nlines::Base.RefValue{Int}
    active::Vector{Int}
end

function build_buffer(slp::SharedLinePlanes{dimp,T}) where {dimp,T}
    n = round(Int, slp.L / slp.h)
    s = collect(range(-slp.L, slp.L; length=2n + 1))
    N = dimp^2
    return SharedLinePlanesBuffer{dimp,T,N}(s, NTuple{2,Tensor{2,dimp,T,N}}[], Int[], Matrix{T}[], Matrix{T}[], similar(s), Int[],
                                            Tensor{2,dimp,T,N}[], Vector{T}[], Vector{T}[], Vector{Int}[], Vector{Int}[], Vector{Int}[], Ref(0), Int[])
end

const _SLP_PENALTY = 1e10

function inbounds(𝐱::Tensor{2,dimp,T,dimc}, slp::SharedLinePlanes) where {dimp,T,dimc}
    return all(ntuple(i -> slp.startF[i] - 1e-12 ≤ 𝐱[i] ≤ slp.endF[i] + 1e-12, dimc))
end
_admissible(slp::SharedLinePlanes) = 𝐱 -> inbounds(𝐱, slp) && (slp.GLcheck ? det(𝐱) > 1e-6 : true)

# in-place lower convex hull of y over the abscissae x (monotone chain); idx returns the hull vertices.
# Inadmissible points (penalty value) take no part in the hull and keep their value.
function _lowerhull!(y, x, idx)
    empty!(idx)
    @inbounds for i in eachindex(x)
        y[i] ≥ _SLP_PENALTY && continue
        while length(idx) ≥ 2
            i1, i2 = idx[end-1], idx[end]
            (y[i2] - y[i1]) * (x[i] - x[i1]) ≥ (y[i] - y[i1]) * (x[i2] - x[i1]) ? pop!(idx) : break
        end
        push!(idx, i)
    end
    @inbounds for k in 1:length(idx)-1
        a, b = idx[k], idx[k+1]
        for j in a+1:b-1
            y[j] < _SLP_PENALTY && (y[j] = y[a] + (y[b] - y[a]) * (x[j] - x[a]) / (x[b] - x[a]))
        end
    end
    return y
end

function _relax_plane!(U, W0, buffer, slp, admissible, W::FUN, F, A, B, xargs::Vararg{Any,XN}) where {FUN,XN}
    s = buffer.s; row = buffer.row; idx = buffer.idx
    @inbounds for j in eachindex(s), i in eachindex(s)
        G = F + s[i] * A + s[j] * B
        w = admissible(G) ? W(G, xargs...) : oftype(U[i, j], _SLP_PENALTY)
        W0[i, j] = w
        U[i, j] = w
    end
    for _ in 1:slp.maxsweeps
        δ = zero(eltype(U))
        @inbounds for j in axes(U, 2)
            row .= @view U[:, j]
            _lowerhull!(row, s, idx)
            for i in axes(U, 1)
                δ = max(δ, U[i, j] - row[i]); U[i, j] = row[i]
            end
        end
        @inbounds for i in axes(U, 1)
            row .= @view U[i, :]
            _lowerhull!(row, s, idx)
            for j in axes(U, 2)
                δ = max(δ, U[i, j] - row[j]); U[i, j] = row[j]
            end
        end
        δ < 1e-13 && break
    end
    return U
end

function _ensure_planes!(buffer::SharedLinePlanesBuffer{dim,T}, np) where {dim,T}
    m = length(buffer.s)
    while length(buffer.U) < np
        push!(buffer.U, Matrix{T}(undef, m, m))
        push!(buffer.W0, Matrix{T}(undef, m, m))
    end
end

function _new_line!(buffer::SharedLinePlanesBuffer{dim,T}, D) where {dim,T}
    m = length(buffer.s)
    k = (buffer.nlines[] += 1)
    if k > length(buffer.linedirs)
        push!(buffer.linedirs, D)
        push!(buffer.linevals, Vector{T}(undef, m)); push!(buffer.linehull, Vector{T}(undef, m))
        push!(buffer.lineplane, Vector{Int}(undef, m)); push!(buffer.lineaxis, Vector{Int}(undef, m)); push!(buffer.linesign, Vector{Int}(undef, m))
    else
        buffer.linedirs[k] = D
    end
    return k
end

# group the axes of all relaxed planes by direction and keep the pointwise minimum along every shared line
function _shared_lines!(buffer::SharedLinePlanesBuffer)
    m = length(buffer.s); c = (m + 1) ÷ 2
    buffer.nlines[] = 0
    for p in eachindex(buffer.planes), axis in 1:2
        D = buffer.planes[p][axis]
        U = buffer.U[p]
        k = 0; sgn = 1
        for l in 1:buffer.nlines[]
            if norm(buffer.linedirs[l] - D) < 1e-10
                k = l; sgn = 1; break
            elseif norm(buffer.linedirs[l] + D) < 1e-10
                k = l; sgn = -1; break
            end
        end
        if k == 0
            k = _new_line!(buffer, D)
            Base.fill!(buffer.linevals[k], Inf)
        end
        vals = buffer.linevals[k]
        @inbounds for i in 1:m
            ip = sgn == 1 ? i : m + 1 - i
            v = axis == 1 ? U[ip, c] : U[c, ip]
            if v < vals[i]
                vals[i] = v
                buffer.lineplane[k][i] = p; buffer.lineaxis[k][i] = axis; buffer.linesign[k][i] = sgn
            end
        end
    end
    for k in 1:buffer.nlines[]
        buffer.linehull[k] .= buffer.linevals[k]
        _lowerhull!(buffer.linehull[k], buffer.s, buffer.idx)
    end
end

# maximal affine segment of the relaxed plane through grid point (i, j) along `axis`, or nothing at a vertex
function _affine_segment(U, i, j, axis, tol)
    m = size(U, 1)
    val(k) = axis == 1 ? U[k, j] : U[i, k]
    pos = axis == 1 ? i : j
    (pos == 1 || pos == m) && return nothing
    scale = tol * (1 + abs(val(pos)))
    sl = val(pos) - val(pos - 1); sr = val(pos + 1) - val(pos)
    abs(sr - sl) > scale && return nothing
    slope = (sl + sr) / 2
    a = pos - 1
    while a > 1 && abs((val(a) - val(a - 1)) - slope) ≤ scale
        a -= 1
    end
    b = pos + 1
    while b < m && abs((val(b + 1) - val(b)) - slope) ≤ scale
        b += 1
    end
    return a, b
end

_plane_point(F, buffer, p, i, j) = F + buffer.s[i] * buffer.planes[p][1] + buffer.s[j] * buffer.planes[p][2]

# decompose node `node` = grid point (i, j) of plane p into a laminate along the affine directions of the relaxed plane
function _extract_plane!(bt, buffer, slp, F, p, i, j, node, level, lastaxis)
    U = buffer.U[p]; W0 = buffer.W0[p]
    push!(buffer.active, buffer.planeids[p])
    (level ≤ 0 || U[i, j] ≥ W0[i, j] - slp.tol * (1 + abs(W0[i, j]))) && return
    for axis in (lastaxis == 1 ? (2, 1) : (1, 2))
        seg = _affine_segment(U, i, j, axis, slp.tol)
        seg === nothing && continue
        a, b = seg
        pos = axis == 1 ? i : j
        ξ = (buffer.s[pos] - buffer.s[a]) / (buffer.s[b] - buffer.s[a])
        (im, jm) = axis == 1 ? (a, j) : (i, a)
        (ip, jp) = axis == 1 ? (b, j) : (i, b)
        _setnode!(bt, minus_idx(node), BinaryLaminationTreeNode(_plane_point(F, buffer, p, im, jm), W0[im, jm], one(ξ) - ξ, level - 1))
        _setnode!(bt, plus_idx(node), BinaryLaminationTreeNode(_plane_point(F, buffer, p, ip, jp), W0[ip, jp], ξ, level - 1))
        _extract_plane!(bt, buffer, slp, F, p, im, jm, minus_idx(node), level - 1, axis)
        _extract_plane!(bt, buffer, slp, F, p, ip, jp, plus_idx(node), level - 1, axis)
        return
    end
end

# grid indices in plane `p` of the shared-line point i of line k
function _line_to_plane(buffer, k, i)
    m = length(buffer.s); c = (m + 1) ÷ 2
    p = buffer.lineplane[k][i]
    ip = buffer.linesign[k][i] == 1 ? i : m + 1 - i
    return buffer.lineaxis[k][i] == 1 ? (p, ip, c, 1) : (p, c, ip, 2)
end

# ξ-weighted leaf energy of the subtree rooted at node i
function _subtree_energy(bt, i, W::FUN, xargs::Vararg{Any,XN}) where {FUN,XN}
    isleaf(bt, i) && return W(bt.nodes[i].F, xargs...)
    ξ = bt.nodes[plus_idx(i)].ξ
    return (1 - ξ) * _subtree_energy(bt, minus_idx(i), W, xargs...) + ξ * _subtree_energy(bt, plus_idx(i), W, xargs...)
end

function _clear_subtree!(bt, i)
    for c in (minus_idx(i), plus_idx(i))
        (c ≤ length(bt.active) && bt.active[c]) || continue
        _clear_subtree!(bt, c)
        bt.active[c] = false
    end
end

# copy the descendants of node j of `src` below node i of `bt`
function _copy_subtree!(bt, i, src, j)
    haschildren(src, j) || return
    for (cb, cs) in ((minus_idx(i), minus_idx(j)), (plus_idx(i), plus_idx(j)))
        n = src.nodes[cs]
        _setnode!(bt, cb, BinaryLaminationTreeNode(n.F, n.W, n.ξ, max(bt.nodes[i].level - 1, 0)))
        _copy_subtree!(bt, cb, src, cs)
    end
end

# re-centred search at node i: the planes through the node itself replace its subtree if they give a lower energy,
# otherwise the children are tried
function _recenter!(bt, slp, buffer, W::FUN, i, r, xargs::Vararg{Any,XN}) where {FUN,XN}
    (r ≤ 0 || _heapdepth(i) ≥ slp.maxlevel) && return
    Ei = _subtree_energy(bt, i, W, xargs...)
    sub = BinaryLaminationTree(slp, buffer, W, bt.nodes[i].F, xargs...; recursion=r - 1)
    if haschildren(sub, 1) && _subtree_energy(sub, 1, W, xargs...) < Ei - slp.tol * (1 + abs(Ei))
        _clear_subtree!(bt, i)
        _copy_subtree!(bt, i, sub, 1)
    elseif haschildren(bt, i)
        _recenter!(bt, slp, buffer, W, minus_idx(i), r, xargs...)
        _recenter!(bt, slp, buffer, W, plus_idx(i), r, xargs...)
    end
end

# sample and relax all candidate planes at F and combine them along the shared lines; false if there are no planes
function _relax_planes!(slp::SharedLinePlanes, buffer::SharedLinePlanesBuffer, W::FUN, F, xargs::Vararg{Any,XN}; planes=nothing) where {FUN,XN}
    empty!(buffer.active)
    candidate_planes!(buffer.planes, slp.planes, F)
    empty!(buffer.planeids); append!(buffer.planeids, eachindex(buffer.planes))
    if planes !== nothing
        keep = [k for k in planes if k in eachindex(buffer.planes)]
        selected = buffer.planes[keep]
        empty!(buffer.planes); append!(buffer.planes, selected)
        empty!(buffer.planeids); append!(buffer.planeids, keep)
    end
    isempty(buffer.planes) && return false
    _ensure_planes!(buffer, length(buffer.planes))
    admissible = _admissible(slp)
    for p in eachindex(buffer.planes)
        A, B = buffer.planes[p]
        _relax_plane!(buffer.U[p], buffer.W0[p], buffer, slp, admissible, W, F, A, B, xargs...)
    end
    _shared_lines!(buffer)
    return true
end

# laminate of the relaxed value at F on shared line k (outer split along the line, inner laminates in the planes)
function _line_tree(slp::SharedLinePlanes, buffer::SharedLinePlanesBuffer, F::Tensor{2,dim,T,N}, k) where {dim,T,N}
    level = slp.maxlevel
    bt = _make_tree(Tensor{2,dim,T,N}, level)
    _setnode!(bt, 1, BinaryLaminationTreeNode(F, zero(T), one(T), level + 1))
    m = length(buffer.s); c = (m + 1) ÷ 2
    copyto!(buffer.row, buffer.linevals[k])
    _lowerhull!(buffer.row, buffer.s, buffer.idx)
    ia = findlast(v -> v ≤ c, buffer.idx); ib = findfirst(v -> v ≥ c, buffer.idx)
    a, b = buffer.idx[ia], buffer.idx[ib]
    if a == b
        # no further lamination along the shared line: the value is a plane value at F
        p, i, j, axis = _line_to_plane(buffer, k, c)
        _extract_plane!(bt, buffer, slp, F, p, i, j, 1, level + 1, 0)
    else
        D = buffer.linedirs[k]
        ξ = (buffer.s[c] - buffer.s[a]) / (buffer.s[b] - buffer.s[a])
        for (child, i, w) in ((minus_idx(1), a, one(ξ) - ξ), (plus_idx(1), b, ξ))
            p, ip, jp, axis = _line_to_plane(buffer, k, i)
            _setnode!(bt, child, BinaryLaminationTreeNode(F + buffer.s[i] * D, buffer.W0[p][ip, jp], w, level))
            _extract_plane!(bt, buffer, slp, F, p, ip, jp, child, level, axis)
        end
    end
    return bt
end

function BinaryLaminationTree(slp::SharedLinePlanes, buffer::SharedLinePlanesBuffer, W::FUN, F::Tensor{2,dim,T,N}, xargs::Vararg{Any,XN};
                              planes::Union{Nothing,AbstractVector{Int}}=nothing, recursion::Int=slp.recursion) where {dim,T,N,FUN,XN}
    level = slp.maxlevel
    bt = _make_tree(Tensor{2,dim,T,N}, level)
    _setnode!(bt, 1, BinaryLaminationTreeNode(F, zero(T), one(T), level + 1))
    _relax_planes!(slp, buffer, W, F, xargs...; planes) || return bt
    c = (length(buffer.s) + 1) ÷ 2
    WF = W(F, xargs...)
    kbest = argmin(k -> buffer.linehull[k][c], 1:buffer.nlines[])
    buffer.linehull[kbest][c] ≥ WF - slp.tol * (1 + abs(WF)) && return bt
    bt = _line_tree(slp, buffer, F, kbest)
    unique!(buffer.active)
    if recursion > 0
        # the searches at the nodes overwrite the buffer; `active` keeps the planes through F
        active = copy(buffer.active)
        _recenter!(bt, slp, buffer, W, minus_idx(1), recursion, xargs...)
        _recenter!(bt, slp, buffer, W, plus_idx(1), recursion, xargs...)
        empty!(buffer.active); append!(buffer.active, active)
    end
    return bt
end

@doc raw"""
    convexify(slp::SharedLinePlanes, buffer::SharedLinePlanesBuffer, W::FUN, F, xargs...; planes=nothing) -> bt::BinaryLaminationTree

Shared-line plane convexification of `W` at `F` (see [`SharedLinePlanes`](@ref)). The returned laminate can be evaluated
with `eval(bt, W, xargs...)`, which yields the relaxed energy and its stress and tangent averaged over the leaves, as for [`HROC`](@ref).
With `planes`, only the given indices of the candidate list are relaxed (e.g. `buffer.active` of a previous call at a nearby
point), which reduces the cost to a few planes per call.
"""
function convexify(slp::SharedLinePlanes, buffer::SharedLinePlanesBuffer, W::FUN, F::Tensor{2}, xargs::Vararg{Any,XN}; planes=nothing) where {FUN,XN}
    return BinaryLaminationTree(slp, buffer, W, F, xargs...; planes)
end

@doc raw"""
    laminates(slp::SharedLinePlanes, buffer::SharedLinePlanesBuffer, W::FUN, F, xargs...; n=4, planes=nothing) -> Vector{BinaryLaminationTree}

The laminates of the (at most) `n` shared lines with the lowest relaxed value at `F` below ``W(\boldsymbol{F})``, lowest first; the first
one is the laminate of [`convexify`](@ref) (without `recursion`). Different lines give different outer directions and, in general,
different laminate families, e.g. as starting points of several continued laminates.
"""
function laminates(slp::SharedLinePlanes, buffer::SharedLinePlanesBuffer, W::FUN, F::Tensor{2,dim,T,N}, xargs::Vararg{Any,XN};
                   n=4, planes=nothing) where {dim,T,N,FUN,XN}
    out = BinaryLaminationTree{dim,T,N}[]
    _relax_planes!(slp, buffer, W, F, xargs...; planes) || return out
    c = (length(buffer.s) + 1) ÷ 2
    WF = W(F, xargs...)
    for k in sortperm(1:buffer.nlines[]; by = k -> buffer.linehull[k][c])
        (length(out) ≥ n || buffer.linehull[k][c] ≥ WF - slp.tol * (1 + abs(WF))) && break
        push!(out, _line_tree(slp, buffer, F, k))
    end
    unique!(buffer.active)
    return out
end

BinaryLaminationTree(slp::SharedLinePlanes{dimp}) where dimp = BinaryLaminationTree(one(Tensor{2,dimp}), 0.0, 0.0, slp.maxlevel)

############################################################
# Microstructure catalogue of multiwell energies
############################################################

@doc raw"""
    twin_solutions(F::Tensor{2,3}, G::Tensor{2,3}; tol=1e-8) -> Vector{(Q, a, n)}

Solutions ``(\boldsymbol{Q}, \boldsymbol{a}, \boldsymbol{n})``, ``\boldsymbol{Q} \in SO(3)``, ``|\boldsymbol{n}| = 1``, of the twinning equation
``\boldsymbol{Q}\boldsymbol{G} - \boldsymbol{F} = \boldsymbol{a} \otimes \boldsymbol{n}`` (Ball & James 1987, Prop. 4). Empty if the middle eigenvalue of
``\boldsymbol{F}^{-T}\boldsymbol{G}^T\boldsymbol{G}\boldsymbol{F}^{-1}`` differs from one by more than `tol`.
"""
function twin_solutions(F::Tensor{2,3,T}, G::Tensor{2,3,T}; tol=1e-8) where T
    Fm, Gm = Matrix(F), Matrix(G)
    Fi = inv(Fm)
    E = eigen(Symmetric(Fi' * Gm' * Gm * Fi))
    λ₁, λ₂, λ₃ = E.values
    sols = Tuple{Tensor{2,3,T,9},Vec{3,T},Vec{3,T}}[]
    (abs(λ₂ - 1) < tol && λ₃ - λ₁ > tol) || return sols
    e₁, e₃ = E.vectors[:, 1], E.vectors[:, 3]
    for κ in (-1, 1)
        a = sqrt(λ₃ * (1 - λ₁) / (λ₃ - λ₁)) * e₁ + κ * sqrt(λ₁ * (λ₃ - 1) / (λ₃ - λ₁)) * e₃
        n = (sqrt(λ₃) - sqrt(λ₁)) / sqrt(λ₃ - λ₁) * (-sqrt(1 - λ₁) * Fm' * e₁ + κ * sqrt(λ₃ - 1) * Fm' * e₃)
        ρ = norm(n); n /= ρ; a *= ρ
        Q = (Fm + a * n') * inv(Gm)
        push!(sols, (Tensor{2,3,T}(Q), Vec{3,T}(Tuple(a)), Vec{3,T}(Tuple(n))))
    end
    return sols
end

@doc raw"""
    microstructure_catalogue(Us::AbstractVector{<:Tensor{2,3}}; reference=true, rotated=true, tol=1e-6) -> CataloguePlanes

Planes of zero-energy laminates of a multiwell energy whose martensite wells are stress free at the stretches `Us` and whose
austenite well is stress free at the identity. For every compatible twin system ``\boldsymbol{Q}\boldsymbol{U}_j - \boldsymbol{U}_i = \boldsymbol{a} \otimes \boldsymbol{n}`` and every twin
fraction ``\lambda`` at which the twinned martensite ``\boldsymbol{M} = \boldsymbol{U}_i + \lambda \boldsymbol{a} \otimes \boldsymbol{n}`` is compatible with the austenite,
``\boldsymbol{R}\boldsymbol{M} - \boldsymbol{I} = \boldsymbol{b} \otimes \boldsymbol{m}``, the planes ``(\boldsymbol{b}\otimes\boldsymbol{m}, \boldsymbol{R}\boldsymbol{a}\otimes\boldsymbol{n})`` (habit plane with twins) and
``(\boldsymbol{a}\otimes\boldsymbol{n}, \boldsymbol{b}\otimes\boldsymbol{m})`` (twins with habit plane) are stored. The catalogue depends on the wells only, not on the evaluation point.
"""
function microstructure_catalogue(Us::AbstractVector{<:Tensor{2,3,T}}; reference=true, rotated=true, tol=1e-6) where T
    planes = NTuple{2,Tensor{2,3,T,9}}[]
    I3 = one(Tensor{2,3,T})
    for i in eachindex(Us), j in eachindex(Us)
        i == j && continue
        for (Q, a, n) in twin_solutions(Us[i], Us[j]; tol)
            an = a ⊗ n
            λ₂(λ) = eigvals(Symmetric(Matrix(tdot(Us[i] + λ * an))))[2] - 1
            for (lo, hi) in ((0.0, 0.5), (0.5, 1.0))
                sign(λ₂(lo)) == sign(λ₂(hi)) && continue
                for _ in 1:100
                    mid = (lo + hi) / 2
                    sign(λ₂(mid)) == sign(λ₂(lo)) ? (lo = mid) : (hi = mid)
                end
                M = Us[i] + (lo + hi) / 2 * an
                for (R, b, m) in twin_solutions(I3, M; tol=1e-8)
                    bm = b ⊗ m; Ran = R ⋅ an
                    push!(planes, (bm / norm(bm), Ran / norm(Ran)), (an / norm(an), bm / norm(bm)))
                end
            end
        end
    end
    return CataloguePlanes(planes, reference, rotated)
end

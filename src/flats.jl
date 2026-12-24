############################################################
# Flat-k rank-one convexification
#
# A k-flat is the affine space F + Σ sⱼ Aⱼ of k rank-one directions Aⱼ through F. The energy is sampled on the grid
# s ∈ {s₁, …, sₙ}ᵏ and replaced by its lower convex hull along all grid lines of one direction after the other until
# nothing changes. Flats that share a direction intersect in a line through F; along such a shared line the pointwise
# minimum of their relaxed values is hulled once more, so that every point of the line may use its own inner directions.
# Every value is the energy of an explicit laminate, hence an upper bound of the rank-one convex envelope.
#
# A flat is stored as a linear array of nᵏ values. The grid line along direction a through any point is the set of
# entries with the stride nᵃ⁻¹, so the hulls, the shared lines and the extraction of the laminate do not depend on k;
# only the map from a linear index to a point of the flat does (`_flat_point`). The same scalar functions
# (`_flat_point`, `_hull_vertices!`, `_hull_line!`) are used by the loops on the host and by the kernels of
# KernelAbstractions.
############################################################

@doc raw"""
    FlatK{k}(start::Tensor{2,dim}, stop::Tensor{2,dim}; planes=SVDCartesianPlanes(), L, h=0.05, maxlevel=10, GLcheck=true, maxsweeps=200, tol=1e-10,
             recursion=0, refine=0, polish=nothing, backend=nothing, batch=2^26)

Flat-k rank-one convexification. Every candidate flat ``\boldsymbol{F} + \sum_{j=1}^k s_j \boldsymbol{A}_j`` (rank-one ``\boldsymbol{A}_j``, ``|\boldsymbol{A}_j| = 1``)
is sampled on the grid ``s_j \in [-L, L]`` with spacing `h` and relaxed by 1D lower convex hulls along one direction after the other to a fixed point.
Flats sharing a direction are combined along their common line through ``\boldsymbol{F}`` by the pointwise minimum and one further hull,
so that the branches of a laminate may use different inner directions. The candidate flats are given by `planes`
([`SVDCartesianPlanes`](@ref), [`DirectionPoolPlanes`](@ref), [`FixedFlats`](@ref) or, for ``k \leq 2``, [`CataloguePlanes`](@ref)).
[`SharedLinePlanes`](@ref) is the case ``k = 2``. One flat costs ``(2L/h + 1)^k`` evaluations of ``W``.

The flats all pass through ``\boldsymbol{F}``, so below the shared line every branch stays in one flat. With `recursion` ``> 0`` the search
is repeated at the nodes ``\boldsymbol{G}`` of the laminate with the candidate flats centred at ``\boldsymbol{G}``; a lower energy replaces the
subtree of the node (which is itself refined with `recursion - 1`). The laminate energy only decreases, at the cost of one search per node.

The grid is centred at ``\boldsymbol{F}`` and moves with it, so a well at a fixed deformation gradient lies up to `h/2` away from the nearest grid point.
The value then ripples along a loading path with period ``h`` and an amplitude of order ``h^2``. Two options remove this grid error:
`refine` adds the points ``\pm h/2, \dots, \pm h/2^{\mathtt{refine}}`` to the abscissae, so that a well closer to ``\boldsymbol{F}`` than the spacing is still found
(otherwise the grid returns ``W(\boldsymbol{F})`` there), and `polish` (`true` for [`LaminateBFGS`](@ref), or an optimizer such as [`BFGS`](@ref)) minimizes the energy of the grid laminate over its
rank-one directions and leaf offsets at fixed topology. The grid laminate is kept if the polish does not lower the energy, so the value stays an upper bound.
[`laminates`](@ref) returns the unpolished laminates.

Points outside the box `[start, stop]` (entrywise) and, with `GLcheck`, points with ``\det \boldsymbol{F} \leq 10^{-6}`` are inadmissible.
`L` defaults to the largest box width, so that the whole box can be reached from any point inside it.
The result is an explicit laminate (a [`BinaryLaminationTree`](@ref) with at most `maxlevel` levels) and therefore an upper bound of the rank-one convex envelope.

With a `backend` of KernelAbstractions.jl (e.g. `CUDABackend()`) the flats are sampled and relaxed on that device, at most `batch` grid points at a time;
the laminate is always extracted on the host. ``W`` and its arguments must then be `isbits` and compile for the device. The default
`backend=nothing` runs plain loops and works for every ``W``.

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
- `refine::Int`
- `polish::Union{Nothing,AbstractPolishOptimizer}`
- `backend::Union{Nothing,KernelAbstractions.Backend}`
- `batch::Int`
"""
struct FlatK{K,dimp,T,P<:AbstractPlaneSet,O<:Union{Nothing,AbstractPolishOptimizer},B<:Union{Nothing,KernelAbstractions.Backend}} <: AbstractConvexification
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
    refine::Int
    polish::O
    backend::B
    batch::Int
end

function FlatK{K}(start::Tensor{2,dimp,T}, stop::Tensor{2,dimp,T}; planes=SVDCartesianPlanes(), L=maximum((stop - start).data),
                  h=0.05, maxlevel=10, GLcheck=true, maxsweeps=200, tol=1e-10, recursion=0,
                  refine=0, polish=nothing, backend=nothing, batch=2^26) where {K,dimp,T}
    K isa Int && 1 ≤ K ≤ dimp^2 || throw(ArgumentError("flats of dimension k = $K do not exist in $dimp×$dimp matrices, 1 ≤ k ≤ $(dimp^2)"))
    opt = polish === true ? LaminateBFGS() : _polish_optimizer(polish)
    return FlatK{K,dimp,T,typeof(planes),typeof(opt),typeof(backend)}(planes, T(L), T(h), maxlevel, GLcheck, collect(start.data), collect(stop.data),
                                                                      maxsweeps, T(tol), recursion, refine, opt, backend, batch)
end

@doc raw"""
    SharedLinePlanes(start::Tensor{2,dim}, stop::Tensor{2,dim}; kwargs...)

Flat-2, i.e. [`FlatK`](@ref)`{2}`: relaxation on the planes ``\boldsymbol{F} + s\boldsymbol{A} + t\boldsymbol{B}``, combined along shared directions.
"""
const SharedLinePlanes = FlatK{2}

@doc raw"""
    FlatKBuffer

Work arrays of [`FlatK`](@ref): one flat (unrelaxed and relaxed values), for every candidate flat the relaxed values on its `k` grid lines
through ``\boldsymbol{F}`` (`lines[i, a, p]`: point `i` of the line along direction `a` of flat `p`), the shared lines
with the flat that attains the minimum at every grid point, and `active`, the indices of the candidate flats used by the last
laminate. Construct with `build_buffer`; one buffer per thread.
"""
mutable struct FlatKBuffer{K,dim,T,N} <: AbstractConvexificationBuffer
    s::Vector{T}
    planes::Vector{NTuple{K,Tensor{2,dim,T,N}}}
    planeids::Vector{Int}
    U::Vector{T}
    W0::Vector{T}
    lines::Array{T,3}
    capped::Array{T,3}          # as `lines`, after at most maxlevel - 1 hulls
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

"""
    SharedLinePlanesBuffer

Buffer of [`SharedLinePlanes`](@ref), i.e. [`FlatKBuffer`](@ref)`{2}`.
"""
const SharedLinePlanesBuffer = FlatKBuffer{2}

function build_buffer(fk::FlatK{K,dimp,T}) where {K,dimp,T}
    n = round(Int, fk.L / fk.h)
    s = collect(range(-fk.L, fk.L; length=2n + 1))
    if fk.refine > 0
        # symmetric about the centre, which the shared lines rely on (reversed index = opposite sign)
        fine = [fk.h / 2^k for k in fk.refine:-1:1]
        s = [s[1:n]; -reverse(fine); zero(T); fine; s[n+2:end]]
    end
    N = dimp^2; m = length(s)
    return FlatKBuffer{K,dimp,T,N}(s, NTuple{K,Tensor{2,dimp,T,N}}[], Int[], zeros(T, m^K), zeros(T, m^K), zeros(T, m, K, 0), zeros(T, m, K, 0),
                                   similar(s), Int[], Tensor{2,dimp,T,N}[], Vector{T}[], Vector{T}[], Vector{Int}[], Vector{Int}[], Vector{Int}[], Ref(0), Int[])
end

############################################################
# Scalar building blocks, shared by the host loops and the device kernels
############################################################

const _SLP_PENALTY = 1e10

# entrywise box and det F > 0
struct _AdmissibleBox{N,T}
    start::NTuple{N,T}
    stop::NTuple{N,T}
    GLcheck::Bool
end
@inline function (b::_AdmissibleBox{N,T})(𝐱) where {N,T}
    inside = all(ntuple(i -> @inbounds(b.start[i] - T(1e-12) ≤ 𝐱[i] ≤ b.stop[i] + T(1e-12)), Val(N)))
    return inside && (!b.GLcheck || det(𝐱) > T(1e-6))
end
_admissible(fk::FlatK{K,dimp,T}) where {K,dimp,T} = _admissible(fk, Val(dimp^2))
_admissible(fk::FlatK{K,dimp,T}, ::Val{N}) where {K,dimp,T,N} = _AdmissibleBox{N,T}(ntuple(i -> fk.startF[i], Val(N)), ntuple(i -> fk.endF[i], Val(N)), fk.GLcheck)

# point of the flat F + Σ sⱼ Aⱼ with the linear index `lin`
@inline function _flat_point(F, s, flat::NTuple{K}, lin, n) where K
    r = lin - 1
    @inbounds for j in 1:K
        r, d = divrem(r, n)
        F += s[d+1] * flat[j]
    end
    return F
end

# indices of the vertices of the lower convex hull of y over the ascending abscissae x (monotone chain), written to idx; returns
# their number. Inadmissible points (penalty value) take no part in the hull.
@inline function _hull_vertices!(idx, y, x, n)
    pen = eltype(y)(_SLP_PENALTY); m = 0
    @inbounds for i in 1:n
        y[i] ≥ pen && continue
        while m ≥ 2
            i1, i2 = idx[m-1], idx[m]
            (y[i2] - y[i1]) * (x[i] - x[i1]) ≥ (y[i] - y[i1]) * (x[i2] - x[i1]) ? (m -= 1) : break
        end
        m += 1
        idx[m] = i
    end
    return m
end

# replace the values U[offset + stride i], i = 1…n, of one grid line by their lower convex hull; returns the largest decrease.
# y and idx are work arrays of length n.
@inline function _hull_line!(U, x, offset, stride, n, y, idx)
    pen = eltype(y)(_SLP_PENALTY); δ = zero(eltype(y))
    @inbounds begin
        for i in 1:n
            y[i] = U[offset+stride*i]
        end
        m = _hull_vertices!(idx, y, x, n)
        for k in 1:m-1
            a, b = idx[k], idx[k+1]
            for j in a+1:b-1
                y[j] < pen || continue
                v = y[a] + (y[b] - y[a]) * (x[j] - x[a]) / (x[b] - x[a])
                δ = max(δ, y[j] - v)
                U[offset+stride*j] = v
            end
        end
    end
    return δ
end

# offset of the l-th grid line along direction `axis`
@inline function _line_offset(l, stride, n)
    hi, lo = divrem(l - 1, stride)
    return hi * stride * n + lo + 1 - stride
end

# in-place lower convex hull of y over the abscissae x; idx returns the hull vertices.
# Inadmissible points (penalty value) take no part in the hull and keep their value.
function _lowerhull!(y, x, idx)
    resize!(idx, length(x))
    resize!(idx, _hull_vertices!(idx, y, x, length(x)))
    @inbounds for k in 1:length(idx)-1
        a, b = idx[k], idx[k+1]
        for j in a+1:b-1
            y[j] < _SLP_PENALTY && (y[j] = y[a] + (y[b] - y[a]) * (x[j] - x[a]) / (x[b] - x[a]))
        end
    end
    return y
end

############################################################
# Relaxation of the flats on the host
############################################################

function _sample_flat!(U, F, s, flat, admissible, W::FUN, xargs::Vararg{Any,XN}) where {FUN,XN}
    n = length(s)
    @inbounds for i in eachindex(U)
        G = _flat_point(F, s, flat, i, n)
        U[i] = admissible(G) ? W(G, xargs...) : oftype(U[i], _SLP_PENALTY)
    end
    return U
end

# lower convex hulls along all grid lines of direction `axis`; returns the largest decrease
function _hull_axis!(U, buffer, axis)
    n = length(buffer.s); stride = n^(axis - 1); δ = zero(eltype(U))
    resize!(buffer.idx, n)
    for l in 1:length(U)÷n
        δ = max(δ, _hull_line!(U, buffer.s, _line_offset(l, stride, n), stride, n, buffer.row, buffer.idx))
    end
    return δ
end

_centre(n, K) = (n^K + 1) ÷ 2

# the grid lines through F of the flat U
function _centre_lines!(lines, U, n, K, p)
    c = (n + 1) ÷ 2
    @inbounds for a in 1:K, i in 1:n
        lines[i, a, p] = U[_centre(n, K)+(i-c)*n^(a-1)]
    end
end

# sample and relax flat p (buffer.W0, buffer.U); `capped(U)` is called with the values after at most `ncap` hulls
function _relax_flat!(capped::CAP, fk::FlatK{K}, buffer, admissible, W::FUN, F, p, xargs::Vararg{Any,XN}) where {CAP,K,FUN,XN}
    U = buffer.U; ncap = fk.maxlevel - 1
    _sample_flat!(buffer.W0, F, buffer.s, buffer.planes[p], admissible, W, xargs...)
    copyto!(U, buffer.W0)
    pass = 0
    for _ in 1:fk.maxsweeps
        δ = zero(eltype(U))
        for axis in 1:K
            δ = max(δ, _hull_axis!(U, buffer, axis))
            (pass += 1) == ncap && capped(U)
        end
        δ < 1e-13 && break
    end
    pass < ncap && capped(U)
    return U
end

############################################################
# Relaxation of the flats on a device
############################################################

@kernel function _sample_kernel!(U, @Const(Fs), @Const(flats), @Const(s), admissible, W, xargs, ::Val{n}) where n
    i, f = @index(Global, NTuple)
    @inbounds begin
        G = _flat_point(Fs[f], s, flats[f], i, n)
        U[i, f] = admissible(G) ? W(G, xargs...) : eltype(U)(_SLP_PENALTY)
    end
end

@kernel function _hull_kernel!(U, changed, @Const(s), stride, npoints, ::Val{n}) where n
    l, f = @index(Global, NTuple)
    y = MVector{n,eltype(U)}(undef); idx = MVector{n,Int32}(undef)
    δ = _hull_line!(U, s, (f - 1) * npoints + _line_offset(l, stride, n), stride, n, y, idx)
    # several lines of a flat may write the same value
    δ ≥ eltype(U)(1e-13) && (@inbounds changed[f] = Int32(1))
end

@kernel function _centre_kernel!(lines, @Const(U), centre, ::Val{n}) where n
    i, a, f = @index(Global, NTuple)
    @inbounds lines[i, a, f] = U[centre+(i-(n+1)÷2)*n^(a-1), f]
end

function _todevice(backend, x::Array)
    y = KernelAbstractions.allocate(backend, eltype(x), size(x))
    KernelAbstractions.copyto!(backend, y, x)
    return y
end

"""
    relax_flats!(lines, capped, fk::FlatK, s, W, Fs, flats, xargs...)

Relax the flats `flats[p]` centred at `Fs[p]` on the device `fk.backend`, in batches of at most `fk.batch` grid points, and return the
values on the grid lines through `Fs[p]` in `lines[i, a, p]` (`capped`: after at most `maxlevel - 1` hulls). The flats of one call may belong
to different deformation gradients, e.g. to all Gauss points of a mesh.
"""
function relax_flats!(lines::Array{T,3}, capped::Array{T,3}, fk::FlatK{K,dimp}, s::Vector{T}, W::FUN, Fs::Vector{<:Tensor{2,dimp,T}},
                      flats::Vector{<:NTuple{K,Tensor{2,dimp,T}}}, xargs::Vararg{Any,XN}) where {T,K,dimp,FUN,XN}
    length(Fs) == length(flats) || throw(DimensionMismatch("$(length(Fs)) deformation gradients for $(length(flats)) flats"))
    n = length(s); np = n^K; nbatch = clamp(fk.batch ÷ np, 1, max(length(flats), 1))
    be = fk.backend; vn = Val(n); admissible = _admissible(fk); ncap = fk.maxlevel - 1
    sample! = _sample_kernel!(be); hull! = _hull_kernel!(be); centre! = _centre_kernel!(be)
    sd = _todevice(be, s)
    U = KernelAbstractions.allocate(be, T, np, nbatch); changed = KernelAbstractions.allocate(be, Int32, nbatch)
    out = KernelAbstractions.allocate(be, T, n, K, nbatch); hchanged = zeros(Int32, nbatch); hout = zeros(T, n, K, nbatch)
    fetch!(dest, r) = begin
        centre!(out, U, _centre(n, K), vn; ndrange=(n, K, length(r)))
        KernelAbstractions.copyto!(be, hout, out); KernelAbstractions.synchronize(be)
        copyto!(view(dest, :, :, r), view(hout, :, :, 1:length(r)))
    end
    for r in Iterators.partition(eachindex(flats), nbatch)
        nf = length(r)
        sample!(U, _todevice(be, Fs[r]), _todevice(be, flats[r]), sd, admissible, W, xargs, vn; ndrange=(np, nf))
        pass = 0
        for _ in 1:fk.maxsweeps
            Base.fill!(changed, Int32(0))
            for axis in 1:K
                hull!(U, changed, sd, n^(axis - 1), np, vn; ndrange=(n^(K - 1), nf))
                (pass += 1) == ncap && fetch!(capped, r)
            end
            KernelAbstractions.copyto!(be, hchanged, changed); KernelAbstractions.synchronize(be)
            all(iszero, view(hchanged, 1:nf)) && break
        end
        fetch!(lines, r)
        pass < ncap && fetch!(capped, r)
    end
    return lines
end

############################################################
# Shared lines
############################################################

function _new_line!(buffer::FlatKBuffer{K,dim,T}, D) where {K,dim,T}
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

# group the directions of all flats and keep the pointwise minimum of `lines` along every shared line
function _shared_lines!(buffer::FlatKBuffer{K}, lines) where K
    m = length(buffer.s)
    buffer.nlines[] = 0
    for p in eachindex(buffer.planes), axis in 1:K
        D = buffer.planes[p][axis]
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
            v = lines[sgn == 1 ? i : m + 1 - i, axis, p]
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

# flat, linear index in it and direction of the point i of shared line k
function _line_to_flat(buffer::FlatKBuffer{K}, k, i) where K
    m = length(buffer.s); axis = buffer.lineaxis[k][i]
    ip = buffer.linesign[k][i] == 1 ? i : m + 1 - i
    return buffer.lineplane[k][i], _centre(m, K) + (ip - (m + 1) ÷ 2) * m^(axis - 1), axis
end

# shared line with the lowest value at F
_best_line(buffer) = (c = (length(buffer.s) + 1) ÷ 2; argmin(k -> buffer.linehull[k][c], 1:buffer.nlines[]))

# hull vertices of shared line k next to F
function _outer_split(buffer, k)
    c = (length(buffer.s) + 1) ÷ 2
    copyto!(buffer.row, buffer.linevals[k])
    _lowerhull!(buffer.row, buffer.s, buffer.idx)
    return buffer.idx[findlast(≤(c), buffer.idx)], buffer.idx[findfirst(≥(c), buffer.idx)]
end

############################################################
# Extraction of the laminate
############################################################

# maximal affine segment of the relaxed flat through the point `lin` along a grid line, or nothing at a vertex; pos is the position
# of the point on this line
function _affine_segment(U, s, lin, stride, pos, tol)
    m = length(s)
    val(k) = U[lin+(k-pos)*stride]
    (pos == 1 || pos == m) && return nothing
    scale = tol * (1 + abs(val(pos)))
    # slopes per unit length, deviations compared as values: the abscissae need not be equidistant
    dl = s[pos] - s[pos-1]; dr = s[pos+1] - s[pos]
    sl = (val(pos) - val(pos - 1)) / dl; sr = (val(pos + 1) - val(pos)) / dr
    abs(sr - sl) * min(dl, dr) > scale && return nothing
    slope = (val(pos + 1) - val(pos - 1)) / (dl + dr)
    a = pos - 1
    while a > 1 && abs(val(a) - val(a - 1) - slope * (s[a] - s[a-1])) ≤ scale
        a -= 1
    end
    b = pos + 1
    while b < m && abs(val(b + 1) - val(b) - slope * (s[b+1] - s[b])) ≤ scale
        b += 1
    end
    return a, b
end

_position(lin, stride, n) = ((lin - 1) ÷ stride) % n + 1

# split `node` along the grid line with the given stride into its points a and b; extract!(child, lin, level) continues at the children
function _split_node!(extract!::EX, bt, buffer, W0, F, p, lin, stride, a, b, node, level) where EX
    s = buffer.s; n = length(s); pos = _position(lin, stride, n)
    ξ = (s[pos] - s[a]) / (s[b] - s[a])
    children = ((minus_idx(node), lin + (a - pos) * stride, one(ξ) - ξ), (plus_idx(node), lin + (b - pos) * stride, ξ))
    for (child, l, w) in children
        _setnode!(bt, child, BinaryLaminationTreeNode(_flat_point(F, s, buffer.planes[p], l, n), W0[l], w, level - 1))
    end
    for (child, l, _) in children
        extract!(child, l, level - 1)
    end
end

# decompose `node` = grid point `lin` of the relaxed flat p (in the buffer) into a laminate along its affine directions
function _extract_flat!(bt, buffer::FlatKBuffer{K}, fk, F, p, lin, node, level, lastaxis) where K
    U = buffer.U; W0 = buffer.W0; n = length(buffer.s)
    push!(buffer.active, buffer.planeids[p])
    (level ≤ 0 || U[lin] ≥ W0[lin] - fk.tol * (1 + abs(W0[lin]))) && return
    for q in 1:K+1
        # the direction of the parent split comes last
        axis = q ≤ K ? q : lastaxis
        (axis == 0 || (q ≤ K && q == lastaxis)) && continue
        stride = n^(axis - 1)
        seg = _affine_segment(U, buffer.s, lin, stride, _position(lin, stride, n), fk.tol)
        seg === nothing && continue
        _split_node!(bt, buffer, W0, F, p, lin, stride, seg[1], seg[2], node, level) do child, l, lev
            _extract_flat!(bt, buffer, fk, F, p, l, child, lev, axis)
        end
        return
    end
end

# root of a laminate at F with the outer split along shared line k; inner!(p, lin, axis, node, level) extracts the inner laminates
function _outer_tree(inner!::IN, fk::FlatK, buffer::FlatKBuffer, F::Tensor{2,dim,T,N}, k) where {IN,dim,T,N}
    level = fk.maxlevel; s = buffer.s; c = (length(s) + 1) ÷ 2
    bt = _make_tree(Tensor{2,dim,T,N}, level)
    _setnode!(bt, 1, BinaryLaminationTreeNode(F, zero(T), one(T), level + 1))
    a, b = _outer_split(buffer, k)
    if a == b
        # no further lamination along the shared line: the value is the value of a flat at F
        p, lin, _ = _line_to_flat(buffer, k, c)
        inner!(bt, p, lin, 0, 1, level + 1)
    else
        ξ = (s[c] - s[a]) / (s[b] - s[a])
        for (child, i, w) in ((minus_idx(1), a, one(ξ) - ξ), (plus_idx(1), b, ξ))
            p, lin, axis = _line_to_flat(buffer, k, i)
            W0 = inner!(bt, p, lin, axis, child, level)
            _setnode!(bt, child, BinaryLaminationTreeNode(F + s[i] * buffer.linedirs[k], W0, w, level))
        end
    end
    return bt
end

# laminate of the relaxed value at F on shared line k (outer split along the line, inner laminates in the flats)
function _line_tree(fk::FlatK, buffer::FlatKBuffer, W::FUN, F, k, xargs::Vararg{Any,XN}) where {FUN,XN}
    admissible = _admissible(fk); current = Ref(0)
    return _outer_tree(fk, buffer, F, k) do bt, p, lin, axis, node, level
        p == current[] || _relax_flat!(_ -> nothing, fk, buffer, admissible, W, F, p, xargs...)
        current[] = p
        _extract_flat!(bt, buffer, fk, F, p, lin, node, level, axis)
        return buffer.W0[lin]
    end
end

############################################################
# Laminates of bounded depth
#
# The converged flat may describe a laminate of infinite order that returns to the same grid points again and again
# (as Tartar's T4). Its tree is cut at `maxlevel`, where the remaining node enters with the unrelaxed W, so that the
# energy of the tree lies above the value of the grid. In that case the values after at most maxlevel - 1 hulls are used;
# every hull adds one level, and with the supports of the individual hulls the extracted laminate attains the value of the grid.
############################################################

function _extract_bounded!(bt, buffer::FlatKBuffer{K}, F, p, hist, m, lin, node, level) where K
    while m > 0 && hist[m+1][lin] ≥ hist[m][lin]     # not lowered by the m-th hull
        m -= 1
    end
    m == 0 && return
    n = length(buffer.s); stride = n^mod(m - 1, K); pos = _position(lin, stride, n)
    for i in 1:n
        buffer.row[i] = hist[m][lin+(i-pos)*stride]
    end
    _lowerhull!(buffer.row, buffer.s, buffer.idx)
    b = buffer.idx[findfirst(≥(pos), buffer.idx)]; a = buffer.idx[findlast(≤(pos), buffer.idx)]
    a == b && return
    _split_node!(bt, buffer, hist[1], F, p, lin, stride, a, b, node, level) do child, l, lev
        _extract_bounded!(bt, buffer, F, p, hist, m - 1, l, child, lev)
    end
end

# values of flat p after 0, 1, …, npass hulls
function _hull_history(fk::FlatK{K}, buffer, W::FUN, F, p, npass, xargs::Vararg{Any,XN}) where {K,FUN,XN}
    hist = [copy(_sample_flat!(buffer.W0, F, buffer.s, buffer.planes[p], _admissible(fk), W, xargs...))]
    for m in 1:npass
        push!(hist, copy(hist[end])); _hull_axis!(hist[end], buffer, mod1(m, K))
    end
    return hist
end

# lowest laminate with at most `maxlevel` levels on the flats relaxed last
function _bounded_tree(fk::FlatK, buffer::FlatKBuffer, W::FUN, F, xargs::Vararg{Any,XN}) where {FUN,XN}
    _shared_lines!(buffer, buffer.capped)
    empty!(buffer.active)
    return _bounded_line_tree(fk, buffer, W, F, _best_line(buffer), xargs...)
end

# laminate of shared line k, with the shared lines of buffer.capped
function _bounded_line_tree(fk::FlatK, buffer::FlatKBuffer, W::FUN, F, k, xargs::Vararg{Any,XN}) where {FUN,XN}
    npass = fk.maxlevel - 1
    return _outer_tree(fk, buffer, F, k) do bt, p, lin, _, node, level
        push!(buffer.active, buffer.planeids[p])
        hist = _hull_history(fk, buffer, W, F, p, npass, xargs...)
        _extract_bounded!(bt, buffer, F, p, hist, npass, lin, node, level)
        return hist[1][lin]
    end
end

# laminate of the single flat p with the energy buffer.capped at F
function _bounded_flat_tree(fk::FlatK{K}, buffer::FlatKBuffer, W::FUN, F::Tensor{2,dim,T,N}, p, xargs::Vararg{Any,XN}) where {K,FUN,XN,dim,T,N}
    npass = fk.maxlevel - 1
    bt = _make_tree(Tensor{2,dim,T,N}, fk.maxlevel)
    _setnode!(bt, 1, BinaryLaminationTreeNode(F, zero(T), one(T), fk.maxlevel + 1))
    _extract_bounded!(bt, buffer, F, p, _hull_history(fk, buffer, W, F, p, npass, xargs...), npass, _centre(length(buffer.s), K), 1, fk.maxlevel + 1)
    return bt
end

############################################################
# Search at a deformation gradient
############################################################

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

# re-centred search at node i: the flats through the node itself replace its subtree if they give a lower energy,
# otherwise the children are tried. Nodes with a volume fraction below `minweight` in the whole laminate are skipped.
function _recenter!(bt, fk, buffer, W::FUN, i, r, xargs::Vararg{Any,XN}; weight=bt.nodes[i].ξ, minweight=zero(weight)) where {FUN,XN}
    (r ≤ 0 || weight < minweight || _heapdepth(i) ≥ fk.maxlevel) && return
    Ei = _subtree_energy(bt, i, W, xargs...)
    sub = BinaryLaminationTree(fk, buffer, W, bt.nodes[i].F, xargs...; recursion=r - 1)
    if haschildren(sub, 1) && _subtree_energy(sub, 1, W, xargs...) < Ei - fk.tol * (1 + abs(Ei))
        _clear_subtree!(bt, i)
        _copy_subtree!(bt, i, sub, 1)
    elseif haschildren(bt, i)
        for c in (minus_idx(i), plus_idx(i))
            _recenter!(bt, fk, buffer, W, c, r, xargs...; weight=weight * bt.nodes[c].ξ, minweight)
        end
    end
end

# sample and relax all candidate flats at F and combine them along the shared lines; false if there are no flats
function _relax_flats!(fk::FlatK{K}, buffer::FlatKBuffer{K,dim,T}, W::FUN, F, xargs::Vararg{Any,XN}; planes=nothing) where {K,dim,T,FUN,XN}
    empty!(buffer.active)
    candidate_flats!(buffer.planes, fk.planes, F)
    empty!(buffer.planeids); append!(buffer.planeids, eachindex(buffer.planes))
    if planes !== nothing
        keep = [k for k in planes if k in eachindex(buffer.planes)]
        selected = buffer.planes[keep]
        empty!(buffer.planes); append!(buffer.planes, selected)
        empty!(buffer.planeids); append!(buffer.planeids, keep)
    end
    isempty(buffer.planes) && return false
    _relax_candidates!(fk, buffer, W, F, xargs...)
    _shared_lines!(buffer, buffer.lines)
    return true
end

# sample and relax the flats buffer.planes at F: buffer.lines and buffer.capped
function _relax_candidates!(fk::FlatK{K}, buffer::FlatKBuffer{K,dim,T}, W::FUN, F, xargs::Vararg{Any,XN}) where {K,dim,T,FUN,XN}
    np = length(buffer.planes); n = length(buffer.s)
    if size(buffer.lines, 3) < np
        buffer.lines = zeros(T, n, K, np); buffer.capped = zeros(T, n, K, np)
    end
    if fk.backend === nothing
        admissible = _admissible(fk)
        for p in 1:np
            U = _relax_flat!(V -> _centre_lines!(buffer.capped, V, n, K, p), fk, buffer, admissible, W, F, p, xargs...)
            _centre_lines!(buffer.lines, U, n, K, p)
        end
    else
        relax_flats!(buffer.lines, buffer.capped, fk, buffer.s, W, fill(F, np), buffer.planes, xargs...)
    end
    return buffer
end

function BinaryLaminationTree(fk::FlatK, buffer::FlatKBuffer, W::FUN, F::Tensor{2,dim,T,N}, xargs::Vararg{Any,XN};
                              planes::Union{Nothing,AbstractVector{Int}}=nothing, recursion::Int=fk.recursion) where {dim,T,N,FUN,XN}
    level = fk.maxlevel
    bt = _make_tree(Tensor{2,dim,T,N}, level)
    _setnode!(bt, 1, BinaryLaminationTreeNode(F, zero(T), one(T), level + 1))
    _relax_flats!(fk, buffer, W, F, xargs...; planes) || return bt
    WF = W(F, xargs...)
    kbest = _best_line(buffer)
    value = buffer.linehull[kbest][(length(buffer.s)+1)÷2]
    value ≥ WF - fk.tol * (1 + abs(WF)) && return bt
    bt = _line_tree(fk, buffer, W, F, kbest, xargs...)
    E = _subtree_energy(bt, 1, W, xargs...)
    if E > value + sqrt(fk.tol) * (1 + abs(value))      # the tree was cut at `maxlevel`
        active = copy(buffer.active)
        bounded = _bounded_tree(fk, buffer, W, F, xargs...)
        if _subtree_energy(bounded, 1, W, xargs...) < E
            bt = bounded
        else
            empty!(buffer.active); append!(buffer.active, active)
        end
    end
    unique!(buffer.active)
    if recursion > 0
        # the searches at the nodes overwrite the buffer; `active` keeps the flats through F
        active = copy(buffer.active)
        _recenter!(bt, fk, buffer, W, minus_idx(1), recursion, xargs...)
        _recenter!(bt, fk, buffer, W, plus_idx(1), recursion, xargs...)
        empty!(buffer.active); append!(buffer.active, active)
    end
    return bt
end

# continuous polish of the grid laminate `bt` at full depth (fixed topology); `bt` itself if this does not lower the energy
function _polished(bt, fk::FlatK, W::FUN, F::Tensor{2,dim,T}, xargs::Vararg{Any,XN}) where {FUN,XN,dim,T}
    return fk.polish === nothing ? bt : _polished(bt, fk.polish, _admissible(fk), W, F, xargs...)
end
function _polished(bt, polish::AbstractPolishOptimizer, admissible::_AdmissibleBox, W::FUN, F::Tensor{2,dim,T}, xargs::Vararg{Any,XN}) where {FUN,XN,dim,T}
    haschildren(bt, 1) || return bt
    p, offsets = polish_parameters(bt)
    polish_minimize!(polish, p, offsets, F, admissible, W, xargs...)
    bp = deepcopy(bt)
    polish_apply!(bp, p, offsets, 1, F, one(T), W, xargs...)
    return _subtree_energy(bp, 1, W, xargs...) < _subtree_energy(bt, 1, W, xargs...) ? bp : bt
end

@doc raw"""
    convexify(fk::FlatK, buffer::FlatKBuffer, W::FUN, F, xargs...; planes=nothing) -> bt::BinaryLaminationTree

Flat-k convexification of `W` at `F` (see [`FlatK`](@ref)). The returned laminate can be evaluated
with `eval(bt, W, xargs...)`, which yields the relaxed energy and its stress and tangent averaged over the leaves, as for [`HROC`](@ref).
With `planes`, only the given indices of the candidate list are relaxed (e.g. `buffer.active` of a previous call at a nearby
point), which reduces the cost to a few flats per call. With the `polish` option of `fk` the laminate is polished continuously.
"""
function convexify(fk::FlatK, buffer::FlatKBuffer, W::FUN, F::Tensor{2}, xargs::Vararg{Any,XN}; planes=nothing) where {FUN,XN}
    return _polished(BinaryLaminationTree(fk, buffer, W, F, xargs...; planes), fk, W, F, xargs...)
end

@doc raw"""
    laminates(fk::FlatK, buffer::FlatKBuffer, W::FUN, F, xargs...; n=4, planes=nothing) -> Vector{BinaryLaminationTree}

The laminates of the (at most) `n` shared lines with the lowest relaxed value at `F` below ``W(\boldsymbol{F})``, lowest first; the first
one is the laminate of [`convexify`](@ref) (without `recursion`). Different lines give different outer directions and, in general,
different laminate families, e.g. as starting points of several continued laminates.
"""
function laminates(fk::FlatK, buffer::FlatKBuffer, W::FUN, F::Tensor{2,dim,T,N}, xargs::Vararg{Any,XN};
                   n=4, planes=nothing) where {dim,T,N,FUN,XN}
    out = BinaryLaminationTree{dim,T,N}[]
    _relax_flats!(fk, buffer, W, F, xargs...; planes) || return out
    c = (length(buffer.s) + 1) ÷ 2
    WF = W(F, xargs...)
    for k in sortperm(1:buffer.nlines[]; by = k -> buffer.linehull[k][c])
        (length(out) ≥ n || buffer.linehull[k][c] ≥ WF - fk.tol * (1 + abs(WF))) && break
        push!(out, _line_tree(fk, buffer, W, F, k, xargs...))
    end
    unique!(buffer.active)
    return out
end

BinaryLaminationTree(fk::FlatK{K,dimp}) where {K,dimp} = BinaryLaminationTree(one(Tensor{2,dimp}), 0.0, 0.0, fk.maxlevel)

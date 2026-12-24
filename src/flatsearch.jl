############################################################
# Search over flats of increasing dimension
#
# All subsets of k directions of a catalogue are far too many for k > 2 (1.3·10⁸ for the 240 directions of Cu-Al-Ni and
# k = 4). The search therefore starts with the candidate planes and extends the best flats of every stage by each direction
# of the catalogue. The value of the grid ranks laminates only up to the grid error, so the best distinct laminates of
# a stage are polished continuously, and the polished energies select the flats that are extended.
#
# All flats pass through F, and the directions of a catalogue are rotated by the rotation of F. The branches of a laminate have
# rotations of their own, so their optimal directions are in general not in any flat through F, whatever its dimension. The best
# laminates of every stage are therefore refined: the planes are searched again at the inner nodes, with the catalogue rotated by the
# node, and the new laminate is polished, until the energy does not decrease any more.
############################################################

@doc raw"""
    FlatSearch(start::Tensor{2,dim}, stop::Tensor{2,dim}; planes, kmax=4, h=0.05, refine=0, beam=4, npolish=8, nrefine=2, rounds=3, minweight=0.05, nrotations=4, hnode=2h, refinenode=2, polish=LaminateBFGS(), kwargs...)

Rank-one convexification on flats of increasing dimension ``k = 2, \dots, k_{\max}``. The first stage relaxes the candidate `planes`
like [`SharedLinePlanes`](@ref). Every further stage extends the `beam` best flats of the previous one by each rank-one direction of `planes`
(for a [`CataloguePlanes`](@ref) every direction that occurs in one of its planes). The directions are taken at ``\boldsymbol{F}`` and at the
`nrotations` nodes of largest volume fraction (at least `minweight`) of the polished laminate of the flat, so that a catalogue is also rotated by the
rotations of the branches, and the flat spanned by the polished directions of this laminate is extended as well. `nrotations=0` uses the directions at ``\boldsymbol{F}`` only. The search then relaxes the resulting ``k``-flats. On every stage the
`npolish` lowest laminates with different energies are polished continuously; their energies rank the flats. The `nrefine` best laminates of a stage
are then refined at most `rounds` times by a search over the planes centred at their nodes with a volume fraction of at least `minweight`
(on a grid with the spacing `hnode` and the refinement `refinenode`), followed by a polish. The result is the lowest laminate of all
stages, so it never lies above that of the first stage, and it is an upper bound of the rank-one convex envelope as for [`FlatK`](@ref).

`h`, `refine`, `beam` and `npolish` may be tuples with one entry per stage ``k = 2, \dots, k_{\max}``; `beam` and `npolish` then belong to the
stage whose flats are extended or polished. Stage ``k > 2`` costs up to `beam` × (number of directions) × ``(2L/h+1)^k`` evaluations of ``W``.
The remaining keyword arguments (`L`, `GLcheck`, `backend`, `batch`, …) are those of [`FlatK`](@ref).
"""
struct FlatSearch{S<:Tuple,N<:FlatK{2},O<:AbstractPolishOptimizer,M,T} <: AbstractConvexification
    stages::S
    nodes::N
    polish::O
    beam::NTuple{M,Int}
    npolish::NTuple{M,Int}
    nrefine::Int
    rounds::Int
    minweight::T
    nrotations::Int
end

function FlatSearch(start::Tensor{2,dimp,T}, stop::Tensor{2,dimp,T}; planes, kmax::Int=4, h=0.05, refine=0, beam=4, npolish=8, nrefine::Int=2, rounds::Int=3, minweight=0.05, nrotations::Int=4, hnode=2first(h), refinenode=2,
                    polish=LaminateBFGS(), maxlevel::Int=10, maxsweeps::Int=200, kwargs...) where {dimp,T}
    kmax ≥ 2 || throw(ArgumentError("the search starts with planes, kmax ≥ 2"))
    M = kmax - 1
    per_stage(x) = x isa Tuple ? (length(x) == M ? x : throw(ArgumentError("$M stages, but $(length(x)) entries in $x"))) : ntuple(_ -> x, M)
    hs, rs = per_stage(h), per_stage(refine)
    # the search uses the values after maxlevel - 1 hulls; only the planes are relaxed to the fixed point
    sweeps(k) = k == 2 ? maxsweeps : min(maxsweeps, cld(maxlevel - 1, k))
    stages = ntuple(q -> FlatK{q + 1}(start, stop; planes, h=hs[q], refine=rs[q], maxlevel, maxsweeps=sweeps(q + 1), kwargs...), M)
    nodes = FlatK{2}(start, stop; planes, h=hnode, refine=refinenode, maxlevel, maxsweeps, kwargs...)
    return FlatSearch(stages, nodes, polish, per_stage(beam), per_stage(npolish), nrefine, rounds, T(minweight), nrotations)
end

"""
    FlatSearchBuffer

Buffer of [`FlatSearch`](@ref): one [`FlatKBuffer`](@ref) per stage, one for the planes at the inner `nodes`, and `energies`, the lowest laminate energy after every stage of the last search.
"""
struct FlatSearchBuffer{B<:Tuple,N<:FlatKBuffer,T} <: AbstractConvexificationBuffer
    stages::B
    nodes::N
    energies::Vector{T}
end
build_buffer(fs::FlatSearch) = FlatSearchBuffer(map(build_buffer, fs.stages), build_buffer(fs.nodes), eltype(first(fs.stages).startF)[])

_admissible(fs::FlatSearch) = _admissible(first(fs.stages))

# copy of `bt` without the branches of a volume fraction below `tol`: such a node is replaced by its other child
function _pruned_tree(bt::BinaryLaminationTree{dim,T,N}; tol=1e-8) where {dim,T,N}
    out = _make_tree(Tensor{2,dim,T,N}, 0)
    _setnode!(out, 1, bt.nodes[1])
    _prune_subtree!(out, 1, bt, 1, tol)
    return out
end
function _prune_subtree!(out, i, bt, j, tol)
    haschildren(bt, j) || return
    ξ = bt.nodes[plus_idx(j)].ξ
    ξ < tol && return _prune_subtree!(out, i, bt, minus_idx(j), tol)
    ξ > 1 - tol && return _prune_subtree!(out, i, bt, plus_idx(j), tol)
    for (ci, cj) in ((minus_idx(i), minus_idx(j)), (plus_idx(i), plus_idx(j)))
        _setnode!(out, ci, bt.nodes[cj])
        _prune_subtree!(out, ci, bt, cj, tol)
    end
end

# the first `n` indices in ascending order of `values` below `bound` with different values
function _lowest_distinct(values, n, bound, tol)
    out = Int[]
    for i in sortperm(values)
        (length(out) ≥ n || values[i] ≥ bound) && break
        isempty(out) || values[i] - values[out[end]] > tol * (1 + abs(values[i])) || continue
        push!(out, i)
    end
    return out
end

# search over the planes centred at the nodes of `bt`, followed by a polish
function _refine_nodes(bt, fs::FlatSearch, nodes::FlatKBuffer, W::FUN, F, xargs::Vararg{Any,XN}) where {FUN,XN}
    # the nodes are stored in heap order: laminates of large depth are not refined any further
    (haschildren(bt, 1) && length(bt.nodes) < 2^14) || return bt
    fk = fs.nodes; new = deepcopy(bt)
    _recenter!(new, fk, nodes, W, minus_idx(1), 1, xargs...; minweight=fs.minweight)
    _recenter!(new, fk, nodes, W, plus_idx(1), 1, xargs...; minweight=fs.minweight)
    return _polished(_pruned_tree(new), fs.polish, _admissible(fk), W, F, xargs...)
end

# refine the laminate `bt` of energy E until the energy does not decrease any more. The polish may end in a local minimum that the search
# at the nodes does not leave, so the laminate `grid` of the grid, from which `bt` was polished, is a second starting point.
function _refined(E, bt, grid, fs::FlatSearch, nodes::FlatKBuffer, W::FUN, F, xargs::Vararg{Any,XN}) where {FUN,XN}
    fk = first(fs.stages); energy(b) = _subtree_energy(b, 1, W, xargs...)
    fs.rounds > 0 || return E, bt
    new = argmin(energy, (_refine_nodes(bt, fs, nodes, W, F, xargs...), _refine_nodes(grid, fs, nodes, W, F, xargs...)))
    for round in 1:fs.rounds
        Enew = energy(new)
        Enew < E - fk.tol * (1 + abs(E)) || break
        E, bt = Enew, new
        round < fs.rounds && (new = _refine_nodes(bt, fs, nodes, W, F, xargs...))
    end
    return E, bt
end

# tree of the root of `bt` alone
_root_tree(bt::BinaryLaminationTree{dim,T,N}) where {dim,T,N} = (out = _make_tree(Tensor{2,dim,T,N}, 0); _setnode!(out, 1, bt.nodes[1]); out)

# laminates of the relaxed flats in the buffer; returns the lowest one and the flats to extend, best first
function _search_stage!(best, grid, fs::FlatSearch, stage, buffer::FlatSearchBuffer, fk::FlatK, b::FlatKBuffer, W::FUN, F, xargs::Vararg{Any,XN}) where {FUN,XN}
    admissible = _admissible(fk); WF = W(F, xargs...); bound = WF - fk.tol * (1 + abs(WF)); c = (length(b.s) + 1) ÷ 2
    npolish = fs.npolish[stage]; pool = [(_subtree_energy(best, 1, W, xargs...), best, grid, 0)]
    add!(bt, p) = (bp = _polished(_pruned_tree(bt), fs.polish, admissible, W, F, xargs...); push!(pool, (_subtree_energy(bp, 1, W, xargs...), bp, bt, p)))
    values = [b.capped[c, 1, p] for p in eachindex(b.planes)]
    for p in _lowest_distinct(values, npolish, bound, fk.tol)
        add!(_bounded_flat_tree(fk, b, W, F, p, xargs...), p)
    end
    # combinations of different flats along a shared line
    _shared_lines!(b, b.capped)
    combined = map(1:b.nlines[]) do k
        v, w = b.linehull[k][c], b.linevals[k][c]
        v < w - fk.tol * (1 + abs(w)) ? v : typemax(WF)
    end
    for k in _lowest_distinct(combined, npolish, bound, fk.tol)
        add!(_bounded_line_tree(fk, b, W, F, k, xargs...), 0)
    end
    sort!(pool; by=first)
    seeds = [(p, bp) for (_, bp, _, p) in pool if p > 0]
    # flats that do not lower W themselves may do so with a further direction
    for p in sortperm(values)
        length(seeds) ≥ fs.beam[stage] && break
        any(s -> s[1] == p, seeds) || push!(seeds, (p, _root_tree(best)))
    end
    E, best = pool[1]; last = -Inf; nref = 0
    for (Ei, bi, gi, _) in pool
        nref ≥ fs.nrefine && break
        Ei - last > fk.tol * (1 + abs(Ei)) || continue
        last = Ei; nref += 1
        Er, br = _refined(Ei, bi, gi, fs, buffer.nodes, W, F, xargs...)
        Er < E && ((E, best) = (Er, br))
    end
    push!(buffer.energies, E)
    return best, seeds[1:min(fs.beam[stage], end)]
end

# rank-one directions of the plane set at F and at the heaviest nodes of the laminate `bt`; directions closer than about 0.4° are merged
function _node_directions(set, F::D, bt, nrotations, minweight) where {D<:Tensor{2}}
    out = first.(candidate_flats!(NTuple{1,D}[], set, F))
    nodes = Tuple{eltype(D),D}[]
    collect!(i, w) = haschildren(bt, i) && for c in (minus_idx(i), plus_idx(i))
        wc = w * bt.nodes[c].ξ
        wc ≥ minweight || continue
        push!(nodes, (wc, bt.nodes[c].F)); collect!(c, wc)
    end
    collect!(1, one(eltype(D)))
    sort!(nodes; by=first, rev=true)
    for (_, G) in nodes[1:min(nrotations, end)]
        new = first.(candidate_flats!(NTuple{1,D}[], set, G))
        append!(out, filter(A -> all(B -> abs(A ⊡ B) < 1 - 2e-5, out), new))
    end
    return out
end

# the flat spanned by the k heaviest directions of the laminate `bt`, which the polish has rotated away from those of `flat`;
# directions of `flat` fill up if the laminate has less than k different ones
function _current_flat(flat::NTuple{K,D}, bt) where {K,D}
    splits = Tuple{eltype(D),D}[]
    collect!(i, w) = if haschildren(bt, i)
        m, p = bt.nodes[minus_idx(i)], bt.nodes[plus_idx(i)]
        A = p.F - m.F
        norm(A) > 1e-10 && push!(splits, (w * m.ξ * p.ξ * norm(A), A / norm(A)))
        collect!(minus_idx(i), w * m.ξ); collect!(plus_idx(i), w * p.ξ)
    end
    collect!(1, one(eltype(D)))
    sort!(splits; by=first, rev=true)
    out = D[]
    add!(A, tol) = length(out) < K && all(B -> abs(A ⊡ B) < 1 - tol, out) && push!(out, A)
    foreach(s -> add!(s[2], 2e-5), splits)
    # a direction of `flat` that the laminate uses in its rotated form is not needed twice
    foreach(A -> add!(A, 1e-2), flat); foreach(A -> add!(A, 1e-10), flat)
    return length(out) == K ? ntuple(i -> out[i], Val(K)) : flat
end

# candidate flats of the next stage: every flat `seeds[q]`, extended by the directions `directions[q]`
function _extend_flats!(flats::Vector{NTuple{K,D}}, seeds, directions) where {K,D}
    empty!(flats)
    seen = Set{Vector{Int}}(); known = D[]
    same(A, B) = abs(A ⊡ B) > 1 - 1e-10
    id(A) = (i = findfirst(B -> same(A, B), known); i === nothing ? (push!(known, A); length(known)) : i)
    for (flat, dirs) in zip(seeds, directions)
        ids = [id(A) for A in flat]
        for B in dirs
            q = id(B)
            q in ids && continue
            key = sort!([ids; q])
            key in seen && continue
            push!(seen, key); push!(flats, (flat..., B))
        end
    end
    return flats
end

_search!(best, fs, stage, kmax, ::Tuple{}, ::Tuple{}, previous, seeds, buffer, W::FUN, F, xargs::Vararg{Any,XN}) where {FUN,XN} = best
function _search!(best, fs, stage, kmax, stages::Tuple, buffers::Tuple, previous, seeds, buffer, W::FUN, F, xargs::Vararg{Any,XN}) where {FUN,XN}
    fk, b = first(stages), first(buffers)
    stage + 1 > kmax && return best
    directions = [_node_directions(fk.planes, F, bt, fs.nrotations, fs.minweight) for (_, bt) in seeds]
    flats = [previous[p] for (p, _) in seeds]
    if fs.nrotations > 0
        append!(flats, [_current_flat(previous[p], bt) for (p, bt) in seeds]); append!(directions, directions)
    end
    _extend_flats!(b.planes, flats, directions)
    isempty(b.planes) && return best
    empty!(b.active); empty!(b.planeids); append!(b.planeids, eachindex(b.planes))
    _relax_candidates!(fk, b, W, F, xargs...)
    best, next = _search_stage!(best, best, fs, stage, buffer, fk, b, W, F, xargs...)
    return _search!(best, fs, stage + 1, kmax, Base.tail(stages), Base.tail(buffers), b.planes, next, buffer, W, F, xargs...)
end

@doc raw"""
    convexify(fs::FlatSearch, buffer::FlatSearchBuffer, W::FUN, F, xargs...; kmax) -> bt::BinaryLaminationTree

Lowest laminate of the search over flats of increasing dimension (see [`FlatSearch`](@ref)). With `kmax` the search stops at flats of this dimension,
e.g. `kmax=2` where the planes suffice. `buffer.energies` holds the lowest energy after every stage.
"""
function convexify(fs::FlatSearch, buffer::FlatSearchBuffer, W::FUN, F::Tensor{2,dim,T,N}, xargs::Vararg{Any,XN}; kmax::Int=typemax(Int)) where {FUN,dim,T,N,XN}
    empty!(buffer.energies)
    fk, b = first(fs.stages), first(buffer.stages)
    # the laminate of the planes itself, then the best planes one by one
    bt = BinaryLaminationTree(fk, b, W, F, xargs...)
    best = _polished(bt, fs.polish, _admissible(fk), W, F, xargs...)
    isempty(b.planes) && return best
    best, seeds = _search_stage!(best, bt, fs, 1, buffer, fk, b, W, F, xargs...)
    return _search!(best, fs, 2, kmax, Base.tail(fs.stages), Base.tail(buffer.stages), b.planes, seeds, buffer, W, F, xargs...)
end

############################################################
# Candidate flats of the flat-k rank-one convexification (flats.jl)
############################################################

abstract type AbstractPlaneSet end

@doc raw"""
    SVDCartesianPlanes(; cartesian=true)

Candidate flats of [`FlatK`](@ref) built from the direction pool ``\{\boldsymbol{u}_i \otimes \boldsymbol{v}_i\} \cup \{\boldsymbol{e}_i \otimes \boldsymbol{e}_j\}``:
the SVD directions of the evaluation point ``\boldsymbol{F} = \boldsymbol{U} \operatorname{diag}(\boldsymbol{\sigma}) \boldsymbol{V}^T`` and, if `cartesian`, the Cartesian stencil.
Every subset of `k` different directions spans one flat, i.e. 15 planes in 2D and 66 in 3D for ``k = 2``.
"""
Base.@kwdef struct SVDCartesianPlanes <: AbstractPlaneSet
    cartesian::Bool = true
end

@doc raw"""
    DirectionPoolPlanes(dirs)

Candidate flats of [`FlatK`](@ref) spanned by every subset of `k` different rank-one directions of a fixed pool,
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

@doc raw"""
    FixedFlats(flats)

Fixed candidate flats of [`FlatK`](@ref)`{k}`, a vector of tuples of `k` rank-one directions. The directions are normalized.
"""
struct FixedFlats{K,dim,T,N} <: AbstractPlaneSet
    flats::Vector{NTuple{K,Tensor{2,dim,T,N}}}
    FixedFlats(flats::Vector{NTuple{K,Tensor{2,dim,T,N}}}) where {K,dim,T,N} = new{K,dim,T,N}([map(A -> A / norm(A), f) for f in flats])
end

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

# all subsets of k directions of the pool, in lexicographic order
function _subsets!(out::Vector{NTuple{K,D}}, pool) where {K,D}
    _subsets!(out, pool, 1, (), Val(K))
    return out
end
function _subsets!(out, pool, first, chosen::NTuple{M,Any}, ::Val{K}) where {M,K}
    if M == K
        push!(out, chosen)
    else
        for i in first:length(pool)
            _subsets!(out, pool, i + 1, (chosen..., pool[i]), Val(K))
        end
    end
    return nothing
end

"""
    candidate_flats!(out::Vector{<:NTuple{k}}, set::AbstractPlaneSet, F) -> out

Fill `out` with the candidate flats of the plane set at `F`, given by their `k` rank-one directions of norm one.
"""
function candidate_flats!(out::Vector{<:NTuple{K,Tensor{2,dim,T}}}, set::SVDCartesianPlanes, F::Tensor{2,dim,T}) where {K,dim,T}
    empty!(out)
    pool = _svd_directions(F)
    set.cartesian && append!(pool, [Tensor{2,dim,T}(basevec(Vec{dim,T}, i) ⊗ basevec(Vec{dim,T}, j)) for i in 1:dim for j in 1:dim])
    return _subsets!(out, pool)
end

function candidate_flats!(out::Vector{<:NTuple{K,Tensor{2,dim,T}}}, set::DirectionPoolPlanes, F::Tensor{2,dim,T}) where {K,dim,T}
    empty!(out)
    return _subsets!(out, set.dirs)
end

function candidate_flats!(out::Vector{<:NTuple{K,Tensor{2,dim,T}}}, set::FixedFlats{K}, F::Tensor{2,dim,T}) where {K,dim,T}
    empty!(out)
    return append!(out, set.flats)
end

function candidate_flats!(out::Vector{<:NTuple{2,Tensor{2,dim,T}}}, set::CataloguePlanes, F::Tensor{2,dim,T}) where {dim,T}
    empty!(out)
    set.reference && append!(out, set.planes)
    if set.rotated
        S = svd(Matrix(F))
        R = Tensor{2,dim,T}(S.U * S.Vt)
        append!(out, [(R ⋅ A, R ⋅ B) for (A, B) in set.planes])
    end
    return out
end

function candidate_flats!(out::Vector{<:NTuple{1,Tensor{2,dim,T}}}, set::CataloguePlanes, F::Tensor{2,dim,T}) where {dim,T}
    planes = candidate_flats!(NTuple{2,eltype(eltype(out))}[], set, F)
    empty!(out)
    return append!(out, tuple.(_unique_lines([D for P in planes for D in P])))
end

candidate_flats!(::Vector{<:NTuple{K}}, set::AbstractPlaneSet, F) where K =
    throw(ArgumentError("$(nameof(typeof(set))) does not provide candidate flats of dimension $K"))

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
``(\boldsymbol{a}\otimes\boldsymbol{n}, \boldsymbol{b}\otimes\boldsymbol{m})`` (twins with habit plane) are stored. For a pair of wells without any habit plane, e.g. the compound twins of a
cubic-to-orthorhombic transformation, the plane of its two twin systems is stored. The catalogue depends on the wells only, not on the evaluation point.
"""
function microstructure_catalogue(Us::AbstractVector{<:Tensor{2,3,T}}; reference=true, rotated=true, tol=1e-6) where T
    planes = NTuple{2,Tensor{2,3,T,9}}[]; without_habit = NTuple{2,Tensor{2,3,T,9}}[]
    I3 = one(Tensor{2,3,T})
    for i in eachindex(Us), j in eachindex(Us)
        i == j && continue
        twins = twin_solutions(Us[i], Us[j]; tol); habit = false
        for (Q, a, n) in twins
            an = a ⊗ n
            λ₂(λ) = eigvals(Symmetric(Matrix(tdot(Us[i] + λ * an))))[2] - 1
            for (lo, hi) in ((0.0, 0.5), (0.5, 1.0))
                sign(λ₂(lo)) == sign(λ₂(hi)) && continue
                for _ in 1:100
                    mid = (lo + hi) / 2
                    sign(λ₂(mid)) == sign(λ₂(lo)) ? (lo = mid) : (hi = mid)
                end
                M = Us[i] + (lo + hi) / 2 * an; habit = true
                for (R, b, m) in twin_solutions(I3, M; tol=1e-8)
                    bm = b ⊗ m; Ran = R ⋅ an
                    push!(planes, (bm / norm(bm), Ran / norm(Ran)), (an / norm(an), bm / norm(bm)))
                end
            end
        end
        if !habit && length(twins) == 2
            A, B = (a ⊗ n for (_, a, n) in twins)
            push!(without_habit, (A / norm(A), B / norm(B)))
        end
    end
    return CataloguePlanes([planes; without_habit], reference, rotated)
end

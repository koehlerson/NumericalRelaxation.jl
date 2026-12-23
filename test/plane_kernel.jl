# Prototype second-order kernel: separately convex envelope of W on rank-one planes
#   G(s,t) = F + s A + t B,   A, B rank-one, |A| = |B| = 1,
# i.e. the Dolzmann/Bartels line-hull iteration restricted to one 2-plane. Every value is
# the energy of an explicit laminate with layers along A and B, hence an upper bound of RW.
import LinearAlgebra

const PLANE_PENALTY = 1e10

# in-place lower convex hull of y over the equidistant abscissae x (monotone chain)
function lowerhull!(y, x, idx)
    empty!(idx)
    @inbounds for i in eachindex(x)
        while length(idx) ≥ 2
            i1, i2 = idx[end-1], idx[end]
            (y[i2]-y[i1])*(x[i]-x[i1]) ≥ (y[i]-y[i1])*(x[i2]-x[i1]) ? pop!(idx) : break
        end
        push!(idx, i)
    end
    @inbounds for k in 1:length(idx)-1
        a, b = idx[k], idx[k+1]
        for j in a+1:b-1
            y[j] = y[a] + (y[b]-y[a])*(x[j]-x[a])/(x[b]-x[a])
        end
    end
    return y
end

"""
    PlaneKernel(; L, h, m, GLcheck)

Candidate planes: all pairs of the SVD directions uᵢ⊗vᵢ of F (together with the Cartesian
stencil eᵢ⊗eⱼ if `cartesian`), plus (m > 0) all pairs of the `m` best integer rank-one
directions, screened by the line hull of W at F (ties broken by the line minimum). Plane coordinates run over [-L, L] with spacing h; with `box`, points of the plane
outside the F-space box are excluded, as HROC does on its lines.
"""
Base.@kwdef struct PlaneKernel
    L::Float64 = 3.0
    h::Float64 = 0.05
    m::Int = 0
    cartesian::Bool = false
    GLcheck::Bool = false
    box::Any = nothing   # (startF, endF): fixed F-space box as in HROC; plane points outside are inadmissible
end

_inbox(box::Nothing, G) = true
_inbox(box, G) = all(i -> box[1][i] - 1e-12 ≤ G[i] ≤ box[2][i] + 1e-12, eachindex(G))
_admissible(pk, G) = _inbox(pk.box, G) && (!pk.GLcheck || LinearAlgebra.det(G) > 1e-6)
_Wsafe(W, pk, G) = _admissible(pk, G) ? W(G) : PLANE_PENALTY

_grid(pk) = (n = round(Int, pk.L/pk.h); (n, collect(range(-pk.L, pk.L; length=2n+1))))

plane_value(W, F, A, B, pk::PlaneKernel; kw...) = (U = relaxed_plane(W, F, A, B, pk; kw...); U[(size(U,1)+1)÷2, (size(U,2)+1)÷2])

# converged plane envelope u∞(s,t) on the grid; column t = 0 / row s = 0 are the relaxed lines through F along A / B
function relaxed_plane(W, F, A, B, pk::PlaneKernel; maxit=200, tol=1e-13)
    _, s = _grid(pk)
    U = [_Wsafe(W, pk, F + si*A + tj*B) for si in s, tj in s]
    row = similar(s); idx = Int[]
    for _ in 1:maxit
        δ = 0.0
        for j in axes(U,2)
            row .= @view U[:,j]; lowerhull!(row, s, idx)
            for i in axes(U,1); δ = max(δ, U[i,j]-row[i]); U[i,j] = row[i]; end
        end
        for i in axes(U,1)
            row .= @view U[i,:]; lowerhull!(row, s, idx)
            for j in axes(U,2); δ = max(δ, U[i,j]-row[j]); U[i,j] = row[j]; end
        end
        δ < tol && break
    end
    return U
end

"""
    shared_line_value(W, F, planes, pk)

Shared-line combination: planes that contain the same direction A intersect in the line F + sA.
Along every such line take the pointwise minimum of the relaxed values of all planes containing it,
so that each point of the line may use its own inner direction, and hull once more along A.
Uses exactly the W-evaluations of the planes; the result is ≤ the plane kernel and still a laminate energy.
"""
function shared_line_value(W, F, planes, pk::PlaneKernel)
    n, s = _grid(pk)
    dirs = Tensor[]; mins = Vector{Float64}[]
    function register!(D, v)
        for (k, E) in enumerate(dirs)
            norm(E - D) < 1e-10 && (mins[k] .= min.(mins[k], v); return)
            norm(E + D) < 1e-10 && (mins[k] .= min.(mins[k], reverse(v)); return)
        end
        push!(dirs, D); push!(mins, copy(v))
    end
    best = W(F)
    for (A, B) in planes
        U = relaxed_plane(W, F, A, B, pk)
        best = min(best, U[n+1, n+1])
        register!(A, U[:, n+1]); register!(B, U[n+1, :])
    end
    idx = Int[]
    for v in mins
        lowerhull!(v, s, idx)
        best = min(best, v[n+1])
    end
    return best
end

shared_line_kernel(W, F, pk::PlaneKernel, lines) = shared_line_value(W, F, candidate_planes(W, F, pk, lines), pk)

function svd_directions(F::Tensor{2,dim}) where dim
    S = LinearAlgebra.svd(Matrix(F))
    return [Tensor{2,dim}(S.U[:,i]*S.Vt[i,:]') for i in 1:dim]
end

# one representative per line (A ~ -A), normalized
function unit_lines(dirs)
    lines = Tensor[]
    for A in dirs
        Â = A / norm(A)
        any(L -> norm(L - Â) < 1e-12 || norm(L + Â) < 1e-12, lines) || push!(lines, Â)
    end
    return [l for l in lines]
end

function screened_directions(W, F, lines, pk::PlaneKernel)
    _, s = _grid(pk)
    y = similar(s); idx = Int[]; c = (length(s)+1) ÷ 2
    keys = map(lines) do A
        y .= [_Wsafe(W, pk, F + si*A) for si in s]
        ymin = minimum(y)
        lowerhull!(y, s, idx)
        (y[c], ymin)
    end
    return lines[sortperm(keys)[1:min(pk.m, length(lines))]]
end

function candidate_planes(W, F::Tensor{2,dim}, pk::PlaneKernel, lines) where dim
    pool = svd_directions(F)
    pk.cartesian && append!(pool, [basevec(Vec{dim}, i) ⊗ basevec(Vec{dim}, j) for i in 1:dim for j in 1:dim])
    planes = [(pool[i], pool[j]) for i in eachindex(pool) for j in i+1:length(pool)]
    if pk.m > 0
        top = screened_directions(W, F, lines, pk)
        append!(planes, [(top[i], top[j]) for i in eachindex(top) for j in i+1:length(top)])
    end
    return planes
end

"""
    plane_kernel(W, F, pk, lines) -> value

min(W(F), min over candidate planes of the plane envelope at F).
"""
function plane_kernel(W, F, pk::PlaneKernel, lines)
    v = W(F)
    for (A, B) in candidate_planes(W, F, pk, lines)
        v = min(v, plane_value(W, F, A, B, pk))
    end
    return v
end

"""
    r1_defect(g, F, lines, εs)

Discrete rank-one convexity defect max_{A,ε} [ g(F) - ½(g(F+εA) + g(F-εA)) ]⁺. It vanishes for
a rank-one convex g; a positive value is a certified violation of rank-one convexity.
"""
function r1_defect(g, F, lines, εs)
    gF = g(F); d = 0.0
    for A in lines, ε in εs
        d = max(d, gF - (g(F + ε*A) + g(F - ε*A))/2)
    end
    return d
end

function random_rank_one_lines(dim, k; seed=1)
    state = UInt64(seed) * 0x9E3779B97F4A7C15
    rnd() = (state ⊻= state << 13; state ⊻= state >> 7; state ⊻= state << 17; (state % 2^53)/2^53*2 - 1)
    map(1:k) do _
        a = Vec{dim}(ntuple(_ -> rnd(), dim)); b = Vec{dim}(ntuple(_ -> rnd(), dim))
        A = a ⊗ b; A / norm(A)
    end
end

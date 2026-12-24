# Relaxed AFO Cu-Al-Ni energy at a material point: shared-line planes with the Ball–James catalogue, followed by a
# continuous polish of the laminate (leaf deformation gradients and volume fractions, the package's HROC polish).
#  - The plane grid moves with F, so without the polish the laminate endpoints are stretched elastically between
#    grid steps and the stress-strain response becomes a sawtooth.
#  - A laminate with a small martensite fraction needs an austenite endpoint closer to F than one grid step, so
#    the grid detects transformation late. If the planes find no laminate, Ball–James habit-plane templates
#    (austenite | twinned martensite, exact magnitudes) with a negative driving force seed the polish instead.
using NumericalRelaxation, Tensors, LinearAlgebra, Printf
include(joinpath(@__DIR__, "..", "cualni_indentation", "material.jl"))
const NR = NumericalRelaxation
# the whole laminate is polished: truncating it (as the HROC polish does with its deep staircases) and re-optimizing
# the truncated tree ends far above the grid laminate once the grid returns trees deeper than the truncation
const POLISH_DEPTH = typemax(Int)

const cualni_catalogue = microstructure_catalogue(collect(CuAlNi_U); reference=false, rotated=true)
cualni_planes(; h=0.015, L=0.3, recursion=0) = SharedLinePlanes(one(Tensor{2,3}) - ones(Tensor{2,3}), one(Tensor{2,3}) + ones(Tensor{2,3});
                                                                planes=cualni_catalogue, L, h, GLcheck=true, recursion)

# habit-plane templates: R M - I = b ⊗ m with the twinned martensite M = U_i + λ a ⊗ n, R(U_i + a ⊗ n) = R Q U_j
function habit_templates(Us)
    I3 = one(Tensor{2,3}); out = NamedTuple{(:H, :T, :λ),Tuple{Tensor{2,3,Float64,9},Tensor{2,3,Float64,9},Float64}}[]
    for i in eachindex(Us), j in eachindex(Us)
        i == j && continue
        for (Q, a, n) in twin_solutions(Us[i], Us[j])
            an = a ⊗ n
            λ₂(λ) = eigvals(Symmetric(Matrix(tdot(Us[i] + λ*an))))[2] - 1
            for (lo, hi) in ((0.0, 0.5), (0.5, 1.0))
                sign(λ₂(lo)) == sign(λ₂(hi)) && continue
                for _ in 1:100
                    mid = (lo + hi)/2
                    sign(λ₂(mid)) == sign(λ₂(lo)) ? (lo = mid) : (hi = mid)
                end
                λ = (lo + hi)/2
                for (R, b, m) in twin_solutions(I3, Us[i] + λ*an; tol=1e-8)
                    push!(out, (; H = b ⊗ m, T = R ⋅ an, λ))
                end
            end
        end
    end
    return out
end
const cualni_templates = habit_templates(collect(CuAlNi_U))

# rank-two template tree at F: austenite F - ξH | twinned martensite F + (1-ξ)H = twins along T with fraction λ
function template_tree(F, H, T, λ, ξ, Wfun, level=10)
    bt = NR._make_tree(typeof(F), level)
    node(G, w, l) = NR.BinaryLaminationTreeNode(G, Wfun(G), w, l)
    NR._setnode!(bt, 1, node(F, 1.0, level + 1))
    F⁺ = F + (1 - ξ)*H
    NR._setnode!(bt, 2, node(F - ξ*H, 1 - ξ, level)); NR._setnode!(bt, 3, node(F⁺, ξ, level))
    NR._setnode!(bt, 6, node(F⁺ - λ*T, 1 - λ, level - 1)); NR._setnode!(bt, 7, node(F⁺ + (1 - λ)*T, λ, level - 1))
    return bt
end

function polish_tree!(bt, F, slp, Wfun; polish=BFGS(), maxdepth=POLISH_DEPTH)
    p, offsets = NR.polish_parameters(bt; maxdepth)
    NR.polish_minimize!(polish, p, offsets, F, NR._admissible(slp), Wfun)
    NR.polish_apply!(bt, p, offsets, 1, F, bt.nodes[1].ξ, Wfun)
    return bt
end
tree_energy(bt, Wfun, i=1) = NR.isleaf(bt, i) ? Wfun(bt.nodes[i].F) :
    (ξ = bt.nodes[2i+1].ξ; ξ*tree_energy(bt, Wfun, 2i+1) + (1 - ξ)*tree_energy(bt, Wfun, 2i))

# seed habit templates whose driving force at ξ → 0, W(F⁺) - W(F) - P(F) : (F⁺ - F), is negative; polish the best `nseed`
# and return those below W(F)
function seeded_trees(F, slp, Wfun; nseed=3, ξ0=0.02)
    P = Tensors.gradient(Wfun, F); WF = Wfun(F)
    S = svd(Matrix(F)); RF = Tensor{2,3}(S.U*S.Vt)
    cands = Tuple{Float64,Int}[]
    for (k, t) in enumerate(cualni_templates)
        H = RF ⋅ t.H; T = RF ⋅ t.T; F⁺ = F + H
        Wm = (1 - t.λ)*Wfun(F⁺ - t.λ*T) + t.λ*Wfun(F⁺ + (1 - t.λ)*T)
        g = Wm - WF - P ⊡ H
        g < 0 && push!(cands, (g, k))
    end
    out = Any[]
    for (g, k) in sort(cands)[1:min(nseed, end)]
        t = cualni_templates[k]
        bt = polish_tree!(template_tree(F, RF ⋅ t.H, RF ⋅ t.T, t.λ, ξ0, Wfun), F, slp, Wfun)
        tree_energy(bt, Wfun) < WF - 1e-12 && push!(out, bt)
    end
    return out
end
# the same candidates before the polish
function seed_templates(F, Wfun; nseed=3, ξ0=0.02)
    P = Tensors.gradient(Wfun, F); WF = Wfun(F); S = svd(Matrix(F)); RF = Tensor{2,3}(S.U*S.Vt); cands = Tuple{Float64,Int}[]
    for (k, t) in enumerate(cualni_templates)
        H = RF ⋅ t.H; T = RF ⋅ t.T; F⁺ = F + H
        g = (1 - t.λ)*Wfun(F⁺ - t.λ*T) + t.λ*Wfun(F⁺ + (1 - t.λ)*T) - WF - P ⊡ H
        g < 0 && push!(cands, (g, k))
    end
    return [(t = cualni_templates[k]; template_tree(F, RF ⋅ t.H, RF ⋅ t.T, t.λ, ξ0, Wfun)) for (_, k) in sort(cands)[1:min(nseed, end)]]
end
function seeded_tree(F, slp, Wfun; kw...)
    trees = seeded_trees(F, slp, Wfun; kw...)
    return isempty(trees) ? nothing : trees[argmin([tree_energy(t, Wfun) for t in trees])]
end

# relaxed energy, stress and laminate tangent at F (crystal frame)
function relaxed(slp, buf, Wfun, F; planes=nothing, polish=BFGS(), seed=true)
    bt = convexify(slp, buf, Wfun, F; planes)
    if NR.haschildren(bt, 1)
        # the polish starts at the grid laminate; keep the grid laminate if BFGS ends higher
        if polish !== nothing
            bp = polish_tree!(deepcopy(bt), F, slp, Wfun; polish)
            tree_energy(bp, Wfun) ≤ tree_energy(bt, Wfun) && (bt = bp)
        end
    elseif seed
        bs = seeded_tree(F, slp, Wfun)
        bs === nothing || (bt = bs)
    end
    𝔸, P, W = NR.eval(bt, Wfun)
    return W, P, 𝔸, bt
end

# the laminate `prev` (found at a nearby F) re-polished at F: directions and offsets are independent of F
function continued(prev, F, slp, Wfun)
    NR.haschildren(prev, 1) || return nothing
    bt = deepcopy(prev)
    p, offsets = NR.polish_parameters(bt; maxdepth=POLISH_DEPTH)
    b0 = deepcopy(bt); NR.polish_apply!(b0, copy(p), offsets, 1, F, 1.0, Wfun)
    NR.polish_minimize!(BFGS(), p, offsets, F, NR._admissible(slp), Wfun)
    NR.polish_apply!(bt, p, offsets, 1, F, 1.0, Wfun)
    # the BFGS may end above its start (nonconvex parameters, line search): then the laminate is kept as it was
    return tree_energy(bt, Wfun) ≤ tree_energy(b0, Wfun) ? bt : b0
end

# Relaxed tangent of a polished laminate by implicit differentiation: with E(p, F) the laminate energy of the polish
# parameters p (directions, offsets) at the macroscopic F and E_p = 0 at the optimum, d²E/dF² = E_FF - E_Fp E_pp⁻¹ E_pF.
# The frozen-laminate tangent E_FF (leaf average) ignores the adaptation of volume fractions and leaves and is far
# too stiff on a transformation plateau.
function relaxed_tangent(bt, F::Tensor{2,3}, slp, Wfun; rtol=1e-8, gtol=1e-5, refine=true)
    NR.haschildren(bt, 1) || return Tensors.hessian(Wfun, F)
    p, offsets = NR.polish_parameters(bt; maxdepth=POLISH_DEPTH); np = length(p)
    adm = NR._admissible(slp)
    E(x) = NR.polish_energy(view(x, 1:np), offsets, 1, Tensor{2,3}(ntuple(k -> x[np + k], 9)), adm, Wfun)
    H = NR.ForwardDiff.hessian(E, [p; collect(F.data)])
    all(isfinite, H) || return NR.eval(bt, Wfun)[1]   # inadmissible neighbourhood: frozen-laminate tangent
    # parameters at a bound of the admissible set (a volume fraction at 0 with E_p pushing outwards) are active
    # constraints: they stay fixed under a perturbation of F and drop out of the Schur complement. Kept in, they
    # turned the Schur complement into nonsense (-600 instead of +80 for the condensed plane-stress stiffness).
    x0 = [p; collect(F.data)]; e(k, h) = (y = copy(x0); y[k] += h; y)
    free = [k for k in 1:np if isfinite(E(e(k, 1e-7))) && isfinite(E(e(k, -1e-7)))]
    HFF = H[np+1:end, np+1:end]
    isempty(free) && return Tensor{4,3}((i, j, k, l) -> HFF[i + 3(j - 1), k + 3(l - 1)])
    Hpp = Symmetric(H[free, free]); HpF = H[free, np+1:end]
    λ, V = eigen(Hpp)
    # the Schur complement is the tangent only at a stationary minimum in the parameters: an unconverged polish
    # (large trees after a repair split) or a saddle is first refined by Newton
    if refine && (λ[1] < -rtol*maximum(abs, λ) || maximum(abs, NR.ForwardDiff.gradient(E, x0)[free]) > gtol)
        return relaxed_tangent(pruned(newton_polish(bt, F, slp, Wfun)), F, slp, Wfun; rtol, gtol, refine=false)
    end
    # degenerate parameter directions (zero curvature) carry no information: pseudo-inverse
    keep = λ .> rtol*maximum(abs, λ; init=1.0)
    A = HFF - (HpF' * V[:, keep]) * Diagonal(1 ./ λ[keep]) * (V[:, keep]' * HpF)
    return Tensor{4,3}((i, j, k, l) -> A[i + 3(j - 1), k + 3(l - 1)])
end

# lowest of W itself, the continued laminate `prev` and, if there is no previous laminate or with `full`, the seeded
# habit-plane laminates; with `full` also the polished shared-line plane laminate. Between full searches the laminate
# of a point keeps its topology, so its stress and tangent stay smooth during the Newton iterations.
#
# Families: `prev` may also be a vector of laminates (different tree shapes / wells, found by earlier searches). All of
# them are continued, a full search adds the polished laminates of the `nfamilies` best shared lines and the seeds, and
# the `nfamilies` lowest distinct ones are returned as the families of the next evaluation. The relaxed energy is then
# the minimum over a few continuous families instead of whatever a single search finds at this F.
function relaxed_point(F, prev, full, slp, buf, Wfun; nfamilies=1, stabilize=false, twinsplit=false, p=nothing, repair=false,
                       wtie=1e-7, repair_cont=false)
    prevs = prev === nothing ? Any[] : prev isa AbstractVector ? prev : Any[prev]
    cands = Any[continued(t, F, slp, Wfun) for t in prevs]
    (isempty(prevs) || full) && append!(cands, seeded_trees(F, slp, Wfun))
    if full
        for bt in NR.laminates(slp, buf, Wfun, F; n=nfamilies)
            bp = polish_tree!(deepcopy(bt), F, slp, Wfun)
            push!(cands, tree_energy(bp, Wfun) ≤ tree_energy(bt, Wfun) ? bp : bt)
        end
    end
    W0 = Wfun(F)
    fams = Any[]; Ws = Float64[]
    for bt in cands
        bt === nothing && continue
        Wt = tree_energy(bt, Wfun)
        Wt < W0 - 1e-14 || continue
        k = findfirst(f -> same_family(f, bt), fams)
        if k === nothing
            push!(fams, bt); push!(Ws, Wt)
        elseif Wt < Ws[k]
            fams[k] = bt; Ws[k] = Wt
        end
    end
    order = sortperm(Ws)[1:min(nfamilies, length(Ws))]
    fams = fams[order]
    best = isempty(fams) ? NR.BinaryLaminationTree(F, W0, 1.0, 1) : fams[1]
    twinsplit && NR.haschildren(best, 1) && (best = fams[1] = twin_split(best, F, slp, Wfun, p))
    stabilize && NR.haschildren(best, 1) && (best = fams[1] = stabilized(best, F, slp, Wfun))
    𝔸 = relaxed_tangent(pruned(best), F, slp, Wfun)
    # with a full search: points failing the Legendre–Hadamard test get the rank-one convexity repair (below)
    if full && repair
        bt, 𝔸 = rank_one_repair(pruned(best), 𝔸, F, slp, buf, Wfun)
        if bt !== best && tree_energy(bt, Wfun) < tree_energy(best, Wfun)
            best = bt; isempty(fams) ? push!(fams, bt) : (fams[1] = bt)
        end
        # the continued families win ties in W against the search, also with a non-elliptic tangent (degenerate
        # laminates of martensite variants): still failing, the search is repeated without history, and of two
        # laminates equal in W within `wtie` the one with the larger acoustic minimum is kept
        λ = min_acoustic(𝔸)
        if REPAIR_OPTS[].tiebreak && !isempty(prevs) && λ < REPAIR_TOL
            _, _, 𝔸n, btn, famsn = relaxed_point(F, nothing, true, slp, buf, Wfun; nfamilies, repair=true)
            Wn = tree_energy(btn, Wfun); Wb = tree_energy(best, Wfun)
            if Wn < Wb - wtie || (Wn ≤ Wb + wtie && min_acoustic(𝔸n) > λ)
                best, 𝔸, fams = btn, 𝔸n, famsn
            end
        end
    elseif repair_cont && min_acoustic(𝔸) < REPAIR_TOL
        # light repair of a continued laminate (once per increment on the converged state): continuation loses the
        # ellipticity a repair at the last search reached (knife edge), a one-node conjugate graft restores most of it
        bt, 𝔸r = conjugate_cascade(pruned(best), 𝔸, F, slp, Wfun; REPAIR_CONT_OPTS[]...)
        if bt !== best && tree_energy(bt, Wfun) < tree_energy(best, Wfun)
            best = bt; 𝔸 = 𝔸r; isempty(fams) ? push!(fams, bt) : (fams[1] = bt)
        end
    end
    _, P, W = NR.eval(best, Wfun)
    return W, P, 𝔸, best, fams
end

# The relaxation with elliptic tangents of the package (`EllipticRelaxation`): laminates continued with free volume fractions and jumps, further
# lamination levels where the Legendre–Hadamard condition fails (in every evaluation), the branch search where that is not enough (full search)
cualni_elliptic(; kw...) = (I3 = one(Tensor{2,3}); O = ones(Tensor{2,3});
    EllipticRelaxation(cualni_planes(; kw...); branches=BranchSearch(I3 - O, I3 + O; wells=[I3, CuAlNi_U...], maxleaves=24, maxlevel=10)))
# `reseed`: compare with the habit-plane seeds also without the search over the planes. On the T-2b dog bone they gave the energy of the
# full search at 1940 of 1944 points, for 1 % of its time
function relaxed_point(F, prev, full, er::EllipticRelaxation, buf, Wfun; reseed=false, kw...)
    start = prev isa AbstractVector ? (isempty(prev) ? nothing : first(prev)) : prev
    r = relax(er, buf, Wfun, F; start, seeds = start === nothing || full || reseed ? seed_templates(F, Wfun) : (), search=full)
    return r.W, r.P, r.𝔸, r.laminate, NR.haschildren(r.laminate, 1) ? Any[r.laminate] : Any[]
end

# copy of the laminate without branches of vanishing volume fraction (a node whose child has ξ ≈ 0 is replaced by the
# other child, which then has the deformation gradient of the node). The implicit tangent of a tree with such a branch
# treats its parameters as free although they do not change the energy, and can come out with the wrong sign. The
# polish leaves slivers of ξ ~ 1e-7 (austenite branches pressed against ξ = 0, not stationary in their parameters):
# kept, their near-zero curvatures turned the Schur complement into -230 instead of +14 on the dog bone.
function pruned(bt; tol=1e-5)
    out = NR._make_tree(typeof(bt.nodes[1].F), 10)
    NR._setnode!(out, 1, bt.nodes[1])
    _prune!(out, 1, bt, 1, tol)
    return out
end
function _prune!(out, i, bt, j, tol)
    NR.haschildren(bt, j) || return
    ξ = bt.nodes[2j+1].ξ
    ξ < tol && return _prune!(out, i, bt, 2j, tol)
    ξ > 1 - tol && return _prune!(out, i, bt, 2j + 1, tol)
    for (ci, cj) in ((2i, 2j), (2i + 1, 2j + 1))
        NR._setnode!(out, ci, bt.nodes[cj])
        _prune!(out, ci, bt, cj, tol)
    end
end

# copy the subtree below node j of `src` below node i of `dst`
function graft!(dst, i, src, j)
    NR.haschildren(src, j) || return dst
    for (ci, cj) in ((2i, 2j), (2i + 1, 2j + 1))
        NR._setnode!(dst, ci, src.nodes[cj])
        graft!(dst, ci, src, cj)
    end
    return dst
end

# smallest eigenvalue of the acoustic tensor of 𝔸 over the unit normals n, with the polarization a
function soft_direction(𝔸::Tensor{4,3}; N=1000)
    best = (Inf, Vec{3}((1.0, 0, 0)), Vec{3}((1.0, 0, 0)))
    for k in 0:N-1
        z = 1 - (2k + 1)/N; r = sqrt(1 - z^2); φ = k*π*(3 - sqrt(5)); n = Vec{3}((r*cos(φ), r*sin(φ), z))
        E = eigen(Symmetric(Matrix(Tensor{2,3}((i, k) -> sum(n[j]*𝔸[i, j, k, l]*n[l] for j in 1:3, l in 1:3)))))
        E.values[1] < best[1] && (best = (E.values[1], Vec{3}(Tuple(E.vectors[:, 1])), n))
    end
    return best
end

# Stability of a laminate: if the acoustic tensor of its relaxed tangent is negative along H = a ⊗ n, the laminate fails
# the Legendre–Hadamard condition and one further lamination level along H lowers the energy. The laminate (its family)
# is continued along F + τH, the lower hull of these energies at τ = 0 gives the two branches, the new tree (root split
# along H, the continued laminates as branches) is polished, and this repeats until the tangent is elliptic.
function stabilized(bt, F, slp, Wfun; maxit=3, τmax=0.06, nτ=24, tol=1e-9)
    E = tree_energy(bt, Wfun)
    for _ in 1:maxit
        λ, a, n = soft_direction(relaxed_tangent(pruned(bt), F, slp, Wfun))
        λ ≥ 0 && break
        H = a ⊗ n
        τs = collect(range(-τmax, τmax; length=2nτ + 1))
        trees = Vector{Any}(undef, length(τs)); Es = fill(Inf, length(τs))
        trees[nτ+1] = bt; Es[nτ+1] = E
        for rng in (nτ+2:2nτ+1, nτ:-1:1)          # continue the family outwards from τ = 0
            prev = bt
            for k in rng
                G = F + τs[k]*H
                t = continued(prev, G, slp, Wfun)
                Wt = t === nothing ? Inf : tree_energy(t, Wfun); WG = Wfun(G)
                if WG ≤ Wt
                    trees[k] = NR.BinaryLaminationTree(G, WG, 1.0, 1); Es[k] = WG
                else
                    trees[k] = t; Es[k] = Wt; prev = t
                end
            end
        end
        # lower hull at τ = 0
        best = (E, 0, 0)
        for i in 1:nτ, j in nτ+2:2nτ+1
            isfinite(Es[i]) && isfinite(Es[j]) || continue
            v = Es[i] + (Es[j] - Es[i])*(0 - τs[i])/(τs[j] - τs[i])
            v < best[1] && (best = (v, i, j))
        end
        E - best[1] ≤ tol*(1 + abs(E)) && break
        _, i, j = best
        ξ = -τs[i]/(τs[j] - τs[i])
        new = NR._make_tree(typeof(F), 10)
        NR._setnode!(new, 1, NR.BinaryLaminationTreeNode(F, E, 1.0, 11))
        NR._setnode!(new, 2, NR.BinaryLaminationTreeNode(F + τs[i]*H, Es[i], 1 - ξ, 10)); graft!(new, 2, trees[i], 1)
        NR._setnode!(new, 3, NR.BinaryLaminationTreeNode(F + τs[j]*H, Es[j], ξ, 10)); graft!(new, 3, trees[j], 1)
        polished = polish_tree!(deepcopy(new), F, slp, Wfun)
        new = tree_energy(polished, Wfun) ≤ tree_energy(new, Wfun) ? polished : new
        Enew = tree_energy(new, Wfun)
        Enew < E - tol*(1 + abs(E)) || break
        bt, E = new, Enew
    end
    return bt
end

# two polished laminates are the same family if their leaves (deformation gradients and volume fractions) coincide
function same_family(a, b; tol=1e-4)
    la = [(a.nodes[i].F, w) for (i, w) in leaves(a)]; lb = [(b.nodes[i].F, w) for (i, w) in leaves(b)]
    length(la) == length(lb) || return false
    used = falses(length(lb))
    for (Fa, wa) in la
        k = findfirst(j -> !used[j] && norm(lb[j][1] - Fa) < tol && abs(lb[j][2] - wa) < tol, eachindex(lb))
        k === nothing && return false
        used[k] = true
    end
    return true
end

leaves(bt, i=1, w=1.0, out=Tuple{Int,Float64}[]) = NR.isleaf(bt, i) ? push!(out, (i, w)) :
    (leaves(bt, 2i, w*bt.nodes[2i].ξ, out); leaves(bt, 2i+1, w*bt.nodes[2i+1].ξ, out); out)
martensite_fraction(bt, p) = sum(w for (i, w) in leaves(bt) if well_index(bt.nodes[i].F, p) > 0; init=0.0)

# Twin split of leaves on a well kink. W is the minimum over the wells, so it is concave across the boundary between two
# wells; the polish of a fixed tree drives leaves that would rather be a twin (or habit) laminate onto that boundary and
# stops there. Such a leaf is not stationary in a smooth sense (the implicit tangent breaks down) and the laminate is not
# stable. It is split along the catalogue direction (rotated by the rotation of the leaf) whose 1D lower hull of W
# through the leaf is lowest, the tree is pruned and polished, and this repeats while leaves remain on a kink.
const cualni_directions = let D = Tensor{2,3,Float64,9}[]
    for (A, B) in cualni_catalogue.planes, X in (A, B)
        any(Y -> norm(Y - X) < 1e-10 || norm(Y + X) < 1e-10, D) || push!(D, X)
    end
    D
end

on_kink(G, p; tol=1e-7) = (e = sort([well_energy(G, m, p) for m in 0:6]); e[2] - e[1] < tol)

# best 1D lamination of W through G along the rotated catalogue directions: (hull value, F⁻, F⁺, ξ⁺) or nothing
function catalogue_split(G, Wfun; τmax=0.3, nτ=60)
    S = svd(Matrix(G)); R = Tensor{2,3}(S.U*S.Vt)
    τs = range(-τmax, τmax; length=2nτ + 1); WG = Wfun(G)
    best = (WG, G, G, 0.0)
    for D0 in cualni_directions
        D = R ⋅ D0
        ws = [(X = G + τ*D; det(X) > 1e-6 ? Wfun(X) : Inf) for τ in τs]
        for i in 1:nτ, j in nτ+2:2nτ+1
            isfinite(ws[i]) && isfinite(ws[j]) || continue
            v = ws[i] + (ws[j] - ws[i])*(0 - τs[i])/(τs[j] - τs[i])
            v < best[1] && (best = (v, G + τs[i]*D, G + τs[j]*D, -τs[i]/(τs[j] - τs[i])))
        end
    end
    return best[1] < WG - 1e-12*(1 + abs(WG)) ? best : nothing
end

function twin_split(bt, F, slp, Wfun, p; maxit=3, wtol=1e-9)
    E = tree_energy(bt, Wfun)
    for _ in 1:maxit
        new = pruned(bt); split = false
        for (i, w) in leaves(new)
            (w > wtol && on_kink(new.nodes[i].F, p)) || continue
            c = catalogue_split(new.nodes[i].F, Wfun)
            c === nothing && continue
            _, F⁻, F⁺, ξ = c; lev = new.nodes[i].level
            NR._setnode!(new, 2i, NR.BinaryLaminationTreeNode(F⁻, Wfun(F⁻), 1 - ξ, max(lev - 1, 0)))
            NR._setnode!(new, 2i + 1, NR.BinaryLaminationTreeNode(F⁺, Wfun(F⁺), ξ, max(lev - 1, 0)))
            split = true
        end
        split || break
        polished = polish_tree!(deepcopy(new), F, slp, Wfun)
        new = tree_energy(polished, Wfun) ≤ tree_energy(new, Wfun) ? polished : new
        Enew = tree_energy(new, Wfun)
        Enew ≤ E + 1e-14 || break
        bt, E = new, Enew
    end
    return pruned(bt)
end

# Legendre–Hadamard test: smallest eigenvalue λ of the acoustic tensor n·𝔸·n over the directions n of a Fibonacci sphere
# (negative: not rank-one convex), with the minimizing amplitude a and normal n. The soft directions of a laminate
# tangent are narrow valleys on the sphere: 600 samples alone reported +0.14 where the minimum is -0.07, and the repair
# never ran. The `nrefine` lowest samples are therefore refined by a pattern search in the tangent plane of the sphere.
function _acoustic_min(𝔸, n)
    e = eigen(Symmetric([sum(n[j]*𝔸[i, j, k2, l]*n[l] for j in 1:3, l in 1:3) for i in 1:3, k2 in 1:3]))
    return e.values[1], Vec{3}(Tuple(e.vectors[:, 1]))
end
function worst_direction(𝔸::Tensor{4,3}; N=600, nrefine=6, htol=1e-4)
    ns = [(z = 1 - (2k + 1)/N; r = sqrt(1 - z^2); φ = k*π*(3 - sqrt(5)); Vec{3}((r*cos(φ), r*sin(φ), z))) for k in 0:N-1]
    λs = [_acoustic_min(𝔸, n)[1] for n in ns]
    λ = Inf; abest = nbest = ns[1]
    for k in partialsortperm(λs, 1:min(nrefine, N))
        n = ns[k]; λn, a = _acoustic_min(𝔸, n); h = 0.1
        while h > htol
            t1 = normalize(abs(n[1]) < 0.9 ? Vec{3}((1.0, 0.0, 0.0)) × n : Vec{3}((0.0, 1.0, 0.0)) × n); t2 = n × t1
            moved = false
            for d in (t1, -t1, t2, -t2)
                m = normalize(n + h*d); λm, am = _acoustic_min(𝔸, m)
                λm < λn && (n = m; λn = λm; a = am; moved = true; break)
            end
            moved || (h /= 2)
        end
        λn < λ && (λ = λn; abest = a; nbest = n)
    end
    return λ, abest, nbest
end
min_acoustic(𝔸::Tensor{4,3}; N=600) = worst_direction(𝔸; N)[1]

############################################################
# Rank-one convexity repair
############################################################
# The plane kernel combines two catalogue directions A, B per plane (and planes sharing a line); the polish keeps the
# topology of the grid laminate. Where the deformation is a mixture of several twin and habit systems (inside the
# transformation bands of a fine mesh), the relaxed energy is then not rank-one convex: along a catalogue direction C the
# energy of the found laminates is concave, and a laminate using A, B and C together is lower (by up to ~25 % of Δw).
# The acoustic tensor of the relaxed tangent names C: its worst direction a ⊗ n is a rotated catalogue direction. At a
# point that fails the Legendre–Hadamard test
#  1. triplet: the cube F + sA + tB + uC on the plane grid (A, B the directions of the laminate, C the worst direction,
#     all snapped to the rotated catalogue) is relaxed by alternating 1D hulls, its laminate extracted and polished;
#  2. outer split (where 1. finds nothing lower): the relaxed energy itself is laminated along a ⊗ n, i.e. the 1D lower
#     hull of t ↦ W_rel(F + t a ⊗ n) with fresh searches, both branches keep their own laminates (and so may use
#     differently rotated variants of the catalogue directions, which a fixed triplet cannot), and the tree is polished;
# repeated while the point is not elliptic.

# rank-one directions of a laminate (unit, up to sign), distinct within `tol`
function tree_directions(bt; tol=0.05)
    D = Tensor{2,3,Float64,9}[]
    for i in eachindex(bt.nodes)
        NR.haschildren(bt, i) || continue
        X = bt.nodes[2i+1].F - bt.nodes[2i].F; nx = norm(X); nx < 1e-10 && continue
        X /= nx
        any(Y -> norm(Y - X) < tol || norm(Y + X) < tol, D) || push!(D, X)
    end
    return D
end

# nearest rotated catalogue direction (rotation of the polar decomposition of F), with its alignment |X : D|
function nearest_catalogue(X, F)
    S = svd(Matrix(F)); R = Tensor{2,3}(S.U*S.Vt)
    best = (0.0, X)
    for D0 in cualni_directions
        D = R ⋅ D0/norm(D0); a = abs(D ⊡ X)
        a > best[1] && (best = (a, D))
    end
    return best
end

depth(bt, i=1) = NR.haschildren(bt, i) ? 1 + max(depth(bt, 2i), depth(bt, 2i + 1)) : 0

# children levels from the parents (grafted subtrees keep the levels of their own tree)
function relevel!(bt, i=1)
    NR.haschildren(bt, i) || return bt
    for c in (2i, 2i + 1)
        n = bt.nodes[c]; NR._setnode!(bt, c, NR.BinaryLaminationTreeNode(n.F, n.W, n.ξ, max(bt.nodes[i].level - 1, 0)))
        relevel!(bt, c)
    end
    return bt
end

# separately convex envelope of W on the grid F + sA + tB + uC, s, t, u ∈ [-L, L], by alternating 1D lower hulls
function cube_relax(F, A, B, C, Wfun, admissible; L=0.3, h=0.015, maxsweeps=200)
    s = collect(range(-L, L; step=h)); n = length(s)
    W0 = Array{Float64}(undef, n, n, n)
    @inbounds for k in 1:n, j in 1:n, i in 1:n
        G = F + s[i]*A + s[j]*B + s[k]*C
        W0[i, j, k] = admissible(G) ? Wfun(G) : NR._SLP_PENALTY
    end
    U = copy(W0); row = zeros(n); idx = Int[]
    for _ in 1:maxsweeps
        δ = 0.0
        for dim in 1:3, b in 1:n, a in 1:n
            I(m) = dim == 1 ? CartesianIndex(m, a, b) : dim == 2 ? CartesianIndex(a, m, b) : CartesianIndex(a, b, m)
            @inbounds for m in 1:n; row[m] = U[I(m)]; end
            NR._lowerhull!(row, s, idx)
            @inbounds for m in 1:n; δ = max(δ, U[I(m)] - row[m]); U[I(m)] = row[m]; end
        end
        δ < 1e-13 && break
    end
    return (; s, U, W0, dirs = (A, B, C), F)
end

# the affine stretch of the relaxed grid through I along `axis` (as _affine_segment of the plane kernel)
function _affine_segment3(U, I::CartesianIndex{3}, axis, tol)
    m = size(U, 1); e = CartesianIndex(ntuple(d -> d == axis ? 1 : 0, 3))
    pos = I[axis]; (pos == 1 || pos == m) && return nothing
    val(k) = U[I + (k - pos)*e]
    scale = tol*(1 + abs(val(pos)))
    sl = val(pos) - val(pos - 1); sr = val(pos + 1) - val(pos)
    abs(sr - sl) > scale && return nothing
    slope = (sl + sr)/2
    a = pos - 1; while a > 1 && abs((val(a) - val(a - 1)) - slope) ≤ scale; a -= 1; end
    b = pos + 1; while b < m && abs((val(b + 1) - val(b)) - slope) ≤ scale; b += 1; end
    return a, b, e
end

cube_point(c, I) = c.F + c.s[I[1]]*c.dirs[1] + c.s[I[2]]*c.dirs[2] + c.s[I[3]]*c.dirs[3]

function _extract_cube!(bt, c, I, node, level, lastaxis; tol=1e-10)
    (level ≤ 0 || c.U[I] ≥ c.W0[I] - tol*(1 + abs(c.W0[I]))) && return
    for axis in sort([1, 2, 3], by = a -> a == lastaxis)
        seg = _affine_segment3(c.U, I, axis, tol); seg === nothing && continue
        a, b, e = seg; pos = I[axis]
        ξ = (c.s[pos] - c.s[a])/(c.s[b] - c.s[a])
        Im = I + (a - pos)*e; Ip = I + (b - pos)*e
        NR._setnode!(bt, 2node, NR.BinaryLaminationTreeNode(cube_point(c, Im), c.W0[Im], 1 - ξ, level - 1))
        NR._setnode!(bt, 2node + 1, NR.BinaryLaminationTreeNode(cube_point(c, Ip), c.W0[Ip], ξ, level - 1))
        _extract_cube!(bt, c, Im, 2node, level - 1, axis; tol)
        _extract_cube!(bt, c, Ip, 2node + 1, level - 1, axis; tol)
        return
    end
end

function cube_tree(c, Wfun; maxlevel=10)
    m = (length(c.s) + 1) ÷ 2
    bt = NR._make_tree(typeof(c.F), maxlevel)
    NR._setnode!(bt, 1, NR.BinaryLaminationTreeNode(c.F, Wfun(c.F), 1.0, maxlevel))
    _extract_cube!(bt, c, CartesianIndex(m, m, m), 1, maxlevel, 0)
    return bt
end

# 1. the best polished cube laminate on (pairs of the laminate's directions) × C, or nothing if none is lower than bt
function triplet_split(bt, F, C, slp, Wfun; L=slp.L, h=slp.h)
    dirs = [nearest_catalogue(X, F)[2] for X in tree_directions(bt)]
    filter!(X -> abs(X ⊡ C) < 0.99, dirs)
    pairs = length(dirs) ≥ 2 ? [(dirs[i], dirs[j]) for i in 1:length(dirs) for j in i+1:length(dirs)] :
            length(dirs) == 1 ? [(dirs[1], zero(C))] : Tuple{typeof(C),typeof(C)}[]
    best = nothing; Wb = tree_energy(bt, Wfun); adm = NR._admissible(slp)
    for (A, B) in pairs
        t = cube_tree(cube_relax(F, A, B, C, Wfun, adm; L, h), Wfun)
        NR.haschildren(t, 1) || continue
        tp = polish_tree!(deepcopy(t), F, slp, Wfun)
        tree_energy(tp, Wfun) < tree_energy(t, Wfun) && (t = tp)
        Wt = tree_energy(t, Wfun)
        Wt < Wb - 1e-14 && (best = t; Wb = Wt)
    end
    return best
end

# 2. lamination of the relaxed energy along D = a ⊗ n (fresh searches at nt points of t ∈ [-T, T]), polished
function outer_split(F, D, slp, buf, Wfun; T=0.05, nt=21, maxlevel=10)
    ts = collect(range(-T, T, length=nt))
    trees = [relaxed_point(F + t*D, nothing, true, slp, buf, Wfun)[4] for t in ts]
    gs = [tree_energy(bt, Wfun) for bt in trees]
    i0 = (nt + 1) ÷ 2; best = (gs[i0], 0, 0, 0.0)
    for i in 1:i0-1, j in i0+1:nt
        ξ = -ts[i]/(ts[j] - ts[i]); v = (1 - ξ)*gs[i] + ξ*gs[j]
        v < best[1] - 1e-14 && (best = (v, i, j, ξ))
    end
    best[2] == 0 && return nothing
    _, i, j, ξ = best
    max(depth(trees[i]), depth(trees[j])) + 1 ≤ maxlevel || return nothing
    new = NR._make_tree(typeof(F), maxlevel)
    NR._setnode!(new, 1, NR.BinaryLaminationTreeNode(F, Wfun(F), 1.0, maxlevel))
    for (c, k, w) in ((2, i, 1 - ξ), (3, j, ξ))
        r = trees[k].nodes[1]; NR._setnode!(new, c, NR.BinaryLaminationTreeNode(r.F, r.W, w, maxlevel - 1))
        graft!(new, c, trees[k], 1)
    end
    relevel!(new)
    pol = polish_tree!(deepcopy(new), F, slp, Wfun)
    return tree_energy(pol, Wfun) ≤ tree_energy(new, Wfun) ? pol : new
end

# first version of the repair (cube on the laminate directions × C, outer split as fallback): ~10 s per point and with
# the refined Legendre–Hadamard test most points stay non-elliptic; superseded by the branch line hull below
function rank_one_repair_cube(bt, 𝔸, F, slp, buf, Wfun; maxit=3)
    for _ in 1:maxit
        λ, a, n = worst_direction(𝔸)
        λ ≥ 0 && break
        new = triplet_split(bt, F, nearest_catalogue(a ⊗ n, F)[2], slp, Wfun)
        new === nothing && (new = outer_split(F, a ⊗ n, slp, buf, Wfun))
        (new === nothing || tree_energy(new, Wfun) ≥ tree_energy(bt, Wfun) - 1e-14) && break
        bt = pruned(new); 𝔸 = relaxed_tangent(bt, F, slp, Wfun)
    end
    return bt, 𝔸
end

# Branch line hull. The plane-kernel laminates at the remaining non-elliptic points are stationary minima in their own
# parameters, but their energy is concave along the worst direction D = a⊗n: a lamination is missing, often in a window
# narrower than the grid step h. The laminate is therefore followed along F + tD by path continuation (fixed topology,
# re-polished; each t starts from its neighbour), the 1D lower hull at t = 0 is taken and, if lower, the root is split
# along D into the two continued trees at the hull support points. The split tree is polished and refined by Newton:
# BFGS does not converge on trees with 50-230 parameters, and the implicit tangent of an unconverged tree is garbage.
# A split is kept only if it lowers W and raises the acoustic minimum. No grid and no fresh searches: 2·length(ts)
# fixed-topology polishes per split, only at points failing the Legendre-Hadamard test.
const BH_TS = [0.5, 1, 1.5, 2, 3, 4, 6, 8, 11, 15, 20, 27, 35, 50]*1e-3

function branch_path(bt, F, D, slp, Wfun; ts=BH_TS)
    out = Dict{Float64,Any}(0.0 => bt)
    for s in (-1, 1)
        prev = bt
        for t in ts
            c = continued(prev, F + s*t*D, slp, Wfun)
            c === nothing && break
            c = pruned(c); out[s*t] = c; prev = c
        end
    end
    tt = sort(collect(keys(out)))
    return tt, [out[t] for t in tt]
end

function root_split(F, tm, tp, ξ, Wfun; maxlevel=10)
    max(depth(tm), depth(tp)) + 1 ≤ maxlevel || return nothing
    new = NR._make_tree(typeof(F), maxlevel)
    NR._setnode!(new, 1, NR.BinaryLaminationTreeNode(F, Wfun(F), 1.0, maxlevel))
    for (c, k, w) in ((2, tm, 1 - ξ), (3, tp, ξ))
        r = k.nodes[1]; NR._setnode!(new, c, NR.BinaryLaminationTreeNode(r.F, r.W, w, maxlevel - 1))
        graft!(new, c, k, 1)
    end
    return relevel!(new)
end

function branch_hull_split(bt, F, D, slp, Wfun; ts=BH_TS, tol=1e-12)
    tt, trees = branch_path(bt, F, D, slp, Wfun; ts)
    gs = [tree_energy(t, Wfun) for t in trees]
    i0 = findfirst(iszero, tt); best = (gs[i0], 0, 0, 0.0)
    for i in 1:i0-1, j in i0+1:length(tt)
        ξ = -tt[i]/(tt[j] - tt[i]); v = (1 - ξ)*gs[i] + ξ*gs[j]
        v < best[1] - tol && (best = (v, i, j, ξ))
    end
    best[2] == 0 && return nothing
    _, i, j, ξ = best
    new = root_split(F, trees[i], trees[j], ξ, Wfun)
    new === nothing && return nothing
    pol = polish_tree!(deepcopy(new), F, slp, Wfun)
    return tree_energy(pol, Wfun) ≤ tree_energy(new, Wfun) ? pol : new
end

# modified Newton on the free polish parameters (eigenvalue shift, Armijo backtracking)
function newton_polish(bt, F, slp, Wfun; maxit=30, gtol=1e-11)
    b = deepcopy(bt)
    p, off = NR.polish_parameters(b; maxdepth=POLISH_DEPTH); np = length(p); adm = NR._admissible(slp)
    E(x) = NR.polish_energy(x, off, 1, F, adm, Wfun)
    f = E(p)
    for _ in 1:maxit
        e(k, h) = (y = copy(p); y[k] += h; y)
        free = [k for k in 1:np if isfinite(E(e(k, 1e-7))) && isfinite(E(e(k, -1e-7)))]
        isempty(free) && break
        g = NR.ForwardDiff.gradient(E, p)[free]
        maximum(abs, g) < gtol && break
        H = Symmetric(NR.ForwardDiff.hessian(E, p)[free, free])
        λmin = eigmin(H); λmax = eigmax(H)
        Hs = λmin > 1e-10*max(1, λmax) ? H : H + (abs(λmin) + 1e-8*max(1, λmax))*I
        d = -(Hs \ g); α = 1.0; ok = false
        for _ in 1:40
            y = copy(p); y[free] .+= α .* d; fy = E(y)
            if isfinite(fy) && fy ≤ f + 1e-4*α*dot(g, d)
                p = y; f = fy; ok = true; break
            end
            α /= 2
        end
        ok || break
    end
    NR.polish_apply!(b, p, off, 1, F, 1.0, Wfun)
    return b
end

# Legendre-Hadamard tolerance of the repair (GPa, against an elastic acoustic minimum of ~7.9 GPa). The exact envelope is
# nearly flat on the austenite + twinned-martensite set spanned by several habit planes; a laminate of fixed topology is
# flat along its own habits only and slightly concave along the others. The energy keeps decreasing with every further
# habit system mixed in (4-5 directions, 0.002-0.012 Δw per split), so negatives at the 1e-3 level are accepted.
const REPAIR_TOL = -1e-3

nleaves(bt) = count(((i, w),) -> w > 1e-9, leaves(bt))

# candidate split directions: rotated catalogue directions only (the soft direction of a large-tree tangent is often an
# artefact of its conditioning). The worst direction snapped to the catalogue if it is aligned, then the catalogue
# directions of most negative rank-one curvature C:𝔸:C.
function repair_directions(𝔸, a, n, F; ncand=2, snap=0.98)
    S = svd(Matrix(F)); R = Tensor{2,3}(S.U*S.Vt)
    Cs = [(D = R ⋅ D0/norm(D0); (D ⊡ 𝔸 ⊡ D, D)) for D0 in cualni_directions]
    out = typeof(F)[]
    al, C = nearest_catalogue(a ⊗ n, F)
    al > snap && push!(out, C)
    for (κ, D) in sort(Cs, by = first)
        (κ < 0 && length(out) < ncand + 1) || break
        any(X -> abs(X ⊡ D) > 0.99, out) || push!(out, D)
    end
    return out
end

# repair of the laminate bt (with tangent 𝔸) at F; returns the laminate and its tangent. Branch line hull cascade:
# splits along catalogue directions are accepted by energy (gain > wgain); the cascade stops at λ ≥ λtol, at
# `maxleaves` leaves or when no candidate direction lowers W.
function hull_cascade(bt, 𝔸, F, slp, Wfun; maxit=REPAIR_OPTS[].maxit, ts=BH_TS, λtol=REPAIR_TOL,
                         maxleaves=REPAIR_OPTS[].maxleaves, wgain=REPAIR_OPTS[].wgain, monotone=REPAIR_OPTS[].monotone,
                         catalogue=REPAIR_OPTS[].catalogue)
    λ, a, n = worst_direction(𝔸)
    for _ in 1:maxit
        (λ ≥ λtol || nleaves(bt) ≥ maxleaves) && break
        W0 = tree_energy(bt, Wfun); accepted = false
        for D in (catalogue ? repair_directions(𝔸, a, n, F) : [a ⊗ n])
            new = branch_hull_split(bt, F, D, slp, Wfun; ts)
            new === nothing && continue
            new = pruned(newton_polish(new, F, slp, Wfun))
            tree_energy(new, Wfun) < W0 - wgain || continue
            A = relaxed_tangent(new, F, slp, Wfun); λn, an, nn = worst_direction(A)
            monotone && λn ≤ λ && continue
            bt, 𝔸, λ, a, n = new, A, λn, an, nn
            accepted = true; break
        end
        accepted || break
    end
    return bt, 𝔸
end

# Template nucleation at the austenite leaf. The soft mode of a failing laminate is the austenite/martensite fraction at
# the root or level 1; what is missing is a plate of a second habit system with small volume fraction and finite
# amplitude (root jump ~1e-3 ≪ h, leaf jump ~0.1): invisible to any grid through F, but visible to the first-order
# driving force of the Ball–James templates (habit plate H with its twin T, twin fraction λ) at the austenite leaf G:
#   g_k = (1-λ) W(G + H - λT) + λ W(G + H + (1-λ)T) - W(G) - P(G):H        (ΔE = w_A η g_k + O(η²))
# The template with the most negative g is grafted on the leaf as a two-level subtree and polished (AFO branch at
# leaves with the single-variant hull R₁W, which cannot see it: austenite has no rank-one connection to one variant).
_polar_R(F) = (S = svd(Matrix(F)); Tensor{2,3}(S.U*S.Vt))
function template_forces(G, Wfun)
    P = Tensors.gradient(Wfun, G); WG = Wfun(G); R = _polar_R(G)
    [(H = R ⋅ t.H; T = R ⋅ t.T; Fp = G + H;
      (1 - t.λ)*Wfun(Fp - t.λ*T) + t.λ*Wfun(Fp + (1 - t.λ)*T) - WG - P ⊡ H) for t in cualni_templates]
end
function leaf_nucleation(bt, F, slp, Wfun; ntry=2, ξ0=0.02)
    p = Wfun.p; lv = leaves(bt)
    aus = [(i, w) for (i, w) in lv if w > 1e-6 && well_index(bt.nodes[i].F, p) == 0]
    isempty(aus) && return nothing
    i, w = aus[argmax(last.(aus))]
    G = bt.nodes[i].F; R = _polar_R(G); g = template_forces(G, Wfun)
    best = nothing; Wb = tree_energy(bt, Wfun)
    for k in sortperm(g)[1:ntry]
        g[k] < 0 || break
        t = cualni_templates[k]
        new = NR._make_tree(typeof(F), 10)
        for j in eachindex(bt.nodes); bt.active[j] && NR._setnode!(new, j, bt.nodes[j]); end
        depth(bt) + 2 ≤ 10 || continue
        graft!(new, i, template_tree(G, R ⋅ t.H, R ⋅ t.T, t.λ, ξ0, Wfun), 1); relevel!(new)
        pol = polish_tree!(deepcopy(new), F, slp, Wfun)
        tree_energy(pol, Wfun) ≤ tree_energy(new, Wfun) && (new = pol)
        Wn = tree_energy(new, Wfun)
        Wn < Wb - 1e-14 && (best = new; Wb = Wn)
    end
    best === nothing && return nothing
    return pruned(newton_polish(best, F, slp, Wfun))
end

# repair: branch-hull cascade from the laminate, and (`nucleate`) template nucleation at the austenite leaf followed by
# the branch-hull cascade; of the candidates that lower W the one with the larger acoustic minimum is kept
function rank_one_repair(bt, 𝔸, F, slp, buf, Wfun; nucleate=REPAIR_OPTS[].nucleate, kw...)
    λ0 = min_acoustic(𝔸); λ0 ≥ REPAIR_TOL && return bt, 𝔸
    REPAIR_OPTS[].conjugate && return conjugate_cascade(bt, 𝔸, F, slp, Wfun)
    W0 = tree_energy(bt, Wfun)
    cands = Any[hull_cascade(bt, 𝔸, F, slp, Wfun; kw...)]
    if nucleate
        nb = leaf_nucleation(bt, F, slp, Wfun)
        if nb !== nothing && tree_energy(nb, Wfun) < W0 - 1e-14
            push!(cands, hull_cascade(nb, relaxed_tangent(nb, F, slp, Wfun), F, slp, Wfun; kw...))
        end
    end
    best = (bt, 𝔸, λ0)
    for (b, A) in cands
        b === bt && continue
        tree_energy(b, Wfun) < W0 - 1e-14 || continue
        λ = min_acoustic(A); λ > best[3] && (best = (b, A, λ))
    end
    return best[1], best[2]
end

# Conjugate graft. For a rank-one jump X = a ⊗ n at G its conjugate X* = G⁻ᵀn ⊗ Gᵀa has the same first-order Green
# strain, and κ(X*) = κ(X) + S:(X*ᵀX* - XᵀX) with κ(Y) = Y:𝔸:Y. At the root of a laminate κ(X) = 0 (flat along its own
# interface), so the laminate is concave along X* when the normal stress on the interface exceeds the stress along the
# jump (an initial-stress term, independent of the grid and the catalogue). X* is the other Ball–James solution (Type I
# ↔ Type II twin, habit 1 ↔ habit 2), and for the two solutions R_k V - U = a_k ⊗ n_k the matrices U + s a₁⊗n₁ and
# U + t a₂⊗n₂ are compatible for all s, t: the missing microstructure is the second-order laminate of the two.
#
# conjugate curvature κᵢ* of every split i against the average stress of its subtree, and the volume fraction wᵢ of i
function node_conj(bt, Wfun)
    out = NamedTuple{(:i, :w, :κ),Tuple{Int,Float64,Float64}}[]
    _node_conj!(out, bt, 1, 1.0, Wfun)
    out
end
function _node_conj!(out, bt, i, w, Wfun)
    NR.isleaf(bt, i) && return Tensors.gradient(Wfun, bt.nodes[i].F)
    ξ = bt.nodes[2i+1].ξ
    P = (1 - ξ)*_node_conj!(out, bt, 2i, w*bt.nodes[2i].ξ, Wfun) + ξ*_node_conj!(out, bt, 2i + 1, w*ξ, Wfun)
    G = bt.nodes[i].F; X = bt.nodes[2i+1].F - bt.nodes[2i].F
    if norm(X) > 1e-10
        Sv = svd(Matrix(X)); a = Vec{3}(Tuple(Sv.U[:, 1])); n = Vec{3}(Tuple(Sv.V[:, 1]))
        X1 = a ⊗ n; Y = (inv(G)' ⋅ n) ⊗ (G' ⋅ a); c = 1/norm(Y)
        push!(out, (; i, w, κ = (inv(G) ⋅ P) ⊡ (c^2*(Y'⋅Y - X1'⋅X1))))
    end
    return P
end

# copy the subtree below node j of `src` to node i of `dst`, deformation gradients mapped by `map`
function copy_subtree!(dst, i, src, j, map, Wfun)
    n = src.nodes[j]; G = map(n.F)
    NR._setnode!(dst, i, NR.BinaryLaminationTreeNode(G, Wfun(G), n.ξ, n.level))
    if NR.haschildren(src, j)
        copy_subtree!(dst, 2i, src, 2j, map, Wfun); copy_subtree!(dst, 2i + 1, src, 2j + 1, map, Wfun)
    end
    dst
end
function _deactivate_below!(bt, i)
    for c in (2i, 2i + 1)
        c ≤ length(bt.nodes) && bt.active[c] && (_deactivate_below!(bt, c); bt.active[c] = false)
    end
    bt
end

# split i (children G₋, G₊, fraction ξ, jump ≈ a₁⊗n₁) replaced by the second-order laminate
#     [ old subtree, 1 - η ]  ──c⊗N──  [ Q·(old subtree with the right branch rotated to the conjugate a₂⊗n₂), η ]
# (Q B - A = c ⊗ N, A = G₋ + ξ a₁⊗n₁, B = G₋ + ξ a₂⊗n₂), all leaves shifted so that the node average stays G
function conjugate_graft(bt, i, Wfun; η=0.05, tol=5e-3)
    NR.haschildren(bt, i) || return nothing
    depth(bt) < 10 || return nothing
    G = bt.nodes[i].F; Gm = bt.nodes[2i].F; Gp = bt.nodes[2i+1].F; ξ = bt.nodes[2i+1].ξ
    sols = try twin_solutions(Gm, Gp; tol) catch; return nothing end
    length(sols) == 2 || return nothing
    k1 = argmin([norm(R - one(R)) for (R, _, _) in sols])   # the current jump (R ≈ I)
    R2, a2, n2 = sols[3 - k1]
    A = Gm + ξ*(Gp - Gm); B = Gm + ξ*(a2 ⊗ n2)
    cs = try twin_solutions(A, B; tol=1e-6) catch; return nothing end
    out = Any[]
    for (Q, _, _) in cs
        sh = -η*(Q ⋅ B - A)
        new = NR._make_tree(typeof(G), 10)
        for j in eachindex(bt.nodes); bt.active[j] && NR._setnode!(new, j, bt.nodes[j]); end
        _deactivate_below!(new, i)
        lev = bt.nodes[i].level
        copy_subtree!(new, 2i, bt, i, F -> F + sh, Wfun)
        n2i = new.nodes[2i]; NR._setnode!(new, 2i, NR.BinaryLaminationTreeNode(n2i.F, n2i.W, 1 - η, lev))
        tmp = NR._make_tree(typeof(G), 10); copy_subtree!(tmp, 1, bt, i, identity, Wfun)
        copy_subtree!(tmp, 3, bt, 2i + 1, F -> R2 ⋅ F, Wfun)
        NR._setnode!(tmp, 1, NR.BinaryLaminationTreeNode(B, Wfun(B), 1.0, lev))
        copy_subtree!(new, 2i + 1, tmp, 1, F -> Q ⋅ F + sh, Wfun)
        n3 = new.nodes[2i+1]; NR._setnode!(new, 2i + 1, NR.BinaryLaminationTreeNode(n3.F, n3.W, η, lev))
        push!(out, relevel!(new))
    end
    out
end

# repair cascade with conjugate grafts: candidates are the grafts at the `maxnodes` splits of most negative wᵢκᵢ*
# (both rotations Q, fractions ηs) and the branch-hull split along the worst direction, each polished by BFGS and
# Newton; of those lowering W the one with the largest acoustic minimum is kept (monotone in λ)
function conjugate_cascade(bt, 𝔸, F, slp, Wfun; maxit=4, λtol=REPAIR_TOL, maxleaves=40, maxnodes=4, ηs=(0.01, 0.05))
    λ, a, n = worst_direction(𝔸)
    for _ in 1:maxit
        (λ ≥ λtol || nleaves(bt) ≥ maxleaves) && break
        W0 = tree_energy(bt, Wfun)
        cands = Any[]
        nc = sort(node_conj(bt, Wfun); by = x -> x.w*x.κ)
        for x in nc[1:min(maxnodes, end)], η in ηs
            gs = conjugate_graft(bt, x.i, Wfun; η); gs === nothing || append!(cands, gs)
        end
        s = branch_hull_split(bt, F, a ⊗ n, slp, Wfun); s === nothing || push!(cands, s)
        best = nothing
        for c in cands
            p = polish_tree!(deepcopy(c), F, slp, Wfun); tree_energy(p, Wfun) ≤ tree_energy(c, Wfun) || (p = c)
            p = pruned(newton_polish(p, F, slp, Wfun))
            tree_energy(p, Wfun) < W0 - 1e-14 || continue
            A = relaxed_tangent(p, F, slp, Wfun); λn, an, nn = worst_direction(A)
            (best === nothing || λn > best[3]) && (best = (p, A, λn, an, nn))
        end
        (best === nothing || best[3] ≤ λ) && break
        bt, 𝔸, λ, a, n = best
    end
    return bt, 𝔸
end

# options of the repair (variants compared on the saved non-elliptic points). conjugate: conjugate-graft cascade instead
# of the branch-hull cascade; tiebreak: a still failing point is searched again without history (and the result kept
# within wtie in W if more elliptic)
const REPAIR_OPTS = Ref((; maxit=4, maxleaves=99, wgain=1e-14, monotone=true, catalogue=false, nucleate=false,
                          conjugate=true, tiebreak=false))
# light repair at continuation (Fix C): grafts at the most unstable node only, two cascade steps
const REPAIR_CONT_OPTS = Ref((; maxit=2, maxnodes=1, ηs=(0.01, 0.05)))

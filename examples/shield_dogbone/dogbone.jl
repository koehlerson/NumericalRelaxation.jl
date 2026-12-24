# Tension of a flat Cu-Al-Ni single-crystal dog bone with the relaxed AFO energy (shared-line planes with the
# Ball–James catalogue, polished laminates). The specimen lies in the x-y plane with x along the tension axis t, y along
# w and z along the face normal n (Q = [t w n] in cubic coordinates).
#  - dim = 2: plane stress. At every Gauss point the in-plane deformation gradient comes from the displacement field and
#    the out-of-plane column F e_z is condensed out by P e_z = 0 (traction-free faces); F_zx = F_zy = 0. The condensed
#    energy need not be rank-one convex in 2D even if the 3D relaxed energy is.
#  - dim = 3: a thin 3D specimen (`nz` elements of order `order` through the thickness), no condensation.
# Both grip regions are clamped (left fixed, right moved along x). The strain is read from an extensometer on the
# centre line, the stress is force / (gauge width · thickness).
using Ferrite, SparseArrays, JLD2
include(joinpath(@__DIR__, "uniaxial.jl"))
const WriteVTK = Ferrite.WriteVTK

Base.@kwdef struct DogboneSetup
    axis::Vector{Float64}             # tension axis in cubic coordinates
    face::Vector{Float64}             # normal of the flat faces in cubic coordinates
    p::CuAlNiParameters
    dim::Int = 2                      # 2: plane stress, 3: thin 3D specimen
    thickness::Float64 = 1.0          # (mm, dim = 3; assumed, not taken from Shield (1995))
    nz::Int = 1                       # elements through the (modelled) thickness (dim = 3)
    # dim = 3: model only z ≥ 0 with u_z = 0 on the mid-plane. Exact for the boundary value problem when the face normal
    # is a mirror normal of the cubic group (<100>, <110>), but it excludes solutions that break the symmetry
    symmetric::Bool = false
    order::Int = 1                    # interpolation order (Lagrange; 2 on quadratic quadrilaterals/hexahedra)
    continuation::Bool = true         # false: no laminate continuation, the full search at every evaluation
    nfamilies::Int = 1                # laminate families kept and continued per Gauss point (dim = 3)
    repair::Bool = false              # dim = 3: rank-one convexity repair at non-elliptic points after each full search
    # dim = 3: energy at the Gauss points. :relaxed (shared-line planes with the catalogue, polished), :hroc (the
    # package's HROC, pointwise, no continuation), :elliptic (EllipticRelaxation) or :unrelaxed (W itself; microstructure only through the mesh)
    material::Symbol = :relaxed
    hroc_points::Int = 1000           # grid points per rank-one line (:hroc)
    Lgauge::Float64 = 20.0            # parallel gauge length (mm)
    Wgauge::Float64 = 4.0             # gauge width (mm)
    Wgrip::Float64 = 8.0              # grip width (mm)
    Rfillet::Float64 = 6.0            # fillet radius (mm)
    Lgrip::Float64 = 6.0              # free length of the grip sections that is modelled (mm)
    Lext::Float64 = 20.0              # strain gauge length (mm); the full parallel length, as transformation localizes
                                      # in fronts that a shorter extensometer only sees once they cross it
    nx::Int = 72
    ny::Int = 8
    strains::Vector{Float64} = collect(0.0005:0.0005:0.03)   # nominal strains δ / L of the grip displacement path
    unload::Bool = true
    h::Float64 = 0.015                # plane grid spacing
    # plane search: :step (at transformed points at the start of an increment and after convergence, in between the
    # laminates are continued), :stepall (as :step, but at every point) or :always (at every point in every evaluation,
    # Newton iterations and line-search trials)
    search::Symbol = :step
    # plane searches per increment. The first one is at the start of the increment, the others follow the converged iterations and end when a
    # search leaves the state in equilibrium. With 2 the relaxed energy is still far from settled (6 % on a coarse T-2b dog bone)
    # material = :elliptic: the rounds compare with the habit-plane seeds only, until the state stays in equilibrium, and then search the planes
    # to confirm it; `maxrounds` counts both
    maxrounds::Int = 2
    maxit::Int = 40
    # global solver: :newton (K shifted by μ M until positive definite), :gradient (M-preconditioned steepest descent)
    # or :fallback (Newton where K is positive definite, the descent where it is not); M is the H¹ metric. :lbfgs is
    # the descent with an L-BFGS update of the inverse metric (memory `lbfgsmem`): the same energy-decreasing line search
    # from the previous state, far fewer iterations where the relaxed tangent is soft in some directions only
    solver::Symbol = :newton
    graditers::Int = 200              # descent iterations per increment (:gradient, :lbfgs, :fallback)
    lbfgsmem::Int = 10
    mincut::Float64 = 1/16            # smallest increment (fraction of the nominal one) before a step is accepted unconverged
    maxstep::Float64 = 0.02           # largest nodal displacement increment per Newton iteration (mm)
    η::Float64 = 1e-5                 # weight of the selection term
    selection::Symbol = :h1           # :h1 (mesh independent) or :diagonal (the earlier runs, see run_dogbone)
    rtol::Float64 = 1e-4              # |r| / |reaction|; below that Newton only wanders along the flat plateau mode
    # :gradient: an increment whose line search collapses (no energy decrease down to α = 1/1024) is accepted when
    # |r| / |reaction| is below rtol_stag (stagnation acceptance as in convexified-damage); 0 disables it
    rtol_stag::Float64 = 0.0
    outdir::String = joinpath(@__DIR__, "output")
    name::String = "dogbone"
end

# half width of the specimen at x (gauge, circular fillets tangent to the gauge, grips)
function half_width(x, s::DogboneSetup)
    ξ = abs(x) - s.Lgauge/2
    ξ ≤ 0 && return s.Wgauge/2
    Δ = (s.Wgrip - s.Wgauge)/2; Lf = sqrt(s.Rfillet^2 - (s.Rfillet - Δ)^2)
    ξ ≥ Lf && return s.Wgrip/2
    return s.Wgauge/2 + s.Rfillet - sqrt(s.Rfillet^2 - ξ^2)
end
fillet_length(s) = (Δ = (s.Wgrip - s.Wgauge)/2; sqrt(s.Rfillet^2 - (s.Rfillet - Δ)^2))
total_length(s) = s.Lgauge + 2fillet_length(s) + 2s.Lgrip

mutable struct GaussPoint{TP,TA}
    F3::Vec{3,Float64}                # F e_z (specimen frame, dim = 2)
    W::Float64
    P::TP                             # first Piola-Kirchhoff stress (specimen frame; in-plane for dim = 2)
    𝔸::TA                             # tangent (condensed in-plane tangent for dim = 2)
    tree::Any                         # laminate (crystal frame), the lowest of the families
    families::Vector{Any}             # continued laminate families (dim = 3)
    martensite::Float64
end
GaussPoint(dim=2) = GaussPoint(Vec{3}((0.0, 0.0, 1.0)), 0.0, zero(Tensor{2,dim}), zero(Tensor{4,dim}), nothing, Any[], 0.0)

function build_dogbone(s::DogboneSetup)
    L = total_length(s); dim = s.dim
    # linear geometry (the fillets are piecewise straight), Lagrange displacement field of order `order`
    if dim == 2
        ref = RefQuadrilateral
        grid = generate_grid(Quadrilateral, (s.nx, s.ny), Vec((-L/2, -1.0)), Vec((L/2, 1.0)))
        transform_coordinates!(grid, x -> Vec((x[1], x[2]*half_width(x[1], s))))
    else
        ref = RefHexahedron
        z0 = s.symmetric ? 0.0 : -s.thickness/2
        grid = generate_grid(Hexahedron, (s.nx, s.ny, s.nz), Vec((-L/2, -1.0, z0)), Vec((L/2, 1.0, s.thickness/2)))
        transform_coordinates!(grid, x -> Vec((x[1], x[2]*half_width(x[1], s), x[3])))
    end
    ip = Lagrange{ref,s.order}()^dim
    cv = CellValues(QuadratureRule{ref}(s.order + 1), ip)
    dh = DofHandler(grid); add!(dh, :u, ip); close!(dh)
    ch = ConstraintHandler(dh)
    add!(ch, Dirichlet(:u, getfacetset(grid, "left"), (x, t) -> zero(Vec{dim}), collect(1:dim)))
    add!(ch, Dirichlet(:u, getfacetset(grid, "right"), (x, t) -> Vec{dim}(i -> i == 1 ? t : 0.0), collect(1:dim)))
    dim == 3 && s.symmetric && add!(ch, Dirichlet(:u, getfacetset(grid, "bottom"), x -> 0.0, [3]))
    close!(ch)
    # reaction: the x-dofs of the moving grip face
    chx = ConstraintHandler(dh); add!(chx, Dirichlet(:u, getfacetset(grid, "right"), x -> 0.0, [1])); close!(chx)
    # extensometer: x-displacement on the centre line (mid-plane for dim = 3) at x = ±Lext/2
    ext = PointEvalHandler(grid, [Vec{dim}(i -> i == 1 ? sgn*s.Lext/2 : 0.0) for sgn in (-1, 1)])
    return (; grid, dh, cv, ch, ext, Lext = s.Lext, rightdofs = copy(chx.prescribed_dofs))
end

# plane-stress condensation of the relaxed energy at the in-plane deformation gradient F2
function update_point!(gp::GaussPoint, F2::Tensor{2,2}, Q, full, slp, buf, Wfun, p; everywhere=false, continuation=true, nfamilies=1,
                       repair=false)   # repair: dim = 3 only
    Fs = Tensor{2,3}((F2[1, 1], F2[2, 1], 0.0, F2[1, 2], F2[2, 2], 0.0, gp.F3[1], gp.F3[2], gp.F3[3]))
    prev = continuation ? gp.tree : nothing
    continuation || (full = everywhere = true)
    # untransformed points: the habit-plane seeding detects the onset exactly, the plane search is only needed to
    # verify (or switch) existing laminates. The search runs once at the current F: inside the lateral Newton loop
    # it may switch laminates between neighbouring iterates, and the loop would never converge.
    if full && (prev !== nothing || everywhere)
        bt = relaxed_point(Q ⋅ Fs ⋅ Q', prev, true, slp, buf, Wfun)[4]
        prev = NR.haschildren(bt, 1) ? bt : nothing
    end
    ev = Fc -> relaxed_point(Fc, prev, false, slp, buf, Wfun)
    Fs, W, P, 𝔸, bt, res, _ = lateral_equilibrium(Fs, Q, (3,), ev; tol=1e-9)
    if !(all(isfinite, P) && all(isfinite, 𝔸))
        DOGBONE_BAD[] = (; F2, F3 = gp.F3, prev, Fs, P, 𝔸, bt)
        error("non-finite stress or tangent at a Gauss point, see DOGBONE_BAD[]")
    end
    Ps = Q' ⋅ P ⋅ Q; 𝔸s = to_specimen(𝔸, Q)
    e = ((1, 1), (2, 1), (1, 2), (2, 2)); f = ((1, 3), (2, 3), (3, 3))
    Aee = [𝔸s[i, j, k, l] for (i, j) in e, (k, l) in e]; Aef = [𝔸s[i, j, k, l] for (i, j) in e, (k, l) in f]
    Aff = [𝔸s[i, j, k, l] for (i, j) in f, (k, l) in f]; Afe = [𝔸s[i, j, k, l] for (i, j) in f, (k, l) in e]
    K = Aee - Aef*(pinv(Aff; rtol=1e-10)*Afe)
    pos = Dict((1, 1) => 1, (2, 1) => 2, (1, 2) => 3, (2, 2) => 4)
    gp.F3 = Vec{3}((Fs[1, 3], Fs[2, 3], Fs[3, 3])); gp.W = W
    gp.P = Tensor{2,2}((Ps[1, 1], Ps[2, 1], Ps[1, 2], Ps[2, 2]))
    gp.𝔸 = Tensor{4,2}((i, j, k, l) -> K[pos[(i, j)], pos[(k, l)]])
    gp.tree = NR.haschildren(bt, 1) ? bt : nothing
    gp.martensite = martensite_fraction(bt, p)
    return res
end

# comparison energies (dim = 3): HROC and W itself, fresh at every evaluation
struct Unrelaxed end
NR.build_buffer(::Unrelaxed) = nothing
function update_point!(gp::GaussPoint, F::Tensor{2,3}, Q, full, cs::Union{HROC,Unrelaxed}, buf, Wfun, p; kw...)
    Fc = Q ⋅ F ⋅ Q'
    bt = cs isa HROC ? convexify(cs, buf, Wfun, Fc) : NR.BinaryLaminationTree(Fc, Wfun(Fc), 1.0, 1)
    𝔸, P, W = NR.eval(bt, Wfun)
    gp.W = W; gp.P = Q' ⋅ P ⋅ Q; gp.𝔸 = to_specimen(𝔸, Q)
    gp.tree = NR.haschildren(bt, 1) ? bt : nothing
    gp.martensite = martensite_fraction(bt, p)
    return 0.0
end

# 3D: the relaxed energy at the full deformation gradient F (specimen frame). Without continuation every evaluation is
# a full search (grid laminate, polished to full depth, against the habit-plane seeds and W itself).
function update_point!(gp::GaussPoint, F::Tensor{2,3}, Q, full, slp, buf, Wfun, p; everywhere=false, continuation=true, nfamilies=1, repair=false,
                       repair_cont=false, rk...)
    prev = continuation && !isempty(gp.families) ? gp.families : nothing
    search = !continuation || (full && (prev !== nothing || everywhere))
    W, P, 𝔸, bt, fams = relaxed_point(Q ⋅ F ⋅ Q', prev, search, slp, buf, Wfun; nfamilies, repair, repair_cont, rk...)
    if !(all(isfinite, P) && all(isfinite, 𝔸))
        DOGBONE_BAD[] = (; F, prev, P, 𝔸, bt)
        error("non-finite stress or tangent at a Gauss point, see DOGBONE_BAD[]")
    end
    gp.W = W; gp.P = Q' ⋅ P ⋅ Q; gp.𝔸 = to_specimen(𝔸, Q)
    gp.tree = NR.haschildren(bt, 1) ? bt : nothing
    gp.families = fams
    gp.martensite = martensite_fraction(bt, p)
    return 0.0
end

const DOGBONE_BUFFERS = Dict{UInt,Vector{Any}}()
const DOGBONE_VERBOSE = Ref(false)
const DOGBONE_BAD = Ref{Any}(nothing)
# Fix C: after convergence of an increment, one evaluation with the light repair of the continued laminates (repair_cont)
# and, if that unbalances the state, a further round of iterations
const DOGBONE_REPAIR_CONT = Ref(false)
const DOGBONE_STATE = Ref{Any}(nothing)   # final state of the last run (inspection)
# smallest eigenvalue of the acoustic tensor in 2D over the in-plane directions (3D: relaxation.jl)
function min_acoustic(𝔸::Tensor{4,2}; nθ=180)
    λ = Inf
    for θ in range(0, π, length=nθ + 1)[1:end-1]
        n = Vec{2}((cos(θ), sin(θ)))
        Ac = Tensor{2,2}((i, k) -> sum(n[j]*𝔸[i, j, k, l]*n[l] for j in 1:2, l in 1:2))
        λ = min(λ, eigmin(Symmetric(Matrix(Ac))))
    end
    return λ
end

const DOGBONE_TIMES = zeros(100_000)   # seconds per Gauss point of the last full update (profiling)
function update_points!(gps, F2s, Q, full, slp, Wfun, p; everywhere=false, continuation=true, nfamilies=1, repair=false, rk...)
    nchunks = 4*Threads.nthreads()
    chunks = collect(Iterators.partition(eachindex(gps), cld(length(gps), nchunks)))
    buffers = get!(() -> Any[build_buffer(slp) for _ in 1:nchunks], DOGBONE_BUFFERS, objectid(slp))
    res = zeros(length(gps))
    @sync for (ic, chunk) in enumerate(chunks)
        Threads.@spawn for q in chunk
            t = time_ns()
            res[q] = update_point!(gps[q], F2s[q], Q, full, slp, buffers[ic], Wfun, p; everywhere, continuation, nfamilies, repair, rk...)
            full && (DOGBONE_TIMES[q] = (time_ns() - t)/1e9)
        end
    end
    return maximum(res)
end

function deformation_gradients!(F2s, m, u)
    q0 = 0
    for cell in CellIterator(m.dh)
        reinit!(m.cv, cell); ue = u[celldofs(cell)]
        for q in 1:getnquadpoints(m.cv)
            F2s[q0 + q] = one(eltype(F2s)) + function_gradient(m.cv, q, ue)
        end
        q0 += getnquadpoints(m.cv)
    end
    return F2s
end

function assemble_dogbone!(K, r, m, gps)
    cv = m.cv; nb = getnbasefunctions(cv); ke = zeros(nb, nb); re = zeros(nb)
    asm = start_assemble(K, r); q0 = 0; Π = 0.0
    for cell in CellIterator(m.dh)
        reinit!(cv, cell); fill!(ke, 0); fill!(re, 0)
        for q in 1:getnquadpoints(cv)
            gp = gps[q0 + q]; dΩ = getdetJdV(cv, q); Π += gp.W*dΩ
            for i in 1:nb
                ∇δu = shape_gradient(cv, q, i); re[i] += (∇δu ⊡ gp.P)*dΩ; ∇δu𝔸 = ∇δu ⊡ gp.𝔸
                for j in 1:nb; ke[i, j] += (∇δu𝔸 ⊡ shape_gradient(cv, q, j))*dΩ; end
            end
        end
        assemble!(asm, celldofs(cell), ke, re)
        q0 += getnquadpoints(cv)
    end
    return Π
end

# H¹ metric ∫ ∇δu ⊡ ∇u dΩ, scaled to the elastic stiffness: the preconditioner of the gradient descent, which needs no
# tangent and therefore also works where the relaxed energy has none (flat transformation plateau)
function assemble_h1(m)
    M = allocate_matrix(m.dh); cv = m.cv; nb = getnbasefunctions(cv); me = zeros(nb, nb)
    asm = start_assemble(M)
    for cell in CellIterator(m.dh)
        reinit!(cv, cell); fill!(me, 0)
        for q in 1:getnquadpoints(cv), i in 1:nb, j in 1:nb
            me[i, j] += (shape_gradient(cv, q, i) ⊡ shape_gradient(cv, q, j))*getdetJdV(cv, q)
        end
        assemble!(asm, celldofs(cell), me)
    end
    return M
end

# `start = (; u, δ)`: begin at the displacements u of the grip displacement δ (e.g. from the output of another run) instead of the unloaded state
function run_dogbone(s::DogboneSetup; start=nothing)
    mkpath(s.outdir)
    m = build_dogbone(s)
    Q = specimen_frame_face(s.axis, s.face)
    slp = s.material === :hroc ? HROC(one(Tensor{2,3}) - 0.3ones(Tensor{2,3}), one(Tensor{2,3}) + 0.3ones(Tensor{2,3});
                                      GLcheck=true, n_convexpoints=s.hroc_points, maxlevel=10) :
          s.material === :unrelaxed ? Unrelaxed() :
          s.material === :elliptic ? cualni_elliptic(; h=s.h) : cualni_planes(; h=s.h)
    p = s.p; Wfun = F -> W_CuAlNi(F, p)
    always = s.search === :always; everywhere = s.search !== :step; cont = s.continuation; dim = s.dim
    nq = getncells(m.grid)*getnquadpoints(m.cv)
    gps = [GaussPoint(dim) for _ in 1:nq]; F2s = [one(Tensor{2,dim}) for _ in 1:nq]
    u = zeros(ndofs(m.dh)); K = allocate_matrix(m.dh); r = zeros(ndofs(m.dh))
    free = setdiff(1:ndofs(m.dh), m.ch.prescribed_dofs)
    Lfree = total_length(s)
    targets = s.unload ? vcat(s.strains, reverse(s.strains)[2:end], 0.0) : s.strains
    hist = (; δ = Float64[], strain = Float64[], stress = Float64[], martensite = Float64[], iterations = Int[], residual = Float64[],
             acoustic = Float64[], nonelliptic = Int[])
    pvd = WriteVTK.paraview_collection(joinpath(s.outdir, s.name))
    @printf("%s: axis %s, face %s, Δw = %.4f GPa, %d cells, %d Gauss points\n", s.name, s.axis, s.face, p.Δw, getncells(m.grid), nq)
    # Selection term (η/2) Δu' Mz Δu, Δu = u - uₙ, with Mz the H¹ metric scaled to the elastic stiffness: on a
    # transformation plateau the relaxed energy is flat in the distribution of martensite, the equilibrium is not unique
    # and Newton wanders in the zero-energy subspace; the term picks the equilibrium closest to the previous step and
    # makes K positive definite. It acts like an added stiffness η·E on the increment, independent of the mesh. (The
    # diagonal variant (η/2) Σ D_i Δu_i², selection = :diagonal, is an L²-type body force η E/h² that grows as the mesh
    # is refined: on 72×8×4 it adds about 2 MPa per 1e-3 mm of grip increment to the reaction.)
    update_points!(gps, F2s, Q, false, slp, Wfun, p; continuation=cont, nfamilies=s.nfamilies, repair=s.repair); assemble_dogbone!(K, r, m, gps)
    D = abs.(diag(K))
    # H¹ metric with the magnitude of the elastic stiffness (shift of the modified Newton, preconditioner of the descent)
    Mz = assemble_h1(m); Mz .*= sum(D[free])/sum(diag(Mz)[free]); apply_zero!(Mz, zeros(ndofs(m.dh)), m.ch)
    CM = cholesky(Symmetric(Mz))
    # η Mz on the sparsity pattern of K (the scaling and apply_zero! drop entries of Mz), for the selection term
    ηMz = copy(K); fill!(nonzeros(ηMz), 0.0); Mrows = rowvals(Mz); Mvals = nonzeros(Mz)
    for j in 1:size(Mz, 2), k in nzrange(Mz, j)
        ηMz[Mrows[k], j] = s.η*Mvals[k]
    end
    function assemble_reg!(K, r, u, un)
        Π = assemble_dogbone!(K, r, m, gps)
        if s.selection === :diagonal
            for i in free
                Π += s.η/2*D[i]*(u[i] - un[i])^2; r[i] += s.η*D[i]*(u[i] - un[i]); K[i, i] += s.η*D[i]
            end
        else
            Δu = u - un; gs = s.η*(Mz*Δu)   # Δu vanishes at the prescribed dofs
            Π += dot(Δu, gs)/2; r[free] .+= gs[free]; nonzeros(K) .+= nonzeros(ηMz)
        end
        return Π
    end
    relative_residual() = norm(r[free])/max(abs(sum(r[m.rightdofs])), 1e-8)
    # L-BFGS two-loop recursion for H r with the initial inverse H₀ = γ M⁻¹ (γ from the newest pair, τ without pairs);
    # r vanishes at the prescribed dofs, so does the direction
    function lbfgs_direction(r, Sm, Ym, τ)
        q = copy(r); k = length(Sm); a = zeros(k); ρ = [1/dot(Ym[i], Sm[i]) for i in 1:k]
        for i in k:-1:1
            a[i] = ρ[i]*dot(Sm[i], q); q .-= a[i] .* Ym[i]
        end
        z = CM \ q
        z .*= k == 0 ? τ : dot(Sm[k], Ym[k])/dot(Ym[k], CM \ Ym[k])
        for i in 1:k
            b = ρ[i]*dot(Ym[i], z); z .+= (a[i] - b) .* Sm[i]
        end
        return z
    end
    # one increment of the grip displacement δ0 → δ1 from the converged state in u, gps
    function solve_step!(u, δ0, δ1)
        tf = tn = ta = tl = 0.0
        un = copy(u); update!(m.ch, δ1); apply!(un, m.ch)
        # predictor: the previous field scaled with the grip displacement, from the unloaded state the homogeneous
        # stretch between the grips (only moving the grip nodes overstrains the elements next to them, which then
        # transform and stay in martensite)
        if δ0 == 0
            apply_analytical!(u, m.dh, :u, x -> Vec{dim}(i -> i == 1 ? δ1*(x[1]/Lfree + 1/2) : 0.0))
        else
            u .*= δ1/δ0
        end
        apply!(u, m.ch)
        its = nn = nd = 0; relres = Inf; μprev = 0.0; τ = 1.0; stagnated = false
        Sm = Vector{Float64}[]; Ym = Vector{Float64}[]   # L-BFGS pairs, cleared after every plane search
        nrounds = s.maxrounds + DOGBONE_REPAIR_CONT[]
        cheap = s.material === :elliptic; planes = !cheap   # does this round search the planes?
        for round in 1:nrounds   # plane search at the start and after convergence (last round of DOGBONE_REPAIR_CONT: light repair)
            empty!(Sm); empty!(Ym)
            deformation_gradients!(F2s, m, u)
            if DOGBONE_REPAIR_CONT[] && round == nrounds
                tf += @elapsed update_points!(gps, F2s, Q, false, slp, Wfun, p; continuation=cont, nfamilies=s.nfamilies, repair_cont=true)
            elseif !planes
                tf += @elapsed update_points!(gps, F2s, Q, false, slp, Wfun, p; continuation=cont, reseed=true)
            else
                tf += @elapsed update_points!(gps, F2s, Q, true, slp, Wfun, p; everywhere, continuation=cont, nfamilies=s.nfamilies, repair=s.repair)
            end
            Π0 = assemble_reg!(K, r, u, un); relres = relative_residual()
            DOGBONE_VERBOSE[] && @printf("    round %d (%s): Π = %.8e  |r|/|f| = %.1e\n", round, planes ? "planes" : "seeds", Π0, relres)
            settled = round > 1 && (relres < s.rtol || stagnated && relres < s.rtol_stag)
            if cheap && settled && !planes && round < nrounds
                planes = true
                continue
            end
            cheap && (planes = false)
            if settled
                (round == nrounds || !DOGBONE_REPAIR_CONT[]) && break
                continue   # converged after the search: on to the light repair
            end
            stagnated = false
            while nn < s.maxit && nd < s.graditers
                its += 1
                apply_zero!(K, r, m.ch)
                t1 = time(); du = r; μ = 0.0
                C = s.solver in (:gradient, :lbfgs) ? nothing : cholesky(Symmetric(K); check=false)
                newton = C !== nothing && (issuccess(C) || s.solver === :newton)
                if newton
                    # Hessian modification: the relaxed tangent is only rank-one convex and the polished laminates are
                    # not always strict minima in their parameters, so K can be indefinite on the plateau. Factor
                    # K + μ M with the smallest μ (from the previous iterate's value) that makes it positive definite;
                    # μ → ∞ is the preconditioned descent.
                    μ = issuccess(C) ? 0.0 : max(μprev/10, 1e-6)
                    while !issuccess(C)
                        C = cholesky(Symmetric(K + μ*Mz); check=false)
                        issuccess(C) || (μ *= 10)
                    end
                    μprev = μ; nn += 1
                    du = -(C \ r)
                else
                    # H¹-preconditioned steepest descent (as GradientDescent in convexified-damage): needs no tangent,
                    # the step length τ adapts from iteration to iteration
                    nd += 1
                    du = s.solver === :lbfgs ? -lbfgs_direction(r, Sm, Ym, τ) : -τ*(CM \ r)
                end
                tl += time() - t1
                r0 = copy(r); slope = dot(r, du)
                # trust region: the largest nodal increment stays below `maxstep`
                dumax = maximum(abs, du); cut = min(1.0, s.maxstep/dumax)
                du .*= cut; slope *= cut
                # backtracking on the energy (Armijo). Every trial starts from the laminates of the current iterate: the
                # points continue their laminate from the last evaluation, and a rejected trial far away would otherwise
                # leave laminates that are worse local minima at the shorter steps (the energy then jumps up along the
                # line). If the Newton direction finds no decrease, the iteration falls back to the descent direction.
                trees = [gp.tree for gp in gps]; fams = [gp.families for gp in gps]; F3s = [gp.F3 for gp in gps]
                function evaluate!(v)
                    for (q, gp) in enumerate(gps); gp.tree = trees[q]; gp.families = fams[q]; gp.F3 = F3s[q]; end
                    deformation_gradients!(F2s, m, v)
                    tn += @elapsed update_points!(gps, F2s, Q, always, slp, Wfun, p; everywhere=always, continuation=cont, nfamilies=s.nfamilies, repair=s.repair)
                    t2 = time(); Π = assemble_reg!(K, r, v, un); ta += time() - t2
                    return Π
                end
                α = 1.0; accepted = true
                while true
                    ut = u + α*du
                    Πt = evaluate!(ut)
                    if Πt ≤ Π0 + 1e-4*α*slope
                        u .= ut; Π0 = Πt; break
                    end
                    if (newton || !isempty(Sm)) && α < 1/64
                        newton = false; nd += 1; empty!(Sm); empty!(Ym)
                        du = -τ*(CM \ r0); slope = dot(r0, du)
                        dumax = maximum(abs, du); cut = min(1.0, s.maxstep/dumax); du .*= cut; slope *= cut
                        α = 1.0; continue
                    end
                    if !newton && α < 1/1024
                        accepted = false; break
                    end
                    α /= 2
                end
                accepted || (Π0 = evaluate!(u))   # restore the state of u
                if s.solver === :lbfgs && accepted
                    sk = α*du; yk = r - r0; yk[m.ch.prescribed_dofs] .= 0
                    if dot(sk, yk) > 1e-12*norm(sk)*norm(yk)   # curvature condition (the energy is not convex)
                        push!(Sm, sk); push!(Ym, yk)
                        length(Sm) > s.lbfgsmem && (popfirst!(Sm); popfirst!(Ym))
                    end
                end
                newton || (τ = clamp(α == 1 && cut == 1 ? 2τ : α*cut*τ, 1e-3, 1e3))
                relres = relative_residual()
                DOGBONE_VERBOSE[] && @printf("      it %2d %s α = %.3f  Π = %.10e  |r|/|f| = %.2e  max|du| = %.2e%s\n", its,
                                             newton ? "N" : "G", α, Π0, relres, dumax, newton ? (μ > 0 ? @sprintf("  (μ = %.0e)", μ) : "") : @sprintf("  (τ = %.2e)", τ))
                stagnated = !accepted && relres < s.rtol_stag
                (relres < s.rtol || !accepted) && break
            end
        end
        return relres < s.rtol || stagnated, its, relres, (tf, tn, ta, tl)
    end
    # grip-displacement control (the crosshead in the experiment) with step cutting: an increment that does not
    # converge within `maxit` iterations is undone and halved, down to `mincut` of the nominal increment
    δ = 0.0; step = 0
    start === nothing || (u .= start.u; δ = start.δ*(1 - 1e-8))   # so that an increment to the same δ is still solved
    for δt in Lfree .* targets
        Δn = δt - δ; Δ = Δn
        while abs(δt - δ) > 1e-12
            δ1 = abs(δt - δ) ≤ abs(Δ) + 1e-12 ? δt : δ + Δ
            u0 = copy(u); gps0 = deepcopy(gps)
            t0 = time()
            converged, its, relres, timing = solve_step!(u, δ, δ1)
            if !converged && abs(Δ) > s.mincut*abs(Δn) + 1e-12
                u .= u0; gps .= gps0; Δ /= 2
                @printf("    δ = %.4f mm: |r|/|f| = %.1e after %d its, halving the increment to %.5f mm (%.1f s)\n", δ1, relres, its, Δ, time() - t0)
                continue
            end
            δ = δ1; step += 1
            deformation_gradients!(F2s, m, u); update_points!(gps, F2s, Q, always, slp, Wfun, p; everywhere=always, continuation=cont, nfamilies=s.nfamilies, repair=s.repair)
            assemble_dogbone!(K, r, m, gps)
            force = sum(r[m.rightdofs])*(s.symmetric ? 2 : 1)  # GPa mm² (dim = 3), per unit thickness GPa mm (dim = 2)
            ue = evaluate_at_points(m.ext, m.dh, u, :u); strain = (ue[2][1] - ue[1][1])/m.Lext
            stress = 1e3*force/(s.Wgauge*(dim == 3 ? s.thickness : 1.0))   # MPa
            mart = sum(gp.martensite for gp in gps)/nq
            push!(hist.δ, δ); push!(hist.strain, strain); push!(hist.stress, stress); push!(hist.martensite, mart)
            push!(hist.iterations, its); push!(hist.residual, relres)
            ac = zeros(nq); Threads.@threads for q in 1:nq; ac[q] = min_acoustic(gps[q].𝔸); end
            push!(hist.acoustic, minimum(ac)); push!(hist.nonelliptic, count(<(0), ac))
            @printf("  step %3d δ = %.4f mm  ε_ext = %.5f  σ = %7.2f MPa  martensite %.3f  its %2d  |r|/|f| = %.1e%s  %.1f s  (%d non-elliptic, %d below %.0e, min %.2g)\n",
                    step, δ, strain, stress, mart, its, relres, converged ? "" : " (not converged)", time() - t0,
                    hist.nonelliptic[end], count(<(REPAIR_TOL), ac), REPAIR_TOL, hist.acoustic[end])
            tw = @elapsed write_dogbone_step(pvd, m, s, step, u, gps, δ, strain, stress; residual = relres, converged)
            DOGBONE_VERBOSE[] && @printf("      time: full search %.1f s, evaluations %.1f s, assembly %.1f s, solves %.1f s, output %.1f s\n", timing..., tw)
            converged && (Δ = sign(Δn)*min(2abs(Δ), abs(Δn)))
        end
    end
    WriteVTK.vtk_save(pvd)
    DOGBONE_STATE[] = (; m, Q, slp, Wfun, gps, F2s, u)
    jldsave(joinpath(s.outdir, s.name * "_history.jld2"); hist..., axis = s.axis, face = s.face, Δw = p.Δw)
    return hist
end

function write_dogbone_step(pvd, m, s, step, u, gps, δ, strain, stress; residual = NaN, converged = true)
    nqp = getnquadpoints(m.cv); nc = getncells(m.grid)
    cellavg(f) = [sum(f(gps[(c - 1)*nqp + q]) for q in 1:nqp)/nqp for c in 1:nc]
    VTKGridFile(joinpath(s.outdir, @sprintf("%s_step%03d", s.name, step)), m.dh) do vtk
        write_solution(vtk, m.dh, u)
        write_cell_data(vtk, cellavg(gp -> gp.martensite), "martensite")
        write_cell_data(vtk, cellavg(gp -> 1e3*gp.P[1, 1]), "P_xx_MPa")
        write_cell_data(vtk, cellavg(gp -> 1e3*gp.W), "W_MPa")
        s.dim == 2 && write_cell_data(vtk, cellavg(gp -> gp.F3[3]), "F_zz")
        pvd[step] = vtk
    end
    # per quadrature point (cell by cell, in quadrature-rule order) for quadrature-point plots
    jldsave(joinpath(s.outdir, @sprintf("%s_step%03d.jld2", s.name, step)); u, δ, strain, stress, residual, converged,
            martensite = [gp.martensite for gp in gps], W = [gp.W for gp in gps])
end

# Export of the final state of the last run (DOGBONE_STATE) for the microstructure figure (figures.jl): per Gauss point
# the reference position X, F, the von Mises stress of the Cauchy stress (MPa) and the martensite fraction, and the
# laminate of every transformed point as heap index => (; F, ξ, leaf, well) in the specimen frame (F = Q' F_crystal Q).
function export_final_state(path, s::DogboneSetup)
    st = DOGBONE_STATE[]; m = st.m; Q = st.Q; gps = st.gps; p = s.p
    nqp = getnquadpoints(m.cv); N = length(gps)
    X = Vector{Vec{3,Float64}}(undef, N); F = Vector{Tensor{2,3,Float64,9}}(undef, N)
    for cc in CellIterator(m.dh)
        reinit!(m.cv, cc); c = cellid(cc); xs = getcoordinates(cc); ue = st.u[celldofs(cc)]
        for q in 1:nqp
            k = (c - 1)*nqp + q
            X[k] = spatial_coordinate(m.cv, q, xs); F[k] = one(Tensor{2,3}) + function_gradient(m.cv, q, ue)
        end
    end
    vm = map(1:N) do k
        σ = gps[k].P ⋅ F[k]' / det(F[k]); sd = dev(symmetric(σ)); 1e3*sqrt(1.5*(sd ⊡ sd))
    end
    f = [gp.martensite for gp in gps]
    trees = Dict{Int,Any}()
    for k in 1:N
        bt = gps[k].tree; (bt === nothing || f[k] < 1e-3) && continue
        nodes = Dict{Int,Any}()
        walk(i) = (nd = bt.nodes[i]; leaf = !NR.haschildren(bt, i);
                   nodes[i] = (F = Matrix(Q' ⋅ nd.F ⋅ Q), ξ = nd.ξ, leaf, well = leaf ? well_index(nd.F, p) : -1);
                   leaf || (walk(2i); walk(2i + 1)))
        walk(1); trees[k] = nodes
    end
    jldsave(path; X, F = [Matrix(x) for x in F], vm, f, trees, u = st.u)
    return path
end

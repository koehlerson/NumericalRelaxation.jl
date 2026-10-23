# Spherical indentation of a Cu-Al-Ni single crystal, after the finite-element example of
# Aubry, Fago & Ortiz, CMAME 192 (2003), Sec. 6: quarter of a 20 mm cube, indenter radius 15 mm,
# frictionless contact by a penalty, base fully supported, depths up to 0.4 mm. The relaxed run
# replaces W at every Gauss point by the shared-line plane convexification with the Ball–James
# microstructure catalogue (NumericalRelaxation.SharedLinePlanes); the unrelaxed run uses W itself.
using Ferrite, Tensors, NumericalRelaxation, JLD2, SparseArrays, LinearAlgebra, Printf
const WriteVTK = Ferrite.WriteVTK

include(joinpath(@__DIR__, "material.jl"))

Base.@kwdef struct IndentationSetup
    L::Float64 = 20.0              # quarter-domain edge length (mm)
    nel::Int = 10                  # elements per direction
    grading::Float64 = 2.0         # mesh grading towards the indenter (x = y = 0, z = L)
    R::Float64 = 15.0              # indenter radius (mm)
    κ::Float64 = 1e3               # contact penalty (GPa/mm)
    depths::Vector{Float64} = vcat(range(0.025, 0.4; step=0.025), range(0.35, 0.0; step=-0.05))
    material::CuAlNiParameters = CuAlNiParameters()
    relaxed::Bool = true
    h::Float64 = 0.015             # plane grid spacing
    Lplane::Float64 = 0.3          # plane half-width
    maxit::Int = 60
    rtol::Float64 = 1e-4           # |r| / |contact force|
    stagnation_rtol::Float64 = 1e-2  # accepted when the energy no longer changes
    verify_rounds::Int = 2
    verbose::Bool = false
    outdir::String = joinpath(@__DIR__, "output")
    name::String = relaxed ? "relaxed" : "unrelaxed"
end

# --- material point state -------------------------------------------------------------------------
mutable struct MaterialPoint
    F::Tensor{2,3,Float64,9}
    P::Tensor{2,3,Float64,9}
    𝔸::Tensor{4,3,Float64,81}
    W::Float64
    planes::Vector{Int}                      # catalogue planes of the current laminate
    tree::BinaryLaminationTree{3,Float64,9}
end
MaterialPoint() = MaterialPoint(one(Tensor{2,3}), zero(Tensor{2,3}), zero(Tensor{4,3}), 0.0, Int[],
                                BinaryLaminationTree(one(Tensor{2,3}), 0.0, 1.0, 1))

single_node_tree(F, W) = BinaryLaminationTree(F, W, 1.0, 1)

# energy of a laminate tree without derivatives
function tree_energy(bt, W, i=1)
    NumericalRelaxation.isleaf(bt, i) && return W(bt.nodes[i].F)
    ξ = bt.nodes[2i+1].ξ
    return ξ*tree_energy(bt, W, 2i+1) + (1 - ξ)*tree_energy(bt, W, 2i)
end

# leaves with absolute volume fractions
function leaves(bt, i=1, w=1.0, out=Tuple{Int,Float64}[])
    if NumericalRelaxation.isleaf(bt, i)
        push!(out, (i, w))
    else
        leaves(bt, 2i, w*bt.nodes[2i].ξ, out); leaves(bt, 2i+1, w*bt.nodes[2i+1].ξ, out)
    end
    return out
end
laminate_order(bt) = maximum(floor(Int, log2(i)) for (i, _) in leaves(bt))

# evaluate all material points; mode ∈ (:unrelaxed, :restricted, :full); energy_only skips derivatives
const PLANE_BUFFERS = Dict{UInt,Vector{Any}}()   # persistent per-chunk buffers, keyed by strategy

function update_material!(mps, Fs, mode, slp, Wfun; energy_only=false)
    nchunks = 4*Threads.nthreads()
    chunks = collect(Iterators.partition(eachindex(mps), cld(length(mps), nchunks)))
    buffers = get!(() -> Any[build_buffer(slp) for _ in 1:nchunks], PLANE_BUFFERS, objectid(slp))
    @sync for (ic, chunk) in enumerate(chunks)
        Threads.@spawn begin
            buffer = buffers[ic]
            for q in chunk
                mp = mps[q]; F = Fs[q]
                if mode == :unrelaxed
                    bt = single_node_tree(F, 0.0)
                else
                    bt = convexify(slp, buffer, Wfun, F; planes = mode == :full ? nothing : mp.planes)
                    mode == :full && (mp.planes = copy(buffer.active))
                end
                if energy_only
                    mp.W = tree_energy(bt, Wfun)
                else
                    mp.𝔸, mp.P, mp.W = NumericalRelaxation.eval(bt, Wfun)
                    mp.F = F; mp.tree = bt
                end
            end
        end
    end
end

# --- finite elements ------------------------------------------------------------------------------
struct Model
    grid; dh; cv; ch; qpoints
    topnodes::Vector{Int}; topdofs::Vector{NTuple{3,Int}}; toparea::Vector{Float64}
end

function build_model(s::IndentationSetup)
    L = s.L
    grid = generate_grid(Hexahedron, (s.nel, s.nel, s.nel), Vec((0.0, 0.0, 0.0)), Vec((L, L, L)))
    p = s.grading
    transform_coordinates!(grid, x -> Vec((L*(x[1]/L)^p, L*(x[2]/L)^p, L - L*(1 - x[3]/L)^p)))
    ip = Lagrange{RefHexahedron,1}()^3
    qr = QuadratureRule{RefHexahedron}(2)
    cv = CellValues(qr, ip)
    dh = DofHandler(grid); add!(dh, :u, ip); close!(dh)
    ch = ConstraintHandler(dh)
    add!(ch, Dirichlet(:u, getfacetset(grid, "left"), (x, t) -> 0.0, [1]))     # symmetry x = 0
    add!(ch, Dirichlet(:u, getfacetset(grid, "front"), (x, t) -> 0.0, [2]))    # symmetry y = 0
    add!(ch, Dirichlet(:u, getfacetset(grid, "bottom"), (x, t) -> zero(Vec{3}), [1, 2, 3]))
    close!(ch); update!(ch, 0.0)

    # node -> dofs (vector Lagrange: dofs interleaved per node)
    nodedofs = Dict{Int,NTuple{3,Int}}()
    for cell in CellIterator(dh)
        cd = celldofs(cell)
        for (a, n) in enumerate(getnodes(cell))
            nodedofs[n] = (cd[3a-2], cd[3a-1], cd[3a])
        end
    end
    # tributary areas of the top face nodes
    area = Dict{Int,Float64}()
    for fi in getfacetset(grid, "top")
        nodes = Ferrite.facets(getcells(grid, fi.idx[1]))[fi.idx[2]]
        X = [get_node_coordinate(grid, n) for n in nodes]
        A = norm((X[3] - X[1]) × (X[4] - X[2]))/2
        for n in nodes
            area[n] = get(area, n, 0.0) + A/4
        end
    end
    topnodes = sort(collect(keys(area)))
    # reference positions of all quadrature points (for output)
    qpoints = Vec{3,Float64}[]
    for cell in CellIterator(dh)
        reinit!(cv, cell)
        x = getcoordinates(cell)
        for q in 1:getnquadpoints(cv)
            push!(qpoints, spatial_coordinate(cv, q, x))
        end
    end
    return Model(grid, dh, cv, ch, qpoints, topnodes, [nodedofs[n] for n in topnodes], [area[n] for n in topnodes])
end

function deformation_gradients!(Fs, model, u)
    cv = model.cv; q0 = 0
    for cell in CellIterator(model.dh)
        reinit!(cv, cell)
        ue = u[celldofs(cell)]
        for q in 1:getnquadpoints(cv)
            Fs[q0 + q] = one(Tensor{2,3}) + function_gradient(cv, q, ue)
        end
        q0 += getnquadpoints(cv)
    end
    return Fs
end

# frictionless penalty contact with a rigid sphere centred at (0, 0, L + R − d)
function contact(model, s, u, d; assemble=nothing)
    c = Vec((0.0, 0.0, s.L + s.R - d))
    energy = 0.0; force = 0.0; fc = zeros(length(u))
    for (k, n) in enumerate(model.topnodes)
        dofs = model.topdofs[k]
        x = get_node_coordinate(model.grid, n) + Vec(ntuple(i -> u[dofs[i]], 3))
        r = norm(x - c); pen = s.R - r
        pen ≤ 0 && continue
        kn = s.κ*model.toparea[k]; nrm = (x - c)/r
        energy += kn*pen^2/2
        f = kn*pen*nrm                 # force on the body
        force += f[3]
        for i in 1:3
            fc[dofs[i]] += f[i]
        end
        if assemble !== nothing
            Kc = kn*(nrm ⊗ nrm - (pen/r)*(one(Tensor{2,3}) - nrm ⊗ nrm))
            for i in 1:3, j in 1:3
                assemble[dofs[i], dofs[j]] += Kc[i, j]
            end
        end
    end
    return energy, -force, fc        # indentation force > 0 pushes the indenter up
end

function assemble_system!(K, r, model, mps)
    cv = model.cv; nb = getnbasefunctions(cv)
    ke = zeros(nb, nb); re = zeros(nb)
    asm = start_assemble(K, r); q0 = 0; Π = 0.0
    for cell in CellIterator(model.dh)
        reinit!(cv, cell); fill!(ke, 0); fill!(re, 0)
        for q in 1:getnquadpoints(cv)
            mp = mps[q0 + q]; dΩ = getdetJdV(cv, q)
            Π += mp.W*dΩ
            for i in 1:nb
                ∇δu = shape_gradient(cv, q, i)
                re[i] += (∇δu ⊡ mp.P)*dΩ
                ∇δu𝔸 = ∇δu ⊡ mp.𝔸
                for j in 1:nb
                    ke[i, j] += (∇δu𝔸 ⊡ shape_gradient(cv, q, j))*dΩ
                end
            end
        end
        assemble!(asm, celldofs(cell), ke, re)
        q0 += getnquadpoints(cv)
    end
    return Π
end

function total_energy(model, mps)
    cv = model.cv; q0 = 0; Π = 0.0
    for cell in CellIterator(model.dh)
        reinit!(cv, cell)
        for q in 1:getnquadpoints(cv)
            Π += mps[q0 + q].W*getdetJdV(cv, q)
        end
        q0 += getnquadpoints(cv)
    end
    return Π
end

# --- output ---------------------------------------------------------------------------------------
cauchy(F, P) = symmetric(P ⋅ F')/det(F)
von_mises(σ) = (s = dev(σ); sqrt(3/2*(s ⊡ s)))

function material_point_data(mps, p::CuAlNiParameters, Wfun)
    nq = length(mps)
    fractions = zeros(7, nq); order = zeros(Int, nq); Wun = zeros(nq)
    tree_offsets = [1]; tree_heap = Int[]; tree_F = Float64[]; tree_ξ = Float64[]
    tree_leaf = Bool[]; tree_well = Int[]; tree_W = Float64[]
    Fstack = Array{Float64}(undef, 3, 3, nq); Pstack = similar(Fstack); σstack = similar(Fstack)
    for (q, mp) in enumerate(mps)
        Wun[q] = Wfun(mp.F)
        for (i, w) in leaves(mp.tree)
            fractions[well_index(mp.tree.nodes[i].F, p) + 1, q] += w
        end
        order[q] = laminate_order(mp.tree)
        Fstack[:, :, q] = Matrix(mp.F); Pstack[:, :, q] = Matrix(mp.P); σstack[:, :, q] = Matrix(cauchy(mp.F, mp.P))
        idx = findall(mp.tree.active)
        for i in idx
            node = mp.tree.nodes[i]
            push!(tree_heap, i); append!(tree_F, vec(Matrix(node.F))); push!(tree_ξ, node.ξ)
            leaf = NumericalRelaxation.isleaf(mp.tree, i)
            push!(tree_leaf, leaf); push!(tree_well, leaf ? well_index(node.F, p) : -1); push!(tree_W, leaf ? Wfun(node.F) : NaN)
        end
        push!(tree_offsets, length(tree_heap) + 1)
    end
    return (; fractions, order, Wun, F=Fstack, P=Pstack, σ=σstack,
              laminate=(; offsets=tree_offsets, heap_index=tree_heap, F=reshape(tree_F, 3, 3, :), ξ=tree_ξ, isleaf=tree_leaf, well=tree_well, W=tree_W))
end

function write_step(pvd, model, s, step, d, force, u, mps, Wfun)
    data = material_point_data(mps, s.material, Wfun)
    nqp = getnquadpoints(model.cv); ncells = getncells(model.grid)
    cellavg(v) = [sum(v[(c-1)*nqp+1:c*nqp])/nqp for c in 1:ncells]
    cellavg_rows(M) = reduce(hcat, [vec(sum(M[:, (c-1)*nqp+1:c*nqp]; dims=2))/nqp for c in 1:ncells])
    σ = [Tensor{2,3}(data.σ[:, :, q]) for q in eachindex(mps)]
    base = joinpath(s.outdir, @sprintf("%s_step%03d", s.name, step))
    VTKGridFile(base, model.dh) do vtk
        write_solution(vtk, model.dh, u)
        write_cell_data(vtk, cellavg([mp.W for mp in mps]), "W_relaxed")
        write_cell_data(vtk, cellavg(data.Wun), "W_unrelaxed")
        write_cell_data(vtk, cellavg([von_mises(x) for x in σ]), "von_Mises")
        write_cell_data(vtk, cellavg([x[3, 3] for x in σ]), "sigma_zz")
        write_cell_data(vtk, cellavg_rows(reshape(data.σ, 9, :)), "cauchy_stress")
        write_cell_data(vtk, cellavg_rows(reshape(data.F, 9, :)), "deformation_gradient")
        write_cell_data(vtk, cellavg(Float64.(data.order)), "laminate_order")
        write_cell_data(vtk, cellavg(1 .- data.fractions[1, :]), "martensite_fraction")
        for m in 0:6
            write_cell_data(vtk, cellavg(data.fractions[m+1, :]), m == 0 ? "fraction_austenite" : "fraction_variant$m")
        end
        pvd[step] = vtk
    end
    jldsave(base * ".jld2"; depth=d, force, u, nodes=reduce(hcat, [Vector(get_node_coordinate(n)) for n in getnodes(model.grid)]),
            cells=reduce(hcat, [collect(c.nodes) for c in getcells(model.grid)]), qpoints=reduce(hcat, Vector.(model.qpoints)),
            W_relaxed=[mp.W for mp in mps], W_unrelaxed=data.Wun, F=data.F, P=data.P, cauchy=data.σ,
            phase_fractions=data.fractions, phase_names=["austenite"; ["variant $m" for m in 1:6]],
            laminate_order=data.order, laminate=data.laminate)
end

# --- solver ---------------------------------------------------------------------------------------
function run_indentation(s::IndentationSetup)
    mkpath(s.outdir)
    model = build_model(s)
    p = s.material
    Wfun = F -> W_CuAlNi(F, p)
    catalogue = microstructure_catalogue(collect(CuAlNi_U); reference=false, rotated=true)
    I3 = one(Tensor{2,3})
    slp = SharedLinePlanes(I3 - 1.0*ones(Tensor{2,3}), I3 + 1.0*ones(Tensor{2,3}); planes=catalogue, L=s.Lplane, h=s.h, GLcheck=true)
    nq = length(model.qpoints)
    mps = [MaterialPoint() for _ in 1:nq]; Fs = [one(Tensor{2,3}) for _ in 1:nq]
    u = zeros(ndofs(model.dh)); K = allocate_matrix(model.dh); r = zeros(ndofs(model.dh))
    free = setdiff(1:ndofs(model.dh), model.ch.prescribed_dofs)
    history = (; depth=Float64[], force=Float64[], energy=Float64[], iterations=Int[], residual=Float64[], status=String[], time=Float64[])
    pvd = WriteVTK.paraview_collection(joinpath(s.outdir, s.name))
    mode_full = s.relaxed ? :full : :unrelaxed
    mode_iter = s.relaxed ? :restricted : :unrelaxed
    @printf("%s: %d cells, %d Gauss points, %d dofs, %d catalogue planes\n", s.name, getncells(model.grid), nq, ndofs(model.dh), length(catalogue.planes))

    for (step, d) in enumerate(s.depths)
        t0 = time(); its = 0; status = "not converged"; relres = Inf
        deformation_gradients!(Fs, model, u)
        update_material!(mps, Fs, mode_full, slp, Wfun)
        for round in 0:s.verify_rounds
            Πprev = Inf; flat = 0
            for it in 1:s.maxit
                its += 1
                Kc = spzeros(ndofs(model.dh), ndofs(model.dh))
                Π = assemble_system!(K, r, model, mps)
                Πc, _, fc = contact(model, s, u, d; assemble=Kc)
                r .-= fc; Ktot = K + Kc
                res = norm(r[free]); scale = max(norm(fc), 1e-6)
                s.verbose && @printf("      it %3d  |r| = %.3e  |r|/|f_c| = %.3e  Π = %.6e\n", its, res, res/scale, Π + Πc)
                relres = res/scale
                flat = abs(Πprev - (Π + Πc)) ≤ 1e-12*max(abs(Π + Πc), 1.0) ? flat + 1 : 0
                Πprev = Π + Πc
                if relres ≤ s.rtol
                    status = "converged"; break
                elseif flat ≥ 3 && relres ≤ s.stagnation_rtol
                    status = "stagnated"; break
                end
                status = "not converged"
                Δu = zeros(length(u))
                apply_zero!(Ktot, r, model.ch)
                Δu = -(Ktot \ r)
                # backtracking on the total energy with an Armijo condition
                Π0 = Π + Πc; slope = dot(r, Δu); α = 1.0; accepted = false
                for _ in 1:12
                    ut = u + α*Δu
                    deformation_gradients!(Fs, model, ut)
                    update_material!(mps, Fs, mode_iter, slp, Wfun; energy_only=true)
                    Πt = total_energy(model, mps) + contact(model, s, ut, d)[1]
                    if Πt ≤ Π0 + 1e-4*α*slope || α < 1e-3
                        u .= ut; accepted = true; break
                    end
                    α /= 2
                end
                deformation_gradients!(Fs, model, u)
                update_material!(mps, Fs, mode_iter, slp, Wfun)
            end
            (!s.relaxed || round == s.verify_rounds) && break
            # verification: a full catalogue search at the equilibrium must not find lower laminates
            Wold = [mp.W for mp in mps]
            update_material!(mps, Fs, :full, slp, Wfun)
            drop = maximum(Wold .- [mp.W for mp in mps])
            drop ≤ 1e-8 && break
            @printf("    verification round %d: full search lowered the energy by up to %.2e, iterating again\n", round + 1, drop)
        end
        Π = total_energy(model, mps); Πc, force, _ = contact(model, s, u, d)
        push!(history.depth, d); push!(history.force, 4*force); push!(history.energy, 4*(Π + Πc))
        push!(history.iterations, its); push!(history.residual, relres); push!(history.status, status); push!(history.time, time() - t0)
        @printf("  step %2d  d = %.3f mm  force (full specimen) = %.4e kN  energy = %.4e  its = %d  |r|/|f| = %.1e %s  %.1f s\n",
                step, d, 4*force, 4*(Π + Πc), its, relres, status, time() - t0)
        write_step(pvd, model, s, step, d, 4*force, u, mps, Wfun)
    end
    WriteVTK.vtk_save(pvd)
    jldsave(joinpath(s.outdir, "$(s.name)_history.jld2"); history...)
    return history, model, u, mps
end

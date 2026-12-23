# Laminate microstructure at selected Gauss points, drawn as in the insets of Aubry, Fago & Ortiz (2003), Fig. 8.
# Following convexified-damage/scripts/treeviz.jl: the laminate tree is laid out on a unit-cube RVE with a chosen
# period (ε at the root, shrinking by `ratio` per level), every RVE cell takes the deformation gradient and well of the
# leaf its barycentre falls into, and the piecewise constant field F is L2-projected onto a continuous displacement,
# ∫ ∇δu : ∇u dV = ∫ ∇δu : (F - I) dV, with one corner fixed. The RVE then shows the macroscopic deformation of the
# Gauss point together with the layering. Writes one VTU per RVE, the trees of the sampling points
# (laminate_insets/afo_inset_trees.jld2) and afo_fig8_insets.pdf/.tex.
# The cubes are drawn as in the dog-bone figures (GLMakie, `rve_png` in examples/shield_dogbone/figures.jl: deformed,
# displacement ×4, L2-projection mesh on 24³ cells). The period is longer than the paper default (root 0.5, ratio 0.4):
# root 0.8, ratio 0.5, so that the twins of the two-level laminates span at least two cells. This environment has no
# GLMakie, so the PNGs are rendered in the viz environment from the tree file and composed here:
#   1. julia --project=examples/cualni_indentation examples/cualni_indentation/laminate_insets.jl   (writes the trees)
#   2. in julia --project=examples/shield_dogbone/viz:  include("examples/shield_dogbone/figures.jl");
#      render_rve_trees("examples/cualni_indentation/<output>/laminate_insets/afo_inset_trees.jld2")
#   3. rerun step 1, which now finds the PNGs and writes the figure.
# The trees are in the frame of the indentation model (x, y, z = cube axes of the crystal), which is also the RVE frame.
include(joinpath(@__DIR__, "compare_afo.jl"))

# --- laminate layout on the RVE -------------------------------------------------------------------
# leaf (F, well) at reference position X: at every split, layers of normal n with period ε, the child 2i+1 taking
# the fraction ξ of each period
function laminate_leaf(nodes, X; ε=0.5, ratio=0.25, i=1)
    nd = nodes[i]
    nd.leaf && return nd.F, nd.well
    n, _ = interface(nodes, i)
    z = dot(X, n)/ε; z -= floor(z)
    return laminate_leaf(nodes, X; ε=ε*ratio, ratio, i = z < nodes[2i+1].ξ ? 2i+1 : 2i)
end

function laminate_rve(nodes; N=40, ε=0.5, ratio=0.25)
    grid = generate_grid(Hexahedron, (N, N, N), zero(Vec{3}), Vec((1.0, 1.0, 1.0)))
    ip = Lagrange{RefHexahedron,1}()^3
    cv = CellValues(QuadratureRule{RefHexahedron}(2), ip)
    dh = DofHandler(grid); add!(dh, :u, ip); close!(dh)
    addnodeset!(grid, "corner", x -> norm(x) < 1e-12)
    ch = ConstraintHandler(dh)
    add!(ch, Dirichlet(:u, getnodeset(grid, "corner"), (x, t) -> zero(Vec{3}), [1, 2, 3]))
    close!(ch); update!(ch, 0.0)
    K = allocate_matrix(dh); f = zeros(ndofs(dh))
    nb = getnbasefunctions(cv); Ke = zeros(nb, nb); fe = zeros(nb)
    wells = zeros(Int, getncells(grid)); Fcell = Vector{Tensor{2,3,Float64,9}}(undef, getncells(grid))
    assembler = start_assemble(K, f)
    for (c, cell) in enumerate(CellIterator(dh))
        X = getcoordinates(cell)
        F, well = laminate_leaf(nodes, sum(X)/length(X); ε, ratio)
        H = Tensor{2,3}(F) - one(Tensor{2,3})
        wells[c] = well; Fcell[c] = Tensor{2,3}(F)
        reinit!(cv, cell)
        fill!(Ke, 0); fill!(fe, 0)
        for q in 1:getnquadpoints(cv)
            dΩ = getdetJdV(cv, q)
            for i in 1:nb
                ∇δu = shape_gradient(cv, q, i)
                fe[i] += (∇δu ⊡ H)*dΩ
                for j in 1:nb
                    Ke[i, j] += (∇δu ⊡ shape_gradient(cv, q, j))*dΩ
                end
            end
        end
        assemble!(assembler, celldofs(cell), Ke, fe)
    end
    apply!(K, f, ch)
    u = cholesky(Symmetric(K))\f
    return (; grid, dh, u, wells, F=Fcell, N)
end

function write_rve(path, rve)
    VTKGridFile(path, rve.dh) do vtk
        write_solution(vtk, rve.dh, rve.u)
        write_cell_data(vtk, Float64.(rve.wells), "well")
        write_cell_data(vtk, reduce(hcat, [vec(Matrix(F)) for F in rve.F]), "deformation_gradient")
    end
end

# phase colours of the paper (the discrete well palette, also WELL_COLORS in shield_dogbone/figures.jl)
const well_rgb = well_fill

# --- sampling points: the section Gauss points closest to the three insets of AFO Fig. 8, read off the figure as
# (distance from the indenter axis, depth below the top surface) in mm; listed left to right as drawn
const afo_inset_points = Dict(0.15 => ((3.9, 0.5), (2.7, 3.0), (0.45, 1.9)), 0.375 => ((3.9, 0.8), (2.8, 3.3), (0.4, 2.3)))
# (the closest point that carries a laminate; the closest point overall when none is laminated)
function pick_samples(pts, d)
    map(afo_inset_points[d]) do (x, depth)
        dist = hypot.(pts.x .- x, (20 .- pts.z) .- depth)
        laminated = findall(>(0), pts.order)
        isempty(laminated) ? argmin(dist) : laminated[argmin(dist[laminated])]
    end
end

insetdir = joinpath(outdir, "laminate_insets"); mkpath(insetdir)
# RVE layout of the cubes (passed to rve_png through the tree file): N cells per edge, root period ε, ratio per level
const inset_N, inset_ε, inset_ratio = 24, 0.8, 0.5
# phase fractions of a laminate, e.g. "A 0.86, V3 0.10, V6 0.04"
function phase_label(nodes)
    fr = zeros(7)
    walk(i, w) = (nd = nodes[i]; nd.leaf ? (fr[nd.well + 1] += w) : (walk(2i, w*nodes[2i].ξ); walk(2i + 1, w*nodes[2i + 1].ξ)))
    walk(1, 1.0)
    return join([(w == 0 ? "A" : "V$w") * @sprintf(" %.2f", fr[w + 1]) for w in 0:6 if fr[w + 1] > 5e-3], ", ")
end
trees = Dict{String,Any}(); rows = Any[]; label = 0
for d in (0.15, 0.375)
    local stepr, pts = samples[d]
    step_depth[] = d
    pr, _ = section(stepr)
    picks = map(pick_samples(pts, d)) do k
        global label += 1
        q = pts.q[k]; nodes = laminate_nodes(stepr, q)
        name = @sprintf("rve_d%04d_q%05d", round(Int, 1000d), q)
        trees[name] = nodes
        write_rve(joinpath(insetdir, name), laminate_rve(nodes; N=inset_N, ε=inset_ε, ratio=inset_ratio))
        phases, normals = describe_laminate(stepr, q)
        @printf("(%d) d = %.3f mm, Gauss point %d at x = %.2f, z = %.2f mm: %s; normals %s\n", label, d, q, pts.x[k], pts.z[k], phases, normals)
        (; label, k, name, phases = phase_label(nodes))
    end
    push!(rows, (; d, pr, pts, picks))
end
jldsave(joinpath(insetdir, "afo_inset_trees.jld2"); trees, layout = (; N = inset_N, ε = inset_ε, ratio = inset_ratio))

# One row per depth: the relaxed section (energy density in five turbo bands, laminate rank; horizontal colour bar
# below) and the three cubes to its right, numbered as their Gauss points in the section. Common legend below.
pngs = [joinpath(insetdir, pk.name * ".png") for r in rows for pk in r.picks]
if all(isfile, pngs)
    sec_w, cube_w, gap, row_h = 4.5, 3.15, 0.1, 7.4     # cm: section (axis box), cube image, gap between cubes, row pitch
    x0 = sec_w + 0.4                                    # left edge of the first cube
    fig = TikzPicture()
    for (j, r) in enumerate(rows)
        y = -(j - 1)*row_h
        ax = section_axis("\$d = $(r.d)\$\\,mm", r.pr, r.pr.c, r.pts, [("rank $k", i -> r.pts.rank[i] == k, rank_marks[min(k, 4)+1]) for k in sort(unique(r.pts.rank))];
                          legend=false)
        delete!(ax.options, "width"); delete!(ax.options, "colorbar style")
        ax.options["scale only axis"] = nothing; ax.options["width"] = "$(sec_w)cm"
        ax.options["clip mode"] = "individual"; ax.options["at"] = "{(0,$(y)cm)}"
        ax.options["colorbar horizontal"] = nothing
        ax.options["colorbar style"] = "{xtick={$(join(maximum(r.pr.c) .* (0:5) ./ 5, ","))}, xticklabels={$(join(round.(Int, maximum(r.pr.c) .* (0:5) ./ 5), ","))}, xticklabel style={font=\\footnotesize, /pgf/number format/1000 sep={}}, " *
                                       "xlabel={\$W\$ (MPa)}, xlabel style={font=\\footnotesize}, height=0.22cm, xmajorgrids=false, ymajorgrids=false}"
        for pk in r.picks
            push!(ax, "\\node[circle, draw=black, fill=white, inner sep=0.6pt, font=\\scriptsize\\bfseries] at (axis cs:$(r.pts.x[pk.k]),$(r.pts.z[pk.k])) {$(pk.label)};")
        end
        push!(fig, ax)
        for (s, pk) in enumerate(r.picks)
            x = x0 + (s - 1)*(cube_w + gap) + cube_w/2
            push!(fig, "\\node[inner sep=0pt] (cube$(pk.label)) at ($(x)cm,$(y + 0.55sec_w)cm) " *
                       "{\\includegraphics[width=$(cube_w)cm]{figures/curves/afo_rve/$(pk.name).png}};")
            push!(fig, "\\node[anchor=north, font=\\scriptsize, align=center, text width=$(cube_w)cm, inner sep=1pt] at ($(x)cm,$(y + 0.55sec_w)cm - 1.95cm) " *
                       "{\\textbf{$(pk.label)}\\enspace $(join(replace.(split(pk.phases, ", "), " " => "~"), ", "))};")
        end
    end
    legend_mark(m) = "\\tikz\\draw plot[only marks, mark=$(m[1][2]), mark size=$(m[2][2]), mark options=$(m[3][2])] coordinates {(0,0)};"
    legend = "\\node[anchor=north, font=\\footnotesize, align=center] at ($(0.5*(x0 + 3cube_w + 2gap) - 0.6)cm,$(-(length(rows) - 1)*row_h - 2.6)cm) {" *
             "laminate rank:\\enspace " * join(["$(legend_mark(m))~$k\\quad" for (k, m) in zip(0:3, rank_marks)]) * "\\\\[3pt]" *
             join(["\\tikz\\fill[fill=$(c), draw=black] (0,0) rectangle (0.25,0.25);~$(m == 0 ? "austenite (A)" : "V$m")\\quad" for (m, c) in zip(0:6, well_rgb)]) *
             "(V\$m\$: variant \$m\$)};"
    push!(fig, legend)
    PGFPlotsX.save(joinpath(outdir, "afo_fig8_insets.tex"), fig, include_preamble=false)
    println("afo_fig8_insets.tex written; it includes the cubes as figures/curves/afo_rve/<name>.png (copy $(insetdir)/*.png there)")
else
    @warn "cubes missing: render them in the viz environment with render_rve_trees(\"$(joinpath(insetdir, "afo_inset_trees.jld2"))\") (examples/shield_dogbone/figures.jl) and rerun"
end

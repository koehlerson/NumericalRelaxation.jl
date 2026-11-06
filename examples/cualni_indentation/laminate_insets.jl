# Laminate microstructure at selected Gauss points, drawn as in the insets of Aubry, Fago & Ortiz (2003), Fig. 8.
# Following convexified-damage/scripts/treeviz.jl: the laminate tree is laid out on a unit-cube RVE with a chosen
# period (ε at the root, shrinking by `ratio` per level), every RVE cell takes the deformation gradient and well of the
# leaf its barycentre falls into, and the piecewise constant field F is L2-projected onto a continuous displacement,
# ∫ ∇δu : ∇u dV = ∫ ∇δu : (F - I) dV, with one corner fixed. The RVE then shows the macroscopic deformation of the
# Gauss point together with the layering. Writes one VTU per RVE and afo_fig8_insets.pdf/.tex.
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

# --- drawing: the outer faces of the deformed RVE, coloured by well -------------------------------
const well_rgb = ["white!75!black", "cyan", "magenta", "orange", "blue!60", "yellow", "green!70!black"]
const well_colormap = PGFPlotsX.Options("colormap={wells}{" * join(["color($(k)cm)=($(c))" for (k, c) in enumerate([well_rgb; well_rgb[end]])], " ") * "}" => nothing)

function rve_axis(rve)
    nodal_u = Dict{Int,Vec{3,Float64}}()
    for cell in CellIterator(rve.dh)
        ue = rve.u[celldofs(cell)]
        for (a, n) in enumerate(getnodes(cell))
            nodal_u[n] = Vec{3}((ue[3a-2], ue[3a-1], ue[3a]))
        end
    end
    x = Float64[]; y = Float64[]; z = Float64[]; c = Float64[]
    # outer faces visible from the view below: y = 0 (left face, the cross-section plane as in AFO), x = 1 and z = 1
    for name in ("front", "right", "top")
        for fi in getfacetset(rve.grid, name)
            cid, lf = fi.idx
            for n in Ferrite.facets(getcells(rve.grid, cid))[lf]
                p = get_node_coordinate(rve.grid, n) + nodal_u[n]
                push!(x, p[1]); push!(y, p[2]); push!(z, p[3]); push!(c, rve.wells[cid])
            end
        end
    end
    @pgf Axis({hide_axis, view = "{35}{25}", axis_equal_image, width = "4.5cm", height = "4.5cm", well_colormap...,
               "colormap access" = "piecewise constant", point_meta_min = -0.5, point_meta_max = 6.5, clip = false},
              Plot3({patch, "patch type" = "rectangle", shader = "flat corner", "point meta" = raw"\thisrow{c}", "z buffer" = "sort"},
                    Table(; x, y, z, c)))
end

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
const inset_N = parse(Int, get(ENV, "CUALNI_RVE_N", "40"))
panels = Any[]
for d in (0.15, 0.375)
    local stepr, pts = samples[d]
    i = findfirst(x -> isapprox(x, d), hist["relaxed"]["depth"])
    step_depth[] = d
    pr, _ = section(stepr)
    ax = section_axis("laminate, $(d) mm, \$W\$ (MPa)", pr, pr.c, pts,
                      [("rank $r", k -> pts.rank[k] == r, rank_marks[min(r, 4)+1]) for r in sort(unique(pts.rank))])
    ax.options["clip mode"] = "individual"
    delete!(ax.options, "title"); ax.options["xlabel"] = "\$x\$ (mm); laminate at $(d) mm, \$W\$ in MPa"
    for (slot, k) in enumerate(pick_samples(pts, d))
        q = pts.q[k]
        local rve = laminate_rve(laminate_nodes(stepr, q); N=inset_N)
        base = joinpath(insetdir, @sprintf("rve_d%04d_q%05d", round(Int, 1000d), q))
        write_rve(base, rve)
        PGFPlotsX.save(base * ".pdf", rve_axis(rve), include_preamble=true)
        phases, normals = describe_laminate(stepr, q)
        @printf("d = %.3f mm, Gauss point %d at x = %.2f, z = %.2f mm: %s; normals %s\n", d, q, pts.x[k], pts.z[k], phases, normals)
        xs = (0.12, 0.5, 0.88)[slot]
        push!(ax, "\\node[anchor=south, inner sep=0pt] (ins$slot) at (rel axis cs:$xs,1.06) {\\includegraphics[width=1.6cm]{$(base).pdf}};")
        push!(ax, "\\draw[-latex, thick] (ins$slot.south) -- (axis cs:$(pts.x[k]),$(pts.z[k]));")
    end
    push!(panels, ax)
end
legend = "\\node[anchor=north] at (current bounding box.south) {" *
         join(["\\tikz\\fill[$(c), draw=black] (0,0) rectangle (0.25,0.25); $(m == 0 ? "austenite" : "variant $m")\\quad" for (m, c) in zip(0:6, well_rgb)]) * "};"
fig = TikzPicture(@pgf(GroupPlot({group_style = {group_size = "2 by 1", "horizontal sep" = "4.2cm"}}, panels...)), legend)
PGFPlotsX.save(joinpath(outdir, "afo_fig8_insets.pdf"), TikzDocument(fig; use_default_preamble=true), include_preamble=true)
PGFPlotsX.save(joinpath(outdir, "afo_fig8_insets.tex"), fig, include_preamble=false)

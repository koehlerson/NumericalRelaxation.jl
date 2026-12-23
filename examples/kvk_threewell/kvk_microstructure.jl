# Laminates of flat-2 (twin catalogue, h = 0.0125) at A (ε = 0.125) and B (ε = 0.25) of the three-well benchmark, stored
# by kvk_threewell.jl in output/kvk_threewell.jld2, drawn as in the dog-bone figures (shield_dogbone/figures.jl): unit-cube
# RVE with N = 24 cells per edge, root period 0.5 shrinking by 0.4 per level, the leaf F L2-projected onto a continuous
# displacement (one corner fixed), deformed configuration with the displacement amplified ×4, faces flat-colored by well,
# black edges of the projection mesh (GLMakie). Next to every cube its lamination tree (TikZ): the layer normal n of every
# split (jump F₊ - F₋ = a ⊗ n) and the volume fraction ξ of every child.
# x₂ points up, x₃ towards the viewer and the x₁–x₂ face is on the left, as in KVK Fig. 10c.
# Run with the viz environment (GLMakie, needs a display):
#   julia --project=examples/shield_dogbone/viz examples/kvk_threewell/kvk_microstructure.jl
using NumericalRelaxation, Tensors, Ferrite, PGFPlotsX, Printf, JLD2, LinearAlgebra
import GLMakie
const Mke = GLMakie.Makie
GLMakie.activate!(visible=false)
include(joinpath(@__DIR__, "..", "..", "test", "paper_style.jl"))

outdir = get(ENV, "KVK_OUT", joinpath(@__DIR__, "output"))
laminates = load(joinpath(outdir, "kvk_threewell.jld2"), "laminates")
# wells 1, 2, 3 = U₁ = I (austenite color, gray), U₂ (teal), U₃ (orange-red) in the paper palette
const phase_rgb = paper_well_rgb[[1, 2, 6]]
const phase_hex = paper_well_hex[[1, 2, 6]]

function interface(nodes, i)
    U, S, V = svd(nodes[2i+1].F - nodes[2i].F); n = V[:, 1]
    return n ./ (n[findfirst(x -> abs(x) > 1e-6, n)] < 0 ? -1 : 1), S[1]
end

# --- RVE: as laminate_leaf / laminate_rve of shield_dogbone/figures.jl ------------------------------------
function laminate_leaf(nodes, X; ε=0.5, ratio=0.4, i=1)
    nd = nodes[i]
    nd.leaf && return nd.F, nd.well
    n = svd(nodes[2i+1].F - nodes[2i].F).V[:, 1]
    z = dot(X, n)/ε; z -= floor(z)
    return laminate_leaf(nodes, X; ε=ε*ratio, ratio, i = z < nodes[2i+1].ξ ? 2i+1 : 2i)
end

function laminate_rve(nodes; N=24, ε=0.5, ratio=0.4)
    grid = generate_grid(Hexahedron, (N, N, N), zero(Vec{3}), Vec((1.0, 1.0, 1.0)))
    ip = Lagrange{RefHexahedron,1}()^3
    cv = CellValues(QuadratureRule{RefHexahedron}(2), ip)
    dh = DofHandler(grid); add!(dh, :u, ip); close!(dh)
    addnodeset!(grid, "corner", x -> norm(x) < 1e-12)
    ch = ConstraintHandler(dh); add!(ch, Dirichlet(:u, getnodeset(grid, "corner"), (x, t) -> zero(Vec{3}), [1, 2, 3])); close!(ch)
    K = allocate_matrix(dh); f = zeros(ndofs(dh)); nb = getnbasefunctions(cv); Ke = zeros(nb, nb); fe = zeros(nb)
    wells = zeros(Int, getncells(grid)); assembler = start_assemble(K, f)
    for (c, cell) in enumerate(CellIterator(dh))
        X = getcoordinates(cell)
        F, well = laminate_leaf(nodes, sum(X)/length(X); ε, ratio)
        H = Tensor{2,3}(F) - one(Tensor{2,3}); wells[c] = well
        reinit!(cv, cell); fill!(Ke, 0); fill!(fe, 0)
        for q in 1:getnquadpoints(cv)
            dΩ = getdetJdV(cv, q)
            for i in 1:nb
                ∇δu = shape_gradient(cv, q, i); fe[i] += (∇δu ⊡ H)*dΩ
                for j in 1:nb
                    Ke[i, j] += (∇δu ⊡ shape_gradient(cv, q, j))*dΩ
                end
            end
        end
        assemble!(assembler, celldofs(cell), Ke, fe)
    end
    apply!(K, f, ch)
    return (; grid, dh, u = cholesky(Symmetric(K))\f, wells)
end

# visible faces x₁ = 1 ("right"), x₃ = 1 ("top") and x₂ = 1 ("back"), plotted as (x₁, -x₃, x₂): x₂ up, x₃ towards the camera
plotpoint(x) = Mke.Point3f(x[1], -x[3], x[2])
function rve_mesh(rve; amplify=1.0)
    nodal_u = Dict{Int,Vec{3,Float64}}()
    for cell in CellIterator(rve.dh)
        ue = rve.u[celldofs(cell)]
        for (a, n) in enumerate(getnodes(cell)); nodal_u[n] = Vec{3}((ue[3a-2], ue[3a-1], ue[3a])); end
    end
    pts = Mke.Point3f[]; cols = String[]; faces = Mke.GLTriangleFace[]
    for name in ("right", "top", "back"), fi in getfacetset(rve.grid, name)
        cid, lf = fi.idx
        ns = Ferrite.facets(getcells(rve.grid, cid))[lf]; o = length(pts)
        for n in ns; push!(pts, plotpoint(get_node_coordinate(rve.grid, n) + amplify*nodal_u[n])); push!(cols, phase_hex[rve.wells[cid]]); end
        push!(faces, Mke.GLTriangleFace(o + 1, o + 2, o + 3), Mke.GLTriangleFace(o + 1, o + 3, o + 4))
    end
    return pts, faces, cols
end
function draw_rve!(ax, rve; amplify=1.0, meshlines=true)
    pts, faces, cols = rve_mesh(rve; amplify)
    Mke.mesh!(ax, pts, faces; color=[Mke.parse(Mke.Colorant, c) for c in cols], shading=Mke.NoShading)
    if meshlines
        segs = Mke.Point3f[]
        for o in 0:4:length(pts)-4, (i, k) in ((1, 2), (2, 3), (3, 4), (4, 1)); push!(segs, pts[o + i], pts[o + k]); end
        Mke.linesegments!(ax, segs; color=:black, linewidth=0.5)
    end
end
function render_rve(nodes, path; N=24, ratio=0.4, amplify=1.0)   # KVK strains are ~40 %: true deformation
    rve = laminate_rve(nodes; N, ratio)
    fig = Mke.Figure(; size=(700, 700), figure_padding=0)
    ax = Mke.Axis3(fig[1, 1]; aspect=:data, azimuth=1.62π, elevation=0.2π, perspectiveness=0.3, protrusions=0, viewmode=:fitzoom)
    Mke.hidedecorations!(ax); Mke.hidespines!(ax)
    draw_rve!(ax, rve; amplify)
    Mke.save(path, fig; px_per_unit=2)
    return rve
end

# --- lamination tree (TikZ): leaves in in-order at unit spacing ----------------------------------------
fmtn(x) = abs(x) < 5e-3 ? "0" : @sprintf("%.2f", x)
function tree_tikz(nodes; dx=1.0, dy=1.3)
    pos = Dict{Int,Tuple{Float64,Float64}}(); nleaf = Ref(0)
    function place(i, d)
        if nodes[i].leaf
            pos[i] = (dx*nleaf[], -dy*d); nleaf[] += 1
        else
            place(2i+1, d+1); place(2i, d+1)
            pos[i] = ((pos[2i+1][1] + pos[2i][1])/2, -dy*d)
        end
    end
    place(1, 0)
    io = IOBuffer()
    for (i, nd) in nodes, c in (2i+1, 2i)
        nd.leaf && continue
        (x0, y0), (x1, y1) = pos[i], pos[c]
        @printf(io, "\\draw (%.3f,%.3f) -- node[midway, %s, inner sep=1pt, font=\\scriptsize] {%.2f} (%.3f,%.3f);\n", x0, y0, c == 2i+1 ? "left" : "right", nodes[c].ξ, x1, y1)
    end
    for (i, nd) in nodes
        x, y = pos[i]
        if nd.leaf
            @printf(io, "\\node[draw, fill=%s, minimum size=0.38cm, inner sep=0pt, font=\\scriptsize] at (%.3f,%.3f) {%d};\n", phase_rgb[nd.well], x, y, nd.well)
        else
            n, _ = interface(nodes, i)
            @printf(io, "\\node[draw, rounded corners=1pt, fill=white, inner sep=1pt, font=\\scriptsize] at (%.3f,%.3f) {\$(%s,\\,%s)\$};\n", x, y, fmtn.(n[1:2])...)   # the normals lie in the x₁–x₂ plane
        end
    end
    xs = first.(values(pos)); ys = last.(values(pos))
    return String(take!(io)), (minimum(xs), maximum(xs)), minimum(ys)
end

# one row: cube A, tree A, cube B, tree B (about a third of a page high at \textwidth)
cube_w, gap = 2.9, 0.2
pdf_tikz = TikzPicture(); tex_tikz = TikzPicture()
x0 = 0.0
for (r, label) in enumerate(("A", "B"))
    lam = laminates[label]
    png = joinpath(outdir, "kvk_rve_$label.png")
    rve = render_rve(lam.nodes, png)
    @printf("%s: %d cells, well counts %s\n", label, length(rve.wells), [count(==(w), rve.wells) for w in 1:3])
    caption = "($(Char('a' + r - 1))) $label, \$\\varepsilon = $(lam.ε)\$"
    code, (xa, xb), ymin = tree_tikz(lam.nodes; dx=0.78, dy=0.75)
    for (t, path) in ((pdf_tikz, png), (tex_tikz, "figures/curves/kvk_rve_$label.png"))
        push!(t, "\\node[inner sep=0pt, anchor=west] (cube$label) at ($(x0)cm,0cm) {\\includegraphics[width=$(cube_w)cm]{$path}};",
                 "\\node[anchor=south, font=\\footnotesize] at ($(x0 + cube_w/2)cm,$(cube_w/2 + 0.05)cm) {$caption};",
                 "\\begin{scope}[shift={($(x0 + cube_w + gap - xa)cm,$(-ymin/2)cm)}, every node/.append style={font=\\scriptsize}]\n" * code * "\\end{scope}")
    end
    global x0 += cube_w + 2gap + (xb - xa) + 0.6
end
legend = "\\node[anchor=north, font=\\footnotesize] at (current bounding box.south) {" *
         join(["\\tikz\\filldraw[fill=$(c), draw=black] (0,0) rectangle (0.25,0.25); phase $α\\quad" for (α, c) in enumerate(phase_rgb)]) *
         "\\quad tree: layer normal \$(n_1, n_2)\$ at the splits, \$\\xi\$ on the edges; true deformation of the RVE};"
push!(pdf_tikz, legend); push!(tex_tikz, legend)
PGFPlotsX.save(joinpath(outdir, "kvk_microstructure.pdf"), TikzDocument(pdf_tikz; use_default_preamble=true), include_preamble=true)
PGFPlotsX.save(joinpath(outdir, "kvk_microstructure.tex"), tex_tikz, include_preamble=false)

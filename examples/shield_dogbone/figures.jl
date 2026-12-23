# Paper figures of the 3D dog bones, in the style of the rate-limit paper (convexified-damage/papers/figures):
#  - nominal stress against gauge strain with Shield's curve (PGFPlotsX, grey axis background, white grid), the
#    stations of the field figures marked (a), (b), …
#  - the deformed specimen with the martensite fraction as quadrature-point data (FerriteViz AddQuadraturePointData:
#    flat quadrature-point Voronoi patches, no smoothing; turbo; light wireframe; displacement amplified by `deform`)
# GLMakie, not CairoMakie: CairoMakie has no depth buffer, so in 3D faces and wireframe edges z-fight and back faces
# show through. Needs a display (or a virtual one, e.g. xvfb-run).
# Run with the viz environment, which adds FerriteViz and GLMakie to the example's dependencies:
#   julia --project=examples/shield_dogbone/viz examples/shield_dogbone/figures.jl
include(joinpath(@__DIR__, "run.jl"))
import GLMakie
using FerriteViz
const Mke = GLMakie.Makie
GLMakie.activate!(visible=false)

const PAPER_CMAP = :turbo
const figdir = joinpath(outdir, "figures")

# the specimen of a run, rebuilt from its setup
specimen(k, Δw; kw...) = build_dogbone(dogbone(k, Δw; model3d..., kw...))

loadstep(dir, name, i) = load(joinpath(dir, @sprintf("%s_step%03d.jld2", name, i)))

function martensite_dataset(m, st; deform=10.0)
    nqp = getnquadpoints(m.cv)
    values = permutedims(reshape(st["martensite"], nqp, getncells(m.grid)))   # values[cell, qp]
    qr = QuadratureRule{RefHexahedron}(nqp == 27 ? 3 : 2)
    ds = FerriteViz.FEData(m.dh, st["u"]) |> FerriteViz.AddQuadraturePointData(qr, values; output=:martensite)
    return deform == 0 ? ds : FerriteViz.apply(FerriteViz.WarpByVector(:u, deform), ds)
end

# one field frame without decorations; the colour bar is a separate image
function render_martensite(ds, path; size=(1600, 420), azimuth=1.5π, elevation=0.42π, perspectiveness=0.0, linewidth=0.6,
                           meshcolor="#d0d0d0", px_per_unit=3)
    fig = Mke.Figure(; size, figure_padding=4)
    ax = Mke.Axis3(fig[1, 1]; aspect=:data, azimuth, elevation, perspectiveness, viewmode=:fitzoom, protrusions=0)
    Mke.hidedecorations!(ax); Mke.hidespines!(ax)
    FerriteViz.solutionplot!(ax, ds; color=:martensite, colormap=PAPER_CMAP, colorrange=(0.0, 1.0))
    FerriteViz.meshplot!(ax, ds; plotnodes=false, linewidth, color=meshcolor)
    Mke.save(path, fig; px_per_unit)
    trim(path)
    return path
end

# crop the white margin (ImageMagick), keeping a thin border
trim(path) = (Sys.which("magick") === nothing || run(`magick $path -trim +repage -bordercolor white -border 20 $path`); path)

# `printwidth`: printed width in pt; the text then appears at `fontsize` pt in the paper
function render_colorbar(path; label="martensite fraction", size=(150, 440), printwidth=35.0, fontsize=9.0)
    f = fontsize*size[1]/printwidth
    fig = Mke.Figure(; size, figure_padding=(4, 4, 14, 14))
    Mke.Colorbar(fig[1, 1], colormap=PAPER_CMAP, colorrange=(0.0, 1.0), label=label, labelsize=f,
                 ticklabelsize=f, width=0.5f, ticks=[0.0, 0.5, 1.0])
    Mke.save(path, fig; px_per_unit=3)
    return path
end

# stations: loading steps closest to the given gauge strains, and the unloading step closest to `unload`
function stations(h; loading=(0.004, 0.01, 0.016), unload=nothing)
    imax = argmax(h["δ"])
    idx = [argmin(abs.(h["strain"][1:imax] .- e)) for e in loading]
    push!(idx, imax)
    unload === nothing || push!(idx, imax - 1 + argmin(abs.(h["strain"][imax:end] .- unload)))
    return unique(idx)
end

const paper_axis = @pgf {"axis background/.style" = "{fill={white!89.803921568!black}}", "x grid style" = "{white}",
                         "y grid style" = "{white}", xmajorgrids, ymajorgrids, width = "12cm", height = "8cm",
                         legend_style = "{font=\\footnotesize, at={(0.97,0.03)}, anchor=south east}",
                         legend_cell_align = "{left}"}

function stress_strain_figure(k, h, idx, path; ymax=300)
    exp = read_shield()
    ax = @pgf Axis({paper_axis..., xlabel = "gauge strain (\\%)", ylabel = "nominal stress (MPa)", xmin = 0, ymin = 0, ymax = ymax})
    for (j, c) in enumerate(c for c in sort(collect(keys(exp))) if startswith(c, k))
        push!(ax, @pgf Plot({no_marks, very_thick, densely_dotted, color = "black", forget_plot = j > 1}, Coordinates(100 .* exp[c][1], exp[c][2])))
        j == 1 && push!(ax, LegendEntry("Shield (1995), " * replace(k, "b" => "-b")))
    end
    push!(ax, @pgf(Plot({no_marks, very_thick, color = "red!80!black"}, Coordinates(100 .* h["strain"], h["stress"]))), LegendEntry("flat-2, 3D dog bone"))
    for (j, i) in enumerate(idx)
        push!(ax, @pgf Plot({only_marks, mark = "*", mark_size = "2pt", color = "red!80!black", forget_plot},
                            Coordinates([100h["strain"][i]], [h["stress"][i]])))
        push!(ax, @pgf ["\\node[anchor=south west, font=\\footnotesize] at (axis cs:$(100h["strain"][i]),$(h["stress"][i])) {($('a' + j - 1))};"])
    end
    pgfsave(path * ".pdf", ax); pgfsave(path * ".tex", ax; include_preamble=false)
    return ax
end

# Homogeneous uniaxial material point (lateral faces traction free, `uniaxial_curve`) of the three tests with the
# six-variant model, Δw calibrated on the T-1b plateau of the material point (output/material_points_6var.jld2:
# `points[k] = (ε, σ in MPa)`), against Shield's curves. Paper colour code: flat-2 red, experiment black densely
# dotted; the tests are labelled at the curves.
function material_point_figure(; file=joinpath(outdir, "material_points_6var.jld2"), path=joinpath(figdir, "material_point_6var"),
                               labels=Dict("T1b" => ((2.55, 100, "south"), (2.55, 100, "south")),
                                           "T2b" => ((2.55, 142, "south"), (1.4, 222, "west")),
                                           "T3b" => ((1.2, 272, "north"), (1.0, 540, "south east"))))
    points = load(file, "points"); exp = read_shield()
    ax = @pgf Axis({paper_axis..., legend_style = "{font=\\footnotesize, at={(0.97,0.97)}, anchor=north east}",
                    xlabel = "strain (\\%)", ylabel = "nominal stress (MPa)", xmin = 0, xmax = 3, ymin = 0, ymax = 650})
    for (j, k) in enumerate(("T1b", "T2b", "T3b"))
        ε, σ = points[k]
        push!(ax, @pgf Plot({no_marks, very_thick, color = "red!80!black", forget_plot = j > 1}, Coordinates(100 .* ε, σ)))
        j == 1 && push!(ax, LegendEntry("flat-2, material point"))
    end
    for (j, c) in enumerate(sort(collect(keys(exp))))
        push!(ax, @pgf Plot({no_marks, very_thick, densely_dotted, color = "black", forget_plot = j > 1}, Coordinates(100 .* exp[c][1], exp[c][2])))
        j == 1 && push!(ax, LegendEntry("Shield (1995)"))
    end
    for (k, (pm, pe)) in labels, ((x, y, anchor), clr) in zip((pm, pe), ("red!80!black", "black"))
        k == "T1b" && clr != "black" && continue          # model and experiment coincide: one label
        push!(ax, @pgf ["\\node[anchor=$anchor, font=\\footnotesize, text=$clr, inner sep=2pt] at (axis cs:$x,$y) {$(replace(k, "b" => "-b"))};"])
    end
    pgfsave(path * ".pdf", ax); pgfsave(path * ".tex", ax; include_preamble=false)
    return ax
end

# δ, strain and stress per step from the step files, for a run that is still going (the history is written at the end)
function history_from_steps(dir, name)
    files = sort(filter(f -> occursin(Regex("^" * name * raw"_step\d+\.jld2$"), f), readdir(dir)))
    steps = [load(joinpath(dir, f)) for f in files]
    return Dict(key => [st[key] for st in steps] for key in ("δ", "strain", "stress"))
end

# `peakload`: the loading branch up to the maximum force only (curve and stations)
# `fields=false`: the stress–strain figure only (no specimen renders)
function dogbone_figures(k, Δw; dir=joinpath(outdir, "3d_fixed"), name="$(k)_fixed", deform=10.0, peakload=false, fields=true, kw...)
    mkpath(figdir)
    hist = joinpath(dir, name * "_history.jld2")
    h = isfile(hist) ? load(hist) : history_from_steps(dir, name)
    if peakload
        n = argmax(h["stress"][1:argmax(h["δ"])])
        h = Dict(key => (v isa AbstractVector && length(v) == length(h["δ"]) ? v[1:n] : v) for (key, v) in h)
    end
    idx = stations(h; kw...)
    stress_strain_figure(k, h, idx, joinpath(figdir, "$(k)_3d_stress_strain"))
    fields || return idx
    m = specimen(k, Δw)
    for (j, i) in enumerate(idx)
        ds = martensite_dataset(m, loadstep(dir, name, i); deform)
        render_martensite(ds, joinpath(figdir, @sprintf("%s_3d_martensite_%c_step%03d.png", k, 'a' + j - 1, i)))
    end
    render_colorbar(joinpath(figdir, "martensite_colorbar.png"))
    return idx
end

# T-2b with the comparison energies (output/3d_compare): plane algorithm (relaxed, loading branch), HROC on the coarse
# mesh (stopped; the steps accepted unconverged at the smallest increment as open marks, read from the run log
# T2b_hroc_m1_log.csv: step, δ, strain, stress, martensite, |r|/|f|, converged) and W itself on three meshes.
# Left the full range, right the range of the experiment.
const COMPARE_MESHES = ((1, (nx = 18, ny = 2, nz = 1), "18×2×1"), (2, (nx = 36, ny = 4, nz = 2), "36×4×2"), (3, (nx = 72, ny = 8, nz = 4), "72×8×4"))
function comparison_figure(; cdir=joinpath(outdir, "3d_compare"), path=joinpath(figdir, "T2b_compare_stress_strain"))
    exp = read_shield()
    hr = load(joinpath(outdir, "3d_fixed", "T2b_fixed_history.jld2")); nr = argmax(hr["δ"])
    hl = readdlm(joinpath(cdir, "T2b_hroc_m1_log.csv"), ',')
    hu = Dict(l => load(joinpath(cdir, "T2b_unrelaxed_m$(l)_history.jld2")) for (l, _, _) in COMPARE_MESHES)
    ucolors = ("blue!35!white", "blue!65!white", "blue!90!black")
    gp = @pgf GroupPlot({group_style = {group_size = "2 by 1", horizontal_sep = "1.6cm"}})
    # the legend sits right of the zoomed panel, outside both
    for (ymax, xmax, legend) in ((4500, 8, false), (300, 3, true))
        ax = @pgf Axis({paper_axis..., width = "8cm", height = "7cm", xlabel = "gauge strain (\\%)", ylabel = "nominal stress (MPa)",
                        xmin = 0, xmax = xmax, ymin = 0, ymax = ymax, legend_style = "{font=\\scriptsize, at={(1.04,1)}, anchor=north west}"})
        for (j, c) in enumerate(c for c in sort(collect(keys(exp))) if startswith(c, "T2b"))
            push!(ax, @pgf Plot({no_marks, very_thick, color = "black", forget_plot = j > 1 || !legend}, Coordinates(100 .* exp[c][1], exp[c][2])))
            j == 1 && legend && push!(ax, LegendEntry("Shield (1995)"))
        end
        push!(ax, @pgf Plot({no_marks, thick, color = "red!80!black", forget_plot = !legend}, Coordinates(100 .* hr["strain"][1:nr], hr["stress"][1:nr])))
        legend && push!(ax, LegendEntry("plane algorithm, 18×2×1"))
        for (k, (l, _, lbl)) in enumerate(COMPARE_MESHES)
            h = hu[l]
            push!(ax, @pgf Plot({no_marks, thick, color = ucolors[k], forget_plot = !legend}, Coordinates(100 .* h["strain"], h["stress"])))
            legend && push!(ax, LegendEntry("unrelaxed \$W\$, " * lbl))
        end
        conv = hl[:, 7] .== 1
        push!(ax, @pgf Plot({thick, color = "orange!90!black", mark = "*", mark_size = "1pt", forget_plot = !legend}, Coordinates(100 .* hl[:, 3], hl[:, 4])))
        legend && push!(ax, LegendEntry("HROC (\$N=200\$), 18×2×1"))
        push!(ax, @pgf Plot({only_marks, mark = "o", mark_size = "2pt", color = "orange!90!black", fill = "white", forget_plot = !legend},
                            Coordinates(100 .* hl[.!conv, 3], hl[.!conv, 4])))
        legend && push!(ax, LegendEntry("HROC, not converged"))
        push!(gp, ax)
    end
    pgfsave(path * ".pdf", gp); pgfsave(path * ".tex", gp; include_preamble=false)
    return gp
end

# martensite fields of the unrelaxed runs on the three meshes at equal gauge strains, and of the HROC run
function comparison_fields(; cdir=joinpath(outdir, "3d_compare"), strains=(0.045, 0.055, 0.07), hroc_steps=(44, 71), deform=10.0)
    fdir = joinpath(figdir, "compare"); mkpath(fdir); out = String[]
    for (l, mesh, _) in COMPARE_MESHES
        m = specimen("T2b", 0.003911846552654544; mesh...)
        h = load(joinpath(cdir, "T2b_unrelaxed_m$(l)_history.jld2"))
        for e in strains
            i = argmin(abs.(h["strain"] .- e))
            push!(out, render_martensite(martensite_dataset(m, loadstep(cdir, "T2b_unrelaxed_m$l", i); deform),
                                         joinpath(fdir, @sprintf("T2b_unrelaxed_m%d_eps%03d_step%03d.png", l, round(Int, 1e3e), i))))
        end
    end
    m = specimen("T2b", 0.003911846552654544; COMPARE_MESHES[1][2]...)
    for i in hroc_steps
        push!(out, render_martensite(martensite_dataset(m, loadstep(cdir, "T2b_hroc_m1", i); deform), joinpath(fdir, @sprintf("T2b_hroc_m1_step%03d.png", i))))
    end
    return out
end

# grip force against grip displacement of T-2b: plane algorithm with the conjugate-graft repair (B2) on the two finer
# meshes, HROC on the coarse mesh (unconverged steps as open marks, from T2b_hroc_m1_log.csv: step, δ, strain, stress,
# martensite, |r|/|f|, converged) and W itself on three meshes. Left the full range, right the range of the B2 runs,
# with the steps `stations` of the 72×8×4 B2 run (the field figures) marked (a), (b), …
function force_displacement_figure(; cdir=joinpath(outdir, "3d_compare"), path=joinpath(figdir, "T2b_force_displacement"),
                                   stations=(5, 9, 13, 14, 18, 24))
    s = dogbone("T2b", 0.003911846552654544; model3d...); A = s.Wgauge*s.thickness      # F (N) = σ (MPa) A (mm²)
    hb = Dict(l => load(joinpath(cdir, "T2b_b2_m$(l)_history.jld2")) for l in (2, 3))
    hu = Dict(l => load(joinpath(cdir, "T2b_unrelaxed_m$(l)_history.jld2")) for (l, _, _) in COMPARE_MESHES)
    hl = readdlm(joinpath(cdir, "T2b_hroc_m1_log.csv"), ',')
    # paper colour code: W grey dashed (light to dark from coarse to fine), flat-2 red (light to dark), HROC black
    ucolors = ("gray!40", "gray!65", "gray!90"); bcolors = Dict(2 => "red!50!white", 3 => "red!80!black")
    gp = @pgf GroupPlot({group_style = {group_size = "2 by 1", horizontal_sep = "1.6cm"}})
    for (ymax, xmax, legend) in ((10000, 0.65, false), (1000, 0.5, true))
        ax = @pgf Axis({paper_axis..., width = "8cm", height = "7cm", xlabel = "grip displacement \$\\delta\$ (mm)", ylabel = "force \$F\$ (N)",
                        xmin = 0, xmax = xmax, ymin = 0, ymax = ymax, legend_style = "{font=\\footnotesize, at={(1.04,1)}, anchor=north west}",
                        scaled_y_ticks = "false", yticklabel_style = "{/pgf/number format/1000 sep={\\,}}"})
        for l in (2, 3)
            h = hb[l]
            push!(ax, @pgf Plot({very_thick, color = bcolors[l], mark = "*", mark_size = "0.8pt", forget_plot = !legend},
                                Coordinates([0; h["δ"]], A .* [0; h["stress"]])))
            legend && push!(ax, LegendEntry("flat-2, " * COMPARE_MESHES[l][3]))
        end
        for (k, (l, _, lbl)) in enumerate(COMPARE_MESHES)
            h = hu[l]
            push!(ax, @pgf Plot({no_marks, thick, dashed, color = ucolors[k], forget_plot = !legend}, Coordinates([0; h["δ"]], A .* [0; h["stress"]])))
            legend && push!(ax, LegendEntry("unrelaxed \$W\$, " * lbl))
        end
        conv = hl[:, 7] .== 1
        push!(ax, @pgf Plot({very_thick, color = "black", mark = "*", mark_size = "1pt", forget_plot = !legend},
                            Coordinates([0; hl[:, 2]], A .* [0; hl[:, 4]])))
        legend && push!(ax, LegendEntry("HROC (\$N=200\$), 18×2×1"))
        push!(ax, @pgf Plot({only_marks, mark = "*", mark_size = "2pt", color = "black", mark_options = "{fill=white}", forget_plot = !legend},
                            Coordinates(hl[.!conv, 2], A .* hl[.!conv, 4])))
        legend && push!(ax, LegendEntry("HROC, not converged"))
        legend && for (j, i) in enumerate(stations)
            δ, F = hb[3]["δ"][i], A*hb[3]["stress"][i]
            push!(ax, @pgf Plot({only_marks, mark = "*", mark_size = "2pt", color = "red!80!black", forget_plot}, Coordinates([δ], [F])))
            up = j < length(stations) && hb[3]["stress"][stations[j + 1]] < hb[3]["stress"][i]   # label above a point the next one drops below
            anchor = up ? "south" : j == length(stations) ? "north east" : "north"
            push!(ax, @pgf ["\\node[anchor=$anchor, font=\\footnotesize] at (axis cs:$δ,$(up ? F + 15 : F - 15)) {($('a' + j - 1))};"])
        end
        push!(gp, ax)
    end
    pgfsave(path * ".pdf", gp); pgfsave(path * ".tex", gp; include_preamble=false)
    return gp
end

# --- reconstructed microstructure at selected Gauss points ------------------------------------------
# As in examples/cualni_indentation/laminate_insets.jl (after convexified-damage/scripts/treeviz.jl): the laminate tree
# is laid out on a unit-cube RVE, period ε at the root shrinking by `ratio` per level, every RVE cell takes F and well of
# the leaf its barycentre falls into, and F is L2-projected onto a continuous displacement with one corner fixed.
# `nodes`: heap index => (; F, ξ, leaf, well) in the specimen frame, ξ the fraction of a node within its parent.
function laminate_leaf(nodes, X; ε=0.5, ratio=0.25, i=1)
    nd = nodes[i]
    nd.leaf && return nd.F, nd.well
    n = svd(nodes[2i+1].F - nodes[2i].F).V[:, 1]
    z = dot(X, n)/ε; z -= floor(z)
    return laminate_leaf(nodes, X; ε=ε*ratio, ratio, i = z < nodes[2i+1].ξ ? 2i+1 : 2i)
end

function laminate_rve(nodes; N=40, ε=0.5, ratio=0.25)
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

# the faces of the deformed RVE seen from the specimen view (y = 0, x = 1, z = 1) as a flat-shaded Makie mesh
const WELL_COLORS = ["#bfbfbf", "#19d6cc", "#ebd339", "#4668df", "#940c01", "#e24209", "#78fe5a"]   # austenite, variants 1–6: samples of turbo at 0.30, 0.62, 0.12, 0.97, 0.84, 0.45
function rve_mesh(rve; amplify=1.0)
    nodal_u = Dict{Int,Vec{3,Float64}}()
    for cell in CellIterator(rve.dh)
        ue = rve.u[celldofs(cell)]
        for (a, n) in enumerate(getnodes(cell)); nodal_u[n] = Vec{3}((ue[3a-2], ue[3a-1], ue[3a])); end
    end
    pts = Mke.Point3f[]; cols = String[]; faces = Mke.GLTriangleFace[]
    for name in ("front", "right", "top"), fi in getfacetset(rve.grid, name)
        cid, lf = fi.idx
        ns = Ferrite.facets(getcells(rve.grid, cid))[lf]; o = length(pts)
        for n in ns; push!(pts, Mke.Point3f(get_node_coordinate(rve.grid, n) + amplify*nodal_u[n])); push!(cols, WELL_COLORS[rve.wells[cid] + 1]); end
        push!(faces, Mke.GLTriangleFace(o + 1, o + 2, o + 3), Mke.GLTriangleFace(o + 1, o + 3, o + 4))
    end
    return pts, faces, cols
end

# the RVE into an Axis3, flat-shaded by well, with the edges of the projection mesh (each facet is four consecutive points)
function draw_rve!(ax, rve; amplify=1.0, meshlines=true)
    pts, faces, cols = rve_mesh(rve; amplify)
    Mke.mesh!(ax, pts, faces; color=[Mke.parse(Mke.Colorant, c) for c in cols], shading=Mke.NoShading)
    if meshlines
        segs = Mke.Point3f[]
        for o in 0:4:length(pts)-4, (i, k) in ((1, 2), (2, 3), (3, 4), (4, 1)); push!(segs, pts[o + i], pts[o + k]); end
        Mke.linesegments!(ax, segs; color=:black, linewidth=0.5)
    end
end

# One RVE in detail: the reference layout and the deformed L2-projected field (displacement amplified by `amplify`)
# with the edges of the projection mesh on the visible faces
function rve_figure(nodes, path; N=24, ε=0.5, ratio=0.4, amplify=(1.0, 4.0), azimuth=1.62π, elevation=0.2π, size=(1500, 560),
                    title="")
    rve = laminate_rve(nodes; N, ε, ratio)
    fig = Mke.Figure(; size, figure_padding=10)
    for (j, a) in enumerate((0.0, amplify...))
        ax = Mke.Axis3(fig[1, j]; aspect=:data, azimuth, elevation, perspectiveness=0.3, protrusions=(0, 0, 0, 30),
                       title = a == 0 ? "reference layout" : a == 1 ? "deformed" : "deformed, displacement ×$(round(Int, a))", titlesize=20)
        Mke.hidedecorations!(ax); Mke.hidespines!(ax)
        draw_rve!(ax, rve; amplify=a)
    end
    present = sort(unique(rve.wells))
    Mke.Legend(fig[2, 1:length(amplify) + 1], [Mke.PolyElement(color=WELL_COLORS[w + 1]) for w in present],
               [w == 0 ? "austenite" : "variant $w" for w in present]; orientation=:horizontal, framevisible=false, labelsize=18)
    isempty(title) || Mke.Label(fig[0, :], title; fontsize=22)
    Mke.save(path, fig; px_per_unit=2)
    return path
end

# One RVE alone, drawn as the insets of `microstructure_figure` (deformed, displacement amplified by `amplify`, projection
# mesh shown, same view), as a trimmed PNG for composition in a pgfplots figure (the AFO indentation insets).
# `size` in figure units: 360 gives the line width / cube size ratio of the dog-bone insets.
function rve_png(nodes, path; N=24, ε=0.5, ratio=0.4, amplify=4.0, azimuth=1.62π, elevation=0.2π, size=(360, 360), px_per_unit=3)
    fig = Mke.Figure(; size, figure_padding=0)
    ax = Mke.Axis3(fig[1, 1]; aspect=:data, azimuth, elevation, perspectiveness=0.3, protrusions=0, viewmode=:fit)
    Mke.hidedecorations!(ax); Mke.hidespines!(ax)
    draw_rve!(ax, laminate_rve(nodes; N, ε, ratio); amplify)
    Mke.save(path, fig; px_per_unit)
    return trim(path)
end
# the cubes of a tree file (`trees`: name => heap index => (; F, ξ, leaf, well), e.g. written by
# cualni_indentation/laminate_insets.jl; optional `layout` = (; N, ε, ratio)) as <dir>/<name>.png
function render_rve_trees(file; dir=dirname(file), kw...)
    d = load(file); layout = get(d, "layout", (;))
    return [rve_png(nodes, joinpath(dir, name * ".png"); layout..., kw...) for (name, nodes) in d["trees"]]
end

# Deformed specimen coloured by the von Mises stress of the Cauchy stress (Gauss-point data), with the reconstructed
# laminate of the Gauss points `picks` drawn above it (RVE displacement amplified by `amplify`, projection mesh shown) and connected to their positions. `data`: the export of
# `export_final_state` (dogbone.jl) of the run, `m` its specimen.
function microstructure_figure(m, data, picks, path; deform=10.0, vmrange=(0.0, 300.0), N=24, ratio=0.4, amplify=4.0, meshlines=true, azimuth=1.5π,
                               elevation=0.2π, perspectiveness=0.6, size=(1800, 860), printwidth=395.0, fontsize=9.0)
    nqp = getnquadpoints(m.cv)
    vals = permutedims(reshape(data["vm"], nqp, getncells(m.grid)))
    ds = FerriteViz.FEData(m.dh, data["u"]) |> FerriteViz.AddQuadraturePointData(QuadratureRule{RefHexahedron}(nqp == 27 ? 3 : 2), vals; output=:vm)
    ds = FerriteViz.apply(FerriteViz.WarpByVector(:u, deform), ds)
    # deformed position of a Gauss point
    function xdef(k)
        c, q = divrem(k - 1, nqp) .+ (1, 1)
        cc = CellCache(m.dh); reinit!(cc, c); reinit!(m.cv, cc)
        return data["X"][k] + deform*function_value(m.cv, q, data["u"][celldofs(cc)])
    end
    f = fontsize*size[1]/printwidth   # figure units per printed pt × font size
    fig = Mke.Figure(; size, figure_padding=10)
    insets = Mke.GridLayout(fig[1, 1:2])
    ax = Mke.Axis3(fig[2, 1]; aspect=:data, azimuth, elevation, perspectiveness, viewmode=:fitzoom, protrusions=0)
    Mke.hidedecorations!(ax); Mke.hidespines!(ax)
    FerriteViz.solutionplot!(ax, ds; color=:vm, colormap=PAPER_CMAP, colorrange=vmrange)
    FerriteViz.meshplot!(ax, ds; plotnodes=false, linewidth=0.4, color="#d0d0d0")
    Mke.Colorbar(fig[2, 2]; colormap=PAPER_CMAP, limits=vmrange, label="von Mises stress (MPa)", labelsize=f, ticklabelsize=f, width=0.6f,
                 height=Mke.Relative(0.6), highclip=Mke.to_colormap(PAPER_CMAP)[end])
    iax = map(enumerate(picks)) do (j, k)
        nodes = data["trees"][k]
        fr = zeros(7)
        walk(i, w) = (nd = nodes[i]; nd.leaf ? (fr[nd.well + 1] += w) : (walk(2i, w*nodes[2i].ξ); walk(2i + 1, w*nodes[2i + 1].ξ)))
        walk(1, 1.0)
        lbl = join([(w == 0 ? "A" : "V$w") * @sprintf(" %.2f", fr[w + 1]) for w in 0:6 if fr[w + 1] > 5e-3], ", ")
        nl = count(nd -> nd.leaf, values(nodes))
        a = Mke.Axis3(insets[1, j]; aspect=:data, azimuth=azimuth + 0.12π, elevation, perspectiveness=0.3, protrusions=(0, 0, 0, 40),
                      title="($j)", titlesize=f, titlefont=:regular, titlegap=2)   # phase fractions, leaves and stress: in the caption
        @printf("(%d) %s, %d leaves, σ_vm = %d MPa\n", j, lbl, nl, round(Int, data["vm"][k]))
        Mke.hidedecorations!(a); Mke.hidespines!(a)
        draw_rve!(a, laminate_rve(nodes; N, ratio); amplify, meshlines)
        a
    end
    marks = [Mke.Point3f(xdef(k)) for k in picks]
    sc = Mke.scatter!(ax, marks; color=:white, strokecolor=:black, strokewidth=1.5, markersize=0.9f, overdraw=true)
    Mke.text!(ax, marks; text=["$j" for j in eachindex(picks)], align=(:center, :bottom), offset=(0, 0.6f), fontsize=f,
              color=:white, strokecolor=:black, strokewidth=1, overdraw=true)
    Mke.rowsize!(fig.layout, 1, Mke.Relative(0.45)); Mke.rowgap!(fig.layout, 1, 0)
    present = sort(unique(nd.well for k in picks for nd in values(data["trees"][k]) if nd.leaf))
    Mke.Legend(fig[3, 1:2], [Mke.PolyElement(color=WELL_COLORS[w + 1]) for w in present], [w == 0 ? "austenite (A)" : "variant $w (V$w)" for w in present];
               orientation=:horizontal, framevisible=false, labelsize=f, patchsize=(f, f))
    amplify == 1 || Mke.Label(fig[4, 1:2], "displacements amplified: specimen ×$(round(Int, deform)), RVE ×$(round(Int, amplify))"; fontsize=f)
    # connectors from the bottom of each inset to its point (pixel space of the figure scene)
    Mke.update_state_before_display!(fig)
    for (j, a) in enumerate(iax)
        bb = a.scene.viewport[]; top = Mke.Point2f(bb.origin[1] + bb.widths[1]/2, bb.origin[2] + 0.08bb.widths[2])
        q = ax.scene.camera.projectionview[] * sc.model[] * Mke.Vec4f(marks[j]..., 1); vp = ax.scene.viewport[]
        p = (Mke.Point2f(q[1], q[2])/q[4] .+ 1) ./ 2 .* vp.widths .+ vp.origin
        Mke.lines!(fig.scene, [top, Mke.Point2f(p[1], p[2] + 30)]; color=:black, linewidth=1.2, space=:pixel)
    end
    Mke.save(path, fig; px_per_unit=2)
    return path
end

if abspath(PROGRAM_FILE) == @__FILE__
    dogbone_figures("T1b", 0.003911846552654544; peakload=true, loading=(0.005, 0.01, 0.015))
    dogbone_figures("T2b", 0.003911846552654544; loading=(0.004, 0.01, 0.017), unload=0.006)
end

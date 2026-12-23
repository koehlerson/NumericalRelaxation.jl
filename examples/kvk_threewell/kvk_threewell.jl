# Three-well case (ii) of Kumar, Vidyasagar & Kochmann, IJNME 121 (2020), Fig. 10: the example where their RVE
# solvers (FEM, FFT, max-ent) are furthest from the relaxed energy (QW = 0 for ε ∈ [0, 0.4], computed ≈ 2-5e-3).
# Relaxes F* of eq. (40) along F⁰(ε) with HROC and SharedLinePlanes and stores the laminates at the strain levels
# A (ε = 0.125) and B (ε = 0.25), which kvk_microstructure.jl draws as deformed unit-cube RVEs.
# Run with: julia --project=examples/cualni_indentation --threads=auto examples/kvk_threewell/kvk_threewell.jl
include(joinpath(@__DIR__, "model.jl"))
using Ferrite, PGFPlotsX, Printf, JLD2
include(joinpath(@__DIR__, "..", "..", "test", "paper_style.jl"))   # paper_axis, method colors, phase colors

outdir = get(ENV, "KVK_OUT", joinpath(@__DIR__, "output")); mkpath(outdir)
theme = @pgf {"axis background/.style"="{fill={white!89.803921568!black}}", "x grid style"="{white}", "y grid style"="{white}", "xmajorgrids", "ymajorgrids"}

# --- relaxation methods ------------------------------------------------------------------------------
const Fstart = Tensor{2,3}([0.5 -0.6 -0.3; -0.6 0.5 -0.3; -0.3 -0.3 0.7])
const Fstop  = Tensor{2,3}([1.6 0.6 0.3; 0.6 1.6 0.3; 0.3 0.3 1.3])
# twin catalogue: the 12 rank-one jumps Q U_j - U_i = a ⊗ n between the three wells, every pair spans a plane
twin_dirs = [a ⊗ n for i in 1:3, j in 1:3 if i != j for (Q, a, n) in twin_solutions(kvk_U[i], kvk_U[j])]
twin_lines = NumericalRelaxation._unique_lines(twin_dirs)
twin_planes = CataloguePlanes([(twin_lines[i], twin_lines[j]) for i in eachindex(twin_lines) for j in (i+1):length(twin_lines)])

methods = [
    ("HROC, N = 1000",              "black",          () -> HROC(Fstart, Fstop; n_convexpoints=1000)),
    ("flat-2, generic, h = 0.025", "blue!70!black",   () -> SharedLinePlanes(Fstart, Fstop; planes=SVDCartesianPlanes(), h=0.025)),
    ("flat-2, twins, h = 0.025",     "red!50!white",    () -> SharedLinePlanes(Fstart, Fstop; planes=twin_planes, h=0.025)),
    ("flat-2, twins, h = 0.0125",    "red!80!black",    () -> SharedLinePlanes(Fstart, Fstop; planes=twin_planes, h=0.0125)),
]

function leaves(bt, i=1, w=1.0, out=Tuple{Int,Float64}[])
    if NumericalRelaxation.isleaf(bt, i)
        push!(out, (i, w))
    else
        leaves(bt, 2i, w*bt.nodes[2i].ξ, out); leaves(bt, 2i+1, w*bt.nodes[2i+1].ξ, out)
    end
    return out
end
tree_energy(bt, W) = sum(w*W(bt.nodes[i].F) for (i, w) in leaves(bt))
tree_fractions(bt) = sum(w .* collect(phase_fractions(bt.nodes[i].F)) for (i, w) in leaves(bt))

εs = collect(0.0:0.005:0.46)
results = Dict{String,Any}()
for (name, _, make) in methods
    trees = Vector{Any}(undef, length(εs)); times = zeros(length(εs))
    Threads.@threads for chunk in collect(Iterators.partition(eachindex(εs), cld(length(εs), Threads.nthreads())))
        m = make(); buf = build_buffer(m)
        for k in chunk
            times[k] = @elapsed trees[k] = deepcopy(convexify(m, buf, W_kvk, F0(εs[k])))
        end
    end
    results[name] = (; W = [tree_energy(bt, W_kvk) for bt in trees], Wsharp = [tree_energy(bt, W_sharp) for bt in trees],
                       fractions = reduce(hcat, tree_fractions.(trees)), times, trees)
    @printf("%-28s mean %.3f s per point\n", name, sum(times)/length(times))
end

# --- KVK Fig. 10a, hand-digitized: (ε, energy × 1e3) ---------------------------------------------------
const kvk_maxent = ([0.05, 0.075, 0.1, 0.125, 0.15, 0.175, 0.2, 0.225, 0.25, 0.275, 0.3, 0.325, 0.35, 0.37, 0.39, 0.4, 0.425, 0.45],
                    [2.3, 2.9, 3.4, 3.9, 4.2, 4.7, 4.4, 4.85, 4.6, 4.2, 3.4, 2.7, 1.9, 1.0, 0.1, 0.0, 0.9, 3.0])
const kvk_fft = ([0.0, 0.02, 0.05, 0.075, 0.1, 0.125, 0.15, 0.175, 0.2, 0.225, 0.25, 0.275, 0.3, 0.325, 0.35, 0.375, 0.4, 0.425, 0.45],
                 [0.0, 0.8, 2.1, 2.6, 3.0, 3.3, 3.6, 3.75, 3.75, 3.6, 3.3, 2.9, 2.6, 2.3, 1.7, 0.6, 0.0, 1.0, 3.0])

println("\n ε      F*        W      max-ent    FFT   " * join([@sprintf(" %-12s", first(split(n, ","))[1:min(end, 12)]) for (n, _, _) in methods]))
for ε in (0.05, 0.1, 0.125, 0.2, 0.25, 0.3, 0.35)
    k = findfirst(≈(ε), εs)
    interp(d) = (j = searchsortedfirst(d[1], ε); j > length(d[1]) || d[1][j] < ε ? NaN : d[1][j] ≈ ε ? d[2][j] : d[2][j-1] + (d[2][j] - d[2][j-1])*(ε - d[1][j-1])/(d[1][j] - d[1][j-1]))
    @printf("%.3f  %.2e  %.2e  %.2e  %.2e", ε, W_kvk(F0(ε)), W_sharp(F0(ε)), 1e-3*interp(kvk_maxent), 1e-3*interp(kvk_fft))
    for (n, _, _) in methods
        @printf("  %.2e    ", results[n].W[k])
    end
    println()
end

# --- figure: energies (linear and log), phase fractions ------------------------------------------------
# paper style (test/paper_style.jl): F* and W unrelaxed (gray dashed), exact QW = 0 (green band), HROC black, flat-2 red
# (coarse h light), generic pool blue, KVK results dash-dotted in the literature colors.
# Phases in the paper's well colors: the zero-energy well U₁ = I as austenite (gray), U₂ and U₃ as variants 1 and 2 (cyan, magenta)
const phase_rgb = paper_well_rgb[[1, 2, 6]]
const kvk_maxent_clr, kvk_fft_clr = literature_colors[1], literature_colors[2]
lit(clr, mark) = @pgf {thick, dashdotted, color = clr, mark = mark, mark_size = "1.3pt", "mark options" = "{solid}"}
fine = range(0, 0.46; length=400)
ax_e = @pgf Axis({paper_axis..., xlabel = raw"loading parameter $\varepsilon$", ylabel = raw"energy $\times 10^{3}$", title = "(a)",
                  xmin = 0, xmax = 0.46, ymin = -0.5, ymax = 21, width = "7.5cm", height = "6.5cm", legend_columns = 3,
                  "legend style" = "{font=\\footnotesize, at={(1.78,1.2)}, anchor=south, /tikz/every even column/.append style={column sep=0.12cm}}"},
                 (@pgf Plot({style_W..., color = "gray!50"}, Table(fine, 1e3 .* W_sharp.(F0.(fine))))), LegendEntry(raw"$W$, sharp"),
                 (@pgf Plot(style_W, Table(fine, 1e3 .* W_kvk.(F0.(fine))))), LegendEntry(raw"$F^*$, smoothed"),
                 (@pgf Plot(style_exact, Table([0.0, 0.4], [0.0, 0.0]))), LegendEntry(raw"exact $QW$"),
                 Plot(lit(kvk_maxent_clr, "*"), Table(kvk_maxent...)), LegendEntry("KVK max-ent"),
                 Plot(lit(kvk_fft_clr, "square*"), Table(kvk_fft...)), LegendEntry("KVK FFT"))
for (n, clr, _) in methods
    push!(ax_e, @pgf(Plot({very_thick, no_marks, color = clr}, Table(εs, 1e3 .* results[n].W))), LegendEntry(n))
end
push!(ax_e, raw"\draw[black, densely dotted] (axis cs:0.125,-0.5) -- (axis cs:0.125,21) node[pos=0.95, right, font=\footnotesize] {A};",
            raw"\draw[black, densely dotted] (axis cs:0.25,-0.5) -- (axis cs:0.25,21) node[pos=0.95, right, font=\footnotesize] {B};")
ax_l = @pgf Axis({paper_axis..., xlabel = raw"loading parameter $\varepsilon$", ylabel = raw"$\max(\mathcal{R}W - \min F^*, 10^{-7})$", title = "(b)",
                  ymode = "log", xmin = 0, xmax = 0.4, ymin = 1e-7, ymax = 3e-2, width = "7.5cm", height = "6.5cm"})
Fmin = minimum(W_kvk.(F0.(fine)))   # F* ≤ 0 in the wells: the relaxed F* is bounded below by min F* ≈ -5e-5, not by 0
push!(ax_l, Plot(lit(kvk_maxent_clr, "*"), Table(kvk_maxent[1], max.(1e-3 .* kvk_maxent[2] .- Fmin, 1e-7))),
            Plot(lit(kvk_fft_clr, "square*"), Table(kvk_fft[1], max.(1e-3 .* kvk_fft[2] .- Fmin, 1e-7))))
for (n, clr, _) in methods
    push!(ax_l, @pgf Plot({very_thick, no_marks, color = clr}, Table(εs, max.(results[n].W .- Fmin, 1e-7))))
end
ax_f = @pgf Axis({paper_axis..., xlabel = raw"loading parameter $\varepsilon$", ylabel = "volume fraction", title = "(c)",
                  xmin = 0, xmax = 0.46, ymin = -0.02, ymax = 1.02, width = "7.5cm", height = "6.5cm", legend_pos = "north west"})
fr = results["flat-2, twins, h = 0.0125"].fractions
for (α, clr) in enumerate(phase_rgb)   # phase colors with a black rim, so that the gray of phase 1 stays visible
    push!(ax_f, @pgf(Plot({thin, no_marks, color = "black", double = clr, "double distance" = "1.6pt"}, Table(εs, fr[α, :]))), LegendEntry("phase $α"))
end
gp = @pgf GroupPlot({group_style = {group_size = "3 by 1", "horizontal sep" = "1.5cm"}}, ax_e, ax_l, ax_f)
PGFPlotsX.save(joinpath(outdir, "kvk_fig10.pdf"), gp, include_preamble=true)
PGFPlotsX.save(joinpath(outdir, "kvk_fig10.tex"), gp, include_preamble=false)

# --- laminates at A and B -------------------------------------------------------------------------------
# node dictionary as in compare_afo.jl, with the dominant phase of every leaf
tree_nodes(bt) = Dict(i => (F = Matrix(bt.nodes[i].F), ξ = bt.nodes[i].ξ, leaf = NumericalRelaxation.isleaf(bt, i),
                            well = NumericalRelaxation.isleaf(bt, i) ? argmax(phase_fractions(bt.nodes[i].F)) : 0) for i in findall(bt.active))
function interface(nodes, i)
    U, S, V = svd(nodes[2i+1].F - nodes[2i].F); n = V[:, 1]
    return n ./ (n[findfirst(x -> abs(x) > 1e-6, n)] < 0 ? -1 : 1), S[1]
end
function describe(nodes, i=1, depth=0)
    nd = nodes[i]
    if nd.leaf
        @printf("%sleaf  ξ = %.3f  phase %d  F = %s\n", "  "^depth, nd.ξ, nd.well, round.(nd.F[1:2, 1:2], digits=3))
    else
        n, a = interface(nodes, i)
        @printf("%ssplit ξ = %.3f  normal (%.3f, %.3f, %.3f)  |jump| = %.3f\n", "  "^depth, nd.ξ, n..., a)
        describe(nodes, 2i+1, depth+1); describe(nodes, 2i, depth+1)
    end
end
best = "flat-2, twins, h = 0.0125"
laminates_AB = Dict{String,Any}()
for (label, ε) in (("A", 0.125), ("B", 0.25))
    k = findfirst(≈(ε), εs); bt = results[best].trees[k]
    nodes = tree_nodes(bt)
    println("\nlaminate at $label (ε = $ε), F* relaxed = $(results[best].W[k]), fractions = $(round.(results[best].fractions[:, k], digits=3)):"); describe(nodes)
    ns = unique(n -> round.(n, digits=3), [interface(nodes, i)[1] for (i, nd) in nodes if !nd.leaf])
    println("distinct interface normals: ", length(ns))
    laminates_AB[label] = (; ε, nodes, W = results[best].W[k], fractions = results[best].fractions[:, k])
end
# the RVEs at A and B are drawn by kvk_microstructure.jl (GLMakie, viz environment) from `laminates`
jldsave(joinpath(outdir, "kvk_threewell.jld2"); εs, kvk_maxent, kvk_fft,
        results = Dict(n => (; r.W, r.Wsharp, r.fractions, r.times) for (n, r) in results), laminates = laminates_AB)

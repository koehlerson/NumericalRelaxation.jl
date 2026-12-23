############################################################
# 1D line plots of W, the exact envelope RW (where known) and the approximations
# (discrete HROC, plane kernel, shared-line combination) along lines F(t) = F₀ + t D.
# On rank-one lines (D = a⊗b) every rank-one convex function must be convex in t,
# so a kink pointing up or a dent on such a line is a visible violation;
# rank-two lines carry no such constraint and show how far the relaxation reaches.
# Included at the end of convergence_hroc.jl; runs standalone as well.
############################################################
include(joinpath(@__DIR__, "plane_setup.jl"))
include(joinpath(@__DIR__, "paper_style.jl"))

# discrete convexity defect of sampled values along a line: max_i [gᵢ − ½(gᵢ₋₁ + gᵢ₊₁)]⁺
line_defect(g) = maximum((max(g[i] - (g[i-1] + g[i+1])/2, 0.0) for i in 2:length(g)-1); init=0.0)

E2s = (E2(1,1), E2(1,2), E2(2,1), E2(2,2))
diagT(a, b) = Tensor{2,2}([a 0.0; 0.0 b])

# (title, W, exact RW or nothing, region where RW is known, path, t-range, rank-one?)
lines_2D = [
    (raw"(a) $W_{\mathrm{fail}}$, rank one, $\mathrm{diag}(t,0)$",          W_fail,     W_fail_rc, t -> abs(t) ≤ 3, t -> diagT(t, 0.0), (-3.0, 3.0), true),
    (raw"(b) $W_{\mathrm{fail}}$, rank two, $\mathrm{diag}(t,t)$",          W_fail,     W_fail_rc, t -> abs(t) ≤ 3, t -> diagT(t, t),   (-3.0, 3.0), false),
    (raw"(c) KSD, rank one, $[t\ 0.1;\ 0.1\ 0.3]$",      W_KSD,      W_KSD_rc,  t -> true, t -> Tensor{2,2}([t 0.1; 0.1 0.3]), (-1.2, 1.2), true),
    (raw"(d) KSD, rank two, $t\,\boldsymbol{I}$",                   W_KSD,      W_KSD_rc,  t -> true, t -> diagT(t, t),     (-0.8, 0.8), false),
    (raw"(e) StVK-type, rank one, $[t\ 0.1;\ 0.1\ {-0.3}]$",    W_STVK,     W_STVK_rc, t -> true, t -> Tensor{2,2}([t 0.1; 0.1 -0.3]), (-1.6, 1.6), true),
    (raw"(f) StVK-type, rank two, $[t\ 0.1;\ 0.1\ t]$",       W_STVK,     W_STVK_rc, t -> true, t -> Tensor{2,2}([t 0.1; 0.1 t]), (-1.6, 1.6), false),
    (raw"(g) four-well, rank one, $\mathrm{diag}(t,0)$",      W_fourwell, zero_rc,   t -> abs(t) ≤ 1, t -> diagT(t, 0.0), (-1.6, 1.6), true),
    (raw"(h) T4, rank one, $\mathrm{diag}(t,0)$",             W_T4,       zero_rc,   t -> abs(t) ≤ 1, t -> diagT(t, 0.0), (-2.0, 2.0), true),
]

pk2 = PlaneKernel(L=6.0, h=0.05, cartesian=true, box=(F2_start, F2_stop))
methods_2D = [
    (raw"HROC, $N=1000$",  "black",          () -> (cs = HROC(F2_start, F2_stop; GLcheck=false, n_convexpoints=1000, maxlevel=10); buf = build_buffer(cs);
                                              (W, F) -> hroc_value(cs, buf, W, F))),
    ("flat-2, single planes", "blue!70!black",  () -> ((W, F) -> plane_kernel(W, F, pk2, lines2))),
    ("flat-2, shared lines", "red!80!black",   () -> ((W, F) -> shared_line_kernel(W, F, pk2, lines2))),
]
nt = 49

function line_data(lines, methods, nt)
    map(lines) do (title, W, Wrc, known, path, (t0, t1), _)
        ts = collect(range(t0, t1; length=nt)); Fs = path.(ts)
        vals = Dict{String,Vector{Float64}}("W" => W.(Fs))
        for (label, _, factory) in methods
            vals[label] = tmap(() -> (g = factory(); F -> g(W, F)), Fs)
        end
        Wrc === nothing || (vals["exact RW"] = [known(t) ? Wrc(F) : NaN for (t, F) in zip(ts, Fs)])
        (ts, vals)
    end
end

function report(lines, data, methods)
    for ((title, _, Wrc, _, _, _, r1), (ts, vals)) in zip(lines, data)
        println(title)
        for label in ("W", first.(methods)...)
            g = vals[label]
            err = haskey(vals, "exact RW") ? maximum(abs(g[i] - vals["exact RW"][i]) for i in eachindex(g) if !isnan(vals["exact RW"][i])) : NaN
            @printf("  %-14s max error on known part = %.3e   convexity defect along line = %.3e%s\n",
                    label, err, line_defect(g), r1 ? "" : "  (not a rank-one line: no constraint)")
        end
    end
end

function line_groupplot(lines, data, methods; ncols=2, width="7.5cm", height="5.2cm")
    gp = @pgf GroupPlot({group_style = {group_size = "$ncols by $(cld(length(lines), ncols))", "horizontal sep"="$(ncols == 2 ? 1.6 : 2.3)cm", "vertical sep"="2.0cm"},
                         height = height, width = width})
    for (k, ((title, _, _, _, _, _, _), (ts, vals))) in enumerate(zip(lines, data))
        approx = vcat((vals[l] for (l, _, _) in methods)...)
        haskey(vals, "exact RW") && append!(approx, filter(!isnan, vals["exact RW"]))
        lo, hi = minimum(approx), maximum(approx)
        pad = max(0.08*(hi - lo), 1e-3*max(abs(hi), 1.0))
        ax = PGFPlotsX.Axis(@pgf({paper_axis..., title = title, xlabel = raw"$t$", ylabel = "energy",
                                  ymin = lo - pad, ymax = hi + 3pad, xmin = ts[1], xmax = ts[end],
                                  legend_style = "{font=\\footnotesize, at={($(ncols == 2 ? 1.1 : 1.65),1.25)}, anchor=south, legend columns=-1, /tikz/every even column/.append style={column sep=0.4cm}}"}))
        push!(ax, Plot(style_W, Table(ts, vals["W"])))
        k == 1 && push!(ax, LegendEntry(raw"$W$"))
        if haskey(vals, "exact RW")
            push!(ax, Plot(@pgf({style_exact..., unbounded_coords = "jump"}), Table(ts, vals["exact RW"])))
            k == 1 && push!(ax, LegendEntry(raw"exact $W^{\mathrm{rc}}$"))
        end
        for (label, clr, _) in methods
            style = @pgf({no_marks, very_thick, color = clr})
            push!(ax, Plot(style, Table(ts, vals[label])))
            k == 1 && push!(ax, LegendEntry(label))
        end
        push!(gp, ax)
    end
    return gp
end

data_2D = line_data(lines_2D, methods_2D, nt)
println("\n=== 2D lines ===")
report(lines_2D, data_2D, methods_2D)
gp_lines2 = line_groupplot(lines_2D, data_2D, methods_2D)
PGFPlotsX.save("line_plots_2D.pdf", gp_lines2, include_preamble=true)
PGFPlotsX.save("line_plots_2D.tex", gp_lines2, include_preamble=false)

if get(ENV, "LINE_PLOTS_3D", "true") == "true"   # LINE_PLOTS_3D=false: only the 2D figure
############################################################
# Cu-Al-Ni (Δw = 0): twin and habit lines are rank-one with RW = 0 on [0, 1];
# the straight austenite-martensite segment I → U₁ is a rank-three line
############################################################
lines_3D = [
    ("Cu-Al-Ni: rank-one habit line I + t b⊗m",     W_CuAlNi, zero_rc, t -> 0 ≤ t ≤ 1, t -> I3 + t*bm,                 (-0.25, 1.25), true),
    ("Cu-Al-Ni: rank-one twin line U1 + t a⊗n",      W_CuAlNi, zero_rc, t -> 0 ≤ t ≤ 1, t -> CuAlNi_U[1] + t*an,        (-0.25, 1.25), true),
    ("Cu-Al-Ni: rank-three line I + t (U1 - I)",     W_CuAlNi, nothing, t -> false,     t -> I3 + t*(CuAlNi_U[1] - I3), (-0.25, 1.25), false),
]
pk3 = PlaneKernel(L=0.3, h=0.015, GLcheck=true)
methods_3D = [
    ("HROC N=200",                "black",         () -> (cs = HROC(F3_start, F3_stop; GLcheck=true, n_convexpoints=200, maxlevel=10); buf = build_buffer(cs);
                                                          (W, F) -> hroc_value(cs, buf, W, F))),
    ("shared-line SVD+Cart",      "blue!70!black", () -> ((W, F) -> shared_line_kernel(W, F, PlaneKernel(L=0.3, h=0.015, cartesian=true, GLcheck=true), lines3))),
    ("shared-line catalogue",     "red!80!black",  () -> ((W, F) -> shared_line_value(W, F, catalogue_planes_both(F), pk3))),
]
data_3D = line_data(lines_3D, methods_3D, 31)
println("\n=== Cu-Al-Ni lines ===")
report(lines_3D, data_3D, methods_3D)
gp_lines3 = line_groupplot(lines_3D, data_3D, methods_3D; ncols=3, width="6.2cm")
PGFPlotsX.save("CuAlNi_lines.pdf", gp_lines3, include_preamble=true)
PGFPlotsX.save("CuAlNi_lines.tex", gp_lines3, include_preamble=false)
end

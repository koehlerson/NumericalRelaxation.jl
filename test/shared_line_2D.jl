############################################################
# Error against W-calls at single 2D points (paper figure shared_line_2D): HROC (N = 100 … 30 000), flat-2 (best single
# plane) and flat-2 (shared-line combination) on the generic SVD + Cartesian pool (15 planes), h = 0.2 … 0.02.
# Included by plane_comparison.jl; runs standalone as well.
############################################################
isdefined(Main, :plane_theme) || include(joinpath(@__DIR__, "plane_setup.jl"))
include(joinpath(@__DIR__, "paper_style.jl"))
"\\usepackage{amsmath,bm}" in PGFPlotsX.CUSTOM_PREAMBLE || push!(PGFPlotsX.CUSTOM_PREAMBLE, "\\usepackage{amsmath,bm}")
isdefined(Main, :cases2) || (cases2 = [
        (W_KSD,   W_KSD_rc,   Tensor{2,2}([0.2 0.1; 0.1 0.3]),    "KSD, laminate region"),
        (W_KSD,   W_KSD_rc,   Tensor{2,2}([-0.35 0.0; 0.0 -0.45]), "KSD, greedy-stuck"),
        (W_KSD,   W_KSD_rc,   Tensor{2,2}([0.2 0.1; 0.05 -0.15]),  "KSD, generic"),
        (W_multi, W_multi_rc, Tensor{2,2}([0.3 0.1; -0.1 0.4]),   "multiwell"),
        (W_fail,  W_fail_rc,  zero(Tensor{2,2}),                  "Wfail at F = 0"),
        (W_STVK,  W_STVK_rc,  Tensor{2,2}([0.5 0.1; 0.1 -0.3]),   "StVK-type"),
    ])
isdefined(Main, :Ns_hroc) || (Ns_hroc = [100, 300, 1000, 3000, 10_000, 30_000])

cases_sl = vcat(cases2, [(W_fourwell, zero_rc, zero(Tensor{2,2}), "four-well at F = 0"),
                         (W_T4,       zero_rc, zero(Tensor{2,2}), "T4 at F = 0")])
hs_sl = [0.2, 0.1, 0.05, 0.02]
sl_methods = [("flat-2, single planes", (W, F, pk) -> plane_kernel(W, F, pk, lines2), "blue!70!black"),
              ("flat-2, shared lines", (W, F, pk) -> shared_line_kernel(W, F, pk, lines2), "red!80!black")]

res_sl = map(cases_sl) do (W, Wrc, F, name)
    res = Dict{String,NTuple{2,Vector{Float64}}}()
    errs = Float64[]; calls = Float64[]
    for N in Ns_hroc
        cs = HROC(F2_start, F2_stop; GLcheck=false, n_convexpoints=N, maxlevel=10)
        buf = build_buffer(cs)
        push!(errs, max(abs(hroc_value(cs, buf, W, F) - Wrc(F)), 1e-16))
        PLANE_WCALLS[] = 0; convexify(cs, buf, counted(W), F); push!(calls, PLANE_WCALLS[])
    end
    res["HROC discrete"] = (errs, calls)
    for (label, kernel, _) in sl_methods
        errs = Float64[]; calls = Float64[]
        for h in hs_sl
            pk = PlaneKernel(; h, cartesian=true)
            push!(errs, max(abs(kernel(W, F, pk) - Wrc(F)), 1e-16))
            PLANE_WCALLS[] = 0; kernel(counted(W), F, pk); push!(calls, PLANE_WCALLS[])
        end
        res[label] = (errs, calls)
    end
    res
end

println("\n=== 2D: flat-2 vs. flat-2 (SVD+Cart pool, 15 planes) ===")
for ((_, _, _, name), res) in zip(cases_sl, res_sl)
    @printf("%-26s HROC best=%.2e |", name, minimum(res["HROC discrete"][1]))
    for (label, _, _) in sl_methods
        @printf("  %s: %s", label, join((@sprintf("%.1e", e) for e in res[label][1]), " "))
    end
    println()
end

sl_titles = [raw"(a) KSD, laminate region", raw"(b) KSD, HROC stuck", raw"(c) KSD, generic point", raw"(d) multiwell",
             raw"(e) $W_{\mathrm{fail}}$ at $\bm{0}$", raw"(f) StVK-type", raw"(g) four-well at $\bm{0}$", raw"(h) T4 at $\bm{0}$"]
gp_sl = @pgf GroupPlot({group_style = {group_size = "4 by 2", "horizontal sep"="1.8cm", "vertical sep"="2.0cm"}, height = "5cm", width = "5.2cm"})
for (k, ((_, _, _, name), res)) in enumerate(zip(cases_sl, res_sl))
    ax = PGFPlotsX.Axis(@pgf({paper_axis..., title = sl_titles[k], xlabel = raw"evaluations of $W$", ylabel = "error", xmode = "log", ymode = "log",
                              ymin = 1e-17, ymax = 1e3, legend_style = raw"{font=\footnotesize, at={(2.35,1.2)}, anchor=south, legend columns=-1, /tikz/every even column/.append style={column sep=0.4cm}}"}))
    for (label, st) in (("HROC", style_hroc), [(l, @pgf({no_marks, very_thick, color = c})) for (l, _, c) in sl_methods]...)
        errs, calls = res[label == "HROC" ? "HROC discrete" : label]
        push!(ax, Plot(@pgf({st..., mark = "*", mark_size = "1.2pt"}), Table(calls, errs)))
        k == 1 && push!(ax, LegendEntry(label))
    end
    push!(gp_sl, ax)
end
PGFPlotsX.save("shared_line_2D.pdf", gp_sl, include_preamble=true)
PGFPlotsX.save("shared_line_2D.tex", gp_sl, include_preamble=false)

############################################################
# Plane kernel (second-order, separately convex envelope on rank-one planes) vs. discrete HROC
#  (1) 2D benchmarks: error vs. W-calls
#  (2) 2D rank-one convexity defect maps of the approximations on a sheared slice
#  (3) 3D Cu-Al-Ni six-well model: twin / habit-plane laminates (RW = 0), path and defect
# Included at the end of convergence_hroc.jl; runs standalone as well.
############################################################
include(joinpath(@__DIR__, "plane_setup.jl"))

############################################################
# (1) 2D error vs. W-calls
############################################################
cases2 = [
    (W_KSD,   W_KSD_rc,   Tensor{2,2}([0.2 0.1; 0.1 0.3]),    "KSD, laminate region"),
    (W_KSD,   W_KSD_rc,   Tensor{2,2}([-0.35 0.0; 0.0 -0.45]), "KSD, greedy-stuck"),
    (W_KSD,   W_KSD_rc,   Tensor{2,2}([0.2 0.1; 0.05 -0.15]),  "KSD, generic"),
    (W_multi, W_multi_rc, Tensor{2,2}([0.3 0.1; -0.1 0.4]),   "multiwell"),
    (W_fail,  W_fail_rc,  zero(Tensor{2,2}),                  "Wfail at F = 0"),
    (W_STVK,  W_STVK_rc,  Tensor{2,2}([0.5 0.1; 0.1 -0.3]),   "StVK-type"),
]
Ns_hroc = [100, 300, 1000, 3000, 10_000, 30_000]
hs_plane = [0.2, 0.1, 0.05, 0.02, 0.01]
plane_methods2 = [("plane SVD", false, "orange!80!black"), ("plane SVD+Cart", true, "blue!70!black")]

function sweep_case(W, Wrc, F)
    res = Dict{String,NTuple{3,Vector{Float64}}}()
    errs = Float64[]; calls = Float64[]; times = Float64[]
    for N in Ns_hroc
        cs = HROC(F2_start, F2_stop; GLcheck=false, n_convexpoints=N, maxlevel=10)
        buf = build_buffer(cs)
        v = hroc_value(cs, buf, W, F)
        PLANE_WCALLS[] = 0; convexify(cs, buf, counted(W), F)
        push!(calls, PLANE_WCALLS[])
        push!(times, minimum(@elapsed(convexify(cs, buf, W, F)) for _ in 1:3))
        push!(errs, max(abs(v - Wrc(F)), 1e-16))
    end
    res["HROC discrete"] = (errs, calls, times)
    for (label, cart, _) in plane_methods2
        errs = Float64[]; calls = Float64[]; times = Float64[]
        for h in hs_plane
            pk = PlaneKernel(; h, cartesian=cart)
            v = plane_kernel(W, F, pk, lines2)
            PLANE_WCALLS[] = 0; plane_kernel(counted(W), F, pk, lines2)
            push!(calls, PLANE_WCALLS[])
            push!(times, minimum(@elapsed(plane_kernel(W, F, pk, lines2)) for _ in 1:3))
            push!(errs, max(abs(v - Wrc(F)), 1e-16))
        end
        res[label] = (errs, calls, times)
    end
    return res
end

res2 = [sweep_case(W, Wrc, F) for (W, Wrc, F, _) in cases2]

println("\n=== 2D: error / W-calls / time ===")
for ((_, _, _, name), res) in zip(cases2, res2)
    println(name)
    for (label, par) in (("HROC discrete", Ns_hroc), [(l, hs_plane) for (l, _, _) in plane_methods2]...)
        errs, calls, times = res[label]
        for k in eachindex(par)
            @printf("  %-15s %-8s err=%.3e  Wcalls=%9d  t=%8.2f ms\n", label,
                    label == "HROC discrete" ? "N=$(par[k])" : "h=$(par[k])", errs[k], calls[k], 1e3*times[k])
        end
    end
end

function plane_error_groupplot(results, cases)
    gp = @pgf GroupPlot({group_style = {group_size = "3 by $(cld(length(cases),3))", "horizontal sep"="2.0cm", "vertical sep"="2.0cm"},
                         height = "5.5cm", width = "6cm"})
    for (k, ((_, _, _, name), res)) in enumerate(zip(cases, results))
        ax = PGFPlotsX.Axis(@pgf({plane_theme..., title = name, xlabel = "W-calls", ylabel = "Error", xmode = "log", ymode = "log",
                                  ymin = 1e-17, ymax = 1e3,
                                  legend_style = raw"{font=\tiny, at={(0.02,0.02)}, anchor=south west}"}))
        for (label, clr) in (("HROC discrete", "black"), [(l, c) for (l, _, c) in plane_methods2]...)
            errs, calls, _ = res[label]
            push!(ax, @pgf Plot({mark = "*", mark_size = "1pt", thick, color = clr}, Table(calls, errs)))
            k == 1 && push!(ax, LegendEntry(label))
        end
        push!(gp, ax)
    end
    return gp
end

gp_plane2 = plane_error_groupplot(res2, cases2)
PGFPlotsX.save("plane_vs_hroc_2D.pdf", gp_plane2, include_preamble=true)
PGFPlotsX.save("plane_vs_hroc_2D.tex", gp_plane2, include_preamble=false)

############################################################
# (2) 2D rank-one convexity defect on the sheared slice (paper figure r1_defect_2D)
############################################################
include(joinpath(@__DIR__, "r1_defect_2D.jl"))

############################################################
# (3) 3D Cu-Al-Ni: zero-energy twin (U₁ | Q U₅) and habit-plane (austenite | twins) laminates
############################################################
Ns_hroc3 = [50, 100, 200, 500, 1000]
hs_plane3 = [0.03, 0.015, 0.01, 0.005]
cases3 = [(F_twin, "twin"), (F_habit, "habit")]
res3 = Dict{Tuple{String,String},NTuple{2,Vector{Float64}}}()
println("\n=== 3D Cu-Al-Ni (RW = 0): error / W-calls / time ===")
for (F, name) in cases3
    @printf("%s: W(F) = %.4e\n", name, W_CuAlNi(F))
    errs = Float64[]; calls = Float64[]
    for N in Ns_hroc3
        cs = HROC(F3_start, F3_stop; GLcheck=true, n_convexpoints=N, maxlevel=10)
        buf = build_buffer(cs)
        t = @elapsed v = hroc_value(cs, buf, W_CuAlNi, F)
        PLANE_WCALLS[] = 0; convexify(cs, buf, counted(W_CuAlNi), F)
        push!(errs, abs(v)); push!(calls, PLANE_WCALLS[])
        @printf("  HROC discrete   N=%-6d err=%.3e  Wcalls=%9d  t=%8.1f ms\n", N, abs(v), calls[end], 1e3t)
    end
    res3[(name, "HROC discrete")] = (errs, calls)
    for (label, cart, kind) in (("plane SVD", false, :generic), ("plane SVD+Cart", true, :generic),
                                ("plane catalogue", false, :catalogue), ("plane oracle", false, :oracle))
        errs = Float64[]; calls = Float64[]
        for h in hs_plane3
            pk = PlaneKernel(; L=0.3, h, cartesian=cart, GLcheck=true)
            planes = kind == :oracle ? oracle_planes[name] :
                     kind == :catalogue ? catalogue_planes_both(F) : candidate_planes(W_CuAlNi, F, pk, lines3)
            t = @elapsed v = plane_kernel_on(W_CuAlNi, F, pk, planes)
            PLANE_WCALLS[] = 0; plane_kernel_on(counted(W_CuAlNi), F, pk, planes)
            push!(errs, abs(v)); push!(calls, PLANE_WCALLS[])
            @printf("  %-15s h=%-6g err=%.3e  Wcalls=%9d  t=%8.1f ms  (%d planes)\n", label, h, abs(v), calls[end], 1e3t, length(planes))
        end
        res3[(name, label)] = (errs, calls)
    end
end

# energy and rank-one convexity defect along the habit path I + μ b⊗m (RW = 0 for μ ∈ [0,1])
μs = collect(range(-0.25, 1.25; length=31))
path3 = [I3 + μ*bm for μ in μs]
defect_lines3 = vcat([basevec(Vec{3}, i) ⊗ basevec(Vec{3}, j) for i in 1:3 for j in 1:3],
                     random_rank_one_lines(3, 12), [bm/norm(bm), Ran/norm(Ran)])
path_methods3 = [
    ("W", "gray!70", () -> W_CuAlNi),
    ("HROC N=200", "black", () -> (cs = HROC(F3_start, F3_stop; GLcheck=true, n_convexpoints=200, maxlevel=10);
                                    buf = build_buffer(cs); F -> hroc_value(cs, buf, W_CuAlNi, F))),
    ("plane SVD+Cart h=0.015", "blue!70!black", () -> (pk = PlaneKernel(L=0.3, h=0.015, cartesian=true, GLcheck=true);
                                                       F -> plane_kernel(W_CuAlNi, F, pk, lines3))),
    ("plane catalogue h=0.015", "red!70!black", () -> (pk = PlaneKernel(L=0.3, h=0.015, GLcheck=true);
                                                       F -> plane_kernel_on(W_CuAlNi, F, pk, catalogue_planes_both(F)))),
]
path_vals = Dict{String,Vector{Float64}}(); path_defects = Dict{String,Vector{Float64}}()
println("\n=== 3D Cu-Al-Ni along I + μ b⊗m: value and defect ===")
for (mname, _, factory) in path_methods3
    t = @elapsed begin
        path_vals[mname] = tmap(factory, path3)
        path_defects[mname] = tmap(() -> (g = factory(); F -> r1_defect(g, F, defect_lines3, (0.02,))), path3)
    end
    inside = 0 .≤ μs .≤ 1
    @printf("  %-24s max value on [0,1]=%.3e  max defect=%.3e  mean defect=%.3e  (%.1fs)\n",
            mname, maximum(path_vals[mname][inside]), maximum(path_defects[mname]), sum(path_defects[mname])/length(μs), t)
end

gp3 = @pgf GroupPlot({group_style = {group_size = "2 by 2", "horizontal sep"="2.2cm", "vertical sep"="2.0cm"}, height = "5.5cm", width = "6.5cm"})
for (F, name) in cases3
    ax = PGFPlotsX.Axis(@pgf({plane_theme..., title = "Cu-Al-Ni $name laminate (RW = 0)", xlabel = "W-calls", ylabel = "Error",
                              xmode = "log", ymode = "log", legend_style = raw"{font=\tiny, at={(0.5,0.5)}, anchor=center}"}))
    for (label, clr) in (("HROC discrete", "black"), ("plane SVD", "orange!80!black"), ("plane SVD+Cart", "blue!70!black"), ("plane catalogue", "red!70!black"), ("plane oracle", "green!55!black"))
        errs, calls = res3[(name, label)]
        push!(ax, @pgf Plot({mark = "*", mark_size = "1pt", thick, color = clr}, Table(calls, max.(errs, 1e-16))))
        name == "twin" && push!(ax, LegendEntry(label))
    end
    push!(gp3, ax)
end
ax_val = PGFPlotsX.Axis(@pgf({plane_theme..., title = raw"energy along $I + \mu\, b\otimes m$", xlabel = raw"$\mu$", ylabel = "energy",
                             legend_style = raw"{font=\tiny, at={(0.02,0.98)}, anchor=north west}"}))
ax_def = PGFPlotsX.Axis(@pgf({plane_theme..., title = "rank-one convexity defect", xlabel = raw"$\mu$", ylabel = "defect", ymode = "log"}))
for (mname, clr, _) in path_methods3
    style = mname == "W" ? @pgf({mark = "none", line_width = "2.5pt", dashed, color = clr}) : @pgf({mark = "none", thick, color = clr})
    push!(ax_val, Plot(style, Table(μs, path_vals[mname])))
    push!(ax_val, LegendEntry(mname))
    push!(ax_def, @pgf Plot({mark = "*", mark_size = "1pt", thick, color = clr}, Table(μs, max.(path_defects[mname], 1e-12))))
end
push!(ax_val, @pgf Plot({mark = "none", thick, dashed, color = "green!55!black"}, Table([0.0, 1.0], [0.0, 0.0])))
push!(ax_val, LegendEntry("exact RW"))
push!(gp3, ax_val); push!(gp3, ax_def)
PGFPlotsX.save("CuAlNi_plane_vs_hroc.pdf", gp3, include_preamble=true)
PGFPlotsX.save("CuAlNi_plane_vs_hroc.tex", gp3, include_preamble=false)

############################################################
# (4) Shared-line combination of planes (same planes, same W-calls as the plane kernel)
#     2D benchmarks + four-well (branch-dependent inner directions) + T4, and Cu-Al-Ni
############################################################
include(joinpath(@__DIR__, "shared_line_2D.jl"))

# Cu-Al-Ni: generic pool (SVD + Cartesian, 66 planes) and the material catalogue (512 planes)
println("\n=== 3D Cu-Al-Ni (RW = 0): plane vs. shared-line ===")
res3_sl = Dict{Tuple{String,String},NTuple{2,Vector{Float64}}}()
for (F, name) in cases3
    for (label, planes_of, combine) in (("plane SVD+Cart", F -> candidate_planes(W_CuAlNi, F, PlaneKernel(cartesian=true), lines3), false),
                                       ("shared-line SVD+Cart", F -> candidate_planes(W_CuAlNi, F, PlaneKernel(cartesian=true), lines3), true),
                                       ("plane catalogue", catalogue_planes_both, false),
                                       ("shared-line catalogue", catalogue_planes_both, true))
        errs = Float64[]; calls = Float64[]
        for h in (0.03, 0.015, 0.01)
            pk = PlaneKernel(; L=0.3, h, GLcheck=true)
            planes = planes_of(F)
            kernel = W -> combine ? shared_line_value(W, F, planes, pk) : plane_kernel_on(W, F, pk, planes)
            t = @elapsed v = kernel(W_CuAlNi)
            PLANE_WCALLS[] = 0; kernel(counted(W_CuAlNi))
            push!(errs, abs(v)); push!(calls, PLANE_WCALLS[])
            @printf("  %-6s %-22s h=%-6g err=%.3e  Wcalls=%9d  t=%8.1f ms\n", name, label, h, abs(v), calls[end], 1e3t)
        end
        res3_sl[(name, label)] = (errs, calls)
    end
end

sl_path_fac = () -> (pk = PlaneKernel(L=0.3, h=0.015, GLcheck=true); F -> shared_line_value(W_CuAlNi, F, catalogue_planes_both(F), pk))
t = @elapsed begin
    path_vals["shared-line catalogue h=0.015"] = tmap(sl_path_fac, path3)
    path_defects["shared-line catalogue h=0.015"] = tmap(() -> (g = sl_path_fac(); F -> r1_defect(g, F, defect_lines3, (0.02,))), path3)
end
for m in ("HROC N=200", "plane catalogue h=0.015", "shared-line catalogue h=0.015")
    @printf("  path %-30s max value on [0,1]=%.3e  max defect=%.3e  mean defect=%.3e\n", m,
            maximum(path_vals[m][0 .≤ μs .≤ 1]), maximum(path_defects[m]), sum(path_defects[m])/length(μs))
end

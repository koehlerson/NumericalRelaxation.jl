############################################################
# 2D rank-one convexity defect on the sheared slice F = [x 0.15; -0.1 y] (paper Fig. "defect")
#   relative defect max_{A,ε} [g(F) - ½(g(F+εA)+g(F-εA))]⁺ / (max W - min W on the slice)
# Columns: W, HROC (N = 1000), flat-k (SharedLinePlanes: shared-line combination, fixed box [-3,3], generic
# SVD+Cartesian pool, h = 0.05) and the exact envelope. Included by plane_comparison.jl; runs standalone as well.
############################################################
isdefined(Main, :plane_theme) || include(joinpath(@__DIR__, "plane_setup.jl"))
include(joinpath(@__DIR__, "paper_style.jl"))

defect_xs = collect(range(-1.0, 1.0; length=21))
defect_pts = [Tensor{2,2}([x 0.15; -0.1 y]) for x in defect_xs, y in defect_xs]
defect_lines2 = vcat(lines2, random_rank_one_lines(2, 8))
defect_εs = (0.05, 0.25)
defect_h = 0.05

defect_energies = [(W_KSD, W_KSD_rc, "KSD"), (W_STVK, W_STVK_rc, "StVK-type"), (W_fail, W_fail_rc, raw"$W_{\mathrm{fail}}$")]
flatk_factory(W; h=defect_h) = () -> (slp = SharedLinePlanes(F2_start, F2_stop; h, GLcheck=false); buf = build_buffer(slp);
                                       F -> NumericalRelaxation.eval(convexify(slp, buf, W, F), W)[3])
defect_methods(W, Wrc) = [
    (raw"$W$", () -> W),
    ("HROC", () -> (cs = HROC(F2_start, F2_stop; GLcheck=false, n_convexpoints=1000, maxlevel=10);
                    buf = build_buffer(cs); F -> hroc_value(cs, buf, W, F))),
    ("flat-k", flatk_factory(W)),
    (raw"exact $W^{\mathrm{rc}}$", () -> Wrc)]

defect_results = Dict{Tuple{String,String},Matrix{Float64}}()
println("\n=== 2D: relative rank-one convexity defect on F = [x 0.15; -0.1 y], x,y ∈ [-1,1] ===")
for (W, Wrc, ename) in defect_energies
    Wvals = W.(defect_pts); scale = maximum(Wvals) - minimum(Wvals)
    for (mname, factory) in defect_methods(W, Wrc)
        local t, d
        t = @elapsed d = tmap(() -> (g = factory(); F -> r1_defect(g, F, defect_lines2, defect_εs)), vec(defect_pts))
        D = reshape(d, size(defect_pts)) ./ scale
        defect_results[(ename, mname)] = D
        @printf("  %-22s %-22s max=%.3e  mean=%.3e  frac>1e-6=%.3f  frac>1e-3=%.3f  (%.1fs)\n",
                ename, mname, maximum(D), sum(D)/length(D), count(>(1e-6), D)/length(D), count(>(1e-3), D)/length(D), t)
    end
    # flat-k against flat-2 (best single plane of the same 15 planes, same box and h: the relaxed planes of the flat-k buffer at F)
    # and against the exact envelope on the slice
    vk2 = tmap(() -> (slp = SharedLinePlanes(F2_start, F2_stop; h=defect_h, GLcheck=false); buf = build_buffer(slp); c = (length(buf.s)+1)÷2;
                      F -> (bt = convexify(slp, buf, W, F); v2 = min(W(F), minimum(buf.lines[c, 1, p] for p in eachindex(buf.planes)));
                            NumericalRelaxation.eval(bt, W)[3] - v2)), vec(defect_pts))
    vk = tmap(flatk_factory(W), vec(defect_pts)); ex = Wrc.(vec(defect_pts))
    @printf("  %-22s flat-k - flat-2: min %.2e, max %.2e; flat-k error: max %.2e, mean %.2e\n", ename, minimum(vk2), maximum(vk2),
            maximum(abs.(vk .- ex)), sum(abs.(vk .- ex))/length(vk))
end

function defect_groupplot(results, energies)
    names = first.(defect_methods(energies[1][1], energies[1][2]))
    ncols, nrows = length(names), length(energies)
    sz, vsep = 3.4, 1.0
    gp = @pgf GroupPlot({group_style = {group_size = "$ncols by $nrows", "horizontal sep"="0.35cm", "vertical sep"="$(vsep)cm",
                                        "xlabels at" = "edge bottom", "ylabels at" = "edge left",
                                        "xticklabels at" = "edge bottom", "yticklabels at" = "edge left"},
                         "scale only axis", height = "$(sz)cm", width = "$(sz)cm"})
    for (r, (_, _, ename)) in enumerate(energies), (k, mname) in enumerate(names)
        z = log10.(max.(results[(ename, mname)], 1e-10))
        opts = @pgf {view = "{0}{90}", xmin = -1, xmax = 1, ymin = -1, ymax = 1, xlabel = raw"$F_{11}$",
                     ylabel = "$ename\\\\[2pt] \$F_{22}\$", "ylabel style" = "{align=center}",
                     point_meta_min = -10, point_meta_max = 0, turbo...,
                     title = r == 1 ? mname : "", xtick = [-1, 0, 1], ytick = [-1, 0, 1]}
        if r == 1 && k == ncols
            opts["colorbar"] = nothing
            opts["colorbar style"] = "{height=$(nrows*sz + (nrows-1)*vsep)cm, at={(1.06,1)}, anchor=north west, " *
                                     "ytick={-10,-8,...,0}, ylabel={\$\\log_{10}\$ relative defect (dimensionless)}}"
        end
        push!(gp, PGFPlotsX.Axis(opts, @pgf Plot3({surf, shader = "flat corner", "mesh/rows" = length(defect_xs)},
                                                  Table(repeat(defect_xs, outer=length(defect_xs)),
                                                        repeat(defect_xs, inner=length(defect_xs)), vec(z)))))
    end
    return gp
end

gp_defect2 = defect_groupplot(defect_results, defect_energies)
PGFPlotsX.save("r1_defect_2D.pdf", gp_defect2, include_preamble=true)
PGFPlotsX.save("r1_defect_2D.tex", gp_defect2, include_preamble=false)

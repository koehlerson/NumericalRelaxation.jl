# Force-depth curves (normalized as in Aubry, Fago & Ortiz 2003, Fig. 9) and microstructure on the
# symmetry plane y = 0 at maximum depth, from the JLD2 output of run.jl.
using JLD2, PGFPlotsX, Printf

outdir = get(ENV, "CUALNI_OUT", joinpath(@__DIR__, "output"))
theme = @pgf {"axis background/.style"="{fill={white!89.803921568!black}}", "x grid style"="{white}", "y grid style"="{white}", "xmajorgrids", "ymajorgrids"}

hist = Dict(name => load(joinpath(outdir, "$(name)_history.jld2")) for name in ("relaxed", "unrelaxed"))
# normalization: E₀ = V₀ C₁₁(austenite) for the full specimen (four quarters of 20 mm cubes), F₀ = E₀ / R
V0 = 4*20.0^3; C11 = 141.76; R = 15.0
E0 = V0*C11; F0 = E0/R

ax_f = @pgf Axis({theme..., xlabel = "depth of indentation (mm)", ylabel = raw"$F / F_0$", title = "Indentation force",
                  legend_pos = "north west"})
ax_e = @pgf Axis({theme..., xlabel = "depth of indentation (mm)", ylabel = raw"$E / E_0$", title = "Total energy",
                  legend_pos = "north west"})
for (name, clr) in (("unrelaxed", "black"), ("relaxed", "red!80!black"))
    h = hist[name]
    push!(ax_f, @pgf Plot({mark = "*", mark_size = "1.2pt", thick, color = clr}, Table(h["depth"], h["force"] ./ F0)))
    push!(ax_f, LegendEntry(name))
    push!(ax_e, @pgf Plot({mark = "*", mark_size = "1.2pt", thick, color = clr}, Table(h["depth"], h["energy"] ./ E0)))
    push!(ax_e, LegendEntry(name))
    for (d, f, st) in zip(h["depth"], h["force"], h["status"])
        @printf("%-9s d = %.3f mm  F = %9.3f kN  F/F0 = %.3e  %s\n", name, d, f, f/F0, st)
    end
end
gp = @pgf GroupPlot({group_style = {group_size = "2 by 1", "horizontal sep" = "2cm"}, height = "6cm", width = "7.5cm"}, ax_f, ax_e)
PGFPlotsX.save(joinpath(outdir, "force_depth.pdf"), gp, include_preamble=true)
PGFPlotsX.save(joinpath(outdir, "force_depth.tex"), gp, include_preamble=false)

# microstructure on the symmetry plane y ≈ 0 at maximum depth: martensite fraction and laminate order
imax = argmax(hist["relaxed"]["depth"])
step = load(joinpath(outdir, @sprintf("relaxed_step%03d.jld2", imax)))
unstep = load(joinpath(outdir, @sprintf("unrelaxed_step%03d.jld2", imax)))
X = step["qpoints"]; ymin = minimum(X[2, :])
sel = findall(abs.(X[2, :] .- ymin) .< 1e-8)
mfrac = 1 .- step["phase_fractions"][1, sel]
order = step["laminate_order"][sel]
unwell = [argmax(unstep["phase_fractions"][:, q]) - 1 for q in sel]
zoom = (raw"$x$ (mm)", raw"$z$ (mm)")
function scatter_axis(title, vals, cmin, cmax)
    @pgf Axis({theme..., title = title, xlabel = zoom[1], ylabel = zoom[2], xmin = 0, xmax = 8, ymin = 12, ymax = 20,
               colorbar, point_meta_min = cmin, point_meta_max = cmax, width = "6.5cm", height = "6.5cm"},
              Plot({scatter, only_marks, mark = "square*", mark_size = "1.6pt", scatter_src = "explicit"},
                   Table({meta = "c"}, x = X[1, sel], y = X[3, sel], c = vals)))
end
gp2 = @pgf GroupPlot({group_style = {group_size = "3 by 1", "horizontal sep" = "2.4cm"}},
                     scatter_axis("relaxed: martensite fraction", mfrac, 0, 1),
                     scatter_axis("relaxed: laminate order", order, 0, maximum(order; init=1)),
                     scatter_axis("unrelaxed: active well (0 = austenite)", unwell, 0, 6))
PGFPlotsX.save(joinpath(outdir, "microstructure_section.pdf"), gp2, include_preamble=true)
PGFPlotsX.save(joinpath(outdir, "microstructure_section.tex"), gp2, include_preamble=false)
@printf("max depth %.3f mm: relaxed force %.2f kN, unrelaxed %.2f kN, %d of %d section points with martensite > 1%%\n",
        step["depth"], step["force"], unstep["force"], count(>(0.01), mfrac), length(sel))

############################################################
# Paper figure CuAlNi_lines_src: Cu-Al-Ni (Δw = 0) along the rank-one habit line I + t b⊗m, the rank-one twin line
# U₁ + t a⊗n (W^rc = 0 on [0, 1]) and the rank-three line I + t (U₁ − I), with the package implementations (src/):
# HROC (N = 200), flat-2 (SharedLinePlanes) with the generic SVD+Cartesian pool and with the Ball–James catalogue.
# The values are computed once (31 points per line, h = 0.015, L = 0.3) and stored in CuAlNi_lines_src.jld2 in the
# working directory; this script only plots them in the style of the paper (figure_style.md). Run from the package
# root, e.g.  include("test/cualni_lines_src.jl").
############################################################
using PGFPlotsX, JLD2

const paper_axis_lines = @pgf {"axis background/.style" = "{fill={white!89.803921568!black}}", "x grid style" = "{white}",
                               "y grid style" = "{white}", xmajorgrids, ymajorgrids, title_style = "{font=\\small}"}
# data label => (legend, style); colour code of the paper
const cualni_line_styles = [
    ("W",                     "\$W\$",                      @pgf {no_marks, dashed, thick, color = "gray"}),
    ("exact",                 "exact \$W^{\\mathrm{rc}}\$", @pgf {no_marks, line_width = "3pt", color = "green!60!black", opacity = 0.45}),
    ("HROC N=200",            "HROC (\$N=200\$)",           @pgf {no_marks, very_thick, color = "black"}),
    ("shared-line SVD+Cart",  "flat-2, generic pool",       @pgf {no_marks, very_thick, color = "blue!70!black"}),
    ("shared-line catalogue", "flat-2, catalogue",          @pgf {no_marks, very_thick, color = "red!80!black"}),
]
const cualni_line_titles = ["(a) habit line \$I + t\\,b\\otimes m\$ (rank one)", "(b) twin line \$U_1 + t\\,a\\otimes n\$ (rank one)",
                            "(c) \$I + t\\,(U_1 - I)\$ (rank three)"]

function cualni_lines_figure(file="CuAlNi_lines_src.jld2"; path="CuAlNi_lines_src")
    d = load(file); ts = d["ts"]
    gp = @pgf GroupPlot({group_style = {group_size = "3 by 1", horizontal_sep = "1.2cm"}, width = "6.4cm", height = "5.2cm"})
    for (k, (_, r1, vals)) in enumerate(d["data"])
        ax = @pgf Axis({paper_axis_lines..., title = cualni_line_titles[k], xlabel = "\$t\$", ylabel = k == 1 ? "energy (GPa)" : "",
                        ymin = -0.01, xmin = ts[1], xmax = ts[end], scaled_y_ticks = "false",
                        yticklabel_style = "{/pgf/number format/fixed, /pgf/number format/precision=2}"})
        k == 1 && (ax.options["legend style"] = "{at={(1.75,1.28)}, anchor=south, legend columns=5, font=\\footnotesize, " *
                                                "/tikz/every even column/.append style={column sep=0.3cm}}")
        for (key, lbl, style) in cualni_line_styles
            if key == "exact"
                r1 || continue
                inside = [0 ≤ τ ≤ 1 for τ in ts]
                push!(ax, Plot(style, Table(ts[inside], zeros(count(inside)))))
            else
                push!(ax, Plot(style, Table(ts, vals[key])))
            end
            k == 1 && push!(ax, LegendEntry(lbl))
        end
        push!(gp, ax)
    end
    PGFPlotsX.save(path * ".pdf", gp, include_preamble=true)
    PGFPlotsX.save(path * ".tex", gp, include_preamble=false)
    return gp
end

cualni_lines_figure()

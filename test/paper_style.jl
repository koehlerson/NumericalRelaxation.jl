# Figure style of the flat-k paper (paper_brief/figure_style.md): gray axis background with white grids, method color code,
# turbo colormap for every continuous field, discrete phase colors. Included by the figure scripts in test/ and examples/.
using PGFPlotsX

const paper_axis = @pgf {"axis background/.style" = "{fill={white!89.803921568!black}}", "x grid style" = "{white}",
                         "y grid style" = "{white}", xmajorgrids, ymajorgrids, title_style = raw"{font=\small}",
                         legend_style = raw"{font=\footnotesize}", legend_cell_align = "{left}"}

# method color code
const style_W      = @pgf {no_marks, thick, dashed, color = "gray"}
const style_exact  = @pgf {no_marks, line_width = "3pt", color = "green!60!black", opacity = 0.45}
const style_hroc   = @pgf {no_marks, very_thick, color = "black"}
const style_flatk  = @pgf {no_marks, very_thick, color = "red!80!black"}
const style_flat2  = @pgf {no_marks, very_thick, color = "blue!70!black"}        # flat-k variants: single plane flat-2, generic pool
const literature_colors = ("orange!80!black", "cyan!70!black", "magenta!70!black", "violet!70!black")   # dash-dotted, thick

# turbo (Google's polynomial approximation of the turbo colormap), 33 samples, as a named pgfplots colormap
function turbo_rgb(x)
    r = 0.13572138 + x*(4.61539260 + x*(-42.66032258 + x*(132.13108234 + x*(-152.94239396 + x*59.28637943))))
    g = 0.09140261 + x*(2.19418839 + x*(4.84296658 + x*(-14.18503333 + x*(4.27729857 + x*2.82956604))))
    b = 0.10667330 + x*(12.64194608 + x*(-60.58204836 + x*(110.36276771 + x*(-89.90310912 + x*27.34824973))))
    return clamp.((r, g, b), 0.0, 1.0)
end
const turbo_colormap_def = "colormap={turbo}{" *
    join((string("rgb=(", join((string(round(c; digits=4)) for c in turbo_rgb(x)), ","), ")") for x in range(0, 1; length=33)), " ") * "}"
# axis options: define the colormap and select it
const turbo = PGFPlotsX.Options(turbo_colormap_def => nothing, "colormap name" => "turbo")

# discrete phase / well colors (turbo samples, figure_style.md): austenite gray, variants 1–6 teal, yellow, blue, dark red,
# orange-red, green (= WELL_COLORS of examples/shield_dogbone/figures.jl)
const paper_well_hex = ["#bfbfbf", "#19d6cc", "#ebd339", "#4668df", "#940c01", "#e24209", "#78fe5a"]
const paper_well_names = ["gray", "teal", "yellow", "blue", "dark red", "orange-red", "green"]
xcolor_rgb255(hex) = (v = parse.(Int, (hex[2:3], hex[4:5], hex[6:7]); base=16); "{rgb,255:red,$(v[1]);green,$(v[2]);blue,$(v[3])}")
const paper_well_rgb = xcolor_rgb255.(paper_well_hex)   # inline xcolor specifications, no preamble needed

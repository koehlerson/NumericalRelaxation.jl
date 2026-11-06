# Calibration of the chemical energy Δw on Shield's T-1b plateau and comparison of the relaxed AFO model (homogeneous
# material point and 2D dog bone) with the three tension tests of Shield, JMPS 43 (1995) 869 (digitized, data/).
using PGFPlotsX, DelimitedFiles, JLD2, Printf

const shield_axes = Dict("T1b" => ([2.43, 1, 0], [0, 0, 1]), "T2b" => ([1, 1, 1.73], [1, -1, 0]), "T3b" => ([1, 1, 1], [1, -1, 0]))

function read_shield(path=joinpath(@__DIR__, "data", "shield1995_fig_tbs40.csv"))
    rows = [split(l, ',') for l in eachline(path) if !startswith(l, '#') && !startswith(l, "curve")]
    data = Dict{String,Tuple{Vector{Float64},Vector{Float64}}}()
    for r in rows
        e, s = get!(data, String(r[1]), (Float64[], Float64[]))
        push!(e, parse(Float64, r[2])); push!(s, parse(Float64, r[3]))
    end
    return data
end

# plateau stress: mean stress of the points with strain in [ε₁, ε₂]
plateau(ε, σ, ε₁, ε₂) = (k = findall(e -> ε₁ ≤ e ≤ ε₂, ε); sum(σ[k])/length(k))

theme = @pgf {"axis background/.style"="{fill={white!89.803921568!black}}", "x grid style"="{white}", "y grid style"="{white}", "xmajorgrids", "ymajorgrids"}
const shield_colors = Dict("T1b" => "red!80!black", "T2b" => "green!50!black", "T3b" => "blue!70!black")

function comparison_axis(exp, model; title, xmax=0.03, ymax=600)
    ax = @pgf Axis({theme..., title = title, xlabel = "strain", ylabel = "stress (MPa)", xmin = 0, xmax = xmax, ymin = 0, ymax = ymax,
                    width = "8cm", height = "6.5cm", legend_pos = "north west", "legend style" = "{font=\\scriptsize}", legend_cell_align = "left",
                    "scaled x ticks" = "false", "xticklabel style" = "{/pgf/number format/fixed, /pgf/number format/precision=3}"})
    for k in ("T1b", "T2b", "T3b")
        for key in (k, k * "_load", k * "_unload")
            haskey(exp, key) || continue
            opts = @pgf {color = shield_colors[k], only_marks, mark = "o", mark_size = "1pt"}
            key == k * "_unload" && (opts["forget plot"] = nothing)
            push!(ax, @pgf Plot(opts, Table(exp[key]...)))
            key == k * "_unload" || push!(ax, LegendEntry("$k Shield"))
        end
        haskey(model, k) && push!(ax, @pgf(Plot({color = shield_colors[k], thick}, Table(model[k]...))), LegendEntry("$k model"))
    end
    return ax
end

# Comparison with Aubry, Fago & Ortiz, CMAME 192 (2003): Fig. 9 (energy and force vs. depth) and
# Figs. 7/8 (deformed cross-section with energy-density contours, active well / laminate rank).
# Reads the output of run.jl. The AFO curves are digitized by hand from Fig. 9 of arXiv:cond-mat/0202523v2.
include(joinpath(@__DIR__, "indentation.jl"))
using PGFPlotsX

outdir = get(ENV, "CUALNI_OUT", joinpath(@__DIR__, "output"))
nel = parse(Int, get(ENV, "CUALNI_NEL", "10"))
theme = @pgf {"axis background/.style"="{fill={white!89.803921568!black}}", "x grid style"="{white}", "y grid style"="{white}", "xmajorgrids", "ymajorgrids"}
R = 15.0

# --- AFO Fig. 9, digitized: (depth/R, value) ------------------------------------------------------
const AFO = (
    energy = (unrelaxed = [0 0; 0.005 0.00009; 0.01 0.0003; 0.015 0.00078; 0.02 0.0016; 0.0252 0.003],
              laminate  = [0 0; 0.005 0.00008; 0.01 0.00027; 0.0133 0.0005; 0.015 0.00066; 0.02 0.00128; 0.0234 0.0019; 0.0266 0.0026],
              unloading = [0.0266 0.0026; 0.025 0.0022; 0.0234 0.00185; 0.02 0.00124; 0.015 0.00062; 0.01 0.00025; 0.005 0.00007; 0 0]),
    force  = (unrelaxed = [0 0; 0.005 0.035; 0.01 0.081; 0.0133 0.108; 0.0166 0.159; 0.0183 0.165; 0.02 0.195; 0.0218 0.232; 0.0234 0.251; 0.0261 0.300],
              laminate  = [0 0; 0.00185 0.0028; 0.005 0.035; 0.0068 0.041; 0.0084 0.050; 0.01 0.067; 0.0119 0.079; 0.0133 0.090; 0.015 0.110;
                           0.0158 0.125; 0.0167 0.134; 0.0183 0.153; 0.02 0.163; 0.0218 0.187; 0.0234 0.216; 0.0251 0.230; 0.0266 0.264],
              unloading = [0.0266 0.264; 0.0251 0.231; 0.0234 0.204; 0.02 0.153; 0.0166 0.096; 0.0133 0.062; 0.0119 0.070; 0.01 0.054;
                           0.0084 0.040; 0.0068 0.026; 0.005 0.0136; 0.003 0.011; 0 0]),
)
interp(T, x) = (i = findfirst(>=(x), T[:, 1]); i == 1 ? T[1, 2] : T[i-1, 2] + (T[i, 2] - T[i-1, 2])*(x - T[i-1, 1])/(T[i, 1] - T[i-1, 1]))
# the unrelaxed AFO energy curve ends at δ = 0.0252; extend it by E ∝ d^{5/2} (Hertz) to the reference depth if needed
δref = 0.375/R

hist = Dict(name => load(joinpath(outdir, "$(name)_history.jld2")) for name in ("relaxed", "unrelaxed"))
function branches(h)
    imax = argmax(h["depth"])
    return (load = 1:imax, unload = imax:length(h["depth"]))
end
ours_ref(h, key) = (i = findfirst(d -> isapprox(d, 0.375), h["depth"]); h[key][i])

# --- Fig. 9: curves normalized by the unrelaxed value at d = 0.375 mm ------------------------------
axes9 = map((("energy", raw"$E / E_{\mathrm{unrelaxed}}(0.375\,\mathrm{mm})$", "Total energy"),
             ("force", raw"$F / F_{\mathrm{unrelaxed}}(0.375\,\mathrm{mm})$", "Indentation force"))) do (key, ylabel, title)
    afo = getproperty(AFO, Symbol(key))
    ref_afo = interp(afo.unrelaxed, δref)
    ref_our = ours_ref(hist["unrelaxed"], key)
    ax = @pgf Axis({theme..., xlabel = raw"depth of indentation / $R$", ylabel = ylabel, title = title, xmin = 0, xmax = 0.028, ymin = 0,
                    legend_pos = "north west", legend_cell_align = "left", "legend style" = "{font=\\footnotesize}",
                    "scaled x ticks" = "false", "xticklabel style" = "{/pgf/number format/fixed, /pgf/number format/precision=3}"})
    for (lbl, T, style) in (("AFO unrelaxed", afo.unrelaxed, "black, densely dotted, thick"),
                            ("AFO laminate", afo.laminate, "black, thick"),
                            ("AFO unloading", afo.unloading, "black, dashed, thick"))
        push!(ax, Plot(PGFPlotsX.Options(style => nothing), Table(T[:, 1], T[:, 2] ./ ref_afo)), LegendEntry(lbl))
    end
    hu, hr = hist["unrelaxed"], hist["relaxed"]
    bu, br = branches(hu), branches(hr)
    for (lbl, h, rng, style) in (("unrelaxed", hu, bu.load, "blue!70!black, densely dotted, thick, mark=*, mark size=1.1pt, mark options={solid}"),
                                 ("shared-line laminate", hr, br.load, "red!80!black, thick, mark=*, mark size=1.1pt"),
                                 ("shared-line unloading", hr, br.unload, "red!80!black, dashed, thick, mark=o, mark size=1.3pt, mark options={solid}"))
        x, y = h["depth"][rng] ./ R, h[key][rng] ./ ref_our
        first(rng) == 1 && (x = [0; x]; y = [0; y])
        push!(ax, Plot(PGFPlotsX.Options(style => nothing), Table(x, y)), LegendEntry(lbl))
    end
    ax
end
gp9 = @pgf GroupPlot({group_style = {group_size = "2 by 1", "horizontal sep" = "2.2cm"}, height = "7cm", width = "7.5cm"}, axes9...)
PGFPlotsX.save(joinpath(outdir, "afo_fig9.pdf"), gp9, include_preamble=true)
PGFPlotsX.save(joinpath(outdir, "afo_fig9.tex"), gp9, include_preamble=false)

println("Fig. 9 comparison (relaxed / unrelaxed at equal depth):")
for key in ("energy", "force"), d in (0.15, 0.25, 0.375)
    afo = getproperty(AFO, Symbol(key))
    ratio_afo = interp(afo.laminate, d/R)/interp(afo.unrelaxed, d/R)
    hu, hr = hist["unrelaxed"], hist["relaxed"]
    i = findfirst(x -> isapprox(x, d), hu["depth"]); j = findfirst(x -> isapprox(x, d), hr["depth"])
    @printf("  %-6s d = %.3f mm   AFO %.3f   shared-line %.3f\n", key, d, ratio_afo, hr[key][j]/hu[key][i])
end
# the absolute normalization of AFO (E₀ = V₀ C₁₁, F₀ = E₀/R)
V0 = 4*20.0^3; C11 = 141.76; E0 = V0*C11; F0 = E0/R
for name in ("unrelaxed", "relaxed")
    h = hist[name]; i = findfirst(x -> isapprox(x, 0.375), h["depth"])
    @printf("  %-9s d = 0.375 mm: E/E0 = %.3e, F/F0 = %.3e (AFO Fig. 9: %.2e, %.3f)\n", name, h["energy"][i]/E0, h["force"][i]/F0,
            interp(name == "relaxed" ? AFO.energy.laminate : [AFO.energy.unrelaxed; 0.0266 0.003*(0.0266/0.0252)^2.5], δref),
            interp(name == "relaxed" ? AFO.force.laminate : AFO.force.unrelaxed, δref))
end

# --- laminates: interface normals from F⁺ − F⁻ = a ⊗ n at every internal node ----------------------
function laminate_nodes(step, q)
    lam = step["laminate"]; r = lam.offsets[q]:lam.offsets[q+1]-1
    return Dict(lam.heap_index[k] => (F = lam.F[:, :, k], ξ = lam.ξ[k], leaf = lam.isleaf[k], well = lam.well[k]) for k in r)
end
function interface(nodes, i)
    U, S, V = svd(nodes[2i+1].F - nodes[2i].F); n = V[:, 1]
    return n ./ (n[findfirst(x -> abs(x) > 1e-6, n)] < 0 ? -1 : 1), S[1]   # sign: first nonzero component positive
end
# number of distinct interface normals (up to sign): the rank of the microstructure in the sense of AFO,
# which a deep tree alternating between two normals does not exceed
function distinct_normals(nodes; tol=1e-3)
    ns = Vector{Float64}[]
    for (i, nd) in nodes
        nd.leaf && continue
        n, _ = interface(nodes, i)
        any(m -> norm(m - n) < tol, ns) || push!(ns, n)
    end
    return ns
end

# --- Figs. 7/8: deformed symmetry section y = 0 ---------------------------------------------------
model = build_model(IndentationSetup(; nel))
qr_points = Ferrite.getpoints(QuadratureRule{RefHexahedron}(2))
front_q = findall(ξ -> ξ[2] < 0, qr_points)              # Gauss points next to the face η = -1
nqp = length(qr_points)

function section(step)
    u = step["u"]
    patches = (x = Float64[], z = Float64[], c = Float64[], cun = Float64[])
    pts = (x = Float64[], z = Float64[], order = Int[], rank = Int[], well = Int[], q = Int[])
    cv = model.cv
    for (c, cell) in enumerate(CellIterator(model.dh))
        nodes = getnodes(cell); X = getcoordinates(cell)
        all(abs(X[a][2]) > 1e-10 for a in (1, 2, 6, 5)) && continue
        ue = u[celldofs(cell)]
        qs = [(c - 1)*nqp + q for q in front_q]
        Wr = sum(step["W_relaxed"][qs])/length(qs); Wu = sum(step["W_unrelaxed"][qs])/length(qs)
        for a in (1, 2, 6, 5)
            x = X[a] + Vec{3}((ue[3a-2], ue[3a-1], ue[3a]))
            push!(patches.x, x[1]); push!(patches.z, x[3]); push!(patches.c, 1e3*Wr); push!(patches.cun, 1e3*Wu)
        end
        reinit!(cv, cell)
        for q in front_q
            x = spatial_coordinate(cv, q, X) + function_value(cv, q, ue)
            gq = (c - 1)*nqp + q
            push!(pts.x, x[1]); push!(pts.z, x[3]); push!(pts.q, gq)
            push!(pts.order, step["laminate_order"][gq]); push!(pts.rank, length(distinct_normals(laminate_nodes(step, gq)))); push!(pts.well, argmax(step["phase_fractions"][:, gq]) - 1)
        end
    end
    return patches, pts
end

const afo_colormap = PGFPlotsX.Options("colormap={afo}{color(0cm)=(white!80!black) color(1cm)=(cyan) color(2cm)=(green!80!black) color(3cm)=(yellow) color(4cm)=(red) color(5cm)=(red)}" => nothing)
function section_axis(title, patches, vals, pts, groups; window=8.0)
    vmax = maximum(vals)
    ax = @pgf Axis({theme..., title = title, xlabel = raw"$x$ (mm)", ylabel = raw"$z$ (mm)", x_dir = "reverse",
                    xmin = 0, xmax = window, ymin = 20 - window, ymax = 20.05, axis_equal_image, width = "6.6cm",
                    afo_colormap..., "colormap access" = "piecewise constant", point_meta_min = 0, point_meta_max = vmax,
                    colorbar, "colorbar style" = "{ytick={$(join(round.(Int, vmax .* (0:5) ./ 5), ","))}, yticklabel style={font=\\scriptsize}}",
                    legend_pos = "south west", "legend style" = "{font=\\scriptsize}", legend_cell_align = "left"},
              Plot({patch, "forget plot", "patch type" = "rectangle", shader = "flat corner", "point meta" = raw"\thisrow{c}", draw = "black!60", line_width = "0.2pt"},
                   Table(; x = patches.x, y = patches.z, c = vals)))
    for (lbl, sel, mark) in groups
        idx = findall(sel, eachindex(pts.x))
        isempty(idx) && continue
        push!(ax, Plot(PGFPlotsX.Options("only marks" => nothing, mark...), Table(pts.x[idx], pts.z[idx])), LegendEntry(lbl))
    end
    # indenter
    d = step_depth[]
    push!(ax, @pgf Plot({thick, black, domain = "0:$(window)", samples = 100}, Expression("20 - $d + 15 - sqrt(225 - x^2)")))
    return ax
end
const step_depth = Ref(0.0)
mk(m, size, opts) = ("mark" => m, "mark size" => size, "mark options" => opts)
const well_marks = [mk("*", "0.5pt", "{black}"); [mk(m, "1.6pt", "{black, fill=$c}") for (m, c) in
                    (("*", "red"), ("square*", "blue"), ("triangle*", "magenta"), ("diamond*", "orange"), ("pentagon*", "white"), ("*", "violet"))]]
const rank_marks = [mk("*", "0.5pt", "{black}"), mk("o", "1.5pt", "{black, fill=white}"), mk("triangle*", "1.7pt", "{black, fill=white}"),
                    mk("square*", "1.5pt", "{black, fill=black}"), mk("diamond*", "1.7pt", "{black, fill=black}")]

axes78 = Any[]
samples = Dict{Float64,Any}()
for d in (0.15, 0.375)
    i = findfirst(x -> isapprox(x, d), hist["relaxed"]["depth"])
    stepr = load(joinpath(outdir, @sprintf("relaxed_step%03d.jld2", i)))
    stepu = load(joinpath(outdir, @sprintf("unrelaxed_step%03d.jld2", i)))
    step_depth[] = d
    pu, qu = section(stepu); pr, qr_ = section(stepr)
    wells = sort(unique(qu.well))
    push!(axes78, section_axis("unrelaxed, $(d) mm, \$W\$ (MPa)", pu, pu.cun, qu,
                               [(w == 0 ? "austenite" : "variant $w", k -> qu.well[k] == w, well_marks[w+1]) for w in wells]))
    push!(axes78, section_axis("laminate, $(d) mm, \$W\$ (MPa)", pr, pr.c, qr_,
                               [("rank $r", k -> qr_.rank[k] == r, rank_marks[min(r, 4)+1]) for r in sort(unique(qr_.rank))]))
    @printf("d = %.3f mm: max W on the section: unrelaxed %.1f MPa, relaxed %.1f MPa (AFO Figs. 7/8: %s)\n", d,
            maximum(pu.cun), maximum(pr.c), d == 0.15 ? "144.7 / 79.7" : "224.6 / 147.7")
    @printf("             section points: unrelaxed martensite %d; relaxed rank (distinct normals) 1: %d, 2: %d, ≥ 3: %d; tree depth ≥ 3: %d of %d\n",
            count(>(0), qu.well), count(==(1), qr_.rank), count(==(2), qr_.rank), count(>=(3), qr_.rank), count(>=(3), qr_.order), length(qr_.order))
    samples[d] = (stepr, qr_)
end
gp78 = @pgf GroupPlot({group_style = {group_size = "2 by 2", "horizontal sep" = "3.4cm", "vertical sep" = "2cm"}},
                      axes78[1], axes78[3], axes78[2], axes78[4])
PGFPlotsX.save(joinpath(outdir, "afo_fig78.pdf"), gp78, include_preamble=true)
PGFPlotsX.save(joinpath(outdir, "afo_fig78.tex"), gp78, include_preamble=false)

# --- laminates at sampling points (the insets of Fig. 8): wells, volume fractions and normals -------
function describe_laminate(step, q)
    nodes = laminate_nodes(step, q)
    fractions = zeros(7)
    function walk(i, frac)
        nd = nodes[i]
        nd.leaf ? (fractions[nd.well + 1] += frac) : (walk(2i+1, frac*nodes[2i+1].ξ); walk(2i, frac*nodes[2i].ξ))
    end
    walk(1, 1.0)
    phases = join([@sprintf("%s %.2f", m == 0 ? "austenite" : "variant $m", fractions[m+1]) for m in 0:6 if fractions[m+1] > 1e-3], ", ")
    normals = join([@sprintf("(%.3f, %.3f, %.3f)", n...) for n in distinct_normals(nodes)], ", ")
    return phases, normals
end
for (d, (stepr, pts)) in sort(collect(samples); by=first)
    println("laminates at d = $d mm (three section points closest to the contact axis with martensite):")
    idx = filter(k -> pts.order[k] > 0, sortperm(hypot.(pts.x, 20 .- pts.z)))
    for k in idx[1:min(3, end)]
        phases, normals = describe_laminate(stepr, pts.q[k])
        @printf("  x = %.2f mm, z = %.2f mm, tree depth %d, rank %d\n    %s\n    normals %s\n", pts.x[k], pts.z[k], pts.order[k], pts.rank[k], phases, normals)
    end
end

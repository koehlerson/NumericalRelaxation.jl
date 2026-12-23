############################################################
# Plane relaxation of W_fail on span{e1⊗e1, e2⊗e2} through F = 0 (paper Fig. "fail_plane"):
#  (a) u_0 = W_fail(diag(s,t)) with the HROC split and the flat-2 tree,
#  (b) u_1 after the first sweep (1D lower hulls along s, i.e. along e1⊗e1),
#  (c) u_2 after the second sweep (1D lower hulls along t, i.e. along e2⊗e2).
# Same grid as SharedLinePlanes (box [-3,3], h = 0.05); same colormap and color range in all panels.
# Runs standalone (writes fail_plane_sweeps.{pdf,tex} into the working directory).
############################################################
include(joinpath(@__DIR__, "plane_setup.jl"))
include(joinpath(@__DIR__, "paper_style.jl"))
"\\usepackage{amsmath,bm}" in PGFPlotsX.CUSTOM_PREAMBLE || push!(PGFPlotsX.CUSTOM_PREAMBLE, "\\usepackage{amsmath,bm}")

pk_fail = PlaneKernel(L=3.0, h=0.05)
_, s_fail = _grid(pk_fail)
A_fail, B_fail = E2(1,1), E2(2,2)
u0 = [W_fail(si*A_fail + tj*B_fail) for si in s_fail, tj in s_fail]   # u[i,j] = u(s_i, t_j)
function sweep(u, axis)
    v = copy(u); row = similar(s_fail); idx = Int[]
    for k in axes(v, axis == 1 ? 2 : 1)
        line = axis == 1 ? view(v, :, k) : view(v, k, :)
        row .= line; lowerhull!(row, s_fail, idx); line .= row
    end
    return v
end
u1 = sweep(u0, 1)          # along s for every t
u2 = sweep(u1, 2)          # along t for every s
u3 = sweep(sweep(u2, 1), 2)
c_fail = (length(s_fail) + 1) ÷ 2
jt = findfirst(≈(3.0), s_fail)
@printf("W_fail plane: u0(0,0) = %.4g, u0(0,±3) = %.4g, u1(0,0) = %.4g, u1(0,±3) = %.2e, u2(0,0) = %.2e, max u2 = %.2e, sweep 3 changes %.1e\n",
        u0[c_fail,c_fail], u0[c_fail,jt], u1[c_fail,c_fail], u1[c_fail,jt], u2[c_fail,c_fail], maximum(u2), maximum(abs.(u3 - u2)))

# HROC at F = 0 (fixed box [-3,3]); W_fail is isotropic, so its first split is drawn in the plane via the singular values of the jump
cs_fail = HROC(F2_start, F2_stop; GLcheck=false, n_convexpoints=1000, maxlevel=10)
bt_hroc = convexify(cs_fail, build_buffer(cs_fail), W_fail, zero(Tensor{2,2}))
tstar = LinearAlgebra.svdvals(Matrix(bt_hroc.nodes[3].F - bt_hroc.nodes[2].F))[1] / 2
@printf("HROC: value %.4g, first split %s / %s, t* = %.3f\n", NumericalRelaxation.eval(bt_hroc, W_fail)[3],
        Matrix(bt_hroc.nodes[2].F), Matrix(bt_hroc.nodes[3].F), tstar)

# flat-2 tree as extracted by SharedLinePlanes (the code returns the mirror image of the tree read off from the sweeps)
slp_fail = SharedLinePlanes(F2_start, F2_stop; h=0.05, GLcheck=false)
bt_flat = convexify(slp_fail, build_buffer(slp_fail), W_fail, zero(Tensor{2,2}))
println("SharedLinePlanes tree at F = 0:")
for i in findall(bt_flat.active)
    @printf("  node %d  F = diag(%.2f, %.2f)  W = %.3g  ξ = %.2f\n", i, bt_flat.nodes[i].F[1,1], bt_flat.nodes[i].F[2,2], bt_flat.nodes[i].W, bt_flat.nodes[i].ξ)
end

stride = 2
sub = 1:stride:length(s_fail)
logu(u) = log10.(1 .+ max.(u[sub, sub], 0.0))
cmax = maximum(logu(u0))
seg(pts, clr, dashed=false) = Plot3(PGFPlotsX.Options(clr => nothing, "very thick" => nothing, "mark" => "*", "mark size" => "1.6pt", (dashed ? ("dashed" => nothing,) : ())...),
                                    Coordinates([(p..., 10.0) for p in pts]))
function sweep_axis(u, title; colorbar=false, first=true)
    @pgf PGFPlotsX.Axis({ylabel = first ? raw"$t$ (along $\bm{e}_2\otimes\bm{e}_2$)" : "", yticklabels = first ? "{-3,0,3}" : "{}", view = "{0}{90}", xmin = -3, xmax = 3, ymin = -3, ymax = 3, axis_equal_image, width = "5.6cm",
                         xlabel = raw"$s$ (along $\bm{e}_1\otimes\bm{e}_1$)", turbo...,
                         point_meta_min = 0, point_meta_max = cmax, colorbar = colorbar, clip = false,
                         "colorbar style" = raw"{ylabel={$\log_{10}(1+u)$ (energy, dimensionless)}}", title = title, title_style = raw"{font=\small}",
                         xtick = [-3, 0, 3], ytick = [-3, 0, 3]},
                        Plot3({surf, shader = "interp", "mesh/rows" = length(sub)},
                              Table(repeat(s_fail[sub], outer=length(sub)), repeat(s_fail[sub], inner=length(sub)), vec(logu(u)))))
end
ax_a = sweep_axis(u0, raw"(a) $u_0 = W_{\mathrm{fail}}$")
push!(ax_a, seg([(-tstar, 0.0), (tstar, 0.0)], "black"),
      raw"\node[font=\scriptsize,fill=white,inner sep=1pt] at (axis cs:1.6,0.6,10) {HROC};",
      seg([(0.0, -3.0), (0.0, 3.0)], "red", true), seg([(-3.0, 3.0), (3.0, 3.0)], "red", true), seg([(-3.0, -3.0), (3.0, -3.0)], "red", true))
ax_b = sweep_axis(u1, raw"(b) $u_1$, sweep along $s$"; first = false)
push!(ax_b, seg([(-3.0, 3.0), (3.0, 3.0)], "red", true), seg([(-3.0, -3.0), (3.0, -3.0)], "red", true),
      raw"\node[font=\scriptsize,fill=white,inner sep=1pt] at (axis cs:0,0.6,10) {$u_1(\bm{0})\approx143$};")
ax_c = sweep_axis(u2, raw"(c) $u_2$, sweep along $t$"; colorbar = true, first = false)
push!(ax_c, seg([(0.0, -3.0), (0.0, 3.0)], "red", true),
      raw"\node[font=\scriptsize,fill=white,inner sep=1pt] at (axis cs:1.6,0.6,10) {$u_2(\bm{0})=0$};")
gp_fail = @pgf GroupPlot({group_style = {group_size = "3 by 1", "horizontal sep" = "0.75cm"}}, ax_a, ax_b, ax_c)
PGFPlotsX.save("fail_plane_sweeps.pdf", gp_fail, include_preamble=true)
PGFPlotsX.save("fail_plane_sweeps.tex", gp_fail, include_preamble=false)

############################################################
# Laminates extracted by flat-2 (SharedLinePlanes, generic pool, fixed box [-3,3], h = 0.05) at F = 0 for W_fail and the
# four-well energy, with the layer normal n of every split (jump F₊ - F₋ = a ⊗ n), to check the unit cells of the paper
# (Fig. "cells2d"). Runs standalone; prints only.
############################################################
isdefined(Main, :plane_theme) || include(joinpath(@__DIR__, "plane_setup.jl"))

function print_tree(bt, W, i=1, depth=0)
    nd = bt.nodes[i]
    pre = "  "^depth * (i == 1 ? "root" : @sprintf("ξ = %.3f", nd.ξ))
    if NumericalRelaxation.isleaf(bt, i)
        @printf("%s  leaf F = %s  W = %.2e\n", pre, round.(Matrix(nd.F), digits=3), W(nd.F))
    else
        S = LinearAlgebra.svd(Matrix(bt.nodes[2i+1].F - bt.nodes[2i].F))
        a, n = S.U[:, 1] * S.S[1], S.V[:, 1]
        sgn = n[findfirst(x -> abs(x) > 1e-8, n)] < 0 ? -1 : 1
        @printf("%s  F = %s  split: a = (%.3f, %.3f), normal n = (%.3f, %.3f)\n", pre, round.(Matrix(nd.F), digits=3), (sgn .* a)..., (sgn .* n)...)
        print_tree(bt, W, 2i+1, depth+1); print_tree(bt, W, 2i, depth+1)
    end
end

slp_cells = SharedLinePlanes(F2_start, F2_stop; h=0.05, GLcheck=false)
buf_cells = build_buffer(slp_cells)
for (W, name) in ((W_fail, "W_fail"), (W_fourwell, "four-well"))
    bt = convexify(slp_cells, buf_cells, W, zero(Tensor{2,2}))
    @printf("\n%s at F = 0: flat-2 value %.3e\n", name, NumericalRelaxation.eval(bt, W)[3])
    print_tree(bt, W)
end

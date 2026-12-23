# Shared definitions for the plane-kernel studies (plane_comparison.jl, line_plots.jl):
# benchmark energies with their exact envelopes where known, HROC/plane helpers, Cu-Al-Ni reference laminates.
using NumericalRelaxation, Tensors, PGFPlotsX, Printf
import LinearAlgebra

include(joinpath(@__DIR__, "plane_kernel.jl"))
include(joinpath(@__DIR__, "cualni.jl"))

plane_theme = @pgf {"axis background/.style"="{fill={white!89.803921568!black}}", "x grid style"="{white}", "y grid style"="{white}", "xmajorgrids", "ymajorgrids"}

W_KSD(F) = norm(F) ≥ √2 - 1 ? (1+norm(F)^2) : (2*√2*norm(F))
function W_KSD_rc(F)
    D = norm(det(F)); ρ = sqrt(norm(F)^2 + 2*D)
    ρ ≥ 1 ? (1+norm(F)^2) : 2*(ρ - norm(det(F)))
end
W_multi(F::Tensor{2,dim}) where dim = (norm(F)-1)^2
W_multi_rc(F::Tensor{2,dim}) where dim = norm(F) ≤ 1 ? 0.0 : (norm(F)-1)^2
function W_fail(F::Tensor{2,2})
    trC = norm(F)^2; detC = det(F)^2
    (trC^2 - 2*detC - 18*trC + 162) * ((sqrt(trC) - 1)^2 + 1)
end
W_fail_rc(F) = 0.0
W_STVK(F::Tensor{2,2}) = (F[1,1]^2 - 1)^2 + (F[2,2]^2 - 1)^2
convf(x) = abs(x) ≤ 1 ? 0.0 : (x^2 - 1)^2
W_STVK_rc(F) = convf(F[1,1]) + convf(F[2,2])

const PLANE_WCALLS = Ref(0)
counted(W) = F -> (PLANE_WCALLS[] += 1; W(F))

hroc_value(cs, buf, W, F) = NumericalRelaxation.eval(convexify(cs, buf, W, F), W)[3]

# threaded map with one evaluator (and buffer) per task
function tmap(factory, xs)
    out = Vector{Float64}(undef, length(xs))
    @sync for c in Iterators.partition(eachindex(xs), cld(length(xs), 4*Threads.nthreads()))
        Threads.@spawn begin
            g = factory()
            for i in c; out[i] = g(xs[i]); end
        end
    end
    return out
end

F2_start = ones(Tensor{2,2}) * -3
F2_stop = ones(Tensor{2,2}) * 3
lines2 = unit_lines(ParametrizedR1Directions(2).dirs)

hab = habit_laminate()
I3 = one(Tensor{2,3})
bm = Tensor{2,3}(hab.b * hab.m')            # habit-plane jump
Ran = Tensor{2,3}(hab.R * hab.a * hab.n')    # twin jump inside the rotated martensite layer
an = Tensor{2,3}(hab.a * hab.n')
F_twin = CuAlNi_U[1] + 0.5*an
F_habit = I3 + 0.5*bm
F3_start = I3 - 0.3*ones(Tensor{2,3})
F3_stop = I3 + 0.3*ones(Tensor{2,3})
lines3 = unit_lines(ParametrizedR1Directions(3).dirs)
oracle_planes = Dict("twin" => [(an/norm(an), bm/norm(bm))], "habit" => [(bm/norm(bm), Ran/norm(Ran))])

cualni_catalogue = microstructure_catalogue(CuAlNi_U)   # F-independent, computed once per material
catalogue_planes_both(F) = vcat(cualni_catalogue, catalogue_planes(cualni_catalogue, F))

plane_kernel_on(W, F, pk, planes) = min(W(F), minimum(plane_value(W, F, A, B, pk) for (A, B) in planes))

E2(i, j) = basevec(Vec{2}, i) ⊗ basevec(Vec{2}, j)
# zero-energy laminate 0 = ½A + ½(−A), A split along B, −A split along C: no single plane contains it
const FW_wells = [E2(1,1) + E2(2,2), E2(1,1) - E2(2,2), -E2(1,1) + E2(2,1), -E2(1,1) - E2(2,1)]
W_fourwell(F) = minimum(norm(F - P)^2 for P in FW_wells)
# Tartar's T4 in diagonal matrices: hull reached only by infinite-order laminates
const T4_wells = [Tensor{2,2}([p[1] 0; 0 p[2]]) for p in ((-3.0,-1.0), (-1.0,3.0), (3.0,1.0), (1.0,-3.0))]
W_T4(F) = minimum(norm(F - P)^2 for P in T4_wells)
zero_rc(F) = 0.0

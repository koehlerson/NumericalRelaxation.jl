# Calibration of the chemical energy Δw on Shield's T-1b dog bone and the 2D dog-bone simulations of the three tension
# tests with the calibrated value. Run from this directory with
#   julia --project=../cualni_indentation --threads=auto run.jl
include(joinpath(@__DIR__, "dogbone.jl"))
include(joinpath(@__DIR__, "compare.jl"))

const outdir = joinpath(@__DIR__, "output")
const plateau_range = (0.008, 0.02)   # strain window of the T-1b plateau used for the calibration
# nominal grip strains δ / L of the load path (loading, then unloading to zero)
const nominal_max = Dict("T1b" => 0.015, "T2b" => 0.012, "T3b" => 0.012)

# plateau stress of the homogeneous uniaxial test (material point) as a function of Δw (GPa)
function plateau_stress(Δw, axis, face; εs=0.004:0.002:0.02, Cscale=0.25)
    Q = specimen_frame_face(axis, face)
    c = uniaxial_curve(axis, Q[:, 2], εs, CuAlNiParameters(; Δw, Cscale))
    return plateau(c.ε, c.σ*1e3, plateau_range...), c
end

# plateau of a dog-bone history over the converged steps of the loading branch
function dogbone_plateau(h, rtol)
    last = argmax(h.δ)
    k = [i for i in 1:last if h.residual[i] < rtol && plateau_range[1] ≤ h.strain[i] ≤ plateau_range[2]]
    return sum(h.stress[k])/length(k)
end

# thin 3D specimen: quadratic elements, one through the (assumed) thickness, plane search at every point per increment
const model3d = (; dim = 3, order = 2, nx = 18, ny = 2, nz = 1, thickness = 1.0, search = :stepall, graditers = 10)

# keyword arguments override the defaults (e.g. `model3d...`)
dogbone(k, Δw; kw...) = DogboneSetup(; merge((; axis = shield_axes[k][1], face = shield_axes[k][2], p = CuAlNiParameters(; Δw, Cscale=0.25),
                                             nx = 36, ny = 4, strains = collect(0.0005:0.0005:nominal_max[k]), outdir, name = k), kw)...)

# Secant iteration on Δw for the measured T-1b plateau, on the dog bone itself. The plateau stress is close to
# proportional to Δw, the sensitivity is taken from the (cheap) material point.
function calibrate_dogbone(exp; Δw=0.004609, tol=0.5, maxit=4, kw...)
    target = plateau(exp["T1b"]..., plateau_range...)
    axis, face = shield_axes["T1b"]
    dσdΔw = (plateau_stress(1.05Δw, axis, face)[1] - plateau_stress(Δw, axis, face)[1])/(0.05Δw)
    history = Tuple{Float64,Float64}[]
    for it in 1:maxit
        s = dogbone("T1b", Δw; unload=false, strains=collect(0.0005:0.0005:0.012), name="T1b_calibration_$it", kw...)
        σ = dogbone_plateau(run_dogbone(s), s.rtol)
        push!(history, (Δw, σ))
        @printf("calibration %d: Δw = %.4f MPa, dog-bone plateau %.2f MPa (Shield %.2f MPa)\n", it, 1e3Δw, σ, target)
        abs(σ - target) < tol && break
        Δw += (target - σ)/dσdΔw
    end
    return Δw, target, history
end

# one test: homogeneous material point and dog bone (history in output/<k>_history.jld2)
function run_test(k, Δw; kw...)
    s = dogbone(k, Δw; kw...)
    run_dogbone(s)
    return s
end

function material_points(Δw, tests=("T1b", "T2b", "T3b"))
    points = Dict{String,Any}()
    for k in tests
        axis, face = shield_axes[k]
        Q = specimen_frame_face(axis, face)
        c = uniaxial_curve(axis, Q[:, 2], 0.0:0.0005:0.03, CuAlNiParameters(; Δw, Cscale=0.25))
        points[k] = (c.ε, 1e3*c.σ)
    end
    return points
end

# collects the dog-bone histories of the tests into output/shield_comparison.jld2
function collect_results(Δw, calibration=Tuple{Float64,Float64}[]; tests=("T1b", "T2b", "T3b"), rtol=DogboneSetup(; axis=[1.0, 0, 0], face=[0, 0, 1.0], p=CuAlNiParameters()).rtol)
    bones = Dict{String,Any}()
    for k in tests
        h = load(joinpath(outdir, k * "_history.jld2"))
        bones[k] = (h["strain"], h["stress"], h["residual"] .< rtol)
    end
    points = material_points(Δw, tests)
    jldsave(joinpath(outdir, "shield_comparison.jld2"); Δw, calibration, points, bones)
    return points, bones
end

function main(tests=("T1b", "T2b", "T3b"); calibrate=true, Δw=0.004609, kw...)
    mkpath(outdir)
    exp = read_shield()
    calibration = calibrate ? calibrate_dogbone(exp; Δw, kw...) : (Δw, NaN, Tuple{Float64,Float64}[])
    Δw = calibration[1]
    foreach(k -> run_test(k, Δw; kw...), tests)
    points, bones = collect_results(Δw, calibration[3]; tests)
    return Δw, points, bones
end

# comparison figure: experiment, homogeneous material point and dog bone
function shield_figure(path=joinpath(outdir, "shield_comparison.jld2"))
    d = load(path); exp = read_shield()
    gp = @pgf GroupPlot({group_style = {group_size = "2 by 1", horizontal_sep = "1.8cm"}})
    push!(gp, comparison_axis(exp, d["points"]; title = "homogeneous material point"))
    push!(gp, comparison_axis(exp, Dict(k => v[1:2] for (k, v) in d["bones"]); title = "2D dog bone (gauge strain)"))
    pgfsave(joinpath(outdir, "shield_comparison.pdf"), gp)
    pgfsave(joinpath(outdir, "shield_comparison.tex"), gp)
    return gp
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
    shield_figure()
end

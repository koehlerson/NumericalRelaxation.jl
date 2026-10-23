# Relaxed (shared-line planes + microstructure catalogue) and unrelaxed indentation of Cu-Al-Ni.
# Run with: julia --project=examples/cualni_indentation --threads=auto examples/cualni_indentation/run.jl
include(joinpath(@__DIR__, "indentation.jl"))

nel = parse(Int, get(ENV, "CUALNI_NEL", "10"))
for relaxed in (false, true)
    setup = IndentationSetup(; nel, relaxed, outdir=get(ENV, "CUALNI_OUT", joinpath(@__DIR__, "output")))
    @time run_indentation(setup)
end
include(joinpath(@__DIR__, "postprocess.jl"))

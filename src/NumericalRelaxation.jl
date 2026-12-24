module NumericalRelaxation

using Tensors
import ForwardDiff
using StaticArrays
using SparseArrays
using AbstractTrees
using Interpolations
using LinearAlgebra
using JuMP, HiGHS
import KernelAbstractions
using KernelAbstractions: @kernel, @index, @Const

abstract type AbstractConvexification end
abstract type AbstractConvexificationBuffer end

include("utils.jl")
include("convexify.jl")
include("planes.jl")
include("flats.jl")
include("flatsearch.jl")
include("branchsearch.jl")
include("elliptic.jl")
include("derivative.jl")
include("export.jl")

end

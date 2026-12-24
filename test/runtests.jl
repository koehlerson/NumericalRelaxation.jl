using NumericalRelaxation
using StaticArrays
using Tensors
using Test
import ForwardDiff

W(F::Number,x1=2,x2=6) = (F-1)^x1 * (42 + 77*F + 15*F^x1 - 102.5*F^3 + 58.89*F^4 - 12.89*F^5 + F^x2)
W(F::Tensor{2,1},x1=2,x2=6) = W(F[1],x1,x2)

W_multi(F::Tensor{2,dim}) where dim = (norm(F)-1)^2
W_multi_rc(F::Tensor{2,dim}) where dim = norm(F) ≤ 1 ? 0.0 : (norm(F)-1)^2

@testset "Equidistant Graham Scan" begin
    convexification = GrahamScan(start=0.01,stop=5.0,δ=0.01)
    buffer = build_buffer(convexification)
    W_conv, F⁺, F⁻ = convexify(convexification,buffer,W,Tensor{2,1}((2.0,)))
    @test isapprox(W_conv,7.2,atol=1e-1)
    @test isapprox(F⁺[1],4.0,atol=1e-1)
    @test isapprox(F⁻[1],1.0,atol=1e-1)
    @test @inferred(convexify(convexification,buffer,W,Tensor{2,1}((2.0,)))) == (W_conv,F⁺,F⁻)
end

##### multi-dimensional relaxation unit tests ####
@testset "Gradient Grid Iterator" begin
    # equidistant meshes
    gradientgrid_axes = -2.0:0.5:2
    gradientgrid1 = GradientGrid((gradientgrid_axes, gradientgrid_axes, gradientgrid_axes, gradientgrid_axes))
    @test size(gradientgrid1) == ntuple(x->length(gradientgrid_axes),4)
    @test size(gradientgrid1,1) == size(gradientgrid1,2) == size(gradientgrid1,3) == size(gradientgrid1,4)  == length(gradientgrid_axes)
    @test eltype(gradientgrid1) == Tensor{2,2,Float64,4}
    @test gradientgrid1[2,3,4,5] == Tensor{2,2}((gradientgrid_axes[2],gradientgrid_axes[3],gradientgrid_axes[4],gradientgrid_axes[5]))
    @test gradientgrid1[9,9,9,9] == gradientgrid1[end]
    @test gradientgrid1[1,1,1,1] == gradientgrid1[1]
    @test gradientgrid1[2] == gradientgrid1[2,1,1,1]
    @test gradientgrid1[9] == gradientgrid1[9,1,1,1]
    @test gradientgrid1[10] == gradientgrid1[1,2,1,1]
    @test NumericalRelaxation.center(gradientgrid1) == Tensor{2,2}((0.0,0.0,0.0,0.0))
    @test NumericalRelaxation.δ(gradientgrid1) == 0.5
    @test NumericalRelaxation.radius(gradientgrid1) == 2.0

    gradientgrid_axes = -1.0:0.5:2
    gradientgrid2 = GradientGrid((gradientgrid_axes, gradientgrid_axes, gradientgrid_axes, gradientgrid_axes))
    @test gradientgrid2[2,3,4,5] == Tensor{2,2}((gradientgrid_axes[2],gradientgrid_axes[3],gradientgrid_axes[4],gradientgrid_axes[5]))
    @test size(gradientgrid2) == ntuple(x->length(gradientgrid_axes),4)
    @test size(gradientgrid2,1) == size(gradientgrid2,2) == size(gradientgrid2,3) == size(gradientgrid2,4)  == length(gradientgrid_axes)
    @test NumericalRelaxation.center(gradientgrid2) == Tensor{2,2}((0.5,0.5,0.5,0.5))
    @test NumericalRelaxation.δ(gradientgrid2) == 0.5
    @test NumericalRelaxation.radius(gradientgrid2) == 1.5

    gradientgrid_axes = 1.0:0.1:2
    gradientgrid3 = GradientGrid((gradientgrid_axes, gradientgrid_axes, gradientgrid_axes, gradientgrid_axes))
    @test gradientgrid3[2,3,4,5] == Tensor{2,2}((gradientgrid_axes[2],gradientgrid_axes[3],gradientgrid_axes[4],gradientgrid_axes[5]))
    @test size(gradientgrid3) == ntuple(x->length(gradientgrid_axes),4)
    @test size(gradientgrid3,1) == size(gradientgrid3,2) == size(gradientgrid3,3) == size(gradientgrid3,4)  == length(gradientgrid_axes)
    @test NumericalRelaxation.center(gradientgrid3) == Tensor{2,2}((1.5,1.5,1.5,1.5))
    @test NumericalRelaxation.δ(gradientgrid3) == 0.1
    @test NumericalRelaxation.radius(gradientgrid3) == 0.5

    # non equidistant meshes
    gradientgrid_axes_diag = -2.0:0.5:2; gradientgrid_axes_off = -1.0:0.1:1.0
    gradientgrid1 = GradientGrid((gradientgrid_axes_diag, gradientgrid_axes_off, gradientgrid_axes_off, gradientgrid_axes_diag))
    @test eltype(gradientgrid1) == Tensor{2,2,Float64,4}
    @test size(gradientgrid1) == (length(gradientgrid_axes_diag),length(gradientgrid_axes_off),length(gradientgrid_axes_off),length(gradientgrid_axes_diag))
    @test size(gradientgrid1,1) == size(gradientgrid1,4) == length(gradientgrid_axes_diag)
    @test size(gradientgrid1,2) == size(gradientgrid1,3) == length(gradientgrid_axes_off)
    @test gradientgrid1[2,3,4,5] == Tensor{2,2}((gradientgrid_axes_diag[2],gradientgrid_axes_off[3],gradientgrid_axes_off[4],gradientgrid_axes_diag[5]))
    @test gradientgrid1[9,21,21,9] == gradientgrid1[end]
    @test gradientgrid1[1,1,1,1] == gradientgrid1[1]
    @test gradientgrid1[2] == gradientgrid1[2,1,1,1]
    @test gradientgrid1[9] == gradientgrid1[9,1,1,1]
    @test gradientgrid1[10] == gradientgrid1[1,2,1,1]
    @test NumericalRelaxation.δ(gradientgrid1) == 0.1
    @test NumericalRelaxation.center(gradientgrid1) == Tensor{2,2}((0.0,0.0,0.0,0.0))
    @test NumericalRelaxation.radius(gradientgrid1) == 2.0

    gradientgrid_axes_diag = -1.0:0.5:2; gradientgrid_axes_off = -3.0:0.1:0.0
    gradientgrid2 = GradientGrid((gradientgrid_axes_diag, gradientgrid_axes_off, gradientgrid_axes_off, gradientgrid_axes_diag))
    @test size(gradientgrid2) == (length(gradientgrid_axes_diag),length(gradientgrid_axes_off),length(gradientgrid_axes_off),length(gradientgrid_axes_diag))
    @test size(gradientgrid2,1) == size(gradientgrid2,4) == length(gradientgrid_axes_diag)
    @test size(gradientgrid2,2) == size(gradientgrid2,3) == length(gradientgrid_axes_off)
    @test NumericalRelaxation.center(gradientgrid2) == Tensor{2,2}((0.5,-1.5,-1.5,0.5))
    @test NumericalRelaxation.δ(gradientgrid2) == 0.1
    @test NumericalRelaxation.radius(gradientgrid2) == 1.5

    gradientgrid_axes_diag = 1.0:0.1:2; gradientgrid_axes_off = 0.0:0.1:2.0
    gradientgrid3 = GradientGrid((gradientgrid_axes_diag, gradientgrid_axes_off, gradientgrid_axes_off, gradientgrid_axes_diag))
    @test size(gradientgrid3) == (length(gradientgrid_axes_diag),length(gradientgrid_axes_off),length(gradientgrid_axes_off),length(gradientgrid_axes_diag))
    @test size(gradientgrid3,1) == size(gradientgrid3,4) == length(gradientgrid_axes_diag)
    @test size(gradientgrid3,2) == size(gradientgrid3,3) == length(gradientgrid_axes_off)
    @test NumericalRelaxation.center(gradientgrid3) == Tensor{2,2}((1.5,1.0,1.0,1.5))
    @test NumericalRelaxation.δ(gradientgrid3) == 0.1
    @test NumericalRelaxation.radius(gradientgrid3) == 1.0

    @test @inferred(gradientgrid1[1,1,1,1]) == Tensor{2,2}((-2.0,-1.0,-1.0,-2.0))
    @test @inferred(Union{Tensor{2,2},Nothing}, Base.iterate(gradientgrid1,1)) == (Tensor{2,2}((-2.0,-1.0,-1.0,-2.0)),2)
    @test @inferred(Union{Tensor{2,2},Nothing}, Base.iterate(gradientgrid1,100000)) === nothing
    @test @inferred(NumericalRelaxation.center(gradientgrid3)) == Tensor{2,2}((1.5,1.0,1.0,1.5))
    @test @inferred(NumericalRelaxation.δ(gradientgrid3)) == 0.1
    @test @inferred(NumericalRelaxation.radius(gradientgrid3)) == 1.0
    @test @inferred(size(gradientgrid3,1)) == size(gradientgrid3,4) == length(gradientgrid_axes_diag)
    @test size(gradientgrid3,1) == @inferred(size(gradientgrid3,4)) == length(gradientgrid_axes_diag)
    @test size(gradientgrid3,1) == size(gradientgrid3,4) == @inferred(length(gradientgrid_axes_diag))
end

@testset "Rank One Direction Iterator" begin
    gradientgrid_axes = -2.0:0.5:2
    gradientgrid1 = GradientGrid((gradientgrid_axes, gradientgrid_axes, gradientgrid_axes, gradientgrid_axes))
    dirs = ParametrizedR1Directions(2)
    @test(@inferred Union{Nothing,Tuple{Tuple{Vec{2,Int},Vec{2,Int}},Int}} Base.iterate(dirs,1) == (ones(Tensor{2,2}),2))
    (𝐚,i) = Base.iterate(dirs,1)
    #@test @inferred(NumericalRelaxation.inbounds_𝐚(gradientgrid1,𝐚)) && @inferred(NumericalRelaxation.inbounds_𝐛(gradientgrid1,𝐛))
end

#@testset "R1Convexification" begin
#    d = 2
#    a = -2.0:0.5:2.0
#    r1convexification_reduced = R1Convexification(a,a,dim=d,dirtype=ParametrizedR1Directions)
#    buffer_reduced = build_buffer(r1convexification_reduced)
#    convexify!(r1convexification_reduced,buffer_reduced,W_multi;buildtree=true)
#    @test all(isapprox.(buffer_reduced.W_rk1.itp.itp.coefs .- [W_multi_rc(Tensor{2,2}((x1,x2,y1,y2))) for x1 in a, x2 in a, y1 in a, y2 in a],0.0,atol=1e-8))
#    r1convexification_full = R1Convexification(a,a,dim=d,dirtype=ℛ¹Direction)
#    buffer_full = build_buffer(r1convexification_full)
#    convexify!(r1convexification_full,buffer_full,W_multi;buildtree=false)
#    @test all(isapprox.(buffer_full.W_rk1.itp.itp.coefs .- [W_multi_rc(Tensor{2,2}((x1,x2,y1,y2))) for x1 in a, x2 in a, y1 in a, y2 in a],0.0,atol=1e-8))
#    @test all(isapprox.(buffer_full.W_rk1.itp.itp.coefs .- buffer_reduced.W_rk1.itp.itp.coefs ,0.0,atol=1e-8))
#    # test if subsequent convexifications work
#    convexify!(r1convexification_full,buffer_full,W_multi;buildtree=true)
#    @test all(isapprox.(buffer_full.W_rk1.itp.itp.coefs .- buffer_reduced.W_rk1.itp.itp.coefs ,0.0,atol=1e-8))
#
#    @testset "Tree Construction" begin
#        F1 = Tensor{2,2}((0.1,0.0,0.0,0.0))
#        F2 = Tensor{2,2}((0.1,0.5,0.3,0.2))
#        F3 = Tensor{2,2}((0.5,0.5,0.0,0.0))
#        for F in (F1,F2,F3)
#            flt = FlexibleLaminateTree(F,r1convexification_full,buffer_full,3)
#            @test NumericalRelaxation.checkintegrity(flt,buffer_full.W_rk1)
#            𝔸, 𝐏, W = NumericalRelaxation.eval(flt,W_multi)
#            @test W == 0.0
#            @test 𝐏 == zero(Tensor{2,2})
#        end
#    end
#end

@testset "HROC" begin
    for dim in (2,3)
        convexification = HROC(10,500,ParametrizedR1Directions(dim),false,[-2.0 for _ in 1:dim^2],[2.0 for _ in 1:dim^2])
        buffer = build_buffer(convexification)
        F = zero(Tensor{2,dim})
        bt = convexify(convexification,buffer,W_multi,F)
        𝔸, 𝐏, W_val = NumericalRelaxation.eval(bt,W_multi)
        @test NumericalRelaxation.checkintegrity(bt)
        @test isapprox(W_val,0.0,atol=1e-4)
        @test isapprox(𝐏,F,atol=1e-4)

        @testset "HROCBuffer" begin
            ctr_fw = 4
            ctr_bw = 4
            buffer.forward_initial.grid[1:ctr_fw] .= [0,1,2,3]
            buffer.backward_initial.grid[1:ctr_bw] .= [-1,-2,-3,-4]
            NumericalRelaxation.concat!(buffer,ctr_fw+1,ctr_bw)
            @test all(buffer.initial.grid[1:ctr_fw+ctr_bw] .== [-4,-3,-2,-1,0,1,2,3])
        end

        @testset "Type stability" begin
            laminate = @inferred Nothing NumericalRelaxation.hrockernel(BinaryLaminationTree(F,0.0,1.0,0),convexification,buffer,W_multi,zero(Tensor{2,dim}))
            @test laminate.W⁺ == laminate.W⁻ && isapprox(laminate.W⁺,0.0,atol=1e-4) && isapprox(laminate.W⁻,0.0,atol=1e-4)
            if dim ==2
                @test laminate.F⁺ == Tensor{2,dim}([0.0 0.0; -1.0 0.0])
                @test laminate.F⁻ == Tensor{2,dim}([0.0 0.0; 1.0 0.0])
            else
                @test laminate.F⁺ == Tensor{2,dim}([0.0 0.0 0.0; 0.0 0.0 0.0; -1.0 0.0 0.0])
                @test laminate.F⁻ == Tensor{2,dim}([0.0 0.0 0.0; 0.0 0.0 0.0; 1.0 0.0 0.0])
            end
        end
    end
end

@testset "HROC polish" begin
    W_KSD(F) = norm(F) ≥ √2 - 1 ? (1+norm(F)^2) : (2*√2*norm(F))
    W_KSD_rc(F) = (ρ = sqrt(norm(F)^2 + 2*norm(det(F))); ρ ≥ 1 ? 1+norm(F)^2 : 2*(ρ - norm(det(F))))
    F_start = ones(Tensor{2,2})*-3
    F_stop  = ones(Tensor{2,2})*3
    F_lam   = Tensor{2,2}([0.2 0.1; 0.1 0.3])     # greedy stage finds a lamination tree here
    F_stuck = Tensor{2,2}([-0.35 0.0; 0.0 -0.45]) # greedy stage finds no laminate here (rank-two region)
    for optimizer in (CompassSearch(), BFGS(gradient=ADGradient()), BFGS(), Adam(), NonLocalNewton())
        cs = HROC(F_start,F_stop;GLcheck=false,n_convexpoints=1000,maxlevel=10,polish=optimizer)
        buffer = build_buffer(cs)
        for F in (F_lam, F_stuck)
            bt = convexify(cs,buffer,W_KSD,F)
            𝔸, 𝐏, W_val = NumericalRelaxation.eval(bt,W_KSD)
            @test NumericalRelaxation.checkintegrity(bt)
            @test abs(W_val - W_KSD_rc(F)) < 5e-6
        end
    end
    # polish=true sugar maps to the default BFGS optimizer
    @test HROC(F_start,F_stop;polish=true).polish isa BFGS
    @test HROC(F_start,F_stop;polish=false).polish === nothing

    @testset "rate-constrained polish" begin
        # mimics the convexified-damage usage: convexify(btFₖ, btβₖ, cs, buffer, constraint, irr, W, F, material)
        # with a RateConstraint-style predicate on β(F) = Ψ₀(C); the polish must never place a
        # laminate state outside the constraint-admissible set and stays above the constrained optimum
        cap = 0.01
        Ψ₀(F) = 0.5*norm(F)^2
        W_dmg(F, cap) = W_KSD(F)
        function ratecon(prev_F, prev_β, F, cap)
            β = Ψ₀(F)
            for i in 1:length(prev_β.active)
                (prev_β.active[i] && NumericalRelaxation.isleaf(prev_β, i)) || continue
                β ≤ prev_β.nodes[i].F + cap && return true
            end
            return false
        end
        bndcheck(r, parent, F, cap) = Ψ₀(F) ≥ parent.F + cap - 1e-4
        cs0 = HROC(F_start, F_stop; GLcheck=false, n_convexpoints=500, maxlevel=10)
        buf0 = build_buffer(cs0)
        btFₖ = convexify(cs0, buf0, W_dmg, Tensor{2,2}([0.15 0.05; 0.05 0.2]), cap)
        βnodes = Vector{NumericalRelaxation.BinaryLaminationTreeNode{1,Float64,1}}(undef, length(btFₖ.nodes))
        for i in 1:length(btFₖ.active)
            btFₖ.active[i] || continue
            n = btFₖ.nodes[i]
            βnodes[i] = NumericalRelaxation.BinaryLaminationTreeNode(Ψ₀(n.F), 0.0, n.ξ, n.level)
        end
        btβₖ = NumericalRelaxation.BinaryLaminationTree{1,Float64,1}(βnodes, copy(btFₖ.active))
        W_ref = Dict{String,Float64}()
        for (name, polish) in (("discrete", nothing), ("bfgs", BFGS()), ("compass", CompassSearch()))
            cs = HROC(F_start, F_stop; GLcheck=false, n_convexpoints=500, maxlevel=10, polish=polish)
            buffer = build_buffer(cs)
            btF = convexify(btFₖ, btβₖ, cs, buffer, ratecon, bndcheck, W_dmg, F_lam, cap)
            𝔸, 𝐏, W_val = NumericalRelaxation.eval(btF, W_dmg, cap)
            @test NumericalRelaxation.checkintegrity(btF)
            @test all(ratecon(btFₖ, btβₖ, btF.nodes[i].F, cap) for i in 1:length(btF.active) if btF.active[i])
            @test W_val ≥ W_KSD_rc(F_lam) - 1e-10 # rate cap binds: stays above the unconstrained envelope
            W_ref[name] = W_val
        end
        @test W_ref["bfgs"] ≤ W_ref["discrete"] + 1e-12 # polish never worse than the discrete constrained tree
    end

    @testset "analytic gradient vs ForwardDiff" begin
        cs = HROC(F_start,F_stop;GLcheck=false,n_convexpoints=1000,maxlevel=10)
        buffer = build_buffer(cs)
        bt = convexify(cs,buffer,W_KSD,F_lam)
        p, offsets = NumericalRelaxation.polish_parameters(bt)
        p .*= 1 .+ 0.01*sin.(1:length(p)) # move off the discrete optimum, keep offsets positive
        admissible = NumericalRelaxation._admissible(cs)
        E = q -> NumericalRelaxation.polish_energy(q, offsets, 1, F_lam, admissible, W_KSD)
        @test isfinite(E(p))
        g_ad = ForwardDiff.gradient(E, p)
        g_an = zero(p)
        NumericalRelaxation.polish_gradient!(g_an, p, offsets, F_lam, W_KSD)
        @test maximum(abs, g_ad .- g_an) < 1e-12
    end
end

@testset "SharedLinePlanes" begin
    W_KSD(F) = norm(F) ≥ √2 - 1 ? (1+norm(F)^2) : (2*√2*norm(F))
    W_fail(F) = (trC = norm(F)^2; detC = det(F)^2; (trC^2 - 2detC - 18trC + 162)*((sqrt(trC)-1)^2 + 1))
    E(i,j) = basevec(Vec{2},i) ⊗ basevec(Vec{2},j)
    wells = [E(1,1)+E(2,2), E(1,1)-E(2,2), -E(1,1)+E(2,1), -E(1,1)-E(2,1)]
    W_fourwell(F, c=1.0) = c*minimum(norm(F - P)^2 for P in wells)
    start, stop = ones(Tensor{2,2})*-3, ones(Tensor{2,2})*3
    slp = SharedLinePlanes(start, stop; GLcheck=false, h=0.05)
    buffer = build_buffer(slp)
    @test buffer isa SharedLinePlanesBuffer

    # second-order laminate HROC misses (level-wise optimal splits)
    bt = convexify(slp, buffer, W_KSD, Tensor{2,2}([-0.35 0.0; 0.0 -0.45]))
    @test isapprox(NumericalRelaxation.eval(bt, W_KSD)[3], 1.285, atol=1e-8)
    @test NumericalRelaxation.checkintegrity(bt)
    # counter example of the HROC paper: non-optimal intermediate laminate
    bt = convexify(slp, buffer, W_fail, zero(Tensor{2,2}))
    @test isapprox(NumericalRelaxation.eval(bt, W_fail)[3], 0.0, atol=1e-8)
    @test NumericalRelaxation.checkintegrity(bt)
    # branch-dependent inner directions need the shared-line combination; xargs are passed through
    bt = convexify(slp, buffer, W_fourwell, zero(Tensor{2,2}), 2.0)
    @test isapprox(NumericalRelaxation.eval(bt, W_fourwell, 2.0)[3], 0.0, atol=1e-8)
    @test length(buffer.active) == 2
    # restricting to the planes of the previous laminate reproduces the value
    F = Tensor{2,2}([0.3 0.1; -0.1 0.4])
    bt = convexify(slp, buffer, W_multi, F)
    Wr = NumericalRelaxation.eval(bt, W_multi)[3]
    @test isapprox(Wr, W_multi_rc(F), atol=1e-6)
    bt = convexify(slp, buffer, W_multi, F; planes=copy(buffer.active))
    @test NumericalRelaxation.eval(bt, W_multi)[3] ≈ Wr
    # no relaxation: single node
    bt = convexify(slp, buffer, W_multi, Tensor{2,2}([1.5 0.0; 0.0 0.5]))
    @test count(bt.active) == 1
    # fixed direction pool
    slp_pool = SharedLinePlanes(start, stop; GLcheck=false, h=0.1, planes=DirectionPoolPlanes(ParametrizedR1Directions(2)))
    bt = convexify(slp_pool, build_buffer(slp_pool), W_multi, F)
    @test isapprox(NumericalRelaxation.eval(bt, W_multi)[3], 0.0, atol=1e-6)

    @testset "wells between the grid points" begin
        # the envelope vanishes between the wells ±0.26 E₁₁, which the grid centred at F misses by up to h/2
        W_two(F) = min(norm(F - 0.26*E(1,1))^2, norm(F + 0.26*E(1,1))^2)
        value(slp, x) = NumericalRelaxation.eval(convexify(slp, build_buffer(slp), W_two, x*E(1,1)), W_two)[3]
        xs = -0.25:0.05:0.25
        grid = SharedLinePlanes(start, stop; GLcheck=false, h=0.05, L=0.6)
        smooth = SharedLinePlanes(start, stop; GLcheck=false, h=0.05, L=0.6, refine=3, polish=true)
        @test maximum(x -> value(grid, x), xs) > 5e-5
        @test maximum(x -> value(smooth, x), xs) < 1e-8
        # a well closer to F than h/2: the polish alone has no laminate to start from
        @test value(SharedLinePlanes(start, stop; GLcheck=false, h=0.05, L=0.6, polish=true), 0.25) ≈ W_two(0.25*E(1,1))
    end

    @testset "laminates of infinite order" begin
        # Tartar's T4: the tree is finite and has to attain the value of the grid nevertheless
        T4 = [Tensor{2,2}((a, 0.0, 0.0, b)) for (a, b) in ((-3.0,-1.0), (-1.0,3.0), (3.0,1.0), (1.0,-3.0))]
        W_T4(F) = minimum(norm(F - P)^2 for P in T4)
        F = 0.3*E(1,1)
        bt = convexify(slp, buffer, W_T4, F)
        value = minimum(buffer.linehull[k][(end+1)÷2] for k in 1:buffer.nlines[])
        @test isapprox(NumericalRelaxation.eval(bt, W_T4)[3], value, atol=1e-8)
        @test NumericalRelaxation.checkintegrity(bt)
    end

    @testset "flats of dimension k" begin
        A, B, C = E(1,1), E(2,2), E(2,1); F0 = zero(Tensor{2,2})
        flatk(k, flats; kw...) = FlatK{k}(start, stop; GLcheck=false, h=0.25, planes=FixedFlats(flats), kw...)
        function laminate(fk, W, F, xargs...)
            bt = convexify(fk, build_buffer(fk), W, F, xargs...)
            @test NumericalRelaxation.checkintegrity(bt)
            return NumericalRelaxation.eval(bt, W, xargs...)[3]
        end
        # the four-well laminate uses three directions: one 3-flat contains it, no single plane does
        @test laminate(flatk(3, [(A, B, C)]), W_fourwell, F0) < 1e-12
        @test laminate(flatk(2, [(A, B)]), W_fourwell, F0) > 0.1
        @test laminate(flatk(2, [(A, B), (A, C)]), W_fourwell, F0) < 1e-12        # shared line
        # a flat of higher dimension contains the laminates of the lower ones
        F = Tensor{2,2}((0.3, 0.1, -0.2, 0.4)); dirs = (A, B, C, E(1,2))
        for W in (W_KSD, W_multi, W_fourwell)
            values = [laminate(flatk(k, [dirs[1:k]]; maxlevel=12), W, F) for k in 1:4]
            @test issorted(values; rev=true, lt=(x, y) -> x < y - 1e-8)
            @test values[1] ≤ W(F)
        end
        # the default polish never ends above the BFGS polish of the offsets, also for an energy with kinks
        for W in (W_KSD, W_fourwell), G in (F, Tensor{2,2}((0.6, -0.3, 0.2, 0.7)))
            @test laminate(flatk(2, [(A, B), (A, C)]; polish=true), W, G) ≤ laminate(flatk(2, [(A, B), (A, C)]; polish=BFGS()), W, G) + 1e-12
        end
        # pools give all subsets of k directions; the polish works for every k
        @test length(NumericalRelaxation.candidate_flats!(NTuple{3,typeof(F)}[], SVDCartesianPlanes(), F)) == binomial(6, 3)
        fk = FlatK{3}(start, stop; GLcheck=false, h=0.5, refine=2, polish=true)
        @test W_multi_rc(F) - 1e-10 ≤ laminate(fk, W_multi, F) < 1e-6
        @test SharedLinePlanes === FlatK{2} && FlatK{2}(start, stop) isa SharedLinePlanes
        @test_throws ArgumentError FlatK{5}(start, stop)
        @test_throws ArgumentError laminate(FlatK{3}(start, stop; planes=CataloguePlanes([(A, B)])), W_KSD, F)
    end

    @testset "search over flats" begin
        NR = NumericalRelaxation
        F = Tensor{2,2}((0.3, 0.1, -0.2, 0.4)); pool = DirectionPoolPlanes([E(1,1), E(2,2), E(2,1), E(1,2)])
        search(planes; kw...) = FlatSearch(start, stop; GLcheck=false, h=0.25, planes, npolish=4, kw...)
        function laminate(fs, W, F; kw...)
            buffer = build_buffer(fs); bt = convexify(fs, buffer, W, F; kw...)
            @test NR.checkintegrity(bt)
            @test sum(w*n for (n, w) in leaves_of(bt)) ≈ F atol=1e-10
            @test NR._subtree_energy(bt, 1, W) ≈ buffer.energies[end]
            @test issorted(buffer.energies; rev=true)
            return buffer.energies
        end
        leaves_of(bt, i=1, w=1.0) = NR.haschildren(bt, i) ? [leaves_of(bt, NR.minus_idx(i), w*bt.nodes[NR.minus_idx(i)].ξ); leaves_of(bt, NR.plus_idx(i), w*bt.nodes[NR.plus_idx(i)].ξ)] : [(bt.nodes[i].F, w)]
        # one plane does not contain the four-well laminate, its extensions do (without the search at the nodes)
        fixed = FixedFlats([(E(1,1), E(2,2))]); catalogue = CataloguePlanes([(E(1,1), E(2,2)), (E(2,1), E(1,2))]; rotated=false)
        F0 = zero(Tensor{2,2})
        plane = convexify(FlatK{2}(start, stop; GLcheck=false, h=0.25, planes=fixed), build_buffer(FlatK{2}(start, stop; GLcheck=false, h=0.25, planes=fixed)), W_fourwell, F0)
        @test NR._subtree_energy(plane, 1, W_fourwell) > 0.1
        e = laminate(search(catalogue; kmax=3, nrefine=0), W_fourwell, F0)
        @test length(e) == 2 && e[2] < 1e-10
        for (W, lower) in ((W_multi, W_multi_rc(F)), (W_KSD, -Inf))
            e = laminate(search(pool; kmax=4), W, F)
            @test length(e) == 3       # also if no plane lowers W (W_KSD on this grid)
            @test lower - 1e-10 ≤ e[end] ≤ W(F)
            @test length(laminate(search(pool; kmax=4), W, F; kmax=2)) == 1
        end
        @test length(NR._extend_flats!(NTuple{3,typeof(F)}[], [(E(1,1), E(2,2)), (E(1,1), E(2,1))], fill([E(1,1), E(2,2), E(2,1), E(1,2)], 2))) == 3
        # the directions of a catalogue are rotated by the nodes of the laminate
        R = Tensor{2,2}((cos(0.1), sin(0.1), -sin(0.1), cos(0.1))); I2 = one(F); rotating = CataloguePlanes([(E(1,1), E(2,1))]; reference=false)
        bt = NR._make_tree(typeof(F), 1); node(G, w) = NR.BinaryLaminationTreeNode(G, 0.0, w, 0)
        NR._setnode!(bt, 1, node(I2, 1.0)); NR._setnode!(bt, NR.minus_idx(1), node(R, 0.5)); NR._setnode!(bt, NR.plus_idx(1), node(2I2 - R, 0.5))
        R2 = (2I2 - R)/sqrt(det(2I2 - R))       # rotation of the second node
        dirs = NR._node_directions(rotating, I2, bt, 4, 0.05)
        @test length(NR._node_directions(rotating, I2, bt, 0, 0.05)) == 2 && length(dirs) == 6
        A = (2I2 - 2R)/norm(2I2 - 2R)
        @test NR._current_flat((E(1,1), E(2,1)), bt)[1] ≈ A
        @test any(D -> D ≈ R ⋅ E(1,1), dirs) && any(D -> D ≈ R2 ⋅ E(1,1), dirs)
        @test_throws ArgumentError search(pool; kmax=1)
    end

    @testset "device kernels" begin
        # the kernels on the CPU backend of KernelAbstractions against the loops on the host
        backend = NumericalRelaxation.KernelAbstractions.get_backend(zeros(1))
        W_scaled(F, c) = c*W_multi(F)
        F = Tensor{2,2}((0.3, 0.1, -0.2, 0.4))
        for k in 1:4
            kw = (; GLcheck=true, h=0.5, refine=1, maxlevel=6)
            host = FlatK{k}(start, stop; kw...); device = FlatK{k}(start, stop; kw..., backend, batch=4*27^k)   # several batches
            bh, bd = build_buffer(host), build_buffer(device)
            th, td = convexify(host, bh, W_scaled, F, 2.0), convexify(device, bd, W_scaled, F, 2.0)
            @test bh.lines ≈ bd.lines && bh.capped ≈ bd.capped
            @test NumericalRelaxation.eval(th, W_scaled, 2.0)[3] ≈ NumericalRelaxation.eval(td, W_scaled, 2.0)[3] atol=1e-12
        end
    end

    @testset "microstructure catalogue" begin
        ξ, η, ζ = 1.0425, 0.0194, 0.9178
        frames = ((1,2,3,+1), (1,2,3,-1), (1,3,2,+1), (1,3,2,-1), (2,3,1,+1), (2,3,1,-1))     # the six orthorhombic variants
        Us = map(frames) do (i, j, k, s)
            a = (basevec(Vec{3}, i) + s*basevec(Vec{3}, j))/√2; b = basevec(Vec{3}, k); c = (basevec(Vec{3}, i) - s*basevec(Vec{3}, j))/√2
            (ξ + η)*(a ⊗ a) + ζ*(b ⊗ b) + (ξ - η)*(c ⊗ c)
        end
        sols = twin_solutions(Us[1], Us[5]; tol=1e-6)
        @test length(sols) == 2
        Q, a, n = first(sols)
        @test isapprox(Q' ⋅ Q, one(Q), atol=1e-10) && det(Q) > 0
        @test isapprox(Q ⋅ Us[5] - Us[1], a ⊗ n, atol=1e-10)
        catalogue = microstructure_catalogue(collect(Us))
        # 384 planes with habit planes and the planes of the compound twins 1-2, 3-4 and 5-6, which have none
        @test length(catalogue.planes) == 390
        dirs = [D for P in catalogue.planes for D in P]
        @test all(maximum(D -> abs(D ⊡ (a ⊗ n))/norm(a ⊗ n), dirs) > 1 - 1e-8 for i in 1:6 for j in 1:6 if i != j for (_, a, n) in twin_solutions(Us[i], Us[j]; tol=1e-6))
        # frame-indifferent multiwell energy with stress-free wells at I and Uᵢ
        W_wells(F) = min(norm(tdot(F) - one(F))^2, minimum(norm(tdot(F) - tdot(U))^2 for U in Us))
        I3 = one(Tensor{2,3})
        slp3 = SharedLinePlanes(I3 - 0.3*ones(Tensor{2,3}), I3 + 0.3*ones(Tensor{2,3}); planes=catalogue, L=0.3, h=0.015)
        Ftwin = Us[1] + 0.5*(a ⊗ n)
        bt = convexify(slp3, build_buffer(slp3), W_wells, Ftwin)
        @test NumericalRelaxation.eval(bt, W_wells)[3] < 1e-2 * W_wells(Ftwin)
        @test NumericalRelaxation.checkintegrity(bt)

        # search for branches with free directions; twins, compound twins and a rotated frame have zero energy
        NR = NumericalRelaxation
        bs = BranchSearch(I3 - 0.3*ones(Tensor{2,3}), I3 + 0.3*ones(Tensor{2,3}); wells=[I3, Us...]); buffer = build_buffer(bs)
        leaves(bt, i=1, w=1.0) = NR.haschildren(bt, i) ? [leaves(bt, 2i, w*(1 - bt.nodes[2i+1].ξ)); leaves(bt, 2i+1, w*bt.nodes[2i+1].ξ)] : [(w, bt.nodes[i].F)]
        rankone(bt, i=1) = !NR.haschildren(bt, i) || (NR.svdvals(Matrix(bt.nodes[2i+1].F - bt.nodes[2i].F))[2] < 1e-10 && rankone(bt, 2i) && rankone(bt, 2i+1))
        Q2, a2, n2 = first(twin_solutions(Us[1], Us[2]; tol=1e-6)); R = Tensor{2,3}((cos(0.1), sin(0.1), 0.0, -sin(0.1), cos(0.1), 0.0, 0.0, 0.0, 1.0))
        for G in (Ftwin, Us[1] + 0.3*(a2 ⊗ n2), R ⋅ Ftwin)
            b = convexify(bs, buffer, W_wells, G)
            @test NR._subtree_energy(b, 1, W_wells) < 1e-12 && buffer.status == :optimal
            @test sum(w*H for (w, H) in leaves(b)) ≈ G && rankone(b)
        end
        # between wells without a common twin the laminate lies below the one of the planes; the well itself stays a point
        G = (Us[1] + Us[5])/2; b = convexify(bs, buffer, W_wells, G)
        flat = SharedLinePlanes(I3 - 0.3*ones(Tensor{2,3}), I3 + 0.3*ones(Tensor{2,3}); planes=catalogue, L=0.3, h=0.015, polish=true)
        @test 0 < NR._subtree_energy(b, 1, W_wells) < NR._subtree_energy(convexify(flat, build_buffer(flat), W_wells, G), 1, W_wells)
        @test sum(w*H for (w, H) in leaves(b)) ≈ G && rankone(b)
        @test !NR.haschildren(convexify(bs, buffer, W_wells, Us[3]), 1)
        # gradient of the laminate energy, and a vanishing branch that must not stop the polish
        L = NR._free(typeof(G), NR._nested(b)); e = NR._Energy(bs.admissible, W_wells, nothing, ()); work = NR._LaminateWork(G); g = similar(L.x)
        x = L.x .+ 1e-3 .* sin.(eachindex(L.x)); NR._laminate_energy!(work, e, L, x, G, g); f(x) = NR._laminate_energy!(work, e, L, x, G)
        @test g ≈ [(f(x .+ 1e-6 .* (eachindex(x) .== i)) - f(x .- 1e-6 .* (eachindex(x) .== i)))/2e-6 for i in eachindex(x)] atol=1e-6
        S = NR._Split{typeof(G)}; T = a ⊗ n
        sliver = S(0.45, 1.05*T, S(1e-14, 0.1*T, nothing, nothing), nothing)
        @test NR._polish_nested(e, sliver, Ftwin, LaminateBFGS())[1] < 1e-12

        # Legendre–Hadamard test and further lamination levels where the laminate of the planes fails it
        er = EllipticRelaxation(slp3; branches=bs); eb = build_buffer(er)
        for G in (G, 0.6*Us[1] + 0.4*Us[3], 0.5*I3 + 0.3*Us[1] + 0.2*Us[4])
            v0 = NR._subtree_energy(convexify(slp3, eb.planes, W_wells, G), 1, W_wells); r = relax(er, eb, W_wells, G)
            @test r.W ≤ v0 + 1e-12 && r.λ > -1e-3 && NR._subtree_energy(r.laminate, 1, W_wells) ≈ r.W
            @test sum(w*H for (w, H) in leaves(r.laminate)) ≈ G && rankone(r.laminate)
            # continued without a search: stress and tangent against differences of the relaxed energy (larger steps reach further splits)
            H = 1e-6*Tensor{2,3}((i, j) -> sin(3i + j)); q(s) = relax(er, eb, W_wells, G + s*H; start=r.laminate, search=false)
            @test r.P ⊡ H ≈ (q(1).W - q(-1).W)/2 rtol=1e-5
            @test norm((q(1).P - q(-1).P)/2 - r.𝔸 ⊡ H) < 1e-3*norm(r.𝔸 ⊡ H)
        end
        # the gradient next to the Hessian belongs to the point itself, and Newton ends at a stationary point
        NR._laminate_energy!(work, e, L, x, G, g); Lx = NR._FreeLaminate(L.l, L.r, L.k, x)
        @test NR._laminate_hessian(e, Lx, G)[2] ≈ g rtol=1e-12
        Lt = NR._free(typeof(G), NR._laminate_tangent(e, NR._nested(b), G)[2])
        @test maximum(abs, NR._laminate_hessian(e, Lt, G)[2]) < 1e-9
        r = relax(er, eb, W_wells, Us[3]); @test r.W < 1e-14 && !NR.haschildren(r.laminate, 1)
    end
end

@testset "acoustic_minimum" begin
    for dim in (2, 3)
        δ(i, j) = i == j; a = Vec{dim}(i -> cos(i)); a /= norm(a); n = Vec{dim}(i -> sin(2i)); n /= norm(n); D = a ⊗ n
        # |H|² - c (D : H)² has the acoustic minimum 2 - 2c along D
        𝔸 = Tensor{4,dim}((i, j, k, l) -> 2.0*δ(i, k)*δ(j, l)) - 6.0*(D ⊗ D)
        λ, b, m = acoustic_minimum(𝔸)
        @test λ ≈ -4 atol=1e-6
        @test abs((b ⊗ m) ⊡ D) ≈ 1 atol=1e-6
    end
end

@testset "Adaptive Convexification" begin
    ac = AdaptiveGrahamScan(
            interval=[0.001,5.0],
            basegrid_numpoints=50,
            adaptivegrid_numpoints=115,
            exponent=5,
            distribution="fix",
            stepSizeIgnoreHessian=0.05,
            minPointsPerInterval=15,
            radius=3,
            minStepSize=0.03,
            forceAdaptivity=false)
    @testset "build_buffer()" begin
        buf = @inferred NumericalRelaxation.build_buffer(ac)
        @test typeof(buf) == (NumericalRelaxation.AdaptiveConvexificationBuffer1D{Tensor{2,1,Float64,1},Float64,Tensor{4,1,Float64,1}})
        @test length(buf.basebuffer.grid) == ac.basegrid_numpoints
        @test length(buf.basebuffer.values) == ac.basegrid_numpoints
        @test length(buf.basegrid_∂²W) == ac.basegrid_numpoints
        @test length(buf.adaptivebuffer.grid) == ac.adaptivegrid_numpoints
        @test length(buf.adaptivebuffer.values) == ac.adaptivegrid_numpoints
        @test buf.basebuffer.grid[1][1] == ac.interval[1]
        @test buf.basebuffer.grid[end][1] == ac.interval[2]
        δ_sum = 0
        for i in 1:ac.basegrid_numpoints-1 #check for equal distribution
            δ_sum = abs((buf.basebuffer.grid[i+1][1]-buf.basebuffer.grid[i][1])-(ac.interval[2]-ac.interval[1])/(ac.basegrid_numpoints-1))
        end
        @test isapprox(δ_sum,0,atol=1e-10)
    end
    @testset "convexify!()" begin
        buffer = build_buffer(ac)
        F = Tensors.Tensor{2,1}((2.0,))
        W_conv, F⁺, F⁻ = convexify(ac,buffer,W,Tensor{2,1}((2.0,)))
        @test isapprox(W_conv,7.2,atol=1e-1)
        @test isapprox(F⁺[1],4.0,atol=1e-1)
        @test isapprox(F⁻[1],1.0,atol=1e-1)
        @test @inferred(convexify(ac,buffer,W,Tensor{2,1}((2.0,)))) == (W_conv,F⁺,F⁻)
    end
end

@testset "PolyConvexification" begin
    function W(F::Union{Matrix{Float64},SMatrix{d,d,Float64},Tensor{2,d,Float64}},a,b,c) where d
        if !(a == 1 && b == 2 && c == 3)
            error("ARGS not working")
        end
        return (norm(F) <= (sqrt(2) - 1)) ? (2 * sqrt(2) * norm(F)) : (1 + norm(F)^2)
    end

    function DW(F::Union{Matrix{Float64},SMatrix{d,d,Float64},Tensor{2,d,Float64}}) where d
        return (norm(F) <= (sqrt(2) - 1)) ? (2 * sqrt(2) * (norm(F)^(-1)) * F) : 2 .* F
    end

    function Wpc(F::Union{Matrix{Float64},SMatrix{d,d,Float64},Tensor{2,d,Float64}}) where d
        rho = sqrt(norm(F)^2 + 2 * abs(det(F)))
        return (rho <= 1) ? (2 * (rho - abs(det(F)))) : (1 + norm(F)^2)
    end

    function DWpc(F::Union{Matrix{Float64},SMatrix{d,d,Float64},Tensor{2,d,Float64}}) where d
        rho = sqrt(norm(F)^2 + 2 * abs(det(F)))
        Drho = (1 / 2) * (norm(F)^2 + 2 * abs(det(F)))^(-1 / 2) * (2 * F + 2 * sign(det(F)) * inv(F)' * det(F))
        return (rho <= 1) ? (2 * (Drho - sign(det(F)) * inv(F)' * det(F))) : 2 .* F
    end

    function Φ(ν,xargs...)
        return W(diagm(ν),xargs...)
    end

    function Φpc(ν)
        return Wpc(diagm(ν))
    end


    # ##############################################################
    # small convergence test for the polyconvexification approach
    # ##############################################################
    d = 2
    F = (rand(2,2).-0.5) * 2
    ν = ssv(F)
    r = 2
    nrefs = collect(1:10)
    errors = zeros(size(nrefs))
    errorsIso = zeros(size(nrefs))
    errorsDerivative = zeros(size(nrefs))
    errorsDerivativeIso = zeros(size(nrefs))
    for (i, nref) in enumerate(nrefs)
        poly_convexification = PolyConvexification(d, 3.; nref=nref)
        poly_buffer = build_buffer(poly_convexification)

        Φpcνδ, DΦpcνδ, _ = convexify(poly_convexification, poly_buffer, Φ, ν, 1, 2, 3; returnDerivs=true)
        WpcFδ, DWpcFδ, _ = convexify(poly_convexification, poly_buffer, W, F, 1, 2, 3; returnDerivs=true)
        errors[i] = WpcFδ - Wpc(F)
        errorsDerivative[i] = norm(DWpcFδ - DWpc(F))

        errorsIso[i] = Φpcνδ - Wpc(F)
        DWpcFδ = Tensor{3,d}(Dssv(F)) ⋅ Vec{d}(DΦpcνδ)
        errorsDerivativeIso[i] = norm(DWpcFδ - DWpc(F))
    end
    Δ = (2. * r) ./ (2.0 .^ (nrefs))
    @test isapprox(errors[end],0.0,atol=1e-3)
end

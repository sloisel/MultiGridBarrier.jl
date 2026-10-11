# pd_solve: predictor-corrector path following on the finest grid, against mgb_solve.
using Test, MultiGridBarrier, LinearAlgebra, StaticArrays
const _Zoo = MultiGridBarrier.Zoo

# A device whose arrays are the CPU arrays: pd_solve then runs, on the CPU, the device-generic
# code path that CUDADevice runs (G and Gᵀ through the operators D_j and R, reductions without
# early exit, the level matrices assembled from the level bases).
struct PDHostDevice <: MultiGridBarrier.Device end
MultiGridBarrier.native_to_device(::Type{PDHostDevice}, x) = x
MultiGridBarrier.device_to_native(::Type{PDHostDevice}, x) = x

@testset "pd_solve" begin
    fem(n) = amg(fem1d(; nodes = collect(range(-1.0, 1.0, length = n))))
    function agree(prob; kw...)
        s1 = mgb_solve(prob; verbose = false)
        s2 = pd_solve(prob; verbose = false, kw...)
        m = s2.SOL_main
        @test m.status === :converged
        @test m.certified
        # the certified gap bounds the error in the objective
        @test 0 <= m.gap <= 1e-8 * max(1, abs(m.objective))
        @test m.dual_objective <= m.objective
        @test maximum(abs.(s2.z .- s1.z)) < 1e-5
        @test m.iterations <= 40
        @test isempty(s2.log) == false
        s2
    end

    @testset "p-Laplace" begin
        agree(assemble(fem(65); p = 1.5))
        agree(assemble(fem(65); p = 1.5); order = 1)
        agree(assemble(fem(129); p = 3.0))
        agree(assemble(amg(subdivide(fem2d_P1(), 2)); p = 1.5))
        agree(assemble(amg(subdivide(fem2d_P2(), 1)); p = 3.0))
    end

    @testset "Zoo" begin
        mg = amg(subdivide(fem2d_P1(), 2))
        agree(_Zoo.minimal_surface(mg))
        agree(_Zoo.elastoplastic_torsion(mg))
        agree(_Zoo.p_harmonic(mg))
        agree(_Zoo.norton_hoff(mg))          # singular A: null directions that are not coordinates
        agree(_Zoo.two_sided_obstacle(mg))   # intersect of a power cone and linear constraints
        agree(_Zoo.rof(mg))
    end

    @testset "hierarchy start" begin
        # the initial centering sweeps the levels of amg's hierarchy, or the finest grid alone
        # on single_grid. On this strongly graded mesh the slack at the smallest elements carries
        # almost no weight in the objective and is only weakly determined, so the solutions are
        # compared through u and the certified objectives.
        g = fem1d(; nodes = [1 - 2 * (1 - i / 64)^3 for i in 0:64])     # graded towards 1
        pa = assemble(amg(g); p = 1.5)
        ref = mgb_solve(pa; verbose = false)
        for prob in (pa, assemble(single_grid(g); p = 1.5))
            s = pd_solve(prob; verbose = false)
            m = s.SOL_main
            @test m.status === :converged && m.certified
            @test 0 <= m.gap <= 1e-8 * max(1, abs(m.objective))
            @test maximum(abs.(s.z[:, 1] .- ref.z[:, 1])) < 1e-6
            @test sum(m.centering_levels) == m.centering_steps
            @test length(m.centering_levels) == length(prob.M[1].R_fine)
        end
        @test length(pa.M[1].R_fine) > 1
    end

    @testset "finalize keeps the better certificate" begin
        # finalize recomputes the certificate at the finalized point and keeps the earlier one,
        # that of the same solve with finalize = false, when it gives the better bound
        g1 = fem1d(; nodes = [-1.0, 0.0, 1.0])
        for prob in (_Zoo.two_sided_obstacle(single_grid(g1)), _Zoo.rof(single_grid(g1)),
                     _Zoo.elastoplastic_torsion(single_grid(g1)), _Zoo.p_harmonic(single_grid(fem2d_P1())))
            m0 = pd_solve(prob; verbose = false, finalize = false).SOL_main
            m1 = pd_solve(prob; verbose = false).SOL_main
            @test m0.certified && m1.certified
            @test m1.dual_objective >= m0.dual_objective
        end
    end

    @testset "infeasible start" begin
        s = agree(assemble(fem(65); p = 1.5, g = x -> SVector(x[1], 0.01)))
        @test s.SOL_main.start === :interior
        @test s.SOL_main.primal_residual == 0
        mg = amg(subdivide(fem2d_P1(), 2))
        s = agree(_Zoo.two_sided_obstacle(mg; ψ_lower = x -> 0.2 - x[1]^2 - x[2]^2))
        @test s.SOL_main.start === :interior
        @test_throws ArgumentError pd_solve(assemble(fem(65); p = 1.5, g = x -> SVector(x[1], 0.01));
                                            verbose = false, start = :feasible)
    end

    @testset "infeasible problems" begin
        mg = amg(subdivide(fem2d_P1(), 2))
        # an empty node constraint is detected by the per-node phase I
        e = try pd_solve(_Zoo.two_sided_obstacle(mg; ψ_lower = x -> 0.5, ψ_upper = x -> 0.3); verbose = false); nothing
            catch err; err end
        @test e isa MultiGridBarrier.MGBConvergenceFailure && e.code === :infeasible
        # an obstacle above the Dirichlet data: the primal residual cannot vanish
        e = try pd_solve(_Zoo.two_sided_obstacle(mg; ψ_lower = x -> 0.5); verbose = false); nothing
            catch err; err end
        @test e isa MultiGridBarrier.MGBConvergenceFailure && e.code === :infeasible
    end

    @testset "device-generic path" begin
        # it reproduces the CPU solve up to roundoff (with the same iterations, give or take one)
        for (prob, kw) in ((assemble(fem(65); p = 1.5), (;)),
                           (assemble(amg(subdivide(fem2d_P2(), 2)); p = 3.0), (;)),
                           (assemble(single_grid(subdivide(fem2d_P2(; bubble = false), 2)); p = 1.5), (;)),
                           (assemble(single_grid(spectral2d(n = 6)); p = 1.5), (;)),
                           (_Zoo.two_sided_obstacle(amg(subdivide(fem2d_P1(), 2));
                                                    ψ_lower = x -> 0.2 - x[1]^2 - x[2]^2), (;)),
                           (_Zoo.norton_hoff(single_grid(subdivide(fem2d_P1(), 2))), (; order = 1)))
            s1 = pd_solve(prob; verbose = false, kw...)
            s2 = pd_solve(prob; verbose = false, device = PDHostDevice, kw...)
            m1, m2 = s1.SOL_main, s2.SOL_main
            @test m2.status === :converged && m2.certified
            @test abs(m1.objective - m2.objective) <= 1e-8 * max(1, abs(m1.objective))
            @test maximum(abs.(s1.z .- s2.z)) < 1e-6
            @test abs(m1.iterations - m2.iterations) <= 1
            @test occursin("pd_solve: device = PDHostDevice", s2.log)
        end
    end

    @testset "argument checks" begin
        prob = assemble(fem(17); p = 1.5)
        @test_throws ArgumentError pd_solve(prob; verbose = false, order = 3)
        @test_throws ArgumentError pd_solve(prob; verbose = false, prox = 1.5)
        @test_throws ArgumentError pd_solve(prob; verbose = false, start = :nonsense)
        # a constraint without a conic barrier parameter is refused with an explanation
        Q = prob.Q
        Qn = MultiGridBarrier.Convex{Float64}(Q.barrier, Q.cobarrier, Q.slack, Q.args, Q.input_spec)
        prob2 = MultiGridBarrier.MGBProblem{Float64}(prob.M, prob.f, prob.g, Qn, prob.geometry)
        @test_throws ArgumentError pd_solve(prob2; verbose = false)
        @test mgb_solve(prob2; verbose = false).z ≈ mgb_solve(prob; verbose = false).z
    end
end

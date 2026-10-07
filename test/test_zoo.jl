using MultiGridBarrier
using Test
using LinearAlgebra

# Every Zoo problem is solved by both solvers: mgb_solve on the AMG hierarchy, and pd_solve
# on the single grid (the JuMP front end's default) and on the AMG hierarchy (whose levels
# pd_solve uses for its initial centering). The three solutions must agree.
@testset "Zoo problems (both solvers)" begin
    nodes3 = collect(range(-1.0, 1.0, length=3))                 # 2 elements
    geom1 = fem1d(; nodes=nodes3)
    geom2 = fem2d_P1()
    problems = ((Zoo.elastoplastic_torsion, geom1), (Zoo.minimal_surface, geom1),
                (Zoo.p_harmonic, geom2), (Zoo.norton_hoff, geom2),
                (Zoo.rof, geom1), (Zoo.two_sided_obstacle, geom1))

    finite(sol) = all(isfinite, sol.z)

    for (problem, geom) in problems
        @testset "$(nameof(problem))" begin
            smgb = mgb_solve(problem(amg(geom)); verbose=false)
            @test finite(smgb)
            spd = pd_solve(problem(single_grid(geom)); verbose=false)
            @test finite(spd)
            @test spd.SOL_main.certified
            @test length(spd.SOL_main.centering_levels) == 1
            probh = problem(amg(geom))
            spdh = pd_solve(probh; verbose=false)
            @test finite(spdh)
            @test spdh.SOL_main.certified
            @test length(spdh.SOL_main.centering_levels) == length(probh.M[1].R_fine)
            @test maximum(abs.(spd.z[:, 1] .- spdh.z[:, 1])) < 1e-6
            @test maximum(abs.(spd.z[:, 1] .- smgb.z[:, 1])) < 1e-3
        end
    end
end

using MultiGridBarrier
using PyPlot   # activates MultiGridBarrierPyPlotExt (and, via PyCall, the PyAMG ext)
using Test
using LinearAlgebra

# Pin the bulk suite to the CPU so the reference-value tests are deterministic
# regardless of whether a GPU is present (loading CUDA would otherwise flip the
# default device to CUDADevice). The GPU path is exercised separately, with
# explicit converters, in test_cuda.jl.
MultiGridBarrier.default_device!(CPUDevice)

@testset "MultiGridBarrier.jl" begin
    z = reshape(Float64[-1,-1,-1,1,0,0,2,2],(:,2))
    nodes2 = collect(range(-1.0, 1.0, length=3))  # 2 elements; same fine mesh as L=1 (2 elements)
    SOL = mgb_solve(assemble(amg(fem1d(; nodes=nodes2)); p=1.0))
    @test norm(SOL.z-z)<1e-6
    @test abs(interpolate(SOL.geometry,SOL.z[:,1],0.75)-0.5)<1e-6
    @test (plot(SOL); true)

    z = reshape([2.0,1.0,2.0,1.0,2.0,1.0,0.9629629615502254,2.0,1.0,2.0,1.0,2.0,1.0,0.9629629615502254,2.8284271303696036,0.0,2.0,0.0,2.0,0.0,0.0,2.0,0.0,2.8284271303696036,0.0,2.0,0.0,0.0],(:,2))
    sol = mgb_solve(assemble(amg(fem2d_P2()); p=1.0))
    @test norm(sol.z - z) < 1e-6
    @test (plot(sol); true)

    z = reshape([-1.0,-0.9937184291481691,-1.0606601198186663,-0.28661158923558694,1.0,5.3340857286533046e-8,6.270131188059596e-8,1.0297480733710706e-7,2.999999898325467,5.999999681130596],(:,2))
    sol = mgb_solve(assemble(amg(spectral1d(n=5)); p=1.0))
    @test norm(sol.z - z) < 1e-6
    @test (plot(sol); true)

    z = reshape([2.0,1.5,1.0,1.5,2.0,1.5,1.3293564567737008,1.000000018263945,1.3293564567737008,1.5,1.0,1.000000018263945,0.9999999999999992,1.000000018263945,1.0,1.5,1.3293564567737008,1.000000018263945,1.3293564567737006,1.5,2.0,1.5,1.0,1.5,2.0,2.8284271380814046,1.4605935026827006,1.6292452074881896e-7,1.460593502682701,2.8284271380814046,1.4605935026827004,0.9999999768073243,5.33408572865331e-8,0.9999999768073249,1.4605935026827008,1.6292452092368193e-7,5.33408572865331e-8,5.3340857286533106e-8,5.33408572865331e-8,1.6292452052399464e-7,1.4605935026827006,0.9999999768073246,5.334085728653312e-8,0.9999999768073247,1.460593502682701,2.8284271380814046,1.4605935026827008,1.6292452069885802e-7,1.4605935026827015,2.8284271380814046],(:,2))
    sol = mgb_solve(assemble(amg(spectral2d(n=5)); p=1.0))
    @test norm(sol.z - z) < 1e-6
    @test (plot(sol); true)

    z = [-1.0 0.0 0.0; 0.0 0.0 0.0; 0.0 0.0 0.0; 1.0 0.0 0.0;;; -1.0 1.0000000112468264 0.7500000142459804; -0.24999999700084627 0.06250000974724965 0.7500000142459804; -0.24999999700084627 0.06250000974724965 1.2500000082476728; 1.0 1.0000000112468264 1.2500000082476728;;; -1.0 1.00000002 0.5000000363324867; -0.4999999836675137 0.2500000036675139 0.5000000363324867; -0.4999999836675137 0.2500000036675139 1.5000000036675138; 1.0 1.00000002 1.5000000036675138]
    sol = parabolic_solve(amg(fem1d(; nodes=nodes2)); h=0.5, p=1.0)
    @test norm(cat(sol.u...; dims=3) - z) < 1e-6
    @test (plot(sol); true)

    z = [2.0 0.0 0.0; 1.0 0.0 0.0; 2.0 0.0 0.0; 0.0 0.0 0.0; 2.0 0.0 0.0; 1.0 0.0 0.0; 0.2222222222222222 0.0 0.0; 2.0 0.0 0.0; 1.0 0.0 0.0; 2.0 0.0 0.0; 1.0 0.0 0.0; 2.0 0.0 0.0; 0.0 0.0 0.0; 0.2222222222222222 0.0 0.0;;; 2.0 4.000000007142857 2.8284271318890477; 1.0 1.0000000026785714 0.07545108676081287; 2.0 4.000000007142857 2.001422717646399; 0.9622744578589489 0.9259721349263055 5.372014099192369e-9; 2.0 4.000000007142857 2.001422717646399; 1.0 1.0000000026785714 0.07545108676081286; 0.9350181169917727 0.8742588798964912 0.035567983022818876; 2.0 4.000000007142857 2.001422717646399; 1.0 1.0000000026785714 0.07545108676081287; 2.0 4.000000007142857 2.8284271318890477; 1.0 1.0000000026785714 0.07545108676081287; 2.0 4.000000007142857 2.001422717646399; 0.9622744578589489 0.9259721349263055 5.372014099192372e-9; 0.9350181169917727 0.8742588798964912 0.03556798302281903;;; 2.0 4.000000007142857 2.8284271318890477; 1.0 1.0000000026785714 5.688080519809519e-9; 2.0 4.000000007142857 2.000000007142857; 0.9999999994126678 1.000000001503907 5.37164254497681e-9; 2.0 4.000000007142857 2.000000007142857; 1.0 1.0000000026785714 5.68808051980961e-9; 0.9629629624694305 0.9272976678815527 1.7613861926470167e-9; 2.0 4.000000007142857 2.000000007142857; 1.0 1.0000000026785714 5.688080519809539e-9; 2.0 4.000000007142857 2.8284271318890477; 1.0 1.0000000026785714 5.688080519809546e-9; 2.0 4.000000007142857 2.000000007142857; 0.9999999994126678 1.000000001503907 5.371642544976819e-9; 0.9629629624694305 0.9272976678815527 1.7613862824883363e-9]
    sol = parabolic_solve(amg(fem2d_P2()); h=0.5, p=1.0)
    @test norm(cat(sol.u...; dims=3) - z) < 1e-6
    @test (plot(sol); true)

    z = [-1.0 0.0 0.0; -0.5 0.0 0.0; 0.5 0.0 0.0; 1.0 0.0 0.0;;; -1.0 1.0000000199999999 0.33333340133332057; -0.7499999865000032 0.5624999997500051 0.6666666956666663; 0.2500000045000005 0.06250002225000026 1.333333338333336; 1.0 1.0000000199999999 1.6666666866666593;;; -1.0 1.0000000199999999 7.843136722659069e-8; -0.9249999767233775 0.8556249769382487 0.33333338974560867; -0.024999971346599172 0.0006250185673306015 1.5999999871722435; 1.0 1.0000000199999999 2.533333269755225]
    sol = parabolic_solve(amg(spectral1d(n=4)); h=0.5, p=1.0)
    @test norm(cat(sol.u...; dims=3) - z) < 1e-6
    @test (plot(sol); true)

    z = [2.0 0.0 0.0; 1.25 0.0 0.0; 1.25 0.0 0.0; 2.0 0.0 0.0; 1.25 0.0 0.0; 0.5 0.0 0.0; 0.5 0.0 0.0; 1.25 0.0 0.0; 1.25 0.0 0.0; 0.5 0.0 0.0; 0.5 0.0 0.0; 1.25 0.0 0.0; 2.0 0.0 0.0; 1.25 0.0 0.0; 1.25 0.0 0.0; 2.0 0.0 0.0;;; 2.0 4.0000001012499995 2.8284272259961916; 1.25 1.56250001265625 1.0032641803915157; 1.25 1.56250001265625 1.0032641803915159; 2.0 4.0000001012499995 2.828427225996191; 1.25 1.56250001265625 1.0032641803915159; 1.2196759912688242 1.4876095252596204 0.057179500799563056; 1.219675991268824 1.4876095252596198 0.05717950079956337; 1.25 1.56250001265625 1.0032641803915157; 1.25 1.56250001265625 1.003264180391516; 1.219675991268824 1.4876095252596195 0.057179500799563514; 1.2196759912688238 1.4876095252596193 0.057179500799563764; 1.25 1.56250001265625 1.003264180391516; 2.0 4.0000001012499995 2.828427225996191; 1.25 1.56250001265625 1.0032641803915159; 1.25 1.56250001265625 1.0032641803915159; 2.0 4.0000001012499995 2.8284272259961902;;; 2.0 4.000000101249703 2.828427225995895; 1.25 1.562500012656213 1.0000000126562127; 1.25 1.562500012656213 1.0000000126562127; 2.0 4.000000101249703 2.8284272259958945; 1.25 1.562500012656213 1.0000000126562127; 1.2499999994527016 1.5625000002137803 3.4708948701416205e-9; 1.2499999994527016 1.56250000021378 3.470895002849088e-9; 1.25 1.562500012656213 1.0000000126562127; 1.25 1.562500012656213 1.0000000126562127; 1.2499999994527013 1.5625000002137799 3.470895142050547e-9; 1.2499999994527011 1.5625000002137797 3.470895274758095e-9; 1.25 1.562500012656213 1.0000000126562127; 2.0 4.000000101249703 2.8284272259958945; 1.25 1.562500012656213 1.0000000126562127; 1.25 1.562500012656213 1.0000000126562127; 2.0 4.000000101249703 2.8284272259958936]
    sol = parabolic_solve(amg(spectral2d(n=4)); h=0.5, p=1.0)
    @test norm(cat(sol.u...; dims=3) - z) < 1e-6
    @test (plot(sol); true)

    @test (MultiGridBarrier.amg_precompile(); true)
    @test (MultiGridBarrier.parabolic_precompile(); true)
end

@testset "Structured FEM (BlockMatrices)" begin
    # Every FEM geometry carries BlockDiag operators, so the Hessian assembly is
    # the structured batched-GEMM path (no spgemm). Each solves to a finite result.
    for g in (fem1d(; nodes=collect(range(-1.0, 1.0, length=3))),
              fem2d_P1(), fem2d_P2(), fem3d(; k=1))
        @test g.operators[:dx] isa MultiGridBarrier.BlockDiag
        sol = mgb_solve(assemble(amg(g); p=1.0); verbose=false, tol=1e-6)
        @test all(isfinite, sol.z)
    end

    # _extract_block_diag round-trips against to_sparse (block size 7 for P2).
    g = fem2d_P2()
    for (key, op) in g.operators
        sp = MultiGridBarrier.to_sparse(op)
        bd = MultiGridBarrier._extract_block_diag(sp, 7)
        @test norm(MultiGridBarrier.to_sparse(bd) - sp) < 1e-12
    end
end

# Include feasibility-phase tests (bounding box, R-escalation, infeasibility)
include("test_feasibility.jl")

# Include additional coverage tests
include("test_algebraic_coverage.jl")

# Include algebraic-multigrid front-end tests
include("test_algebraic.jl")

# Include pure-P2 (fem2d_P2 bubble=false) tests
include("test_pure_p2.jl")

# Include 3D Mesh tests
include("test_mesh3d.jl")

# Include mixed-BC (find_boundary / dirichlet_nodes) tests
include("test_mixed_bc.jl")

# Include TensorFEM (fem1d/fem2d Q_k) operator/quadrature consistency tests
include("test_tensorfem.jl")

# Include Zoo test-problem smoke tests
include("test_zoo.jl")

# pd_solve (predictor-corrector on the finest grid) against mgb_solve
include("test_pd.jl")

# single_grid: the degenerate one-level MultiGrid used with pd_solve
include("test_single_grid.jl")

# Include JuMP front-end cross-validation tests (JuMP is a test-only dependency)
include("test_jump.jl")

# Include Gmsh mesh-import tests (Gmsh is a test-only dependency)
include("test_gmsh.jl")

# Include topological connectivity tests (tensor_dofmap, native (t,x), slit domains)
include("test_connectivity.jl")

# Include embedded-manifold full-solve tests (curves in R^2/R^3, surfaces in R^3)
include("test_manifold.jl")

# Include CUDA extension tests (skipped if no GPU)
include("test_cuda.jl")

@testset "audit regressions" begin
    # Spectral extrapolation must work on BOTH sides: the x < -1 branch of
    # chebfun was a drifted copy of evaluation's with a wrong-length sign
    # vector, so left extrapolation threw a DimensionMismatch.
    gs = spectral1d(n = 6)
    zq = reshape(gs.x, :) .^ 2
    @test interpolate(gs, zq, [-1.5])[1] ≈ 2.25
    @test interpolate(gs, zq, [-1.5])[1] ≈ interpolate(gs, zq, [1.5])[1]
    # The spectral1d plot method must forward keyword arguments to PyPlot
    # (it used to splat them positionally).
    @test (plot(gs, zq; color = "red"); true)
    close()
end

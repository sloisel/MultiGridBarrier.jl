# MultiGridBarrier.jl

[![Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://sloisel.github.io/MultiGridBarrier.jl/stable/)
[![Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://sloisel.github.io/MultiGridBarrier.jl/dev/)
[![Build Status](https://github.com/sloisel/MultiGridBarrier.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/sloisel/MultiGridBarrier.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![Coverage](https://codecov.io/gh/sloisel/MultiGridBarrier.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/sloisel/MultiGridBarrier.jl)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.20610950-blue.svg)](https://doi.org/10.5281/zenodo.20610950)

<p align="center">
  <img src="docs/src/assets/hero.gif" alt="A nonsmooth p-Laplace solution computed with MultiGridBarrier.jl" width="460">
</p>

**Interior-point solvers for convex variational problems.** `MultiGridBarrier.jl` solves
nonlinear PDEs and boundary-value problems, including the *nonsmooth* ones that defeat most
solvers: the p-Laplacian for every `p ∈ [1, ∞]`, total variation, and obstacle problems. It has
two solvers:

- **`pd_solve`**, a primal-dual path-following method with predictor-corrector steps and per-node
  neighbourhoods of the central path. It works on the fine grid, typically takes 10 to 20 Newton
  steps with little dependence on the mesh size, starts from infeasible data, and returns a
  certified duality gap. It is the default of the JuMP front end.
- **`mgb_solve`**, the **multigrid barrier method**, its predecessor, which couples a barrier
  method with a multigrid hierarchy. It is quasi-optimal under regularity conditions, as the
  papers below prove.

Finite elements in 1D/2D/3D (simplicial `P_k` and tensor-product `Q_k`) and Chebyshev spectral
discretizations, with optional CUDA GPU acceleration for both solvers.

## Install and quickstart

```julia
using Pkg; Pkg.add(["MultiGridBarrier", "PyPlot"])

using MultiGridBarrier, PyPlot                    # PyPlot enables the plotting extension
geom = fem2d_P2()                                       # a 2D P2 triangular mesh
sol  = pd_solve(assemble(single_grid(geom); p = 1.0))   # solve a (nonsmooth) p = 1 problem
plot(sol)
```

The multigrid barrier method solves the same problem on an algebraic multigrid hierarchy:
`mgb_solve(assemble(amg(geom); p = 1.0))`.

`p = 1` is the hardest, nonsmooth case; larger `p` gives smoother problems. Swap `fem2d_P2()` for
`fem2d()`, `fem3d()`, `fem2d_P1()`, `spectral1d()`, `spectral2d()`, or `fem1d(; nodes)`.

## Features

- **Convex variational problems / nonlinear PDEs & BVPs:** the p-Laplacian, total variation,
  obstacle-type constraints, and other convex functionals.
- **Discretizations:** finite elements in 1D/2D/3D (simplicial `P1`/`P2` and tensor-product `Q_k`),
  plus Chebyshev spectral elements; all isoparametric.
- **Solvers:** the primal-dual method `pd_solve` on a single grid (`single_grid`), and the
  multigrid barrier method `mgb_solve` on an algebraic-multigrid hierarchy (`amg`).
- **Python-optional:** the solver core has no Python dependency. Plotting (`using PyPlot`:
  matplotlib in 1D/2D, PyVista in 3D) and the `pyamg` prolongators (`using PyCall`) are
  opt-in extensions.
- **JuMP modeling front end** (loads with `using JuMP`): state variational problems with
  `@variable`/`@constraint`/`@objective`; `optimize!` lowers them straight to the package's
  interior-point solvers (`pd_solve` by default, `mgb_solve` on request).
- **Gmsh mesh import** (loads with `using Gmsh`): triangles, quads, and hexes at any order,
  with physical groups as named regions for boundary conditions.
- **Topological meshes:** slit domains, branch cuts, and glued manifolds via explicit connectivity
  (the `t=` keyword and `tensor_dofmap`).
- **GPU:** optional CUDA acceleration.
- **Time-dependent problems:** `parabolic_solve`.

## Documentation

[**Stable**](https://sloisel.github.io/MultiGridBarrier.jl/stable/) ·
[**Dev**](https://sloisel.github.io/MultiGridBarrier.jl/dev/) ·
[**Paper (PDF)**](https://sloisel.github.io/MultiGridBarrier.jl/paper.pdf)

## Bibliography

This package implements and builds on a growing line of work on interior-point methods for convex
problems in function spaces. If you use it in your research, please cite the paper(s) most relevant to your
work:

- S. Loisel, *Algorithm MGB to solve highly nonlinear elliptic PDEs in Õ(1) Newton steps*, SIAM
  Journal on Optimization, to appear.
- S. Loisel, *The Multi-Grid-Barrier method on nonuniform grids*, SIAM Journal on Numerical
  Analysis, to appear.
- S. Loisel, *The Algebraic Multi-Grid-Barrier Method for Solving p-Laplace and Other Convex
  Optimization Problems*, Proceedings of the 29th International Conference on Domain Decomposition
  Methods, 2026.
  [online PDF](https://www.ddm.org/DD29/proceedings/ID74_pages.pdf)
- S. Loisel, *The spectral barrier method to solve analytic convex optimization problems in function
  spaces*, Numerische Mathematik **158**(1):281–302, 2026.
  [doi:10.1007/s00211-025-01508-0](https://doi.org/10.1007/s00211-025-01508-0)
- S. Loisel, *Efficient algorithms for solving the p-Laplacian in polynomial time*, Numerische
  Mathematik **146**(2):369–400, 2020.
  [doi:10.1007/s00211-020-01141-z](https://doi.org/10.1007/s00211-020-01141-z)

## Author

Sébastien Loisel.

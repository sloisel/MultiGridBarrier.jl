export FEM2D_P1, fem2d_P1

"""
    FEM2D_P1{T}

Discretization tag for 2D P1 triangular FEM. Stores the geometry's own
per-element corner tensor `K` of shape `(3, N, 2)` — `K[v, e, d]` is coordinate
`d` of vertex `v` of triangle `e`, equal to the enclosing `Geometry`'s mesh
tensor `x`, so after `subdivide` it is the fine mesh, not the original input.
Informational: the hierarchy builders work from the `Geometry`'s `x` and
connectivity `t`.
"""
struct FEM2D_P1{T}
    K::Array{T,3}
end

MultiGridBarrier.amg_dim(::FEM2D_P1) = 2

# plot(::Geometry{...FEM2D_P1}, z) lives in MultiGridBarrierPyPlotExt.

"""
    fem2d_P1(::Type{T}=Float64; K=<default unit-square>, t=<from K>) -> Geometry

Construct a **single-level** 2D FEM P1 `Geometry` on the doubled-per-element fine
triangulation `K`. Use `amg(geom)` to attach an algebraic-multigrid
hierarchy. (The legacy `geometric_mg(geom, L)` builds geometric-subdivision transfers
instead.)

# Arguments
- `K::Array{T,3}` (`3 × N × 2`): per-triangle corner tensor; `K[v, t, d]` is
  coordinate `d` of vertex `v` of triangle `t`.
- `t::AbstractMatrix{<:Integer}` (`3 × N`): optional corner connectivity.
  By default it is recovered from `K` by coordinate deduplication. Pass it
  explicitly when coincident vertices must remain topologically distinct.

Boundary conditions are chosen later, at `amg` time, via its `dirichlet_nodes`
keyword (the default constrains the whole boundary).
"""
function fem2d_P1(::Type{T}=Float64;
                  K::Array{T,3} = reshape(T[-1 -1; 1 -1; -1 1; 1 -1; 1 1; -1 1], 3, 2, 2),
                  t::AbstractMatrix{<:Integer} =
                      reshape(_dedupe(_xflat(K))[2], size(K, 1), size(K, 2))) where {T}
    mg = _fem2d_P1_geometric_mg(T, K, t, 1)
    return mg.geometry
end

# ============================================================================
# amg(::Geometry{FEM2D_P1}) — algebraic-MG hierarchy.
# ============================================================================
"""
    find_boundary(geom::Geometry{...,FEM2D_P1{T}}) -> Vector{Tuple{Int,Int}}

`(v, t)` index pairs into `geom.x` for every vertex on `∂Ω`. A corner shared by
`k` triangles contributes its `k` pairs (one per triangle that owns it).
"""
function find_boundary(geom::Geometry{T,<:Any,<:Any,<:Any,FEM2D_P1{T}}) where {T}
    N      = size(geom.x, 2)
    labels = vec(geom.t)                 # authoritative cached connectivity
    tri_conn  = collect(transpose(reshape(labels, 3, N)))
    bdry_corner_set = Set(_find_boundary_corners(tri_conn))
    pairs = Tuple{Int,Int}[]
    for t in 1:N, v in 1:3
        labels[3*(t-1) + v] in bdry_corner_set && push!(pairs, (v, t))
    end
    return pairs
end

# Build an AMG hierarchy on the continuous-P1 stiffness restricted to
# `interior_set` (a subset of corner indices). Used twice from `amg(geom)` —
# once with the user's Dirichlet-aware interior set (for `:dirichlet`), once
# with `1:n_v` (for `:full`, giving the all-corners Neumann variant).
function _fem2d_P1_hierarchy(tri_conn::Matrix{Int},
                              K_full::SparseMatrixCSC{T,Int},
                              interior_set::AbstractVector{<:Integer},
                              n_v::Int, n_doubled::Int,
                              prolongator) where {T}
    K_loc  = K_full[interior_set, interior_set]
    P_amg  = _amg_prolongations(K_loc, T, prolongator)
    bridge = _interior_corners_to_doubled_p1(tri_conn, n_v, interior_set, T)
    return _assemble_amg_ladder(P_amg, bridge, n_doubled)
end

function amg(geom::Geometry{T,<:Any,<:Any,<:Any,FEM2D_P1{T}};
             prolongator = amg_ruge_stuben(max_coarse=2),
             dirichlet_nodes::Dict{Symbol,Vector{Tuple{Int,Int}}} =
                 Dict(:dirichlet => find_boundary(geom)),
             auxiliary_postprocess::Function = identity) where {T}
    x_fine    = _xflat(geom.x)
    N         = size(geom.x, 2)
    n_doubled = 3 * N

    labels = vec(geom.t)                 # authoritative cached connectivity
    unique_corners = _unique_coords(labels, x_fine)
    n_v = size(unique_corners, 1)
    tri_conn = collect(transpose(reshape(labels, 3, N)))

    # All-corners (Neumann) Galerkin stiffness, optionally swapped for a
    # graph-Laplacian-style matrix on the same sparsity. The Dirichlet
    # restriction `K_full[interior_set, interior_set]` happens downstream, so
    # the postprocess sees the full graph as the user intended.
    K_full = auxiliary_postprocess(
        _assemble_p1_stiffness_full(unique_corners, tri_conn))::SparseMatrixCSC{T,Int}

    # :full hierarchy (all-corners Neumann); :uniform rides it.
    refine_full, sizes_full, L_full, K_amg_full =
        _fem2d_P1_hierarchy(tri_conn, K_full,
                             collect(1:n_v), n_v, n_doubled, prolongator)

    # One zero-trace continuous subspace per named dirichlet node set.
    build_dirichlet = function (nodes::Vector{Tuple{Int,Int}})
        dirichlet_corner_set = Set(labels[r] for r in _pairs_to_linear(nodes, 3))
        interior_corners     = sort!(collect(setdiff(1:n_v, dirichlet_corner_set)))
        refine_dir, sizes_dir, L_dir, K_amg_dir =
            _fem2d_P1_hierarchy(tri_conn, K_full,
                                 interior_corners, n_v, n_doubled, prolongator)
        sub = Vector{SparseMatrixCSC{T,Int}}(undef, L_dir)
        for kk in 1:K_amg_dir
            sub[kk] = sparse(one(T) * I, sizes_dir[kk], sizes_dir[kk])
        end
        sub[L_dir] = SparseMatrixCSC{T,Int}(refine_dir[K_amg_dir])
        return refine_dir, sub
    end

    return _assemble_amg_dicts(T, geom, n_doubled, dirichlet_nodes,
        refine_full, sizes_full, L_full, K_amg_full, build_dirichlet)
end

single_grid(geom::Geometry{T,<:Any,<:Any,<:Any,FEM2D_P1{T}};
            dirichlet_nodes::Dict{Symbol,Vector{Tuple{Int,Int}}} =
                Dict(:dirichlet => find_boundary(geom))) where {T} =
    _single_grid_fem(geom, dirichlet_nodes)

# ============================================================================
# geometric_mg(::Geometry{FEM2D_P1}, L)
# ============================================================================
function geometric_mg(geom::Geometry{T,<:Any,<:Any,<:Any,FEM2D_P1{T}}, L::Int) where {T}
    _fem2d_P1_geometric_mg(T, geom.x, geom.t, L)
end

# Internal: build geometric L-level multigrid for a P1 triangulation `K`.
function _fem2d_P1_geometric_mg(::Type{T}, K::Array{T,3},
                                t::AbstractMatrix{<:Integer}, L::Int) where {T}
    size(K, 1) == 3 ||
        throw(ArgumentError("K must have 3 vertices per triangle (size(K,1) = 3)"))
    size(K, 3) == 2 ||
        throw(ArgumentError("K must have spatial dim 2 (size(K,3) = 2)"))
    size(t) == (3, size(K, 2)) ||
        throw(ArgumentError("t must have size (3, size(K,2))"))
    all(>(0), t) || throw(ArgumentError("t must contain positive node ids"))
    L >= 1 || throw(ArgumentError("L must be ≥ 1"))

    nn   = size(K, 2)
    Kf   = _xflat(K)               # (3*nn, 2) flat view used by the sparse matmuls

    R_refine  = _p1_reference_refine(T)

    x       = Vector{Matrix{T}}(undef, L)   # internal flat coordinates per level
    refine  = Vector{SparseMatrixCSC{T,Int}}(undef, L)
    topology = Vector{Matrix{Int}}(undef, L)

    x[1] = Matrix{T}(Kf)
    topology[1] = Matrix{Int}(t)

    for l in 1:L-1
        n_tri      = nn * 4^(l - 1)
        refine[l]  = kron(sparse(one(T) * I, n_tri, n_tri), R_refine)
        x[l + 1]   = refine[l] * x[l]
        topology[l + 1] = _refine_p1_connectivity(topology[l])
    end

    n_doubled = size(x[L], 1)
    N_fine    = n_doubled ÷ 3

    id    = sparse(one(T) * I, n_doubled, n_doubled)
    dx_op, dy_op, w = _p1_assemble_operators(x[L], N_fine, T)

    refine[L]  = id

    sub_dirichlet = Vector{SparseMatrixCSC{T,Int}}(undef, L)
    sub_full      = Vector{SparseMatrixCSC{T,Int}}(undef, L)
    sub_uniform   = Vector{SparseMatrixCSC{T,Int}}(undef, L)
    for l in 1:L
        sub_dirichlet[l] = _continuous_p1(topology[l], T)
        sub_full[l]      = sparse(one(T) * I, size(x[l], 1), size(x[l], 1))
        sub_uniform[l]   = sparse(ones(T, size(x[l], 1), 1))
    end

    subspaces = Dict{Symbol, Vector{SparseMatrixCSC{T,Int}}}(
        :dirichlet => sub_dirichlet,
        :full      => sub_full,
        :uniform   => sub_uniform,
    )
    # P1 broken operators are element-block-diagonal (3 DOFs / triangle); store
    # them as BlockDiag so the Hessian assembly runs as batched dense GEMM.
    operators = Dict{Symbol, BlockDiag{T,Array{T,3}}}(
        :id => _extract_block_diag(id, 3),
        :dx => _extract_block_diag(dx_op, 3),
        :dy => _extract_block_diag(dy_op, 3),
    )

    x_fine = reshape(x[L], 3, N_fine, 2)   # store the fine mesh as a 3-tensor
    disc   = FEM2D_P1{T}(x_fine)
    geom = Geometry{T, Array{T,3}, Vector{T}, BlockDiag{T,Array{T,3}}, FEM2D_P1{T}}(
        disc, topology[end], x_fine, w, operators)
    return MultiGrid(geom, subspaces, refine)
end

# ============================================================================
# Helpers
# ============================================================================

# Doubling map (continuous corners → doubled per-element corners).
# Direct bridge from interior-P1 corners to doubled P1 basis: per triangle, each
# of the 3 doubled vertex DOFs receives its corner's interior coefficient (or no
# entry if the corner is on the Dirichlet boundary).
function _interior_corners_to_doubled_p1(tri_conn::Matrix{Int}, n_v::Int,
                                         interior_corners::Vector{Int},
                                         ::Type{T}) where {T}
    interior_idx = zeros(Int, n_v)
    @inbounds for (i, c) in enumerate(interior_corners)
        interior_idx[c] = i
    end
    n_int = length(interior_corners)
    N = size(tri_conn, 1)
    rows = Int[]; cols = Int[]; vals = T[]
    sizehint!(rows, 3*N); sizehint!(cols, 3*N); sizehint!(vals, 3*N)
    @inbounds for e in 1:N
        for c in 1:3
            vi = interior_idx[tri_conn[e, c]]
            if vi != 0
                push!(rows, 3*(e-1) + c); push!(cols, vi); push!(vals, T(1))
            end
        end
    end
    return sparse(rows, cols, vals, 3*N, n_int)
end

# Refine map per parent triangle: 12×3.
function _p1_reference_refine(::Type{T}) where {T}
    sparse(T[
        1.0 0.0 0.0;     # child 0, corner 1 = P1
        0.5 0.5 0.0;     # child 0, corner 2 = M12
        0.5 0.0 0.5;     # child 0, corner 3 = M31
        0.5 0.5 0.0;     # child 1, corner 1 = M12
        0.0 1.0 0.0;     # child 1, corner 2 = P2
        0.0 0.5 0.5;     # child 1, corner 3 = M23
        0.5 0.0 0.5;     # child 2, corner 1 = M31
        0.0 0.5 0.5;     # child 2, corner 2 = M23
        0.0 0.0 1.0;     # child 2, corner 3 = P3
        0.5 0.5 0.0;     # child 3, corner 1 = M12
        0.0 0.5 0.5;     # child 3, corner 2 = M23
        0.5 0.0 0.5;     # child 3, corner 3 = M31
    ])
end

function _refine_p1_connectivity(t::AbstractMatrix{<:Integer})
    N = size(t, 2)
    out = Matrix{Int}(undef, 3, 4N)
    edge_nodes = Dict{Tuple{Int,Int},Int}()
    next_id = maximum(t)
    @inbounds for e in 1:N
        a, b, c = t[:, e]
        mids = ntuple(3) do j
            u, v = ((a, b), (b, c), (c, a))[j]
            key = u < v ? (u, v) : (v, u)
            edge_id = get(edge_nodes, key, 0)
            if edge_id == 0
                next_id += 1
                edge_id = next_id
                edge_nodes[key] = edge_id
            end
            edge_id
        end
        ab, bc, ca = mids
        j = 4(e - 1)
        out[:, j + 1] .= (a, ab, ca)
        out[:, j + 2] .= (ab, b, bc)
        out[:, j + 3] .= (ca, bc, c)
        out[:, j + 4] .= (ab, bc, ca)
    end
    return out
end

function _p1_assemble_operators(x_fine::Matrix{T}, N::Int, ::Type{T}) where {T}
    rows_dx = Vector{Int}(undef, 9*N); cols_dx = Vector{Int}(undef, 9*N); vals_dx = Vector{T}(undef, 9*N)
    rows_dy = Vector{Int}(undef, 9*N); cols_dy = Vector{Int}(undef, 9*N); vals_dy = Vector{T}(undef, 9*N)
    w = zeros(T, 3*N)
    @inbounds for k in 1:N
        i1, i2, i3 = 3*(k-1) + 1, 3*(k-1) + 2, 3*(k-1) + 3
        x1, y1 = x_fine[i1, 1], x_fine[i1, 2]
        x2, y2 = x_fine[i2, 1], x_fine[i2, 2]
        x3, y3 = x_fine[i3, 1], x_fine[i3, 2]
        det2 = (x2 - x1)*(y3 - y1) - (x3 - x1)*(y2 - y1)
        area = abs(det2) / 2
        b = (y2 - y3, y3 - y1, y1 - y2)
        c = (x3 - x2, x1 - x3, x2 - x1)
        for i in 1:3, j in 1:3
            idx = 9*(k-1) + 3*(i-1) + j
            rows_dx[idx] = 3*(k-1) + i
            cols_dx[idx] = 3*(k-1) + j
            vals_dx[idx] = b[j] / det2
            rows_dy[idx] = 3*(k-1) + i
            cols_dy[idx] = 3*(k-1) + j
            vals_dy[idx] = c[j] / det2
        end
        w[i1] = area / 3
        w[i2] = area / 3
        w[i3] = area / 3
    end
    dx = sparse(rows_dx, cols_dx, vals_dx, 3*N, 3*N)
    dy = sparse(rows_dy, cols_dy, vals_dy, 3*N, 3*N)
    return dx, dy, w
end

function _continuous_p1(t::AbstractMatrix{<:Integer}, ::Type{T}) where {T}
    labels = vec(t)
    n = length(labels)
    n_v = maximum(labels)
    tri_conn = collect(transpose(t))
    boundary = _find_boundary_corners(tri_conn)
    interior = setdiff(1:n_v, boundary)
    n_int    = length(interior)

    interior_pos = Dict{Int, Int}()
    for (j, ui) in enumerate(interior)
        interior_pos[ui] = j
    end

    rows = Int[]; cols = Int[]; vals = T[]
    sizehint!(rows, n); sizehint!(cols, n); sizehint!(vals, n)
    for i in 1:n
        ui = labels[i]
        if haskey(interior_pos, ui)
            push!(rows, i)
            push!(cols, interior_pos[ui])
            push!(vals, T(1))
        end
    end
    return sparse(rows, cols, vals, n, n_int)
end

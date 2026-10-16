# pd_solve: predictor-corrector path following on the finest grid.
#
# The problem is MGB's: minimize Σ_k w_k f_k·(Dz)_k over z = g + R x, subject to
# (Dz)_k ∈ C_k at every barrier node k. Write y_k = (Dz)_k = (G x + a)_k and let F_k be the
# node barrier of C_k (the `barrier` of the `Convex`). If F_k is the slice t = 1 of the
# logarithmically homogeneous barrier
#
#     F̃_k(y, t) = F_k(y/t) − ν_k log t                                         (*)
#
# of a cone K_k (ν_k is the `nu` of the `Convex`), the problem is the conic program
#
#     minimize cᵀx + c₀  subject to  ũ_k = (y_k, 1) ∈ K_k,   y = G x + a,
#
# and the method is the "combined" predictor-corrector stepper of Hypatia (Coey, Kapelevich
# and Vielma 2023), with one factorization of MGB's own Newton matrix M = Gᵀ ∇²F(y) G per
# iteration. Everything F̃ needs at t = 1 (gradient, Hessian, third derivative along
# directions with Δt = 0) follows from F_k's value, gradient and Hessian, ν_k and (*); no
# conjugate barrier and no dual-cone oracle is used.
#
# The barrier is the average θ Σ_k F̃_k of the node barriers over the n barrier nodes, θ = 1/n,
# as in mgb_solve, so that the central point at μ minimizes cᵀx/μ + θ Σ_k F_k(Gx + a), the duality
# gap on the central path is ϑ̄μ with ϑ̄ = θ Σ_k ν_k the mean of the ν_k, and μ is 1/t for the
# barrier parameter t of mgb_solve; μ does not depend on the mesh. The computations work with
# the coefficient θμ of each node barrier, written μθ; μ itself is what the log, the history
# and `SOL_main.μ` report.
#
# Unknowns: x (MGB's fine-level coordinates), the cone variables y (one N-vector per node,
# N = number of rows of D) and the dual λ̃ = (λ, λ_t) (one (N+1)-vector per node). The
# iterates satisfy
#     y − G x − a = r_p,  Gᵀλ = c − r_d,  λ̃_k ≈ −θμ ∇F̃_k(ũ_k),
# A strictly feasible start has r_p = 0 throughout. An infeasible start takes y from a
# per-node phase I; the predictor and the centering step both remove r_p, so the first
# accepted combined step lands on y = Gx + a. The dual residual r_d shrinks with μ.
#
# Devices. The per-node quantities (y, λ̃, the gradients and Hessians of the node barriers,
# ...) are vectors with one static vector per barrier node, in the array type of the device
# (`Vector` on the CPU, `CuVector` with CUDA), and every per-node computation is a map or a
# reduction over them: one kernel each on a GPU. The Newton matrix is assembled on the device
# with MGB's structured operators and factored there once per iteration (`_pd_factorize`:
# CHOLMOD on the CPU; the CUDA extension adds cuDSS). On the CPU, G is an explicit sparse
# matrix; on the other devices G and Gᵀ are applied through the operators D_j and R.

_pd_r(x) = round(x; sigdigits = 4)

const _PD_ALPHAS = (0.9999, 0.999, 0.99, 0.97, 0.95, 0.9, 0.85, 0.8, 0.7, 0.6,
                    0.5, 0.3, 0.1, 0.05, 0.01, 0.005, 0.001, 0.0005)

# ---------------------------------------------------------------------------------------
# Devices

# Host-to-device transfer of the data that pd_solve builds itself (node indices, per-node
# vectors, the level maps of the hierarchy); the identity on the CPU. The CUDA extension adds
# the method for sparse matrices.
_pd_to_device(::CPUDevice, x) = x
_pd_to_device(d::Device, x) = native_to_device(typeof(d), x)

# Per-node maps and reductions: entry k of every argument belongs to barrier node k (scalars
# are passed to every node). Off the CPU, `f` runs in a kernel, so it must be an isbits
# callable. On the CPU the reductions stop at the first node that fails.
_pd_map(f::F, A...) where {F} = broadcast(f, A...)

function _pd_all(::CPUDevice, f::F, A...) where {F}
    for k in eachindex(A[1])
        f(map(a -> @inbounds(a[k]), A)...) || return false
    end
    true
end
_pd_all(::Device, f::F, A...) where {F} = mapreduce(f, &, A...; init = true)

# max_k f(A_k...) if no value exceeds b (or is NaN), `nothing` otherwise
function _pd_maxle(::CPUDevice, f::F, b::T, A...) where {F,T}
    worst = zero(T)
    for k in eachindex(A[1])
        v = f(map(a -> @inbounds(a[k]), A)...)
        v <= b || return nothing
        worst = max(worst, v)
    end
    worst
end
function _pd_maxle(::Device, f::F, b::T, A...) where {F,T}
    worst = mapreduce(f, max, A...; init = zero(T))
    worst <= b ? worst : nothing
end

# ---------------------------------------------------------------------------------------
# Problem data on the finest grid

_pd_sparse(D::BlockColumn) =
    hcat([j == D.active_col ? to_sparse(D.active_block) :
          spzeros(eltype(D), D.total_rows, D.col_sizes[j]) for j in 1:D.nu]...)
_pd_sparse(D) = sparse(D)

# The values of a nodal vector or matrix at the barrier nodes `sel` (`nothing`: all nodes),
# a matrix as one static vector per node.
_pd_rows(a::AbstractVector, sel) = sel === nothing ? a : a[sel]
_pd_rows(a::AbstractMatrix, sel) = _rows_to_svectors(sel === nothing ? a : a[sel, :])
# The argument rows of the node barriers (the `args` of the Convex) at the barrier nodes, as
# one tuple per node: the barrier of node k is F(argp[k]..., y_k). One array, however many
# arguments the constraint has (`intersect` has many), keeps the per-node maps to a few
# arguments.
_pd_argrows(args, sel, like) =
    isempty(args) ? map(_ -> (), like) : map(tuple, map(A -> _pd_rows(A, sel), args)...)

# The conic data of an assembled problem: the shift a, the cost c, c0, G (explicit on the
# CPU), the node barrier callables with their per-node argument rows, and ν. `prob` is the
# problem in native types and `probd` the same problem on the device `dev`.
function _pd_data(prob::MGBProblem{T}, probd, dev::Device, barrier_nodes) where {T}
    Q = prob.Q
    Q.nu === nothing && throw(ArgumentError(
        "pd_solve needs a conic barrier: this constraint carries no barrier parameter ν " *
        "(the `nu` of its Convex). The built-in convex_linear, convex_Euclidian_power, " *
        "convex_piecewise and intersect provide it; for a user-defined Convex, pass " *
        "`nu` such that F(y/t) - ν log t is a logarithmically homogeneous barrier."))
    M = prob.M[1]
    m = size(M.x, 1)
    nodes = barrier_nodes isa Colon ? collect(1:m) :
            barrier_nodes isa AbstractVector{Bool} ? findall(barrier_nodes) :
            collect(Int, barrier_nodes)
    n = length(nodes)
    N = length(M.D_fine)
    sel = nodes == 1:m ? nothing : nodes
    Md = probd.M[1]
    if dev isa CPUDevice
        # G as an explicit sparse matrix, node-major rows (N per node)
        R = sparse(M.R_fine[end])
        D = [_pd_sparse(Dj) for Dj in M.D_fine]
        gvec = vec(prob.g)
        w, f = M.w, prob.f
        DR = [Dj * R for Dj in D]
        Dg = [Dj * gvec for Dj in D]
        c = sum(DR[j]' * (w .* f[:, j]) for j in 1:N)
        c0 = sum(dot(w .* f[:, j], Dg[j]) for j in 1:N)
        perm = vec([(j - 1) * n + k for j in 1:N, k in 1:n])     # component-major → node-major
        G = vcat([DRj[nodes, :] for DRj in DR]...)[perm, :]
        Gt = sparse(G')
        a = [SVector{N,T}(ntuple(j -> Dg[j][nodes[k]], N)) for k in 1:n]
        argp = host_argp = _pd_argrows(Q.args, sel, a)
        Rh, seld = R, sel
    else
        # G through the operators: (G x)_k = (D_j R x)_j at node k, for j = 1, ..., N. (The
        # explicit G above, moved to the device, makes each product one SpMV, but forming it takes
        # sparse matrix products on the host that cost more than they save in a GPU solve.)
        seld = sel === nothing ? nothing : _pd_to_device(dev, sel)
        R = Md.R_fine[end]
        gvec = vec(probd.g)
        w, f = Md.w, probd.f
        Dg = [Dj * gvec for Dj in Md.D_fine]
        c = R' * sum(Md.D_fine[j]' * (w .* f[:, j]) for j in 1:N)
        c0 = sum(dot(w .* f[:, j], Dg[j]) for j in 1:N)
        G = Gt = nothing
        a = _pd_pack(ntuple(j -> _pd_gather(Dg[j], seld), N))
        argp = _pd_argrows(probd.Q.args, seld, a)
        host_argp = _pd_argrows(Q.args, sel, 1:n)
        Rh = sparse(M.R_fine[end])
    end
    ν = Q.nu isa Number ? fill(T(Q.nu), n) : T.(collect(Q.nu)[nodes])
    all(>(0), ν) || throw(ArgumentError("the barrier parameter ν must be positive"))
    (; dev, G, Gt, a, c, c0, R, g = probd.g, nodes, sel = seld, ν = _pd_to_device(dev, ν),
       νsum = sum(ν), argp, host_argp, m, Dops = Md.D_fine, Rop = Md.R_fine[end],
       Rlevels = Md.R_fine, Rh, Rfh = M.R_fine,
       F = Q.barrier, Fco = Q.cobarrier, slack = Q.slack, N, n, θ = inv(T(n)))
end

_pd_nodal(::Val{N}, v::AbstractVector{T}) where {N,T} = collect(reinterpret(SVector{N,T}, v))
_pd_flat(v::Vector{SVector{N,T}}) where {N,T} = collect(reinterpret(T, v))
_pd_mat(::Val{N}, h::SVector{L,T}) where {N,L,T} = SMatrix{N,N,T,L}(Tuple(h))
# The node dimension as a compile-time constant, from the type of the node vectors.
@generated function _pd_sq(h::SVector{L,T}) where {L,T}
    N = isqrt(L)
    :(SMatrix{$N,$N,$T,$L}(Tuple(h)))
end
_pdN(P) = length(eltype(P.a))

# Nodal vectors on the fine nodes and per-node vectors at the barrier nodes
_pd_gather(v, sel) = sel === nothing ? v : v[sel]
function _pd_scatter(P, v)
    P.sel === nothing && return v
    out = fill!(similar(v, P.m), zero(eltype(v)))
    out[P.sel] = v
    out
end
_pd_sv(xs::Vararg{Any,N}) where {N} = SVector(xs)
_pd_pack(cols::Tuple) = map(_pd_sv, cols...)
_pd_comp(v, j) = map(vk -> vk[j], v)

# G x: the vectors (D R x)_k at the barrier nodes, one per node (without the shift a)
function _pd_G(P, x)
    N = _pdN(P)
    P.G === nothing || return _pd_nodal(Val(N), P.G * x)
    z = P.Rop * x
    _pd_pack(ntuple(j -> _pd_gather(P.Dops[j] * z, P.sel), Val(N)))
end

# Gᵀ v for one N-vector v_k per barrier node
function _pd_Gt(P, v)
    P.G === nothing || return P.Gt * _pd_flat(v)
    r = P.Dops[1]' * _pd_scatter(P, _pd_comp(v, 1))
    for j in 2:_pdN(P)
        r = r + P.Dops[j]' * _pd_scatter(P, _pd_comp(v, j))
    end
    P.Rop' * r
end

# Barrier value, gradient and Hessian of every node at the points y.
function _pd_F0(P, y)
    F0 = P.F[1]
    _pd_map((ak, yk) -> F0(ak..., yk), P.argp, y)
end
function _pd_F1(P, y)
    F1 = P.F[2]
    _pd_map((ak, yk) -> SVector(F1(ak..., yk)), P.argp, y)
end
function _pd_F2(P, y)
    F2 = P.F[3]
    _pd_map((ak, yk) -> _pd_sq(SVector(F2(ak..., yk))), P.argp, y)
end

# ---------------------------------------------------------------------------------------
# The cone barrier (*) at t = 1 and its local norms

# Gradient and Hessian of F̃(y, t) = F(y/t) − ν log t at t = 1, from g = ∇F(y), H = ∇²F(y).
@inline function _pd_homog(y::SVector{N,T}, g::SVector{N,T}, H::SMatrix{N,N,T}, ν::T) where {N,T}
    Hy = H * y
    h = -g - Hy
    gy = dot(g, y)
    htt = ν + 2gy + dot(y, Hy)
    # The t-direction is degenerate when F is itself homogeneous of degree −ν (a cone
    # constraint without affine shift): then h = 0 and htt = 0 up to roundoff.
    tdeg = abs(htt) <= 1e-9 * (ν + 2abs(gy) + abs(dot(y, Hy)))
    hz = tdeg ? zero(h) : h
    g̃ = vcat(g, SVector(-ν - gy))
    H̃ = vcat(hcat(H, hz), hcat(transpose(hz), SMatrix{1,1,T}(tdeg ? zero(T) : htt)))
    g̃, H̃, tdeg
end

# The null space of a node Hessian: the directions of Dz that the barrier does not see
# (coordinates outside its index set, or combinations killed by a singular A). It is the
# same at every point of the domain, so it is computed once, at the well-conditioned starting
# point, and then used exactly; near the cone boundary the Hessian has genuinely tiny
# eigenvalues that a numerical rank decision would confuse with null directions.
function _pd_nullbasis(H::SMatrix{N,N,T}) where {N,T}
    d = diag(H)
    act = [x > 0 && isfinite(x) for x in d]
    s = [a ? inv(sqrt(x)) : zero(T) for (x, a) in zip(d, act)]
    cols = Vector{Vector{T}}()
    for i in 1:N
        act[i] || push!(cols, [j == i ? one(T) : zero(T) for j in 1:N])
    end
    ia = findall(act)
    if !isempty(ia)
        Hs = Symmetric(Matrix(H)[ia, ia] .* (s[ia] * s[ia]'))
        E = eigen(Hs)
        for (l, v) in zip(E.values, eachcol(E.vectors))
            if l <= 1e-10 * maximum(E.values)
                u = zeros(T, N); u[ia] = s[ia] .* v
                push!(cols, u)
            end
        end
    end
    isempty(cols) && return SVector{N,T}[]
    Qm = Matrix(qr(hcat(cols...)).Q)[:, 1:length(cols)]
    [SVector{N,T}(Qm[:, j]) for j in 1:length(cols)]
end

# That basis as a fixed-size value per node (so that it lives in a device array): its vectors
# are the first r columns of Q.
struct _PDNull{N,T,L}
    Q::SMatrix{N,N,T,L}
    r::Int
end
_PDNull(qs::Vector{SVector{N,T}}) where {N,T} =
    _PDNull(hcat(ntuple(i -> i <= length(qs) ? qs[i] : zero(SVector{N,T}), Val(N))...), length(qs))

# Solve A x = b for a small symmetric positive semidefinite A with unit-size diagonal, by
# LDLᵀ without pivoting in which pivots at roundoff level are dropped (the corresponding
# component of the solution is set to zero). For b in the range of A the result is a
# generalized inverse applied to b, so that bᵀx is the quadratic form of the pseudo-inverse.
# No exceptions and no allocation: this runs for every node at every trial step. The
# elimination is unrolled into straight-line code on scalars (no mutable arrays, so that it
# also runs in GPU kernels); the arithmetic is that of the plain loops, in the same order.
@generated function _pd_semichol_solve(A::SMatrix{L,L,T}, b::SVector{L,T}) where {L,T}
    l(i, j) = Symbol(:l_, i, :_, j)
    d(j) = Symbol(:d_, j)
    z(i) = Symbol(:z_, i)
    ex = Expr(:block)
    for j in 1:L
        dj, ok = Symbol(:p_, j), Symbol(:ok_, j)
        push!(ex.args, :($dj = A[$j, $j]))
        for k in 1:j-1
            push!(ex.args, :($dj -= $(l(j, k))^2 * $(d(k))))
        end
        push!(ex.args, :($ok = $dj > 1e-13 * max(A[$j, $j], eps(T)) && isfinite($dj)))
        push!(ex.args, :($(d(j)) = $ok ? $dj : zero(T)))
        for i in j+1:L
            v = Symbol(:v_, i, :_, j)
            push!(ex.args, :($v = A[$i, $j]))
            for k in 1:j-1
                push!(ex.args, :($v -= $(l(i, k)) * $(l(j, k)) * $(d(k))))
            end
            push!(ex.args, :($(l(i, j)) = $ok ? $v / $dj : zero(T)))
        end
    end
    for i in 1:L
        push!(ex.args, :($(z(i)) = b[$i]))
        for k in 1:i-1
            push!(ex.args, :($(z(i)) -= $(l(i, k)) * $(z(k))))
        end
    end
    for i in 1:L
        push!(ex.args, :($(z(i)) = $(d(i)) > 0 ? $(z(i)) / $(d(i)) : zero(T)))
    end
    for i in L:-1:1, k in i+1:L
        push!(ex.args, :($(z(i)) -= $(l(k, i)) * $(z(k))))
    end
    push!(ex.args, :(SVector{$L,$T}($([z(i) for i in 1:L]...))))
    ex
end

# Pseudo-inverse of a node Hessian with known orthonormal null basis (the vectors q(i),
# i = 1, ..., nq), applied to v: solve with H + c QQᵀ (positive definite, genuine eigenvalues
# of H untouched) after symmetric scaling to unit diagonal, then remove the part added along Q.
@inline function _pd_pinv_core(H::SMatrix{L,L,T}, v::SVector{L,T}, nq::Int, q::QF) where {L,T,QF}
    c = max(maximum(abs, diag(H)), one(T))
    Hr = H
    for i in 1:nq
        qi = q(i)
        Hr = Hr + c * (qi * transpose(qi))
    end
    s = map(x -> x > 0 && isfinite(x) ? inv(sqrt(x)) : zero(T), diag(Hr))
    x = s .* _pd_semichol_solve(Hr .* (s * transpose(s)), s .* v)
    for i in 1:nq
        qi = q(i)
        x = x - qi * (dot(qi, v) / c)
    end
    x
end
# with the null basis Q of the node Hessian H
@inline _pd_pinv_mul(H, Q::_PDNull, v) = _pd_pinv_core(H, v, Q.r, i -> Q.Q[:, i])
# with the null basis of the extended Hessian H̃ in (y, t): that of H padded with t = 0, plus
# the t-direction when it is degenerate
@inline _pd_pinv_mul(H̃, Q::_PDNull{N,T}, tdeg::Bool, v) where {N,T} =
    _pd_pinv_core(H̃, v, Q.r + tdeg, i -> i <= Q.r ? vcat(Q.Q[:, i], SVector(zero(T))) :
                                                   vcat(zero(SVector{N,T}), SVector(one(T))))

# Third derivative ∇³F[d, d] of the node barrier in y, extended to F̃ along (d, 0), whose
# t-component follows from homogeneity: −⟨∇³F[d,d], y⟩ − 2 dᵀ∇²F d. The barrier's own
# directional third derivative (the optional fourth callable) is used when it exists;
# otherwise a central difference of the Hessian along d at a step of 10⁻³ in the local
# norm (inside the Dikin ellipsoid).
function _pd_dder3(P, y, d, H)
    if length(P.F) >= 4
        F3 = P.F[4]
        k = function (yk, dk, Hk, ak)
            D3k = SVector(F3(ak..., yk, dk))
            v = vcat(D3k, SVector(-dot(D3k, yk) - 2dot(dk, Hk * dk)))
            all(isfinite, v) ? v : zero(v)
        end
        return _pd_map(k, y, d, H, P.argp)
    end
    F2 = P.F[3]
    kd = function (yk::SVector{N,T}, dk, Hk, ak) where {N,T}
        dHd = dot(dk, Hk * dk)
        (!(dHd > 0) || !isfinite(dHd)) && return zero(SVector{N + 1,T})
        ε = T(1e-3) / sqrt(dHd)
        D3 = zero(SVector{N,T})
        ok = false
        for _ in 1:20
            Hp = F2(ak..., yk + ε * dk)
            Hm = F2(ak..., yk - ε * dk)
            if all(isfinite, Hp) && all(isfinite, Hm)
                D3 = (_pd_sq(SVector(Hp)) - _pd_sq(SVector(Hm))) * dk / (2ε)
                ok = true
                break
            end
            ε /= 4
        end
        ok ? vcat(D3, SVector(-dot(D3, yk) - 2dHd)) : zero(SVector{N + 1,T})
    end
    _pd_map(kd, y, d, H, P.argp)
end

# ---------------------------------------------------------------------------------------
# The Newton matrix M = Gᵀ blockdiag(H) G: scaled sparse Cholesky with iterative refinement

# A factored Newton matrix: `F \ b` solves with the scaled matrix S M S, S = Diagonal(s).
struct _PDFactor{MS,V,F,PT}
    M::MS                      # M (a Symmetric view on the CPU), for the refinement residuals
    s::V
    F::F
    pattern::PT                # CPU: (colptr, rowval) of M, to check that the symbolic analysis applies
end

# The column l of the node Hessians on the fine nodes (zero at nodes without barrier).
_pd_hcol(P, H, l) = _pd_scatter(P, map(h -> h[l], H))

# Σ_{j,k} D_jᵀ diag(h_jk) D_k, where h_jk is the (j,k) entry of the node Hessians (zero at
# nodes without barrier), assembled exactly as `barrier(Q).f2` does: with MGB's structured
# operators the products are batched per element (BlockHessian); for other operators the
# same expressions fall back to sparse products. Rᵀ·this·R is the matrix of an MGB Newton
# step; it goes through the cached block assembly plan of R.
function _pd_hessian(P, H::AbstractVector{SMatrix{N,N,T,L}}) where {N,T,L}
    D = P.Dops
    # Component pairs involving a coordinate of Dz that the barrier does not see at any node
    # (e.g. u itself in the p-Laplacian; `P.seen`, fixed at the start) are skipped. The first
    # diagonal block is always formed, so that the result has the layout of the full Hessian.
    seen = P.seen
    ret = D[1]' * mgb_diag(D[1], _pd_hcol(P, H, 1)) * D[1]
    for j in 2:N
        seen[j] || continue
        ret = _hess_add!(ret, D[j]' * mgb_diag(D[1], _pd_hcol(P, H, (j - 1) * N + j)) * D[j])
        for k in 1:j-1
            seen[k] || continue
            foo = mgb_diag(D[1], _pd_hcol(P, H, (j - 1) * N + k))
            ret = _hess_add!(ret, _hess_add!(D[j]' * foo * D[k], D[k]' * foo * D[j]))
        end
    end
    ret
end

# The assembled Newton matrix in the form its factorization takes: a SparseMatrixCSC for
# CHOLMOD. The CUDA extension keeps its device matrices.
_pd_newton_matrix(M) = sparse(M)

_pd_assemble(P, H) = _pd_newton_matrix(P.Rop' * _pd_hessian(P, H) * P.Rop)

_pd_zero_diagonal(level::Bool) = level ?
    "pd_solve: a Newton matrix of the hierarchy has a zero diagonal entry" :
    "pd_solve: the Newton matrix has a zero diagonal entry (a degree of freedom that no barrier term sees)"
_pd_not_posdef(level::Bool) = level ?
    "pd_solve: a Newton matrix of the hierarchy is not positive definite" :
    "pd_solve: the Newton matrix is not positive definite"

# Factor M (`level`: a matrix of the hierarchy, for the messages). With `Kprev`, the previous
# factorization, CHOLMOD reuses its symbolic analysis (ordering and elimination tree) when the
# pattern of M is unchanged, which it is at every iteration. A pivot that is not positive is
# retried with shifts 1e-14, ..., 1e-8 of the unit diagonal.
function _pd_factorize(M::SparseMatrixCSC, Kprev = nothing; level::Bool = false)
    # M is symmetric up to roundoff and is used through `Symmetric`. (Symmetrizing by
    # (M + M')/2 would drop stored zeros, which are numerous at points where gradients
    # vanish, and change the sparsity pattern from one iteration to the next.)
    dg = Vector(diag(M))
    all(>(0), dg) || throw(MGBConvergenceFailure(_pd_zero_diagonal(level), :singular))
    s = 1 ./ sqrt.(dg)
    M̃ = Symmetric(Diagonal(s) * M * Diagonal(s))
    F = nothing
    if Kprev !== nothing && Kprev.pattern[1] == M.colptr && Kprev.pattern[2] == M.rowval
        F = cholesky!(Kprev.F, M̃; check = false)       # numeric refactorization only
    end
    F === nothing && (F = cholesky(M̃; check = false))
    shift = 1e-14
    while !issuccess(F) && shift <= 1e-8
        F = cholesky!(F, M̃; shift, check = false)
        shift *= 10
    end
    issuccess(F) || throw(MGBConvergenceFailure(_pd_not_posdef(level), :singular))
    _PDFactor(Symmetric(M), s, F, (M.colptr, M.rowval))
end

_pd_factor(P, H, Kprev = nothing) = _pd_factorize(_pd_assemble(P, H), Kprev)

# The levels of the hierarchy in the fine coordinates x: the matrices T_i with R_L T_i = R_i,
# i = 1, ..., L-1, where the columns of R_i = M.R_fine[i] are the level-i basis functions on the
# fine grid and R_L = M.R_fine[end] embeds x. They exist because the levels are nested in the
# finest one; `nothing` reports a hierarchy whose levels are not. (`Rs` are the native
# M.R_fine, `R` = sparse(R_L).)
function _pd_level_maps(Rs, R::SparseMatrixCSC{T}) where {T}
    maps = SparseMatrixCSC{T,Int}[]
    length(Rs) <= 1 && return maps
    RtR = sparse(R' * R)
    F = isdiag(RtR) ? Diagonal(Vector(diag(RtR))) : cholesky(Symmetric(RtR))
    for i in 1:length(Rs)-1
        Ri = sparse(Rs[i])
        Ti = sparse(F \ sparse(R' * Ri))
        droptol!(Ti, eps(T) * maximum(abs, nonzeros(Ti); init = zero(T)))
        norm(R * Ti - Ri, Inf) <= sqrt(eps(T)) * max(one(T), norm(Ri, Inf)) || return nothing
        push!(maps, Ti)
    end
    maps
end

# The levels for the initial centering, coarsest first: the maps T_i, and off the CPU the level
# bases R_i on the device, from which the level matrices are assembled.
function _pd_levels(P)
    maps = _pd_level_maps(P.Rfh, P.Rh)
    maps === nothing && return nothing
    P.dev isa CPUDevice && return [(; T = Ti) for Ti in maps]
    [(; T = _pd_to_device(P.dev, Ti), R = P.Rlevels[i]) for (i, Ti) in enumerate(maps)]
end

# The Newton step for φ(x) = cᵀx/(θμ₀) + Σ_k F_k((Gx + a)_k), n times the averaged barrier
# function, restricted to range T: Δx = T Δy with
# Tᵀ M T Δy = −Tᵀ ∇φ(x), M the fine Newton matrix. The level matrices are small except near the
# top of the hierarchy, and are factored afresh at every step (they are not reused).
function _pd_level_step(::CPUDevice, P, H, level, grad)
    Tl = level.T
    M = _pd_assemble(P, H)
    Ml = Tl' * M * Tl
    Ml = (Ml + Ml') / 2
    dg = Vector(diag(Ml))
    all(>(0), dg) || throw(MGBConvergenceFailure(_pd_zero_diagonal(true), :singular))
    s = 1 ./ sqrt.(dg)
    S = Diagonal(s) * Ml * Diagonal(s)
    dense = size(S, 1) <= 1000
    F = dense ? cholesky(Symmetric(Matrix(S)); check = false) : cholesky(Symmetric(S); check = false)
    shift = 1e-14
    while !issuccess(F) && shift <= 1e-8
        F = dense ? cholesky(Symmetric(Matrix(S) + shift * I); check = false) :
                    cholesky(Symmetric(S); shift, check = false)
        shift *= 10
    end
    issuccess(F) || throw(MGBConvergenceFailure(_pd_not_posdef(true), :singular))
    Tl * (-(s .* (F \ (s .* (Tl' * grad)))))
end
# Off the CPU the level matrix Tᵀ M T = R_iᵀ (Σ D_jᵀ diag(h_jk) D_k) R_i is assembled from the
# level basis, like the fine matrix (no sparse matrix products on the device).
function _pd_level_step(::Device, P, H, level, grad)
    K = _pd_factorize(_pd_newton_matrix(level.R' * _pd_hessian(P, H) * level.R); level = true)
    level.T * (-_pd_solve(K, level.T' * grad))
end

# Solves with the factored Newton matrix. Like mgb_solve, the Newton directions use the
# factorization as it is: small solve errors only perturb the step, and the step search
# checks every trial point. Iterative refinement (`refine = true`, up to two steps, kept
# only while they reduce the residual) is used where the solve itself must be accurate:
# the dual restoration GᵀΔλ = r_d behind the certificate.
function _pd_solve(K::_PDFactor, b::AbstractVecOrMat; refine::Bool = false)
    sol(c) = K.s .* (K.F \ (K.s .* c))
    y = sol(b)
    refine || return y
    res = b - K.M * y
    for _ in 1:2
        ynew = y + sol(res)
        resnew = b - K.M * ynew
        norm(resnew) < norm(res) || break
        y, res = ynew, resnew
    end
    y
end

# Solve  Δλ̃ + θμ H̃ (Δy, 0) = ρ̃,  GᵀΔλ = r̂_d,  Δy − GΔx = r̂_p  (r̂ = nothing means 0):
#     θμ M Δx = Gᵀρ − θμ GᵀH r̂_p − r̂_d,  with θμ = S.μθ.
function _pd_direction(P, S, ρ, r̂d = nothing, r̂p = nothing; refine::Bool = false)
    ρy = map(pop, ρ)
    rhs = _pd_Gt(P, ρy)
    r̂p === nothing || (rhs .-= S.μθ .* _pd_Gt(P, S.H .* r̂p))
    r̂d === nothing || (rhs .-= r̂d)
    Δx = _pd_solve(S.K, rhs; refine) ./ S.μθ
    Δy = _pd_G(P, Δx)
    r̂p === nothing || (Δy = Δy .+ r̂p)
    Δλ = ρ .- S.μθ .* map((H̃, d) -> H̃ * vcat(d, SVector(zero(eltype(d)))), S.H̃, Δy)
    (; Δx, Δy, Δλ)
end

# The columns v_1, v_2, ... as one matrix of the same array type.
function _pd_hcat(vs)
    X = similar(first(vs), length(first(vs)), length(vs))
    for (j, v) in enumerate(vs)
        copyto!(view(X, :, j), v)
    end
    X
end

# The same for several systems (ρ̃, r̂_d, r̂_p) with one batched solve.
function _pd_directions(P, S, specs...)
    rhs = map(specs) do (ρ, r̂d, r̂p)
        r = _pd_Gt(P, map(pop, ρ))
        r̂p === nothing || (r .-= S.μθ .* _pd_Gt(P, S.H .* r̂p))
        r̂d === nothing || (r .-= r̂d)
        r
    end
    X = _pd_solve(S.K, _pd_hcat(rhs)) ./ S.μθ
    map(enumerate(specs)) do (j, (ρ, r̂d, r̂p))
        Δx = X[:, j]
        Δy = _pd_G(P, Δx)
        r̂p === nothing || (Δy = Δy .+ r̂p)
        Δλ = ρ .- S.μθ .* map((H̃, d) -> H̃ * vcat(d, SVector(zero(eltype(d)))), S.H̃, Δy)
        (; Δx, Δy, Δλ)
    end
end

_pd_zero_direction(d) = (; Δx = zero(d.Δx), Δy = zero.(d.Δy), Δλ = zero.(d.Δλ))

# Right-hand sides of Hypatia's second-order adjustments (prediction: μ shrinks with α;
# centering: μ fixed). Along point + α d + α² d₂ the centrality condition then holds to O(α³).
function _pd_adjustment(P, S, y, Δy; prediction::Bool)
    D3 = _pd_dder3(P, y, Δy, S.H)
    μθ = S.μθ
    if prediction
        _pd_map((H̃k, Δyk, D3k) -> μθ * (H̃k * vcat(Δyk, SVector(zero(eltype(Δyk))))) - (μθ / 2) * D3k,
                S.H̃, Δy, D3)
    else
        _pd_map(D3k -> -(μθ / 2) * D3k, D3)
    end
end

# ---------------------------------------------------------------------------------------
# Neighbourhood of the central path and the curve search

# Per-node proximity max_k ‖λ̃_k/(θμ) + ∇F̃_k(ũ_k)‖ in the norm of ∇²F̃_k(ũ_k)^+ (Hypatia's
# neighbourhood), with μ = ⟨λ̃, ũ⟩/ϑ̄, after Hypatia's cheap tests; `nothing` if (y, λ̃) is outside.
function _pd_proximity(P, y, λ, prox_bound::T) where {T}
    F0, F1, F2 = P.F[1], P.F[2], P.F[3]
    _pd_all(P.dev, (yk, ak) -> isfinite(F0(ak..., yk)), y, P.argp) || return nothing
    share = map((yk, lk) -> dot(yk, pop(lk)) + lk[end], y, λ)
    μθ = sum(share) / P.νsum                      # θμ = θ⟨λ̃, ũ⟩/ϑ̄
    μθ > eps(T) || return nothing
    central = function (sk, νk)
        ρk = sk / (νk * μθ)
        ρk >= 0.01 && νk * (ρk - 1)^2 <= prox_bound^2
    end
    _pd_all(P.dev, central, share, P.ν) || return nothing
    prox2 = function (yk, lk, Qk, νk, ak)
        gk = SVector(F1(ak..., yk))
        Hk = _pd_sq(SVector(F2(ak..., yk)))
        (all(isfinite, gk) && all(isfinite, Hk)) || return T(Inf)
        g̃, H̃, tdeg = _pd_homog(yk, gk, Hk, νk)
        ψ = lk / μθ + g̃
        dot(ψ, _pd_pinv_mul(H̃, Qk, tdeg, ψ))
    end
    worst = _pd_maxle(P.dev, prox2, prox_bound^2, y, λ, P.Qn, P.ν, P.argp)
    worst === nothing ? nothing : sqrt(worst)
end

function _pd_curve_search(P, y, λ, dirs, prox_bound, order, i0 = 1)
    # Largest α on one curve (combined or centering, with or without the second-order terms)
    # for which the point stays in the neighbourhood.
    function along(kind, adj, ifirst, ilast = length(_PD_ALPHAS))
        for i in ifirst:ilast
            α = _PD_ALPHAS[i]
            wts = kind === :combined ? (α, adj ? α^2 : 0.0, 1 - α, adj ? (1 - α)^2 : 0.0) :
                                       (0.0, 0.0, α, adj ? α^2 : 0.0)
            yt = y .+ wts[1] .* dirs.pred.Δy .+ wts[2] .* dirs.predadj.Δy .+
                      wts[3] .* dirs.cent.Δy .+ wts[4] .* dirs.centadj.Δy
            λt = λ .+ wts[1] .* dirs.pred.Δλ .+ wts[2] .* dirs.predadj.Δλ .+
                      wts[3] .* dirs.cent.Δλ .+ wts[4] .* dirs.centadj.Δλ
            prox = _pd_proximity(P, yt, λt, prox_bound)
            prox === nothing && continue
            return (; α, index = i, kind = adj ? kind : Symbol(kind, "_noadj"), weights = wts, λ = λt, prox)
        end
        nothing
    end
    # Hypatia tries the curve with the second-order terms first and the plain curve only if
    # the first fails entirely. Near the end of hard problems the corrected curve can accept
    # a much shorter step than the plain one, and keep doing so; so whenever it accepts less
    # than α = 1/2, the plain curve is tried too and the longer step is taken.
    # The combined curve starts at `i0`, two entries above the step accepted at the previous
    # iteration (accepted steps change slowly), instead of at α = 0.9999.
    for kind in (:combined, :centering)
        ifirst = kind === :combined ? i0 : 1
        best = order >= 2 ? along(kind, true, ifirst) : nothing
        if best === nothing || best.α < 0.5
            # only steps longer than the one already found are of interest
            plain = along(kind, false, ifirst, best === nothing ? length(_PD_ALPHAS) : best.index - 1)
            plain !== nothing && (best === nothing || plain.α > best.α) && (best = plain)
        end
        best === nothing || return best
    end
    nothing
end

# ---------------------------------------------------------------------------------------
# Dual certificate

# The homogenizing component of a dual vector is free: (λ, λ_t) ∈ K_k* exactly when
# λ_t ≥ sup_{y ∈ C_k} −⟨λ, y⟩, the support function of the node set C_k at −λ, and the best
# lower bound uses that value. It is bounded by the barrier method on the slice barrier F
# alone (no t-direction, so no cancellation near the cone boundary): if y minimizes
# τ⟨λ, y⟩ + F(y) up to a Newton decrement δ < 1, then
#     sup_{C_k} −⟨λ, ·⟩ ≤ −⟨λ, y⟩ + (ν + (δ + √ν) δ/(1 − δ))/τ ,
# because ⟨∇F(y), z − y⟩ ≤ ν on C_k for the slice of a ν-logarithmically homogeneous barrier.
# Returns (true, bound, projected λ) at a node, or (false, ...) if the sup is +∞ (λ has a
# component along a direction of C_k that no barrier term sees, or the minimization runs
# away) or Newton fails. `a` are the argument rows of the node barrier F = (F0, F1, F2).
@inline function _pd_support_node(F0::F0T, F1::F1T, F2::F2T, y0::SVector{N,T}, λ::SVector{N,T},
                                  Q::_PDNull, ν::T, τ::T, a::Tuple) where {F0T,F1T,F2T,N,T}
    fail = (false, zero(T), λ)
    y = y0
    isfinite(F0(a..., y)) || return fail
    # C_k contains every line along a null direction of the Hessian (a direction the barrier
    # does not see), so −⟨λ, ·⟩ is bounded on C_k only if λ is in the range of the Hessian.
    # The iterates keep λ there up to roundoff; project it, and refuse if it is really off.
    λp = λ
    for i in 1:Q.r
        q = Q.Q[:, i]
        λp = λp - q * dot(q, λ)
    end
    norm(λ - λp) <= 1e-8 * norm(λ) || return fail
    λ = λp
    for _ in 1:100
        g = SVector(F1(a..., y)); H = _pd_mat(Val(N), SVector(F2(a..., y)))
        (all(isfinite, g) && all(isfinite, H)) || return fail
        gr = τ * λ + g
        dy = -_pd_pinv_mul(H, Q, gr)
        dec2 = -dot(gr, dy)
        (isfinite(dec2) && dec2 >= 0) || return fail
        δ = sqrt(dec2)
        # any δ < 1 gives a valid bound; 10⁻³ costs 0.2% of ν/τ and stays above the
        # roundoff floor of the decrement near the cone boundary (about 10⁻⁶)
        δ < 1e-3 && return (true, -dot(λ, y) + (ν + (δ + sqrt(ν)) * δ / (1 - δ)) / τ, λ)
        step = dec2 > 1/16 ? 1 / (1 + δ) : one(T)
        ynew = y + step * dy
        for _ in 1:30
            isfinite(F0(a..., ynew)) && break
            step /= 2
            ynew = y + step * dy
        end
        isfinite(F0(a..., ynew)) || return fail
        y = ynew
    end
    fail
end

# The support bounds at all barrier nodes, from the points y and the duals λ (the λ-part of λ̃).
function _pd_support_bounds(P, y, λ, τ)
    F0, F1, F2 = P.F[1], P.F[2], P.F[3]
    k = (yk, lk, Qk, νk, ak) -> _pd_support_node(F0, F1, F2, yk, lk, Qk, νk, τ, ak)
    _pd_map(k, y, λ, P.Qn, P.ν, P.argp)
end

# λ̂ = λ̃ + Δλ̃ with GᵀΔλ = r_d makes the equilibrium equation exact (one more solve).
_pd_restore_dual(P, S, λ, rd) = λ .+ _pd_direction(P, S, zero.(λ), rd; refine = true).Δλ

# The dual certificate at (y, λ): exact equilibrium, then the smallest valid homogenizing
# component per node, and the dual objective and primal feasibility it gives.
function _pd_certify(P, S, y, x, λ, rd, μθ)
    λr = _pd_restore_dual(P, S, λ, rd)
    λry = map(lk -> pop(lk), λr)
    bounds = _pd_support_bounds(P, y, λry, inv(μθ))       # with the node parameter θμ
    nfail = count(bk -> !bk[1], bounds)
    dual_ok = nfail == 0
    λ̂ = dual_ok ? map(bk -> vcat(bk[3], SVector(bk[2])), bounds) : λr
    dual_objective = P.c0 - sum(map((ak, lk) -> dot(ak, pop(lk)) + lk[end], P.a, λ̂))
    yfeas = P.a .+ _pd_G(P, x)
    primal_ok = all(isfinite, _pd_F0(P, yfeas))
    (; λ̂, dual_objective, dual_ok, primal_ok, nfail)
end

# ---------------------------------------------------------------------------------------
# Infeasible start: an interior point of each node constraint, node by node

# Per-node phase I with MGB's cobarrier: minimize t·σ + F_co(y, σ) + (γ/2)‖y − y₀‖² over
# (y, σ) for increasing t, from σ = 2 max(slack, 1); stop once σ < 0 at t ≥ 2 t_first. The
# constraint is local, so this is a small dense problem per node; the coupling y = Gx + a is
# left to the main iteration (as a residual that shrinks with μ). It runs on the host, for the
# few infeasible nodes, with the argument rows `P.host_argp`.
function _pd_interior_node(P, k, y0::SVector{N,T}) where {N,T}
    argk = P.host_argp[k]
    σ0 = 2 * max(T(P.slack(argk..., y0)), one(T))
    z = vcat(y0, SVector(σ0))
    Fco(z) = P.Fco[1](argk..., z)
    for _ in 1:60
        isfinite(Fco(z)) && break
        z = vcat(y0, SVector(2 * z[end]))
    end
    isfinite(Fco(z)) || return nothing
    γ = one(T) / max(one(T), maximum(abs, y0))^2
    reg = vcat(SVector(ntuple(_ -> γ, N)), SVector(zero(T)))
    eσ = vcat(zero(SVector{N,T}), SVector(one(T)))
    tfirst = T(Inf)
    t = γ
    for _ in 1:200
        for _ in 1:100
            gco = SVector(P.Fco[2](argk..., z)); Hco = _pd_mat(Val(N + 1), SVector(P.Fco[3](argk..., z)))
            gr = t * eσ + gco + reg .* (z - vcat(y0, SVector(zero(T))))
            Hm = Hco + Diagonal(reg)
            dz = -(Symmetric(Matrix(Hm)) \ Vector(gr))
            dz = SVector{N + 1,T}(dz)
            dec2 = -dot(gr, dz)
            (isfinite(dec2) && dec2 >= 0) || break
            dec2 < 1e-12 && break
            step = dec2 > 1/16 ? 1 / (1 + sqrt(dec2)) : one(T)
            for _ in 1:40
                isfinite(Fco(z + step * dz)) && break
                step /= 2
            end
            z = z + step * dz
        end
        if z[end] < 0
            tfirst = min(tfirst, t)
            if t >= 2tfirst
                y = SVector{N,T}(ntuple(i -> z[i], N))
                isfinite(P.F[1](argk..., y)) && return y
            end
        end
        t *= 2
        t > γ * 1e30 && break
    end
    nothing
end

# ---------------------------------------------------------------------------------------
# The solver

@doc raw"""
    pd_solve(prob::MGBProblem; tol = 1e-8, maxit = 200, order = 2, prox = 0.99,
             start = :auto, barrier_nodes = .!iszero.(prob.M[1].w), finalize = true,
             device = ..., verbose = true, logfile = devnull) -> MGBSOL

Solve an assembled problem by predictor-corrector path following on the finest grid, an
alternative to [`mgb_solve`](@ref) for problems whose constraints are conic.

Each iteration factors MGB's Newton matrix ``M = G^T \nabla^2 F(y) G`` once and solves for
four directions: a centering step, the tangent of the central path (the predictor), and a
second-order correction of each built from the third derivative of the barrier. It then
searches along the curve
``\alpha \mapsto \text{point} + \alpha\,\text{pred} + \alpha^2\,\text{pred}_2 + (1-\alpha)\,\text{cent} + (1-\alpha)^2\,\text{cent}_2``
for the largest ``\alpha`` that stays in the per-node neighbourhood
``\max_k \|\lambda_k/(\theta\mu) + \nabla\tilde F_k(\tilde u_k)\| \le`` `prox` (the "combined"
stepper of Hypatia). As in `mgb_solve`, the barrier is the average of the node barriers over the
``n`` barrier nodes, with the weight ``\theta = 1/n``: the central point at ``\mu`` minimizes
``c^T x/\mu + \theta\sum_k F_k((Dz)_k)``, so that ``\mu = 1/t`` for the barrier parameter ``t``
of `mgb_solve`, and the duality gap on the central path is ``\bar\vartheta\mu``, where
``\bar\vartheta`` is the mean of the parameters ``\nu_k``. A dual vector ``\lambda`` is carried along; it costs nothing beyond one
product per node, and it gives the per-node neighbourhood and the certificate.

The initial centering at the first barrier parameter sweeps the multigrid hierarchy of the
problem from the coarsest level to the finest, as the initial step of `mgb_solve` does: each
level minimizes the same fine-grid barrier function over the subspace of that level, started
from the output of the previous level, so that every iterate is a point of the fine space.
Everything else is done on the finest grid. On a problem assembled on
[`single_grid`](@ref)`(geom)` instead of [`amg`](@ref)`(geom)`, the centering uses the finest
grid alone, which is usually faster.

The constraint `prob.Q` must be conic: its barrier ``F`` at each node must be the slice
``t = 1`` of the logarithmically homogeneous cone barrier ``F(y/t) - \nu\log t``, with ``\nu``
given by the `nu` of the `Convex`. The built-in constraints (`convex_linear`,
`convex_Euclidian_power`, `convex_piecewise`, `intersect`) provide it.

# Keyword arguments
- `tol`: relative accuracy: stop once the duality gap is below
  `tol * max(1, |objective|)` and the dual has been made exactly feasible. If the certificate
  cannot be established at that accuracy (a roundoff floor of the equilibrium residual on
  strongly graded meshes), the point is accepted after a few more iterations provided the
  equilibrium `Gᵀλ = c` holds to `√tol`; `certified` in the result records which.
- `maxit`: maximum number of iterations (one factorization each).
- `order`: `2` uses the second-order corrections, which need the third derivative of the
  barrier along each step: the barrier's own `F3` when it has one (the built-in constraints
  do), otherwise a central difference of its Hessian; `1` uses the predictor and the
  centering step only.
- `prox`: radius of the per-node neighbourhood, below `1`.
- `start`: `:feasible` requires the initial data `g` to be strictly feasible at every
  barrier node; `:interior` replaces the nodal values at infeasible nodes by interior points
  of the node constraints (a small phase I per node, with the `cobarrier` and `slack` of the
  `Convex`), and the first accepted step removes the residual ``y - (Dz)``; `:auto` uses
  `:feasible` when it applies and `:interior` otherwise.
- `barrier_nodes`: the nodes where the constraint is imposed (a `Bool` mask, indices, or
  `Colon()`), as in `mgb_solve`.
- `finalize`: once the path following has converged, take centering steps at the final barrier
  parameter until the per-node proximity to the central path is below `1e-8` (at most `20`
  steps, one factorization each; it stops earlier when a step no longer lowers the proximity),
  and recompute the certificate there. The returned point then lies on the central path at
  `sol.SOL_main.μ` to that accuracy, so that the gradient of the barrier at `sol.z` gives the
  dual variables node by node, as it does for `mgb_solve`; with `finalize = false` the returned
  point is the last iterate, which lies only in the neighbourhood of radius `prox`.
- `device::Type{<:Device}`: compute backend, `CPUDevice` or `CUDADevice`, with the same
  default as `mgb_solve`: `CPUDevice`, unless the CUDA extension is loaded
  (`using CUDA, CUDSS_jll`) and a functional GPU is present. The problem is moved to the
  device, solved there (the Newton matrix is factored with cuDSS on `CUDADevice`), and the
  solution moved back, so the returned `MGBSOL` is always in native CPU types.
- `verbose`: show a progress bar. Nothing else is printed; the iteration log is in `sol.log`.
- `logfile`: an `IO` that receives a copy of the log.

# Result
An [`MGBSOL`](@ref) like the one of `mgb_solve`; as there, a solve that does not converge
throws an `MGBConvergenceFailure` (code `:infeasible` when the primal residual does not
vanish, `:stall`, `:iteration_limit` or `:numerical` otherwise), whose message includes
the iteration log. `sol.z` is the solution, `sol.log` the
log, and `sol.SOL_main` holds the diagnostics: `objective`, `dual_objective`, `gap`,
`certified` (whether `dual_objective` is a proven lower bound and the primal point is
strictly feasible, so that `gap` bounds the error in the objective), `λ` (one vector per
barrier node: the dual of ``(Dz)_k`` and of the homogenizing coordinate), `primal_residual`,
`dual_residual`, `μ` (the final barrier parameter, in the scale of the averaged barrier above),
`iterations`, `factorizations`,
`centering_steps` and `centering_levels` (the Newton steps of the initial centering, in all and
per level from the coarsest), `finalize_steps`, `status` (`:converged`), `start` and `history`.
`sol.SOL_feasibility` is `nothing`.

# Example
```julia
using MultiGridBarrier
prob = assemble(amg(fem1d(; nodes = collect(range(-1.0, 1.0, length = 65)))); p = 1.5)
sol = pd_solve(prob; verbose = false)
sol.SOL_main.certified, sol.SOL_main.gap
```
"""
function pd_solve(prob::MGBProblem{T};
                  tol = 1e-8, maxit::Integer = 200, order::Integer = 2, prox = 0.99,
                  start::Symbol = :auto, barrier_nodes = .!iszero.(prob.M[1].w),
                  finalize::Bool = true, device::Type{<:Device} = default_device(),
                  verbose::Bool = true, logfile = devnull) where {T}
    order in (1, 2) || throw(ArgumentError("order must be 1 or 2"))
    0 < prox < 1 || throw(ArgumentError("prox must lie in (0, 1)"))
    start in (:auto, :feasible, :interior) || throw(ArgumentError("start must be :auto, :feasible or :interior"))
    log_buffer = IOBuffer()
    printlog(args...) = (println(log_buffer, args...); println(logfile, args...))
    pbar = verbose ? Progress(1000000; dt = 1.0) : nothing
    # the backend goes into the solve's own log, as for mgb_solve
    printlog("pd_solve: device = ", device)
    dev = device()
    sol = try
        probd = native_to_device(device, prob)
        P = _pd_data(prob, probd, dev, barrier_nodes)
        # function barrier: the node dimension is known to the compiler from here on
        _pd_main(probd, P, T(tol), Int(maxit), Int(order), T(prox), start, finalize, printlog, log_buffer, pbar)
    finally
        # device caches (assembly plans, factorizations), as mgb_solve flushes them
        dev isa CPUDevice || mgb_cleanup(device)
    end
    device_to_native(device, sol)
end

# The starting point (with the per-node phase I where it is infeasible) and the null bases of
# the node Hessians; the iteration itself is `_pd_iterate`.
function _pd_main(prob, P, tol::T, maxit, order, prox::T, start, finalize, printlog, log_buffer, pbar) where {T}
    N = _pdN(P)
    x = fill!(similar(P.c), zero(T))
    y = copy(P.a)

    # Starting point. A node is infeasible when its barrier is infinite, or when its slack is
    # zero to within √eps relative to the node data: the barrier is then numerically singular
    # (its gradient is of the order of 1/slack), and the point is as good as on the boundary.
    F0y = _pd_F0(P, y)
    slack = P.slack
    isbad = (f0k, yk, ak) -> !isfinite(f0k) || slack(ak..., yk) > -sqrt(eps(T)) * (1 + maximum(abs, yk))
    bad = findall(_pd_map(isbad, F0y, y, P.argp))
    if !isempty(bad)
        start === :feasible && throw(ArgumentError(
            "pd_solve: the initial data g is not strictly feasible at $(length(bad)) barrier " *
            "node(s); use start = :interior (or :auto)"))
        yh = Array(y)
        for k in Array(bad)
            yk = _pd_interior_node(P, k, yh[k])
            yk === nothing && throw(MGBConvergenceFailure(
                "pd_solve: the problem is infeasible at barrier node $(P.nodes[k]): its " *
                "constraint has no interior point (the per-node phase I did not reach a " *
                "negative slack)", :infeasible))
            yh[k] = yk
        end
        y = _pd_to_device(P.dev, yh)
        g_bad = _pd_F1(P, y)[bad]
        printlog("pd_solve: infeasible start at ", length(bad), " of ", P.n,
                 " barrier nodes; interior points from the per-node phase I (largest barrier ",
                 "gradient there ", _pd_r(maximum(norm, g_bad)), ", largest slack ",
                 _pd_r(maximum(_pd_map((ak, yk) -> slack(ak..., yk), P.argp[bad], y[bad]))), ")")
    end
    used_start = isempty(bad) ? :feasible : :interior
    rp = y .- P.a                                    # y − Gx − a at x = 0
    g = _pd_F1(P, y); H = _pd_F2(P, y)
    Qn = _pd_to_device(P.dev, map(Hk -> _PDNull(_pd_nullbasis(Hk)), Array(H)))
    # coordinates of Dz seen by the barrier at some node (a seen coordinate has a positive
    # diagonal Hessian entry; an unseen one is structurally zero)
    seen = [any(Hk -> Hk[j, j] != 0, H) for j in 1:N]
    _pd_iterate(prob, merge(P, (; Qn, seen)), x, y, rp, g, H, used_start, tol, maxit, order, prox,
                finalize, printlog, log_buffer, pbar)
end

function _pd_iterate(prob, P, x, y, rp, g, H, used_start, tol::T, maxit, order, prox::T,
                     finalize, printlog, log_buffer, pbar) where {T}
    K = _pd_factor(P, H)
    b = _pd_Gt(P, g)
    Mb = _pd_solve(K, b)
    # the node coefficient θμ₀ minimizing the decrement at the start, or μ₀ = 1 if it is not positive
    μθ0 = -dot(P.c, Mb) / dot(b, Mb)
    (isfinite(μθ0) && μθ0 > 0) || (μθ0 = P.θ)
    # Initial centering: damped Newton steps on φ(x) = cᵀx/(θμ₀) + Σ_k F_k(G x + a + r_p), n times
    # the averaged barrier function, until
    # the Newton decrement is below 1/4. For an infeasible start the residual r_p = y − Gx − a
    # of the per-node phase I is held in the shift a + r_p, which is strictly feasible at x = 0,
    # and the first predictor step removes it afterwards; without the centering, the dual
    # λ = −μ₀∇F̃ read off an uncentered point can leave the equilibrium Gᵀλ = c with an enormous
    # residual (a node with a tiny slack has a gradient of the order of 1/slack). Without it, λ = −μ₀∇F leaves the dual residual
    # c − Gᵀλ at its initial size relative to μ, which on strongly graded meshes is enormous
    # (the smallest elements dominate it), and the iteration then follows the central path of
    # a badly perturbed cost. With it, the residual starts at the level of the decrement.
    # The centering sweeps the hierarchy of the problem from the coarsest level to the finest,
    # as the initial step of mgb_solve does: level i minimizes the same fine-grid function φ over
    # x₀ + range R_i, started from the output of level i − 1, so every iterate is a point of the
    # fine space and strict feasibility is checked on the fine grid by the line search. With a
    # one-level hierarchy (`single_grid`) this is damped Newton on the finest grid alone.
    ncenter, nfine = 0, 0
    levels = Int[]
    a_eff = P.a .+ rp
    tcenter = @elapsed begin
        maps = _pd_levels(P)
        if maps === nothing
            printlog("pd_solve: the levels of the hierarchy are not nested in the finest level; ",
                     "the initial centering uses the finest grid only")
            maps = ()
        end
        nlev = length(maps) + 1
        levels = zeros(Int, nlev)
        Kcurrent = true                      # K is the factorization at the current x
        for lev in 1:nlev
            level = lev < nlev ? maps[lev] : nothing
            for _ in 1:500
                grad = P.c ./ μθ0 .+ _pd_Gt(P, g)
                if level === nothing
                    Kcurrent || (K = _pd_factor(P, H, K); nfine += 1; Kcurrent = true)
                    Δx = -_pd_solve(K, grad)
                else
                    Δx = _pd_level_step(P.dev, P, H, level, grad)
                end
                δ = sqrt(max(-dot(grad, Δx), zero(T)))
                δ <= T(0.25) && break
                # backtracking (Armijo) line search on φ, as mgb_solve does: far from the
                # centre it takes much longer steps than the damping 1/(1 + δ)
                φ0 = dot(P.c, x) / μθ0 + sum(_pd_F0(P, y))
                slope = dot(grad, Δx)
                step = one(T)
                local ynew
                for _ in 1:60
                    ynew = a_eff .+ _pd_G(P, x .+ step .* Δx)
                    F0new = _pd_F0(P, ynew)
                    if all(isfinite, F0new) &&
                       dot(P.c, x .+ step .* Δx) / μθ0 + sum(F0new) <= φ0 + step * slope / 4
                        break
                    end
                    step /= 2
                end
                x = x .+ step .* Δx
                y = ynew
                g = _pd_F1(P, y); H = _pd_F2(P, y)
                if level === nothing
                    K = _pd_factor(P, H, K); nfine += 1
                else
                    Kcurrent = false
                end
                levels[lev] += 1
                ncenter += 1
            end
        end
    end
    λ = _pd_map((yk, gk, Hk, νk, m0) -> -m0 * _pd_homog(yk, gk, Hk, νk)[1], y, g, H, P.ν, μθ0)
    printlog("pd_solve: ", P.n, " barrier nodes, ", length(x), " unknowns, ϑ̄ = ", P.θ * P.νsum,
             ", μ₀ = ", μθ0 / P.θ, ", start = ", used_start, ", initial centering: ", ncenter, " damped Newton steps",
             length(levels) > 1 ? string(" on ", length(levels), " levels (", join(levels, ", "), ")") : "")

    history = NamedTuple[]
    # wall-clock time per phase, in seconds (reported in SOL_main.timings)
    tm = Dict(:centering => tcenter, :barrier => 0.0, :factor => 0.0, :directions => 0.0, :third_derivative => 0.0,
              :step_search => 0.0, :certificate => 0.0, :finalize => 0.0)
    tic() = time_ns()
    toc!(key, t0) = (tm[key] += (time_ns() - t0) / 1e9)
    istart = 1
    uncertified_tries = 0
    status, certified, iterations, nfact = :iteration_limit, false, 0, 1
    gap0 = P.νsum * μθ0
    objective = dual_objective = T(NaN)
    λ̂ = λ
    rnorm(v) = isempty(v) ? zero(T) : maximum(vk -> maximum(abs, vk), v)
    # μθ, hom and S are those of the last iteration once the loop has ended
    μθ = μθ0
    hom = _pd_map(_pd_homog, y, g, H, P.ν)
    S = (; μθ, K, H, H̃ = map(h -> h[2], hom))
    for it in 0:maxit
        yλ = map((yk, lk) -> dot(yk, pop(lk)) + lk[end], y, λ)
        μθ = sum(yλ) / P.νsum                    # θμ, with μ = ⟨λ̃, ũ⟩/ϑ̄
        λy = map(lk -> pop(lk), λ)
        rd = P.c - _pd_Gt(P, λy)
        objective = dot(P.c, x) + P.c0
        gap = P.νsum * μθ
        pres = rnorm(rp) / (1 + rnorm(P.a))
        dres = norm(rd, Inf) / (1 + norm(P.c, Inf))
        if it > 0
            t0 = tic()
            g = _pd_F1(P, y); H = _pd_F2(P, y)
            toc!(:barrier, t0)
            t0 = tic()
            K = try
                _pd_factor(P, H, K)
            catch e
                e isa MGBConvergenceFailure || rethrow()
                status = :numerical
                printlog("pd_solve: ", e.message, "; stopping")
                break
            end
            toc!(:factor, t0)
            nfact += 1
        end
        t0 = tic()
        hom = _pd_map(_pd_homog, y, g, H, P.ν)
        toc!(:barrier, t0)
        S = (; μθ, K, H, H̃ = map(h -> h[2], hom))
        pbar === nothing || update!(pbar, Int(floor(1000000 * clamp(log(gap0 / max(gap, eps(T))) /
                                                   log(gap0 / (tol * max(1, abs(objective)))), 0, 1))))

        # Stop with a certificate
        if gap <= tol * max(1, abs(objective)) && pres <= tol
            # exact equilibrium, then the smallest valid homogenizing component per node
            tc = tic()
            cert = _pd_certify(P, S, y, x, λ, rd, μθ)
            λ̂, dual_objective = cert.λ̂, cert.dual_objective
            dual_ok, primal_ok = cert.dual_ok, cert.primal_ok
            certified = primal_ok && dual_ok && objective - dual_objective <= tol * max(1, abs(objective))
            toc!(:certificate, tc)
            printlog(it, "  μ=", _pd_r(μθ / P.θ), "  gap=", _pd_r(gap), "  objective=", objective,
                     "  certified gap=", _pd_r(objective - dual_objective),
                     "  primal feasible=", primal_ok, "  dual in cone=", dual_ok)
            if certified
                status = :converged
                break
            end
            # The duality measure is below tolerance but the certificate fails: on strongly
            # graded meshes the dual residual c − Gᵀλ has a roundoff floor that the exact
            # restoration turns into a larger certified gap. Give it a few more iterations,
            # then accept the point without a certificate (the certified gap is reported).
            uncertified_tries += 1
            if uncertified_tries > 5 && dres <= sqrt(tol)
                status = :converged
                printlog("pd_solve: duality measure below tolerance but no certificate at this ",
                         "accuracy; stopping without a certificate")
                break
            end
        end
        it == maxit && break

        # Directions: one factorization, four solves
        # Both directions remove the primal residual, so that an accepted combined step
        # (weights α and 1 − α) lands on y = Gx + a and the iteration is feasible from then on.
        t0 = tic()
        cent, pred = _pd_directions(P, S, (-λ .- μθ .* map(h -> h[1], hom), nothing, -rp),
                                          (-λ, rd, -rp))
        toc!(:directions, t0)
        if order >= 2
            t0 = tic()
            ρc = _pd_adjustment(P, S, y, cent.Δy; prediction = false)
            ρp = _pd_adjustment(P, S, y, pred.Δy; prediction = true)
            toc!(:third_derivative, t0)
            t0 = tic()
            centadj, predadj = _pd_directions(P, S, (ρc, nothing, nothing), (ρp, nothing, nothing))
            toc!(:directions, t0)
        else
            centadj = predadj = _pd_zero_direction(cent)
        end
        t0 = tic()
        step = _pd_curve_search(P, y, λ, (; pred, predadj, cent, centadj), prox, order, istart)
        toc!(:step_search, t0)
        if step === nothing
            status = gap <= tol * max(1, abs(objective)) && pres <= tol && dres <= sqrt(tol) ?
                     :converged : :stall
            printlog("pd_solve: no step stays in the neighbourhood; stopping",
                     status === :converged ? " (duality measure below tolerance, no certificate)" : "")
            break
        end
        istart = step.kind in (:combined, :combined_noadj) ? max(1, step.index - 2) : 1
        wts = step.weights
        x = x + wts[1] * pred.Δx + wts[2] * predadj.Δx + wts[3] * cent.Δx + wts[4] * centadj.Δx
        rp = (1 - wts[1] - wts[3]) .* rp
        all(iszero, rp) || abs(1 - wts[1] - wts[3]) > 1e-12 || (rp = zero.(rp))
        y = P.a .+ _pd_G(P, x) .+ rp
        λ = step.λ
        iterations += 1
        push!(history, (; μ = μθ / P.θ, gap, objective, primal_residual = pres, dual_residual = dres,
                          α = step.α, kind = step.kind, prox = step.prox))
        printlog(it, "  μ=", _pd_r(μθ / P.θ), "  gap=", _pd_r(gap), "  objective=", objective,
                 "  primal res=", _pd_r(pres), "  dual res=", _pd_r(dres), "  α=", step.α,
                 "  ", step.kind, "  prox=", _pd_r(step.prox))
    end
    pbar === nothing || update!(pbar, 1000000)
    # Finalize: centering steps at the final μ, so that the returned point lies on the central
    # path and the gradient of the barrier at it is the dual, as for mgb_solve. Each step is the
    # Newton step for λ̃ + θμ∇F̃ = 0 at fixed μ, shortened to the largest of 1, 1/2, 1/4, ... that
    # lowers the per-node proximity; the loop stops at proximity 1e-8, or when no step lowers it
    # (the roundoff floor of the Newton system at the end of the path).
    nfinal = 0
    if finalize && status === :converged
        tf = tic()
        cur = _pd_proximity(P, y, λ, one(T))
        Kfresh = true                   # K is the factorization at the current point
        while cur !== nothing && cur > T(1e-8) && nfinal < 20
            # the step also restores the equilibrium Gᵀλ = c
            rdc = P.c - _pd_Gt(P, map(lk -> pop(lk), λ))
            d = _pd_direction(P, S, -λ .- μθ .* map(h -> h[1], hom), rdc,
                              all(iszero, rp) ? nothing : -rp; refine = true)
            α = one(T)
            found = false
            local yt, λt, pt
            for _ in 1:12
                yt = y .+ α .* d.Δy
                λt = λ .+ α .* d.Δλ
                pt = _pd_proximity(P, yt, λt, one(T))
                if pt !== nothing && pt <= cur / 2    # stop once a step no longer halves it
                    found = true
                    break
                end
                α /= 2
            end
            found || break
            x = x .+ α .* d.Δx
            rp = (1 - α) .* rp
            y, λ, cur = yt, λt, pt
            nfinal += 1
            g = _pd_F1(P, y); H = _pd_F2(P, y)
            # the point moves by a fraction `cur` of the local scale, so once it is close the
            # factorization is kept (a chord step), and refreshed only for the certificate
            if cur > T(1e-3)
                K = _pd_factor(P, H, K); nfact += 1
                Kfresh = true
            else
                Kfresh = false
            end
            hom = _pd_map(_pd_homog, y, g, H, P.ν)
            μθ = sum(map((yk, lk) -> dot(yk, pop(lk)) + lk[end], y, λ)) / P.νsum
            S = (; μθ, K, H, H̃ = map(h -> h[2], hom))
            printlog("pd_solve: finalize ", nfinal, "  α=", α, "  proximity=", _pd_r(cur),
                     "  dual res=", _pd_r(norm(rdc, Inf) / (1 + norm(P.c, Inf))))
        end
        if !Kfresh                      # the certificate needs the factorization at the point
            K = _pd_factor(P, H, K); nfact += 1
            S = (; μθ, K, H, H̃ = map(h -> h[2], hom))
        end
        toc!(:finalize, tf)
        # the certificate at the finalized point; the earlier one is kept if it was better
        objective = dot(P.c, x) + P.c0
        rdf = P.c - _pd_Gt(P, map(lk -> pop(lk), λ))
        tc = tic()
        cert = _pd_certify(P, S, y, x, λ, rdf, μθ)
        toc!(:certificate, tc)
        if cert.dual_ok && (cert.dual_objective >= dual_objective || !certified)
            λ̂, dual_objective = cert.λ̂, cert.dual_objective
        end
        certified = cert.primal_ok && (cert.dual_ok || certified) &&
                    objective - dual_objective <= tol * max(1, abs(objective))
        printlog("pd_solve: finalize: ", nfinal, " centering steps, proximity ",
                 cur === nothing ? "n/a" : _pd_r(cur), ", certified gap=",
                 _pd_r(objective - dual_objective), "  certified=", certified,
                 cert.dual_ok ? "" : " (support bound failed at $(cert.nfail) nodes; earlier certificate kept)")
    end
    if status !== :converged          # report the last iterate, without a certificate
        λ̂ = λ
        dual_objective = P.c0 - sum(map((ak, lk) -> dot(ak, pop(lk)) + lk[end], P.a, λ̂))
        certified = false
    end

    λy = map(lk -> pop(lk), λ̂)
    dual_residual = norm(P.c - _pd_Gt(P, λy), Inf) / (1 + norm(P.c, Inf))
    z = reshape(vec(P.g) .+ P.R * x, size(P.g))
    SOL_main = (; objective, dual_objective, gap = objective - dual_objective, certified, λ = λ̂, μ = μθ / P.θ,
                  primal_residual = rnorm(rp) / (1 + rnorm(P.a)), dual_residual, iterations,
                  factorizations = nfact + nfine, centering_steps = ncenter, centering_levels = levels,
                  finalize_steps = nfinal, status, start = used_start, history,
                  timings = (; tm...))
    printlog("pd_solve: ", status, " after ", iterations, " iterations; objective = ", objective,
             ", certified = ", certified)
    if status !== :converged
        pr = SOL_main.primal_residual
        infeasible = pr > sqrt(tol)
        msg = "Convergence failure in pd_solve (status $status after $iterations iterations; " *
              "duality measure $(_pd_r(isempty(history) ? gap0 : last(history).gap)), " *
              "relative primal residual $(_pd_r(pr)))" *
              (infeasible ? ". The primal residual did not vanish: the problem appears to be " *
                            "infeasible (pd_solve has no infeasibility certificate)" : "") *
              ". The iteration log follows.\n" * String(take!(log_buffer))
        throw(MGBConvergenceFailure(msg, infeasible ? :infeasible : status))
    end
    MGBSOL(z, nothing, SOL_main, String(take!(log_buffer)), prob.geometry)
end

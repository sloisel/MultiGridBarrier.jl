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
# Unknowns: x (MGB's fine-level coordinates), the cone variables y (one N-vector per node,
# N = number of rows of D) and the dual λ̃ = (λ, λ_t) (one (N+1)-vector per node). The
# iterates satisfy
#     y − G x − a = r_p,  Gᵀλ = c − r_d,  λ̃_k ≈ −μ ∇F̃_k(ũ_k),
# A strictly feasible start has r_p = 0 throughout. An infeasible start takes y from a
# per-node phase I; the predictor and the centering step both remove r_p, so the first
# accepted combined step lands on y = Gx + a. The dual residual r_d shrinks with μ.

_pd_r(x) = round(x; sigdigits = 4)

const _PD_ALPHAS = (0.9999, 0.999, 0.99, 0.97, 0.95, 0.9, 0.85, 0.8, 0.7, 0.6,
                    0.5, 0.3, 0.1, 0.05, 0.01, 0.005, 0.001, 0.0005)

# ---------------------------------------------------------------------------------------
# Problem data on the finest grid

_pd_sparse(D::BlockColumn) =
    hcat([j == D.active_col ? to_sparse(D.active_block) :
          spzeros(eltype(D), D.total_rows, D.col_sizes[j]) for j in 1:D.nu]...)
_pd_sparse(D) = sparse(D)

_pd_rows(a::AbstractVector, nodes) = a[nodes]
_pd_rows(a::AbstractMatrix, nodes) = _rows_to_svectors(a[nodes, :])

# The conic data of an assembled problem: G (node-major rows, N per node), a, c, c0, the
# node barrier callables with their per-node argument rows, and ν.
function _pd_data(prob::MGBProblem{T}, barrier_nodes) where {T}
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
    R = sparse(M.R_fine[end])
    D = [_pd_sparse(Dj) for Dj in M.D_fine]
    N = length(D)
    gvec = vec(prob.g)
    w, f = M.w, prob.f
    DR = [Dj * R for Dj in D]
    Dg = [Dj * gvec for Dj in D]
    c = sum(DR[j]' * (w .* f[:, j]) for j in 1:N)
    c0 = sum(dot(w .* f[:, j], Dg[j]) for j in 1:N)
    n = length(nodes)
    perm = vec([(j - 1) * n + k for j in 1:N, k in 1:n])     # component-major → node-major
    G = vcat([DRj[nodes, :] for DRj in DR]...)[perm, :]
    a = [SVector{N,T}(ntuple(j -> Dg[j][nodes[k]], N)) for k in 1:n]
    ν = Q.nu isa Number ? fill(T(Q.nu), n) : T.(collect(Q.nu)[nodes])
    all(>(0), ν) || throw(ArgumentError("the barrier parameter ν must be positive"))
    args = map(A -> _pd_rows(A, nodes), Q.args)
    (; G, Gt = sparse(G'), a, c, c0, R, g = prob.g, nodes, ν, args, m = size(M.x, 1),
       Dops = M.D_fine, Rop = M.R_fine[end],
       F = Q.barrier, Fco = Q.cobarrier, slack = Q.slack, N, n)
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

# Barrier value, gradient and Hessian of every node at the points y (broadcast over nodes).
# Per-node loops: maps over 1:n (the node vectors are static, so these do not allocate per node)
function _pd_tmap(f::F, n::Int) where {F}
    v1 = f(1)
    out = Vector{typeof(v1)}(undef, n)
    out[1] = v1
    @inbounds for k in 2:n
        out[k] = f(k)
    end
    out
end

function _pd_tall(pred::F, n::Int) where {F}
    for k in 1:n
        pred(k) || return false
    end
    true
end

@inline _pd_argk(P, k) = map(A -> @inbounds(A[k]), P.args)

_pd_F0(P, y) = _pd_tmap(k -> P.F[1](_pd_argk(P, k)..., y[k]), length(y))
_pd_F1(P, y) = _pd_tmap(k -> SVector(P.F[2](_pd_argk(P, k)..., y[k])), length(y))
_pd_F2(P, y) = _pd_tmap(k -> _pd_sq(SVector(P.F[3](_pd_argk(P, k)..., y[k]))), length(y))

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

# Solve A x = b for a small symmetric positive semidefinite A with unit-size diagonal, by
# LDLᵀ without pivoting in which pivots at roundoff level are dropped (the corresponding
# component of the solution is set to zero). For b in the range of A the result is a
# generalized inverse applied to b, so that bᵀx is the quadratic form of the pseudo-inverse.
# No exceptions and no allocation: this runs for every node at every trial step.
@inline function _pd_semichol_solve(A::SMatrix{L,L,T}, b::SVector{L,T}) where {L,T}
    Lm = MMatrix{L,L,T}(I)
    d = MVector{L,T}(ntuple(_ -> zero(T), Val(L)))
    @inbounds for j in 1:L
        dj = A[j, j]
        for k in 1:j-1
            dj -= Lm[j, k]^2 * d[k]
        end
        if dj > 1e-13 * max(A[j, j], eps(T)) && isfinite(dj)
            d[j] = dj
            for i in j+1:L
                v = A[i, j]
                for k in 1:j-1
                    v -= Lm[i, k] * Lm[j, k] * d[k]
                end
                Lm[i, j] = v / dj
            end
        else
            for i in j+1:L
                Lm[i, j] = zero(T)
            end
        end
    end
    z = MVector{L,T}(b)
    @inbounds for i in 1:L, k in 1:i-1
        z[i] -= Lm[i, k] * z[k]
    end
    @inbounds for i in 1:L
        z[i] = d[i] > 0 ? z[i] / d[i] : zero(T)
    end
    @inbounds for i in L:-1:1, k in i+1:L
        z[i] -= Lm[k, i] * z[k]
    end
    SVector(z)
end

# Pseudo-inverse of a node Hessian with known orthonormal null basis Q, applied to v: solve
# with H + c QQᵀ (positive definite, genuine eigenvalues of H untouched) after symmetric
# scaling to unit diagonal, then remove the part added along Q.
@inline function _pd_pinv_mul(H::SMatrix{L,L,T}, Q, v::SVector{L,T}) where {L,T}
    c = max(maximum(abs, diag(H)), one(T))
    Hr = H
    for q in Q
        Hr = Hr + c * (q * transpose(q))
    end
    s = map(x -> x > 0 && isfinite(x) ? inv(sqrt(x)) : zero(T), diag(Hr))
    x = s .* _pd_semichol_solve(Hr .* (s * transpose(s)), s .* v)
    for q in Q
        x = x - q * (dot(q, v) / c)
    end
    x
end

# Null basis of the extended Hessian H̃ in (y, t): that of H padded with t = 0, plus the
# t-direction when it is degenerate.
_pd_ext_null(Q::Vector{SVector{N,T}}, tdeg::Bool) where {N,T} =
    vcat([vcat(q, SVector(zero(T))) for q in Q],
         tdeg ? [vcat(zero(SVector{N,T}), SVector(one(T)))] : SVector{N + 1,T}[])

# Third derivative ∇³F[d, d] of the node barrier in y, extended to F̃ along (d, 0), whose
# t-component follows from homogeneity: −⟨∇³F[d,d], y⟩ − 2 dᵀ∇²F d. The barrier's own
# directional third derivative (the optional fourth callable) is used when it exists;
# otherwise a central difference of the Hessian along d at a step of 10⁻³ in the local
# norm (inside the Dikin ellipsoid).
function _pd_dder3(P, y, d, H)
    T = eltype(eltype(y))
    if length(P.F) >= 4
        return _pd_tmap(length(y)) do k
            D3k = SVector(P.F[4](_pd_argk(P, k)..., y[k], d[k]))
            v = vcat(D3k, SVector(-dot(D3k, y[k]) - 2dot(d[k], H[k] * d[k])))
            all(isfinite, v) ? v : zero(v)
        end
    end
    N = _pdN(P)
    out = similar(y, SVector{N + 1,T})
    for k in eachindex(y)
        dHd = dot(d[k], H[k] * d[k])
        if !(dHd > 0) || !isfinite(dHd)
            out[k] = zero(SVector{N + 1,T})
            continue
        end
        ε = T(1e-3) / sqrt(dHd)
        D3 = zero(SVector{N,T})
        ok = false
        for _ in 1:20
            Hp = P.F[3](map(A -> A[k], P.args)..., y[k] + ε * d[k])
            Hm = P.F[3](map(A -> A[k], P.args)..., y[k] - ε * d[k])
            if all(isfinite, Hp) && all(isfinite, Hm)
                D3 = (_pd_sq(SVector(Hp)) - _pd_sq(SVector(Hm))) * d[k] / (2ε)
                ok = true
                break
            end
            ε /= 4
        end
        out[k] = ok ? vcat(D3, SVector(-dot(D3, y[k]) - 2dHd)) : zero(SVector{N + 1,T})
    end
    out
end

# ---------------------------------------------------------------------------------------
# The Newton matrix M = Gᵀ blockdiag(H) G: scaled sparse Cholesky with iterative refinement

struct _PDFactor{T,F,MS}
    M::MS                      # Symmetric view of M, for the refinement residuals
    s::Vector{T}
    F::F
    colptr::Vector{Int}        # pattern of M, to check that the symbolic analysis applies
    rowval::Vector{Int}
end

function _pd_blockdiag(H::Vector{SMatrix{N,N,T,L}}) where {N,T,L}
    I = Vector{Int}(undef, L * length(H)); J = similar(I); V = Vector{T}(undef, L * length(H))
    t = 0
    for (k, Hk) in enumerate(H), j in 1:N, i in 1:N
        t += 1
        I[t], J[t], V[t] = (k - 1) * N + i, (k - 1) * N + j, Hk[i, j]
    end
    sparse(I, J, V, N * length(H), N * length(H))
end

# With `Kprev`, the previous factorization, CHOLMOD reuses its symbolic analysis (ordering and
# elimination tree) when the pattern of M is unchanged, which it is at every iteration.
# M = Gᵀ blockdiag(H_k) G = Rᵀ (Σ_{j,k} D_jᵀ diag(h_jk) D_k) R, where h_jk is the (j,k) entry of
# the node Hessians (zero at nodes without barrier). This is the matrix of an MGB Newton step,
# and it is assembled exactly as `barrier(Q).f2` does: with MGB's structured operators the
# products are batched per element (BlockHessian) and Rᵀ·R goes through the cached block
# assembly plan; for other operators the same expressions fall back to sparse products.
function _pd_assemble(P, H::Vector{SMatrix{N,N,T,L}}) where {N,T,L}
    D, R = P.Dops, P.Rop
    y = zeros(T, P.m, L)
    @inbounds for (k, node) in enumerate(P.nodes), l in 1:L
        y[node, l] = H[k][l]
    end
    # Component pairs involving a coordinate of Dz that the barrier does not see at any node
    # (e.g. u itself in the p-Laplacian; `P.seen`, fixed at the start) are skipped. The first
    # diagonal block is always formed, so that `ret` has the layout of the full Hessian.
    seen = P.seen
    ret = D[1]' * mgb_diag(D[1], y[:, 1]) * D[1]
    for j in 2:N
        seen[j] || continue
        l = (j - 1) * N + j
        ret = _hess_add!(ret, D[j]' * mgb_diag(D[1], y[:, l]) * D[j])
        for k in 1:j-1
            seen[k] || continue
            l = (j - 1) * N + k
            foo = mgb_diag(D[1], y[:, l])
            ret = _hess_add!(ret, _hess_add!(D[j]' * foo * D[k], D[k]' * foo * D[j]))
        end
    end
    sparse(R' * ret * R)
end

function _pd_factor(P, H, Kprev = nothing)
    # M is symmetric up to roundoff and is used through `Symmetric`. (Symmetrizing by
    # (M + M')/2 would drop stored zeros, which are numerous at points where gradients
    # vanish, and change the sparsity pattern from one iteration to the next.)
    M = _pd_assemble(P, H)
    dg = Vector(diag(M))
    all(>(0), dg) || throw(MGBConvergenceFailure(
        "pd_solve: the Newton matrix has a zero diagonal entry (a degree of freedom that no " *
        "barrier term sees)", :singular))
    s = 1 ./ sqrt.(dg)
    M̃ = Symmetric(Diagonal(s) * M * Diagonal(s))
    F = nothing
    if Kprev !== nothing && Kprev.colptr == M.colptr && Kprev.rowval == M.rowval
        F = cholesky!(Kprev.F, M̃; check = false)       # numeric refactorization only
    end
    F === nothing && (F = cholesky(M̃; check = false))
    shift = 1e-14
    while !issuccess(F) && shift <= 1e-8
        F = cholesky!(F, M̃; shift, check = false)
        shift *= 10
    end
    issuccess(F) || throw(MGBConvergenceFailure("pd_solve: the Newton matrix is not positive definite", :singular))
    _PDFactor(Symmetric(M), s, F, M.colptr, M.rowval)
end

# The levels of the hierarchy in the fine coordinates x: the matrices T_i with R_L T_i = R_i,
# i = 1, ..., L-1, where the columns of R_i = M.R_fine[i] are the level-i basis functions on the
# fine grid and R_L = M.R_fine[end] embeds x. They exist because the levels are nested in the
# finest one; `nothing` reports a hierarchy whose levels are not.
function _pd_level_maps(prob::MGBProblem{T}, R) where {T}
    Rs = prob.M[1].R_fine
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

# The Newton step for φ(x) = cᵀx/μ₀ + Σ_k F_k((Gx + a)_k) restricted to range T: Δx = T Δy with
# Tᵀ M T Δy = −Tᵀ ∇φ(x), M the fine Newton matrix. The level matrices are small except near the
# top of the hierarchy, and are factored afresh at every step (they are not reused).
function _pd_level_step(P, H, Tl::SparseMatrixCSC{T}, grad) where {T}
    M = _pd_assemble(P, H)
    Ml = Tl' * M * Tl
    Ml = (Ml + Ml') / 2
    dg = Vector(diag(Ml))
    all(>(0), dg) || throw(MGBConvergenceFailure(
        "pd_solve: a Newton matrix of the hierarchy has a zero diagonal entry", :singular))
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
    issuccess(F) || throw(MGBConvergenceFailure(
        "pd_solve: a Newton matrix of the hierarchy is not positive definite", :singular))
    Tl * (-(s .* (F \ (s .* (Tl' * grad)))))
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

# Solve  Δλ̃ + μ H̃ (Δy, 0) = ρ̃,  GᵀΔλ = r̂_d,  Δy − GΔx = r̂_p  (r̂ = nothing means 0):
#     μ M Δx = Gᵀρ − μ GᵀH r̂_p − r̂_d.
function _pd_direction(P, S, ρ, r̂d = nothing, r̂p = nothing; refine::Bool = false)
    ρy = map(pop, ρ)
    rhs = P.Gt * _pd_flat(ρy)
    r̂p === nothing || (rhs .-= S.μ .* (P.Gt * _pd_flat(S.H .* r̂p)))
    r̂d === nothing || (rhs .-= r̂d)
    Δx = _pd_solve(S.K, rhs; refine) ./ S.μ
    Δy = _pd_nodal(Val(_pdN(P)), P.G * Δx)
    r̂p === nothing || (Δy = Δy .+ r̂p)
    Δλ = ρ .- S.μ .* map((H̃, d) -> H̃ * vcat(d, SVector(zero(eltype(d)))), S.H̃, Δy)
    (; Δx, Δy, Δλ)
end

# The same for several systems (ρ̃, r̂_d, r̂_p) with one batched solve.
function _pd_directions(P, S, specs...)
    rhs = map(specs) do (ρ, r̂d, r̂p)
        r = P.Gt * _pd_flat(map(pop, ρ))
        r̂p === nothing || (r .-= S.μ .* (P.Gt * _pd_flat(S.H .* r̂p)))
        r̂d === nothing || (r .-= r̂d)
        r
    end
    X = _pd_solve(S.K, reduce(hcat, rhs)) ./ S.μ
    map(enumerate(specs)) do (j, (ρ, r̂d, r̂p))
        Δx = X[:, j]
        Δy = _pd_nodal(Val(_pdN(P)), P.G * Δx)
        r̂p === nothing || (Δy = Δy .+ r̂p)
        Δλ = ρ .- S.μ .* map((H̃, d) -> H̃ * vcat(d, SVector(zero(eltype(d)))), S.H̃, Δy)
        (; Δx, Δy, Δλ)
    end
end

_pd_zero_direction(d) = (; Δx = zero(d.Δx), Δy = zero.(d.Δy), Δλ = zero.(d.Δλ))

# Right-hand sides of Hypatia's second-order adjustments (prediction: μ shrinks with α;
# centering: μ fixed). Along point + α d + α² d₂ the centrality condition then holds to O(α³).
function _pd_adjustment(P, S, y, Δy; prediction::Bool)
    D3 = _pd_dder3(P, y, Δy, S.H)
    _pd_tmap(length(y)) do k
        if prediction
            S.μ * (S.H̃[k] * vcat(Δy[k], SVector(zero(eltype(Δy[k]))))) - (S.μ / 2) * D3[k]
        else
            -(S.μ / 2) * D3[k]
        end
    end
end

# ---------------------------------------------------------------------------------------
# Neighbourhood of the central path and the curve search

# Per-node proximity max_k ‖λ̃_k/μ + ∇F̃_k(ũ_k)‖ in the norm of ∇²F̃_k(ũ_k)^+ (Hypatia's
# neighbourhood), after Hypatia's cheap tests; `nothing` if (y, λ̃) is outside.
function _pd_proximity(P, y, λ, prox_bound)
    n = length(y)
    T = eltype(P.ν)
    _pd_tall(k -> isfinite(P.F[1](_pd_argk(P, k)..., y[k])), n) || return nothing
    share = map((yk, lk) -> dot(yk, pop(lk)) + lk[end], y, λ)
    μ = sum(share) / sum(P.ν)
    μ > eps(T) || return nothing
    for (sk, νk) in zip(share, P.ν)
        ρk = sk / (νk * μ)
        (ρk >= 0.01 && νk * (ρk - 1)^2 <= prox_bound^2) || return nothing
    end
    b2 = prox_bound^2
    worst = zero(T)
    ok = _pd_tall(n) do k
        argk = _pd_argk(P, k)
        gk = SVector(P.F[2](argk..., y[k]))
        Hk = _pd_sq(SVector(P.F[3](argk..., y[k])))
        (all(isfinite, gk) && all(isfinite, Hk)) || return false
        g̃, H̃, tdeg = _pd_homog(y[k], gk, Hk, P.ν[k])
        ψ = λ[k] / μ + g̃
        p2 = dot(ψ, _pd_pinv_mul(H̃, tdeg ? P.QeT[k] : P.QeF[k], ψ))
        p2 <= b2 || return false
        worst = max(worst, p2)
        true
    end
    ok ? sqrt(worst) : nothing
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
# Returns (bound, projected λ), or `nothing` if the sup is +∞ (λ has a component along a direction of
# C_k that no barrier term sees, or the minimization runs away) or Newton fails.
function _pd_support_bound(P, k, y0::SVector{N,T}, λ::SVector{N,T}, τ::T) where {N,T}
    argk = map(A -> A[k], P.args)
    ν = P.ν[k]
    y = y0
    isfinite(P.F[1](argk..., y)) || return nothing
    # C_k contains every line along a null direction of the Hessian (a direction the barrier
    # does not see), so −⟨λ, ·⟩ is bounded on C_k only if λ is in the range of the Hessian.
    # The iterates keep λ there up to roundoff; project it, and refuse if it is really off.
    Q = P.Qn[k]
    λp = λ
    for q in Q
        λp = λp - q * dot(q, λ)
    end
    norm(λ - λp) <= 1e-8 * norm(λ) || return nothing
    λ = λp
    for _ in 1:100
        g = SVector(P.F[2](argk..., y)); H = _pd_mat(Val(N), SVector(P.F[3](argk..., y)))
        (all(isfinite, g) && all(isfinite, H)) || return nothing
        gr = τ * λ + g
        dy = -_pd_pinv_mul(H, Q, gr)
        dec2 = -dot(gr, dy)
        (isfinite(dec2) && dec2 >= 0) || return nothing
        δ = sqrt(dec2)
        # any δ < 1 gives a valid bound; 10⁻³ costs 0.2% of ν/τ and stays above the
        # roundoff floor of the decrement near the cone boundary (about 10⁻⁶)
        δ < 1e-3 && return (-dot(λ, y) + (ν + (δ + sqrt(ν)) * δ / (1 - δ)) / τ, λ)
        step = dec2 > 1/16 ? 1 / (1 + δ) : one(T)
        ynew = y + step * dy
        for _ in 1:30
            isfinite(P.F[1](argk..., ynew)) && break
            step /= 2
            ynew = y + step * dy
        end
        isfinite(P.F[1](argk..., ynew)) || return nothing
        y = ynew
    end
    nothing
end

# λ̂ = λ̃ + Δλ̃ with GᵀΔλ = r_d makes the equilibrium equation exact (one more solve).
_pd_restore_dual(P, S, λ, rd) = λ .+ _pd_direction(P, S, zero.(λ), rd; refine = true).Δλ

# ---------------------------------------------------------------------------------------
# Infeasible start: an interior point of each node constraint, node by node

# Per-node phase I with MGB's cobarrier: minimize t·σ + F_co(y, σ) + (γ/2)‖y − y₀‖² over
# (y, σ) for increasing t, from σ = 2 max(slack, 1); stop once σ < 0 at t ≥ 2 t_first. The
# constraint is local, so this is a small dense problem per node; the coupling y = Gx + a is
# left to the main iteration (as a residual that shrinks with μ).
function _pd_interior_node(P, k, y0::SVector{N,T}) where {N,T}
    argk = map(A -> A[k], P.args)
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
             verbose = true, logfile = devnull) -> MGBSOL

Solve an assembled problem by predictor-corrector path following on the finest grid, an
alternative to [`mgb_solve`](@ref) for problems whose constraints are conic.

Each iteration factors MGB's Newton matrix ``M = G^T \nabla^2 F(y) G`` once and solves for
four directions: a centering step, the tangent of the central path (the predictor), and a
second-order correction of each built from the third derivative of the barrier. It then
searches along the curve
``\alpha \mapsto \text{point} + \alpha\,\text{pred} + \alpha^2\,\text{pred}_2 + (1-\alpha)\,\text{cent} + (1-\alpha)^2\,\text{cent}_2``
for the largest ``\alpha`` that stays in the per-node neighbourhood
``\max_k \|\lambda_k/\mu + \nabla\tilde F_k(\tilde u_k)\| \le`` `prox` (the "combined"
stepper of Hypatia). A dual vector ``\lambda`` is carried along; it costs nothing beyond one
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
`dual_residual`, `μ` (the final barrier parameter), `iterations`, `factorizations`,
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
                  finalize::Bool = true, verbose::Bool = true, logfile = devnull) where {T}
    order in (1, 2) || throw(ArgumentError("order must be 1 or 2"))
    0 < prox < 1 || throw(ArgumentError("prox must lie in (0, 1)"))
    start in (:auto, :feasible, :interior) || throw(ArgumentError("start must be :auto, :feasible or :interior"))
    log_buffer = IOBuffer()
    printlog(args...) = (println(log_buffer, args...); println(logfile, args...))
    pbar = verbose ? Progress(1000000; dt = 1.0) : nothing

    P = _pd_data(prob, barrier_nodes)
    # function barrier: the node dimension is known to the compiler from here on
    _pd_main(prob, P, T(tol), Int(maxit), Int(order), T(prox), start, finalize, printlog, log_buffer, pbar)
end

function _pd_main(prob, P, tol::T, maxit, order, prox::T, start, finalize, printlog, log_buffer, pbar) where {T}
    N = _pdN(P)
    x = zeros(T, length(P.c))
    y = copy(P.a)

    # Starting point. A node is infeasible when its barrier is infinite, or when its slack is
    # zero to within √eps relative to the node data: the barrier is then numerically singular
    # (its gradient is of the order of 1/slack), and the point is as good as on the boundary.
    F0y = _pd_F0(P, y)
    bad = findall(k -> !isfinite(F0y[k]) ||
                       P.slack(_pd_argk(P, k)..., y[k]) > -sqrt(eps(T)) * (1 + maximum(abs, y[k])),
                  1:length(y))
    if !isempty(bad)
        start === :feasible && throw(ArgumentError(
            "pd_solve: the initial data g is not strictly feasible at $(length(bad)) barrier " *
            "node(s); use start = :interior (or :auto)"))
        for k in bad
            yk = _pd_interior_node(P, k, y[k])
            yk === nothing && throw(MGBConvergenceFailure(
                "pd_solve: the problem is infeasible at barrier node $(P.nodes[k]): its " *
                "constraint has no interior point (the per-node phase I did not reach a " *
                "negative slack)", :infeasible))
            y[k] = yk
        end
        g_bad = _pd_F1(P, y)[bad]
        printlog("pd_solve: infeasible start at ", length(bad), " of ", P.n,
                 " barrier nodes; interior points from the per-node phase I (largest barrier ",
                 "gradient there ", _pd_r(maximum(norm, g_bad)), ", largest slack ",
                 _pd_r(maximum(k -> P.slack(_pd_argk(P, k)..., y[k]), bad)), ")")
    end
    used_start = isempty(bad) ? :feasible : :interior
    rp = y .- P.a                                    # y − Gx − a at x = 0
    g = map(SVector, _pd_F1(P, y)); H = _pd_F2(P, y)
    Qn = map(_pd_nullbasis, H)
    # coordinates of Dz seen by the barrier at some node (a seen coordinate has a positive
    # diagonal Hessian entry; an unseen one is structurally zero)
    seen = [any(Hk -> Hk[j, j] != 0, H) for j in 1:N]
    P = merge(P, (; Qn, seen, QeF = map(q -> _pd_ext_null(q, false), Qn), QeT = map(q -> _pd_ext_null(q, true), Qn)))
    K = _pd_factor(P, H)
    b = P.Gt * _pd_flat(g)
    Mb, Mc = _pd_solve(K, b), _pd_solve(K, P.c)
    μ0 = -dot(P.c, Mb) / dot(b, Mb)
    (isfinite(μ0) && μ0 > 0) || (μ0 = one(T))
    # Initial centering: damped Newton steps on φ(x) = cᵀx/μ₀ + Σ_k F_k(G x + a + r_p) until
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
        maps = _pd_level_maps(prob, P.R)
        if maps === nothing
            printlog("pd_solve: the levels of the hierarchy are not nested in the finest level; ",
                     "the initial centering uses the finest grid only")
            maps = SparseMatrixCSC{T,Int}[]
        end
        nlev = length(maps) + 1
        levels = zeros(Int, nlev)
        Kcurrent = true                      # K is the factorization at the current x
        for lev in 1:nlev
            Tl = lev < nlev ? maps[lev] : nothing
            for _ in 1:500
                grad = P.c ./ μ0 .+ P.Gt * _pd_flat(g)
                if Tl === nothing
                    Kcurrent || (K = _pd_factor(P, H, K); nfine += 1; Kcurrent = true)
                    Δx = -_pd_solve(K, grad)
                else
                    Δx = _pd_level_step(P, H, Tl, grad)
                end
                δ = sqrt(max(-dot(grad, Δx), zero(T)))
                δ <= T(0.25) && break
                # backtracking (Armijo) line search on φ, as mgb_solve does: far from the
                # centre it takes much longer steps than the damping 1/(1 + δ)
                φ0 = dot(P.c, x) / μ0 + sum(_pd_F0(P, y))
                slope = dot(grad, Δx)
                step = one(T)
                local ynew
                for _ in 1:60
                    ynew = a_eff .+ _pd_nodal(Val(N), P.G * (x .+ step .* Δx))
                    F0new = _pd_F0(P, ynew)
                    if all(isfinite, F0new) &&
                       dot(P.c, x .+ step .* Δx) / μ0 + sum(F0new) <= φ0 + step * slope / 4
                        break
                    end
                    step /= 2
                end
                x = x .+ step .* Δx
                y = ynew
                g = map(SVector, _pd_F1(P, y)); H = _pd_F2(P, y)
                if Tl === nothing
                    K = _pd_factor(P, H, K); nfine += 1
                else
                    Kcurrent = false
                end
                levels[lev] += 1
                ncenter += 1
            end
        end
    end
    λ = map((yk, gk, Hk, νk) -> -μ0 * _pd_homog(yk, gk, Hk, νk)[1], y, g, H, P.ν)
    printlog("pd_solve: ", P.n, " barrier nodes, ", length(x), " unknowns, ν = ", sum(P.ν),
             ", μ₀ = ", μ0, ", start = ", used_start, ", initial centering: ", ncenter, " damped Newton steps",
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
    gap0 = sum(P.ν) * μ0
    objective = dual_objective = T(NaN)
    λ̂ = λ
    rnorm(v) = isempty(v) ? zero(T) : maximum(vk -> maximum(abs, vk), v)
    # The dual certificate at (y, λ): exact equilibrium, then the smallest valid homogenizing
    # component per node, and the dual objective and primal feasibility it gives.
    function certify(S, y, x, λ, rd, μ)
        λr = _pd_restore_dual(P, S, λ, rd)
        λry = map(lk -> pop(lk), λr)
        bounds = map(k -> _pd_support_bound(P, k, y[k], λry[k], inv(μ)), 1:length(y))
        nfail = count(isnothing, bounds)
        dual_ok = nfail == 0
        λ̂ = dual_ok ? map(bk -> vcat(bk[2], SVector(bk[1])), bounds) : λr
        dual_objective = P.c0 - sum(map((ak, lk) -> dot(ak, pop(lk)) + lk[end], P.a, λ̂))
        yfeas = P.a .+ _pd_nodal(Val(N), P.G * x)
        primal_ok = all(isfinite, _pd_F0(P, yfeas))
        (; λ̂, dual_objective, dual_ok, primal_ok, nfail)
    end
    # μ, hom and S are those of the last iteration once the loop has ended
    μ = μ0
    hom = _pd_tmap(k -> _pd_homog(y[k], g[k], H[k], P.ν[k]), length(y))
    S = (; μ, K, H, H̃ = map(h -> h[2], hom))
    for it in 0:maxit
        yλ = map((yk, lk) -> dot(yk, pop(lk)) + lk[end], y, λ)
        μ = sum(yλ) / sum(P.ν)
        λy = map(lk -> pop(lk), λ)
        rd = P.c - P.Gt * _pd_flat(λy)
        objective = dot(P.c, x) + P.c0
        gap = sum(P.ν) * μ
        pres = rnorm(rp) / (1 + rnorm(P.a))
        dres = norm(rd, Inf) / (1 + norm(P.c, Inf))
        if it > 0
            t0 = tic()
            g = map(SVector, _pd_F1(P, y)); H = _pd_F2(P, y)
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
        hom = _pd_tmap(k -> _pd_homog(y[k], g[k], H[k], P.ν[k]), length(y))
        toc!(:barrier, t0)
        S = (; μ, K, H, H̃ = map(h -> h[2], hom))
        pbar === nothing || update!(pbar, Int(floor(1000000 * clamp(log(gap0 / max(gap, eps(T))) /
                                                   log(gap0 / (tol * max(1, abs(objective)))), 0, 1))))

        # Stop with a certificate
        if gap <= tol * max(1, abs(objective)) && pres <= tol
            # exact equilibrium, then the smallest valid homogenizing component per node
            tc = tic()
            cert = certify(S, y, x, λ, rd, μ)
            λ̂, dual_objective = cert.λ̂, cert.dual_objective
            dual_ok, primal_ok = cert.dual_ok, cert.primal_ok
            certified = primal_ok && dual_ok && objective - dual_objective <= tol * max(1, abs(objective))
            toc!(:certificate, tc)
            printlog(it, "  μ=", _pd_r(μ), "  gap=", _pd_r(gap), "  objective=", objective,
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
        cent, pred = _pd_directions(P, S, (-λ .- μ .* map(h -> h[1], hom), nothing, -rp),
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
        y = P.a .+ _pd_nodal(Val(N), P.G * x) .+ rp
        λ = step.λ
        iterations += 1
        push!(history, (; μ, gap, objective, primal_residual = pres, dual_residual = dres,
                          α = step.α, kind = step.kind, prox = step.prox))
        printlog(it, "  μ=", _pd_r(μ), "  gap=", _pd_r(gap), "  objective=", objective,
                 "  primal res=", _pd_r(pres), "  dual res=", _pd_r(dres), "  α=", step.α,
                 "  ", step.kind, "  prox=", _pd_r(step.prox))
    end
    pbar === nothing || update!(pbar, 1000000)
    # Finalize: centering steps at the final μ, so that the returned point lies on the central
    # path and the gradient of the barrier at it is the dual, as for mgb_solve. Each step is the
    # Newton step for λ̃ + μ∇F̃ = 0 at fixed μ, shortened to the largest of 1, 1/2, 1/4, ... that
    # lowers the per-node proximity; the loop stops at proximity 1e-8, or when no step lowers it
    # (the roundoff floor of the Newton system at the end of the path).
    nfinal = 0
    if finalize && status === :converged
        tf = tic()
        cur = _pd_proximity(P, y, λ, one(T))
        Kfresh = true                   # K is the factorization at the current point
        while cur !== nothing && cur > T(1e-8) && nfinal < 20
            # the step also restores the equilibrium Gᵀλ = c
            rdc = P.c - P.Gt * _pd_flat(map(lk -> pop(lk), λ))
            d = _pd_direction(P, S, -λ .- μ .* map(h -> h[1], hom), rdc,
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
            g = map(SVector, _pd_F1(P, y)); H = _pd_F2(P, y)
            # the point moves by a fraction `cur` of the local scale, so once it is close the
            # factorization is kept (a chord step), and refreshed only for the certificate
            if cur > T(1e-3)
                K = _pd_factor(P, H, K); nfact += 1
                Kfresh = true
            else
                Kfresh = false
            end
            hom = _pd_tmap(k -> _pd_homog(y[k], g[k], H[k], P.ν[k]), length(y))
            μ = sum(map((yk, lk) -> dot(yk, pop(lk)) + lk[end], y, λ)) / sum(P.ν)
            S = (; μ, K, H, H̃ = map(h -> h[2], hom))
            printlog("pd_solve: finalize ", nfinal, "  α=", α, "  proximity=", _pd_r(cur),
                     "  dual res=", _pd_r(norm(rdc, Inf) / (1 + norm(P.c, Inf))))
        end
        if !Kfresh                      # the certificate needs the factorization at the point
            K = _pd_factor(P, H, K); nfact += 1
            S = (; μ, K, H, H̃ = map(h -> h[2], hom))
        end
        toc!(:finalize, tf)
        # the certificate at the finalized point; the earlier one is kept if it was better
        objective = dot(P.c, x) + P.c0
        rdf = P.c - P.Gt * _pd_flat(map(lk -> pop(lk), λ))
        tc = tic()
        cert = certify(S, y, x, λ, rdf, μ)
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
    dual_residual = norm(P.c - P.Gt * _pd_flat(λy), Inf) / (1 + norm(P.c, Inf))
    z = reshape(vec(P.g) .+ P.R * x, size(P.g))
    SOL_main = (; objective, dual_objective, gap = objective - dual_objective, certified, λ = λ̂, μ,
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
              "duality measure $(_pd_r(sum(P.ν) * (isempty(history) ? μ0 : last(history).μ))), " *
              "relative primal residual $(_pd_r(pr)))" *
              (infeasible ? ". The primal residual did not vanish: the problem appears to be " *
                            "infeasible (pd_solve has no infeasibility certificate)" : "") *
              ". The iteration log follows.\n" * String(take!(log_buffer))
        throw(MGBConvergenceFailure(msg, infeasible ? :infeasible : status))
    end
    MGBSOL(z, nothing, SOL_main, String(take!(log_buffer)), prob.geometry)
end

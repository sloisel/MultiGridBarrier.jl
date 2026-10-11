# pd_solver.jl -- the Newton matrix of pd_solve on CUDA: factor once, solve several times.
#
# pd_solve (src/pd.jl) factors its Newton matrix once per iteration and solves with the
# factorization four to six times (predictor, centering, the two second-order adjustments,
# iterative refinement), so it needs the factorization and the solves as separate steps,
# unlike `MultiGridBarrier.solve` (one solve per factorization). As on the CPU, M is scaled to
# unit diagonal, M̃ = S M S, and M̃ (shifted by 1e-14, ..., 1e-8 times the identity when a
# pivot is not positive) is factored by Cholesky:
#
#   - sparse M (the structured FEM assembly returns a CuSparseMatrixCSR): cuDSS, matrix type
#     SPD, upper triangle (the CPU factors `Symmetric(M̃)`, also the upper triangle). The
#     analysis (reordering, symbolic factorization) is cached per sparsity pattern in the
#     cuDSS cache of cudss_solver.jl, under its own matrix type, so it runs once per pattern;
#     the scaled values are written straight into the entry's value buffer.
#   - dense M (the spectral discretizations): CUSOLVER's dense Cholesky.
#
# The returned `_PDFactor` holds the cuDSS cache entry, whose numeric factorization is the
# last one done for that pattern: pd_solve only ever solves with its latest factorization of
# a given matrix, which is what makes the shared entry sufficient.

import MultiGridBarrier: _pd_factorize, _pd_newton_matrix, _pd_to_device, _PDFactor,
                         _pd_zero_diagonal, _pd_not_posdef, MGBConvergenceFailure

const CUDSS_MTYPE_SPD = UInt32(3)
const CUDSS_MVIEW_UPPER = UInt32(2)
const CUDSS_DATA_INFO = UInt32(0)

# The level maps of the hierarchy (SparseMatrixCSC) as device sparse matrices; arrays go
# through `native_to_device` (the generic method).
MultiGridBarrier._pd_to_device(::CUDADevice, A::SparseMatrixCSC) = _op_to_cuda(_Memo(), A)

# The assembled matrices are factored as they are.
MultiGridBarrier._pd_newton_matrix(M::CuSparseMatrixCSR) = M
MultiGridBarrier._pd_newton_matrix(M::CuMatrix) = M

# ============================================================================
# Kernels on CSR matrices (one thread per row)
# ============================================================================

# d[i] = M[i, i] (zero when the diagonal entry is not stored)
function _pd_csr_diag_kernel!(d, rowPtr, colVal, nzVal)
    i = threadIdx().x + (blockIdx().x - Int32(1)) * blockDim().x
    if i <= length(d)
        v = zero(eltype(d))
        for k in rowPtr[i]:(rowPtr[i + 1] - Int32(1))
            @inbounds if colVal[k] == i
                v = nzVal[k]
            end
        end
        @inbounds d[i] = v
    end
    return nothing
end

# out = values of S M S + shift I, on the pattern of M
function _pd_csr_scale_kernel!(out, rowPtr, colVal, nzVal, s, shift)
    i = threadIdx().x + (blockIdx().x - Int32(1)) * blockDim().x
    if i <= length(s)
        @inbounds si = s[i]
        for k in rowPtr[i]:(rowPtr[i + 1] - Int32(1))
            @inbounds j = colVal[k]
            @inbounds v = nzVal[k] * si * s[j]
            @inbounds out[k] = j == i ? v + shift : v
        end
    end
    return nothing
end

# ============================================================================
# cuDSS: the SPD cache entry, the factorization info, the solves
# ============================================================================

# The cuDSS state for the pattern of A (matrix type SPD, upper triangle), from the cache or
# new; `true` as second value for a new entry, whose analysis has not run yet. The matrix
# descriptor points at the entry's own value buffer, which the caller fills before each
# factorization. Creation is transactional, as in `_cudss_solve`.
function _pd_cudss_entry(A::CuSparseMatrixCSR{T,Int32}) where {T}
    m, n = size(A)
    dev = CUDA.deviceid(CUDA.device())
    key = CuDSSCacheKey(dev, m, n, nnz(A), CUDSS_MTYPE_SPD, _cuda_data_type(T), A.rowPtr, A.colVal)
    entry = get(_cudss_cache, key, nothing)::Union{CuDSSCacheEntry{T}, Nothing}
    if entry !== nothing
        _cudss_set_stream(entry.handle, CUDA.stream())
        return entry, false
    end

    rowPtr_0 = A.rowPtr .- Int32(1)
    colVal_0 = A.colVal .- Int32(1)
    nzVal_buf = similar(A.nzVal)
    x_buf = CUDA.zeros(T, m)
    rhs_buf = CUDA.zeros(T, m)

    handle = cudssHandle_t(C_NULL)
    config = cudssConfig_t(C_NULL)
    data = cudssData_t(C_NULL)
    matrix_desc = cudssMatrix_t(C_NULL)
    solution_desc = cudssMatrix_t(C_NULL)
    rhs_desc = cudssMatrix_t(C_NULL)
    try
        handle_ref = Ref{cudssHandle_t}(C_NULL)
        _cudss_create(handle_ref)
        handle = handle_ref[]
        _cudss_set_stream(handle, CUDA.stream())

        config_ref = Ref{cudssConfig_t}(C_NULL)
        _cudss_config_create(config_ref)
        config = config_ref[]

        data_ref = Ref{cudssData_t}(C_NULL)
        _cudss_data_create(handle, data_ref)
        data = data_ref[]

        matrix_ref = Ref{cudssMatrix_t}(C_NULL)
        _cudss_matrix_create_csr(matrix_ref,
            Int64(m), Int64(n), Int64(nnz(A)),
            reinterpret(CuPtr{Cvoid}, pointer(rowPtr_0)),
            CuPtr{Cvoid}(0),
            reinterpret(CuPtr{Cvoid}, pointer(colVal_0)),
            reinterpret(CuPtr{Cvoid}, pointer(nzVal_buf)),
            _cuda_data_type(Int32), _cuda_data_type(T),
            CUDSS_MTYPE_SPD, CUDSS_MVIEW_UPPER, CUDSS_BASE_ZERO)
        matrix_desc = matrix_ref[]

        solution_ref = Ref{cudssMatrix_t}(C_NULL)
        _cudss_matrix_create_dn(solution_ref, Int64(m), Int64(1), Int64(m),
            reinterpret(CuPtr{Cvoid}, pointer(x_buf)), _cuda_data_type(T), CUDSS_LAYOUT_COL_MAJOR)
        solution_desc = solution_ref[]

        rhs_ref = Ref{cudssMatrix_t}(C_NULL)
        _cudss_matrix_create_dn(rhs_ref, Int64(m), Int64(1), Int64(m),
            reinterpret(CuPtr{Cvoid}, pointer(rhs_buf)), _cuda_data_type(T), CUDSS_LAYOUT_COL_MAJOR)
        rhs_desc = rhs_ref[]
    catch
        for (destroy!, obj) in ((_cudss_matrix_destroy, rhs_desc),
                                (_cudss_matrix_destroy, solution_desc),
                                (_cudss_matrix_destroy, matrix_desc),
                                (x -> _cudss_data_destroy(handle, x), data),
                                (_cudss_config_destroy, config),
                                (_cudss_destroy, handle))
            obj == C_NULL && continue
            try destroy!(obj) catch end
        end
        rethrow()
    end

    store_key = CuDSSCacheKey(dev, m, n, nnz(A), CUDSS_MTYPE_SPD, _cuda_data_type(T),
                              copy(A.rowPtr), copy(A.colVal))
    entry = CuDSSCacheEntry{T}(handle, config, data, matrix_desc, solution_desc, rhs_desc,
                               rowPtr_0, colVal_0, nzVal_buf, x_buf, rhs_buf)
    _cudss_cache[store_key] = entry
    return entry, true
end

_pd_cudss_execute(e, phase) =
    _cudss_execute(e.handle, phase, e.config, e.data, e.matrix_desc, e.solution_desc, e.rhs_desc)

# The device error of the last factorization: 0 on success; for SPD, a positive value is the
# (reordered) index of the first pivot that is not positive. cuDSS reports it through
# CUDSS_DATA_INFO after the stream has been synchronized (`cudssExecute` itself succeeds).
function _pd_cudss_info(e)
    CUDA.synchronize()
    info = Ref{Cint}(0)
    written = Ref{Csize_t}(0)
    status = @ccall libcudss.cudssDataGet(e.handle::cudssHandle_t, e.data::cudssData_t,
                                          CUDSS_DATA_INFO::UInt32, info::Ptr{Cvoid},
                                          sizeof(Cint)::Csize_t, written::Ptr{Csize_t})::UInt32
    status == CUDSS_STATUS_SUCCESS || error("cudssDataGet (CUDSS_DATA_INFO) failed with status $status")
    info[]
end

# Clear the device error before refactorizing (cuDSS documents resetting it with
# cudssDataSet; the status is not checked, as a factorization that succeeds reports 0 anyway).
function _pd_cudss_clear_info(e)
    info = Ref{Cint}(0)
    @ccall libcudss.cudssDataSet(e.handle::cudssHandle_t, e.data::cudssData_t,
                                 CUDSS_DATA_INFO::UInt32, info::Ptr{Cvoid}, sizeof(Cint)::Csize_t)::UInt32
    nothing
end

# A numeric cuDSS factorization (the cache entry that holds it): `F \ b` solves with it.
struct _PDCuDSSFactor{E}
    entry::E
end

function Base.:\(F::_PDCuDSSFactor, b::CuVector)
    e = F.entry
    _cudss_set_stream(e.handle, CUDA.stream())
    copyto!(e.rhs_buf, b)
    _pd_cudss_execute(e, CUDSS_PHASE_SOLVE)
    copy(e.x_buf)
end

function Base.:\(F::_PDCuDSSFactor, B::CuMatrix)
    X = similar(B)
    for j in axes(B, 2)
        copyto!(view(X, :, j), F \ B[:, j])
    end
    X
end

# ============================================================================
# pd_solve's factorization of the Newton matrix
# ============================================================================

function MultiGridBarrier._pd_factorize(M::CuSparseMatrixCSR{T,Int32}, Kprev = nothing;
                                        level::Bool = false) where {T}
    n = size(M, 1)
    dg = CUDA.zeros(T, n)
    _launch_cuda_kernel(_pd_csr_diag_kernel!, dg, M.rowPtr, M.colVal, M.nzVal; total = n)
    all(>(0), dg) || throw(MGBConvergenceFailure(_pd_zero_diagonal(level), :singular))
    s = 1 ./ sqrt.(dg)
    entry, fresh = _pd_cudss_entry(M)
    shift = zero(T)
    while true
        _launch_cuda_kernel(_pd_csr_scale_kernel!, entry.nzVal_buf, M.rowPtr, M.colVal,
                            M.nzVal, s, shift; total = n)
        fresh && (_pd_cudss_execute(entry, CUDSS_PHASE_ANALYSIS); fresh = false)
        _pd_cudss_clear_info(entry)
        _pd_cudss_execute(entry, CUDSS_PHASE_FACTORIZATION)
        _pd_cudss_info(entry) == 0 && break
        shift = iszero(shift) ? T(1e-14) : 10 * shift
        shift <= 1e-8 || throw(MGBConvergenceFailure(_pd_not_posdef(level), :singular))
    end
    _PDFactor(M, s, _PDCuDSSFactor(entry), nothing)
end

function MultiGridBarrier._pd_factorize(M::CuMatrix{T}, Kprev = nothing; level::Bool = false) where {T}
    dg = M[diagind(M)]
    all(>(0), dg) || throw(MGBConvergenceFailure(_pd_zero_diagonal(level), :singular))
    s = 1 ./ sqrt.(dg)
    M̃ = s .* M .* reshape(s, 1, :)
    F = cholesky(Symmetric(M̃); check = false)
    shift = T(1e-14)
    while !issuccess(F) && shift <= 1e-8
        A = copy(M̃)
        view(A, diagind(A)) .+= shift
        F = cholesky(Symmetric(A); check = false)
        shift *= 10
    end
    issuccess(F) || throw(MGBConvergenceFailure(_pd_not_posdef(level), :singular))
    _PDFactor(M, s, F, nothing)
end

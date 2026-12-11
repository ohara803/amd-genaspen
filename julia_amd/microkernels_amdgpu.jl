using AMDGPU
using Printf

# MI300A measurement port of the unchanged GH1 Julia kernel bodies.  GenASPEN
# model generation always reads the original files staged from GH1; this file
# supplies only the executable ROCm measurement path.

@inline linear_index() =
    (workgroupIdx().x - 1) * workgroupDim().x + workitemIdx().x

function axpy_kernel!(x, y, alpha, n)
    i = linear_index()
    i <= n && (y[i] = alpha * x[i] + y[i])
    return
end

function copy_kernel!(a, b, n)
    i = linear_index()
    i <= n && (a[i] = b[i])
    return
end

function dot_kernel!(a, b, n)
    i = linear_index()
    i <= n && (b[i] = a[i] * b[i])
    return
end

function softmax_kernel!(x, y, max_value, inv_sum_exp, n)
    i = linear_index()
    i <= n && (y[i] = exp(x[i] - max_value) * inv_sum_exp)
    return
end

function gelu_kernel!(a, b, n)
    i = linear_index()
    if i <= n
        coefficient = 0.7978845608
        x = a[i]
        b[i] = 0.5 * x * (1.0 + tanh(coefficient * (x + 0.044715 * x*x*x)))
    end
    return
end

function relu_kernel!(a, b, n)
    i = linear_index()
    i <= n && (b[i] = a[i] > 0.0 ? a[i] : 0.0)
    return
end

function stencil_1d_kernel!(u, out, n)
    i = linear_index() + 1
    i < n && (out[i] = u[i]*u[i+1] + u[i]*u[i] + u[i]*u[i-1])
    return
end

function gemv_kernel!(a, b, c, n)
    i = linear_index()
    if i <= n
        value = 0.0
        for j in 1:n
            value += a[j, i] * b[j]
        end
        c[i] = value
    end
    return
end

function trmv_kernel!(a, x, y, n)
    i = linear_index()
    if i <= n
        value = 0.0
        for j in i:n
            value += a[i, j] * x[j]
        end
        y[i] = value
    end
    return
end

@inline function index2d()
    i = (workgroupIdx().x - 1) * workgroupDim().x + workitemIdx().x
    j = (workgroupIdx().y - 1) * workgroupDim().y + workitemIdx().y
    return i, j
end

function syr_kernel!(a, b, n)
    i, j = index2d()
    i <= n && j <= n && i <= j && (a[i, j] += b[i] * b[j])
    return
end

function gemm_kernel!(a, b, c, n)
    i, j = index2d()
    if i <= n && j <= n
        value = 0.0
        for k in 1:n
            value += a[i, k] * b[k, j]
        end
        c[i, j] = value
    end
    return
end

function symm_kernel!(a, b, c, n)
    i, j = index2d()
    if i <= n && j <= n
        value = 0.0
        for k in 1:i-1
            value += a[k, i] * b[k, j]
        end
        for k in i:n
            value += a[i, k] * b[k, j]
        end
        c[i, j] = value
    end
    return
end

function trmm_kernel!(a, b, c, n)
    i, j = index2d()
    if i <= n && j <= n
        value = 0.0
        for k in i:n
            value += a[i, k] * b[k, j]
        end
        c[i, j] = value
    end
    return
end

function stencil_2d_kernel!(u, out, n)
    i0, j0 = index2d()
    i, j = i0 + 1, j0 + 1
    if i < n && j < n
        out[i,j] = 0.25*(u[i-1,j] + u[i+1,j]) +
                   0.25*(u[i-1,j-1] + u[i-1,j+1]) +
                   0.25*(u[i+1,j-1] + u[i+1,j+1]) +
                   0.25*(u[i,j-1] + u[i,j+1]) - u[i,j]
    end
    return
end

function laplace_kernel!(u, out, n)
    i0, j0 = index2d()
    i, j = i0 + 1, j0 + 1
    if i < n && j < n
        out[i,j] = 0.3*u[i,j] + 0.2*u[i-1,j] + 0.15*u[i+1,j] +
                   0.2*u[i,j-1] + 0.15*u[i,j+1]
    end
    return
end

@inline function index3d()
    i = (workgroupIdx().x - 1) * workgroupDim().x + workitemIdx().x
    j = (workgroupIdx().y - 1) * workgroupDim().y + workitemIdx().y
    k = (workgroupIdx().z - 1) * workgroupDim().z + workitemIdx().z
    return i, j, k
end

function stencil_3d_kernel!(u, out, n)
    i0, j0, k0 = index3d()
    i, j, k = i0 + 1, j0 + 1, k0 + 1
    if i < n && j < n && k < n
        out[i,j,k] = 0.3*u[i,j,k] +
                     0.15*(u[i-1,j,k] + u[i+1,j,k]) +
                     0.12*(u[i,j-1,k] + u[i,j+1,k]) +
                     0.08*(u[i,j,k-1] + u[i,j,k+1])
    end
    return
end

function spmv_kernel!(row, col, vals, vec, res, nnz)
    i = linear_index()
    if i <= nnz
        @inbounds begin
            tmp = vals[i] * vec[col[i]]
            AMDGPU.@atomic res[row[i]] += tmp
        end
    end
    return
end

const NUM_VECS = 1024
function spmm_kernel!(row, col, vals, vec, res, nnz)
    i = linear_index()
    if i <= nnz
        @inbounds for j in 1:NUM_VECS
            tmp = vals[i] * vec[(Int(col[i])-1)*NUM_VECS+j]
            AMDGPU.@atomic res[(Int(row[i])-1)*NUM_VECS+j] += tmp
        end
    end
    return
end

function launch1(f, args...; n)
    group = 256
    @roc groupsize=group gridsize=cld(n, group) f(args...)
end

function launch2(f, args...; n)
    group = (16, 16)
    grid = (cld(n, group[1]), cld(n, group[2]))
    @roc groupsize=group gridsize=grid f(args...)
end

function launch3(f, args...; n)
    group = (8, 8, 4)
    grid = (cld(n, group[1]), cld(n, group[2]), cld(n, group[3]))
    @roc groupsize=group gridsize=grid f(args...)
end

function allocate_case(name, n)
    if name in ("axpy", "copy", "dot", "softmax", "gelu", "relu", "stencil_1d")
        a = AMDGPU.ones(Float64, n); b = AMDGPU.fill(0.5, n)
        launch = name == "axpy" ? (() -> launch1(axpy_kernel!, a, b, 2.5, n; n=n)) :
                 name == "copy" ? (() -> launch1(copy_kernel!, a, b, n; n=n)) :
                 name == "dot" ? (() -> launch1(dot_kernel!, a, b, n; n=n)) :
                 name == "softmax" ? (() -> launch1(softmax_kernel!, a, b, 1.0, 1.0, n; n=n)) :
                 name == "gelu" ? (() -> launch1(gelu_kernel!, a, b, n; n=n)) :
                 name == "relu" ? (() -> launch1(relu_kernel!, a, b, n; n=n)) :
                 (() -> launch1(stencil_1d_kernel!, a, b, n; n=n))
        return (a, b), launch
    elseif name in ("gemv", "trmv")
        a = AMDGPU.ones(Float64, n, n); b = AMDGPU.ones(Float64, n)
        c = AMDGPU.zeros(Float64, n)
        launch = name == "gemv" ? (() -> launch1(gemv_kernel!, a,b,c,n; n=n)) :
                                  (() -> launch1(trmv_kernel!, a,b,c,n; n=n))
        return (a,b,c), launch
    elseif name == "syr"
        a = AMDGPU.fill(0.5, n, n); b = AMDGPU.ones(Float64, n)
        return (a,b), (() -> launch2(syr_kernel!, a,b,n; n=n))
    elseif name in ("gemm", "symm", "trmm")
        a = AMDGPU.ones(Float64,n,n); b = AMDGPU.ones(Float64,n,n)
        c = AMDGPU.zeros(Float64,n,n)
        launch = name == "gemm" ? (() -> launch2(gemm_kernel!,a,b,c,n; n=n)) :
                 name == "symm" ? (() -> launch2(symm_kernel!,a,b,c,n; n=n)) :
                                   (() -> launch2(trmm_kernel!,a,b,c,n; n=n))
        return (a,b,c), launch
    elseif name in ("stencil_2d", "laplace")
        a = AMDGPU.ones(Float64,n,n); b = AMDGPU.zeros(Float64,n,n)
        launch = name == "stencil_2d" ? (() -> launch2(stencil_2d_kernel!,a,b,n; n=n)) :
                                         (() -> launch2(laplace_kernel!,a,b,n; n=n))
        return (a,b), launch
    elseif name == "stencil_3d"
        a = AMDGPU.ones(Float64,n,n,n); b = AMDGPU.zeros(Float64,n,n,n)
        return (a,b), (() -> launch3(stencil_3d_kernel!,a,b,n; n=n))
    elseif name in ("spmv", "spmm")
        rows = min(742_793, n)
        row_h = Int32.((0:n-1) .% rows .+ 1)
        col_h = Int32.(((0:n-1) .* 17) .% rows .+ 1)
        row = ROCArray(row_h); col = ROCArray(col_h)
        vals = AMDGPU.ones(Float64,n)
        if name == "spmv"
            vec = AMDGPU.ones(Float64,rows); res = AMDGPU.zeros(Float64,rows)
            return (row,col,vals,vec,res), (() -> launch1(spmv_kernel!,row,col,vals,vec,res,n; n=n))
        end
        vec = AMDGPU.ones(Float64,rows*NUM_VECS)
        res = AMDGPU.zeros(Float64,rows*NUM_VECS)
        return (row,col,vals,vec,res), (() -> launch1(spmm_kernel!,row,col,vals,vec,res,n; n=n))
    end
    error("unsupported kernel: $name")
end

function touch(path)
    open(path, "w") do io
        println(io, time_ns())
    end
end

function main(args=ARGS)
    length(args) == 6 || error(
        "usage: microkernels_amdgpu.jl KERNEL N MIN_SECONDS START STOP OUTPUT")
    name, ntext, seconds_text, start_marker, stop_marker, output = args
    n = parse(Int, ntext); min_seconds = parse(Float64, seconds_text)
    n > 0 || error("N must be positive")
    AMDGPU.functional() || error("AMDGPU is not functional")
    arrays, launch = allocate_case(name, n)
    launch(); AMDGPU.synchronize()
    probe_start = time_ns(); launch(); AMDGPU.synchronize()
    probe = max((time_ns()-probe_start)/1e9, 1e-6)
    iterations = clamp(ceil(Int, min_seconds/probe), 3, 1_000_000)
    touch(start_marker)
    started = time_ns()
    for _ in 1:iterations
        launch()
    end
    AMDGPU.synchronize()
    total_seconds = (time_ns()-started)/1e9
    touch(stop_marker)
    avg_ms = total_seconds/iterations*1000
    open(output,"w") do io
        println(io,"kernel,n,iterations,total_kernel_time_s,avg_kernel_time_ms")
        @printf(io,"%s,%d,%d,%.9f,%.9f\n",name,n,iterations,total_seconds,avg_ms)
    end
    @printf("MEASUREMENT,%s,%d,%d,%.9f,%.9f\n",name,n,iterations,total_seconds,avg_ms)
    for a in arrays
        AMDGPU.unsafe_free!(a)
    end
    return 0
end

if abspath(PROGRAM_FILE) == @__FILE__
    exit(main())
end

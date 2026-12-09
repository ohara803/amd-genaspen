using CUDA

# CUDA: update_p.cu
function update_p_kernel!(p, z, beta, n)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if i <= n
        p[i] = z[i] + beta * p[i]
    end
    return nothing
end

using CUDA

# CUDA: update_x_r_z.cu
function update_x_r_z_kernel!(x, r, z, p, ap, alpha, n)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if i <= n
        x[i] += alpha * p[i]
        r[i] -= alpha * ap[i]
        z[i] = 0.5 * r[i]
    end
    return nothing
end

using CUDA

# CUDA: stencil_ap.cu
function stencil_ap_kernel!(p, ap, n)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if i <= n
        if i == 1
            ap[i] = 2.0 * p[i] - p[i + 1]
        elseif i == n
            ap[i] = 2.0 * p[i] - p[i - 1]
        else
            ap[i] = 2.0 * p[i] - p[i - 1] - p[i + 1]
        end
    end
    return nothing
end

using CUDA

# CUDA: dot_partial.cu
function dot_partial_kernel!(a, b, partial, n)
    output_index = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    output_count = cld(n, 8)
    if output_index <= output_count
        sum = 0.0
        for k in 0:7
            i = output_index + k * output_count
            if i <= n
                sum += a[i] * b[i]
            end
        end
        partial[output_index] = sum
    end
    return nothing
end

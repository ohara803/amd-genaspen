using CUDA

# CUDA: reduce_partial.cu
function reduce_partial_kernel!(input, output, n)
    output_index = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    output_count = cld(n, 8)
    if output_index <= output_count
        sum = 0.0
        for k in 0:7
            i = output_index + k * output_count
            if i <= n
                sum += input[i]
            end
        end
        output[output_index] = sum
    end
    return nothing
end

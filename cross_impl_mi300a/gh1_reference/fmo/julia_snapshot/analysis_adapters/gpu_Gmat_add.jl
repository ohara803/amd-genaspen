# One useful thread owns one of four G outputs and reduces six partial rows.
function gpu_Gmat_add!(G_d, G_b)
    i = Int32((blockIdx().x - 1) * blockDim().x + threadIdx().x - 1)
    total = 0.0
    for j in Int32(0):Int32(1):Int32(5)
        total += get0(G_b, j * Int32(4) + i)
    end
    set0!(G_d, i, total)
    return nothing
end

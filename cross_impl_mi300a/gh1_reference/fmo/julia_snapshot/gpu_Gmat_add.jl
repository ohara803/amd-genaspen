function gpu_Gmat_add!(G_d, G_b, nao)
    nao = Int(nao)
    t0 = Int(threadIdx().x) - 1
    b0 = Int(blockIdx().x) - 1
    nt = Int(blockDim().x)
    nb = Int(gridDim().x)
    CUDA.sync_threads()
    CUDA.threadfence()
    stride = nt * nb
    n2 = nao * nao
    for i in (t0 + b0 * nt):stride:(n2 - 1)
        total = 0.0
        for j in 0:(nb - 1)
            total += get0(G_b, j * n2 + i)
        end
        set0!(G_d, i, total)
    end
    CUDA.sync_threads()
    CUDA.threadfence()
    return nothing
end

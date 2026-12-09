function gpu_Gmat_clr!(G_b, Gkl_b, nao, num_Gkl)
    nao, num_Gkl = Int(nao), Int(num_Gkl)
    t0 = Int(threadIdx().x) - 1
    b0 = Int(blockIdx().x) - 1
    nt = Int(blockDim().x)
    gbase = b0 * nao * nao
    klbase = b0 * num_Gkl
    CUDA.threadfence()
    for i in t0:nt:(nao * nao - 1)
        set0!(G_b, gbase + i, 0.0)
    end
    for i in t0:nt:(num_Gkl - 1)
        set0!(Gkl_b, klbase + i, 0.0)
    end
    CUDA.sync_threads()
    CUDA.threadfence()
    return nothing
end

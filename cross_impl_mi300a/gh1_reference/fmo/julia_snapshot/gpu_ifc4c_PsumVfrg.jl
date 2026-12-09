function gpu_ifc4c_PsumVfrg!(nao, V, VP)
    nao = Int(nao)
    t0 = (Int(blockIdx().x) - 1) * blockDim().x + threadIdx().x - 1
    nt = Int(gridDim().x) * blockDim().x
    ntri = div(nao * nao + nao, 2)
    CUDA.threadfence()
    for i in t0:nt:(ntri - 1)
        add0!(VP, i, get0(V, i))
        set0!(V, i, 0.0)
    end
    CUDA.sync_threads()
    CUDA.threadfence()
    return nothing
end

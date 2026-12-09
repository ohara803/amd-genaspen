# One useful thread owns one of three packed nao=2 outputs.
function gpu_ifc4c_ClearVfrg!(V)
    i = Int32((blockIdx().x - 1) * blockDim().x + threadIdx().x - 1)
    set0!(V, i, 0.0)
    return nothing
end

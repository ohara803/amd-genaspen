# Fixed-domain modeling adapter: one useful thread clears one of six partial
# rows.  This preserves 24 stores and removes only idle launch geometry.
function gpu_Gmat_clr!(G_b)
    row = Int32((blockIdx().x - 1) * blockDim().x + threadIdx().x - 1)
    base = row * Int32(4)
    for i in Int32(0):Int32(1):Int32(3)
        set0!(G_b, base + i, 0.0)
    end
    return nothing
end

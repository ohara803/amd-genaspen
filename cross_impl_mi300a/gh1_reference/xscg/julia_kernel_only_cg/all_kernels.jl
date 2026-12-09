# Keep include order aligned with the CUDA CG data flow.
include("stencil_ap.jl")
include("dot_partial.jl")
include("reduce_partial.jl")
include("update_x_r_z.jl")
include("update_p.jl")

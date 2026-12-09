# Source-faithful, non-batched characterization input and replay support.
# This is an artificial low-T workload, not a converged molecular SCF state.
include("run_static_mixed_pipeline.jl")

const NONBATCH_KERNELS = (:gmat_clr, :direct, :gmat_add, :ifc_clear, :ifc, :ifc_psum)

function radical_inverse(index, base)
    value, weight = 0.0, 1.0 / base
    while index > 0
        value += rem(index, base) * weight
        index = div(index, base)
        weight /= base
    end
    return value
end

"""One distinct s basis per center; a fixed Halton prefix in a 1.5-bohr cube."""
function nonbatch_host_input(event_dir, n)
    n = Int(n)
    2 <= n <= 100 || error("input generator is audited only for 2 <= N <= 100")
    meta = read_meta(event_dir)
    meta_i(meta, "nao") == 2 || error("expected the original H2 parameter seed")
    leading = read_raw(Int32, event_dir, "csp_leading_ps_pair")
    seed_i = read_raw(Int32, event_dir, "csp_ics")
    seed_j = read_raw(Int32, event_dir, "csp_jcs")
    diagonal = findfirst(seed_i .== seed_j)
    diagonal === nothing && error("no coincident-center primitive pair seed")
    first = Int(leading[diagonal]) + 1
    last = Int(leading[diagonal + 1])
    last - first + 1 == 9 || error("expected three-by-three primitive pairs")
    zeta0 = read_raw(Float64, event_dir, "psp_zeta")[first:last]
    dk0 = read_raw(Float64, event_dir, "psp_dkps")[first:last]
    xiza0 = read_raw(Float64, event_dir, "psp_xiza")[first:last]
    @assert all(zeta0 .> 0) && all(0 .< xiza0 .< 1)

    # No atom or shell is replicated at the same position. All cross-center
    # interactions are included. Prefixes are identical across problem sizes.
    xyz = [1.5 * (radical_inverse(i, b) - 0.5) for i in 1:n, b in (2, 3, 5)]
    npairs = n * (n + 1) ÷ 2
    ci, cj = Int32[], Int32[]
    zeta, dk, xiza = Float64[], Float64[], Float64[]
    for i in 0:(n - 1), j in 0:i
        push!(ci, Int32(i)); push!(cj, Int32(j))
        r2 = sum((xyz[i + 1, :] .- xyz[j + 1, :]).^2)
        for k in 1:9
            # Original OpenFMO ofmo-cutoff.c: Kab(R) = Kab(0)*exp(-mu*R^2).
            mu = xiza0[k] * (1.0 - xiza0[k]) / zeta0[k]
            push!(zeta, zeta0[k])
            push!(xiza, xiza0[k])
            push!(dk, dk0[k] * exp(-mu * r2))
        end
    end
    # Explicit nonzero symmetric characterization density, not an SCF solution.
    # Off-diagonal elements avoid a mostly-zero arithmetic/power workload.
    density = [i == j ? 1.0 : 0.1 * exp(-sum((xyz[i, :] .- xyz[j, :]).^2))
               for i in 1:n, j in 1:n]
    ds = vec(permutedims(density))  # OpenFMO row-major indexing
    h = (
        nao=n, csp_leading_ps_pair=Int32.(0:9:(9 * npairs)),
        csp_ics=ci, csp_jcs=cj, shel_atm=Int32.(0:(n - 1)),
        shel_ini=Int32.(0:(n - 1)), atom_x=xyz[:, 1], atom_y=xyz[:, 2],
        atom_z=xyz[:, 3], psp_zeta=zeta, psp_dkps=dk, psp_xiza=xiza,
        Ds=ds, fmt_table=read_raw(Float64, event_dir, "fmt_table"),
        fmt_step=meta_f(meta, "fmt_step"), fmt_inv_step=meta_f(meta, "fmt_inv_step"),
        fmt_max_m1=meta_i(meta, "fmt_max_m1"), x_coef=meta_f(meta, "x_coef"),
    )
    # Gaussian product centers are convex combinations of two input centers.
    # Thus |P-Q|^2 <= box_diagonal^2 and rho <= 1/(2*minimum(zeta)).
    t_bound = (3 * 1.5^2) / (2 * minimum(zeta0))
    t_bound < BOYS_LOW_LIMIT || error("low-only proof failed")
    max_table_index = trunc(Int, 0.5 + t_bound * h.fmt_inv_step) * h.fmt_max_m1 + 3
    max_table_index < length(h.fmt_table) || error("Boys table too short")
    direct, ifc = build_static_worklists(Int32[0, npairs])
    return h, direct, ifc, t_bound
end

function nonbatch_memory_bytes(h, direct, ifc)
    n, p = h.nao, length(h.csp_ics)
    base = 8 * (length(direct.ijcs) * n^2 + 2 * n^2 + 3 * p)
    base += sum(sizeof(getproperty(h, k)) for k in (
        :csp_leading_ps_pair, :csp_ics, :csp_jcs, :shel_atm, :shel_ini,
        :atom_x, :atom_y, :atom_z, :psp_zeta, :psp_dkps, :psp_xiza, :fmt_table,
    ))
    base += sizeof(direct.ijcs) + sizeof(direct.klcs) + sizeof(ifc.ijcs) + sizeof(ifc.klcs)
    return base
end

function nonbatch_device_state(h, direct, ifc)
    common = (
        csp_leading_ps_pair=CuArray(h.csp_leading_ps_pair),
        csp_ics=CuArray(h.csp_ics), csp_jcs=CuArray(h.csp_jcs),
        shel_atm=CuArray(h.shel_atm), shel_ini=CuArray(h.shel_ini),
        atom_x=CuArray(h.atom_x), atom_y=CuArray(h.atom_y), atom_z=CuArray(h.atom_z),
        psp_zeta=CuArray(h.psp_zeta), psp_dkps=CuArray(h.psp_dkps),
        psp_xiza=CuArray(h.psp_xiza), fmt_table=CuArray(h.fmt_table),
        fmt_step=h.fmt_step, fmt_inv_step=h.fmt_inv_step, fmt_max_m1=h.fmt_max_m1,
    )
    nd, ni, n, p = length(direct.ijcs), length(ifc.ijcs), h.nao, length(h.csp_ics)
    G_b = CUDA.zeros(Float64, nd * n^2)
    G = CUDA.zeros(Float64, n^2)
    V, VP = CUDA.zeros(Float64, p), CUDA.zeros(Float64, p)
    d = merge(common, (nao=n, x_coef=h.x_coef, Ds=CuArray(h.Ds), G_b=G_b))
    f = (
        csp_leading_ps_pair_frg=common.csp_leading_ps_pair,
        csp_ics_frg=common.csp_ics, csp_jcs_frg=common.csp_jcs,
        shel_atm_frg=common.shel_atm, shel_ini_frg=common.shel_ini,
        atom_x_frg=common.atom_x, atom_y_frg=common.atom_y, atom_z_frg=common.atom_z,
        psp_zeta_frg=common.psp_zeta, psp_dkps_frg=common.psp_dkps, psp_xiza_frg=common.psp_xiza,
        csp_leading_ps_pair_mon=common.csp_leading_ps_pair,
        csp_ics_mon=common.csp_ics, csp_jcs_mon=common.csp_jcs,
        shel_atm_mon=common.shel_atm, shel_ini_mon=common.shel_ini,
        atom_x_mon=common.atom_x, atom_y_mon=common.atom_y, atom_z_mon=common.atom_z,
        psp_zeta_mon=common.psp_zeta, psp_dkps_mon=common.psp_dkps, psp_xiza_mon=common.psp_xiza,
        fmt_table=common.fmt_table, fmt_step=common.fmt_step,
        fmt_inv_step=common.fmt_inv_step, fmt_max_m1=common.fmt_max_m1,
        D_mon=CuArray(packed_density(h.Ds, n)), V_frg=V,
    )
    return (nao=n, nd=nd, ni=ni, direct=d, ifc=f,
            dw=device_work(direct), iw=device_work(ifc), G=G, V=V, VP=VP,
            unused=CUDA.zeros(Float64, 0))
end

"""Launch the actual canonical kernel, preserving the pre-batch geometry."""
function launch_nonbatch!(s, kernel)
    nt = STATIC_MIXED_THREADS
    if kernel == :gmat_clr
        @cuda threads=nt blocks=s.nd gpu_Gmat_clr!(s.direct.G_b, s.unused, s.nao, 0)
    elseif kernel == :direct
        @cuda threads=nt blocks=cld(s.nd, nt) gpu_twoint_direct_ssss_static_mixed!(s.direct, s.dw, s.nd)
    elseif kernel == :gmat_add
        @cuda threads=nt blocks=s.nd gpu_Gmat_add!(s.G, s.direct.G_b, s.nao)
    elseif kernel == :ifc_clear
        @cuda threads=nt blocks=1 gpu_ifc4c_ClearVfrg!(s.nao, s.V)
    elseif kernel == :ifc
        @cuda threads=nt blocks=cld(s.ni, nt) gpu_ifc4c_os_ssss_static_mixed!(s.ifc, s.iw, s.ni)
    elseif kernel == :ifc_psum
        @cuda threads=nt blocks=1 gpu_ifc4c_PsumVfrg!(s.nao, s.V, s.VP)
    else
        error("unknown kernel $kernel")
    end
end

function nonbatch_pipeline!(s)
    fill!(s.VP, 0.0)
    for k in NONBATCH_KERNELS
        launch_nonbatch!(s, k)
        synchronize()
    end
    return (G=Array(s.G), VP=Array(s.VP))
end

"""Prepare the true prefix once, then retain only the small inputs needing replay."""
function prepare_nonbatch_replay!(s, kernel)
    fill!(s.direct.G_b, 0.0); fill!(s.G, 0.0)
    fill!(s.V, 0.0); fill!(s.VP, 0.0)
    for k in NONBATCH_KERNELS
        k == kernel && break
        launch_nonbatch!(s, k)
    end
    synchronize()
    return kernel == :ifc_psum ? copy(s.V) : nothing
end

function restore_nonbatch!(s, kernel, saved_v)
    if kernel == :direct || kernel == :gmat_clr
        fill!(s.direct.G_b, 0.0)
    elseif kernel == :ifc || kernel == :ifc_clear
        fill!(s.V, 0.0)
    elseif kernel == :ifc_psum
        copyto!(s.V, saved_v)
        fill!(s.VP, 0.0)
    end
    synchronize()
end

# Independent CPU integral reference: analytic Boys F0, not the GPU table helper.
function reference_integral(h, ij, kl)
    i, j = Int(h.csp_ics[ij + 1]) + 1, Int(h.csp_jcs[ij + 1]) + 1
    k, l = Int(h.csp_ics[kl + 1]) + 1, Int(h.csp_jcs[kl + 1]) + 1
    A = (h.atom_x[i], h.atom_y[i], h.atom_z[i])
    B = (h.atom_x[j], h.atom_y[j], h.atom_z[j])
    C = (h.atom_x[k], h.atom_y[k], h.atom_z[k])
    D = (h.atom_x[l], h.atom_y[l], h.atom_z[l])
    result = 0.0
    for ab in (9 * ij + 1):(9 * ij + 9), cd in (9 * kl + 1):(9 * kl + 9)
        rho = 1.0 / (h.psp_zeta[ab] + h.psp_zeta[cd])
        p = ntuple(a -> A[a] + h.psp_xiza[ab] * (B[a] - A[a]), 3)
        q = ntuple(a -> C[a] + h.psp_xiza[cd] * (D[a] - C[a]), 3)
        t = rho * sum((p[a] - q[a])^2 for a in 1:3)
        boys = t < 1e-10 ? 1.0 - t / 3 + t^2 / 10 :
            0.5 * sqrt(pi / t) * ccall((:erf, "libm.so.6"), Cdouble, (Cdouble,), sqrt(t))
        result += sqrt(rho) * h.psp_dkps[ab] * h.psp_dkps[cd] * boys
    end
    return result
end

function reference_nonbatch(h, dw, iw)
    n = h.nao
    G, V = zeros(n^2), zeros(n * (n + 1) ÷ 2)
    for q in eachindex(dw.ijcs)
        a, b = Int(dw.ijcs[q]), Int(dw.klcs[q])
        i, j = Int(h.csp_ics[a + 1]), Int(h.csp_jcs[a + 1])
        k, l = Int(h.csp_ics[b + 1]), Int(h.csp_jcs[b + 1])
        c = (i == j ? 0.5 : 1.0) * (k == l ? 0.5 : 1.0) * (a == b ? 0.5 : 1.0)
        x = c * reference_integral(h, a, b)
        ij, ik, il = i*n+j+1, i*n+k+1, i*n+l+1
        jk, jl, kl = j*n+k+1, j*n+l+1, k*n+l+1
        x4, xe = 4*x, -h.x_coef*x
        G[ik] += xe*h.Ds[jl]; G[il] += xe*h.Ds[jk]
        G[jk] += xe*h.Ds[il]; G[jl] += xe*h.Ds[ik]
        G[kl] += x4*h.Ds[ij]; G[ij] += x4*h.Ds[kl]
    end
    for q in eachindex(iw.ijcs)
        a, b = Int(iw.ijcs[q]), Int(iw.klcs[q])
        k, l = Int(h.csp_ics[b + 1]), Int(h.csp_jcs[b + 1])
        V[a + 1] += (k == l ? 1.0 : 2.0) * h.Ds[k*n+l+1] * reference_integral(h, a, b)
    end
    return (G=G, VP=V)
end

"""Check entire first/middle/last private G rows, including >2^31 addresses."""
function validate_direct_rows(s, h, dw)
    worst = 0.0
    n = h.nao
    for q in unique([1, cld(s.nd, 2), s.nd])
        a, b = Int(dw.ijcs[q]), Int(dw.klcs[q])
        i, j = Int(h.csp_ics[a + 1]), Int(h.csp_jcs[a + 1])
        k, l = Int(h.csp_ics[b + 1]), Int(h.csp_jcs[b + 1])
        c = (i == j ? 0.5 : 1.0) * (k == l ? 0.5 : 1.0) * (a == b ? 0.5 : 1.0)
        x = c * reference_integral(h, a, b)
        expected = zeros(n^2)
        ij, ik, il = i*n+j+1, i*n+k+1, i*n+l+1
        jk, jl, kl = j*n+k+1, j*n+l+1, k*n+l+1
        x4, xe = 4*x, -h.x_coef*x
        expected[ik] += xe*h.Ds[jl]; expected[il] += xe*h.Ds[jk]
        expected[jk] += xe*h.Ds[il]; expected[jl] += xe*h.Ds[ik]
        expected[kl] += x4*h.Ds[ij]; expected[ij] += x4*h.Ds[kl]
        actual = Array(s.direct.G_b[((q - 1)*n^2 + 1):(q*n^2)])
        @assert isapprox(actual, expected; rtol=1e-10, atol=1e-11)
        worst = max(worst, maximum(abs.(actual .- expected)))
    end
    return worst
end

function validate_ifc_samples(s, h)
    worst = 0.0
    p = length(h.csp_ics)
    actual = Array(s.VP)
    for a in unique([0, div(p, 2), p - 1])
        expected = 0.0
        for b in 0:(p - 1)
            k, l = Int(h.csp_ics[b + 1]), Int(h.csp_jcs[b + 1])
            expected += (k == l ? 1.0 : 2.0) * h.Ds[k*h.nao+l+1] * reference_integral(h, a, b)
        end
        @assert isapprox(actual[a + 1], expected; rtol=1e-10, atol=1e-11)
        worst = max(worst, abs(actual[a + 1] - expected))
    end
    return worst
end

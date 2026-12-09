#!/usr/bin/env julia

using CUDA
using LinearAlgebra
using Printf

include("OpenFMOStaticMixed.jl")
using .OpenFMOStaticMixed

CUDA.allowscalar(false)

const STATIC_MIXED_THREADS = 128
const BOYS_LOW_LIMIT = 36.0

function read_meta(dir)
    result = Dict{String,String}()
    for line in eachline(joinpath(dir, "meta.txt"))
        isempty(strip(line)) && continue
        key, value = split(line, '='; limit=2)
        result[key] = value
    end
    return result
end

meta_i(meta, key) = parse(Int, meta[key])
meta_f(meta, key) = parse(Float64, meta[key])

function read_raw(::Type{T}, dir, name) where {T}
    path = joinpath(dir, name * ".bin")
    nbytes = filesize(path)
    nbytes % sizeof(T) == 0 ||
        error("$path has an invalid byte count for $T")
    values = Vector{T}(undef, nbytes ÷ sizeof(T))
    open(path, "r") do io
        read!(io, values)
    end
    return values
end

packed_host(i, j) = ((i * i + i) >> 1) + j
flat_host(i, j, n) = i * n + j

"""Enumerate all s/s pair combinations, without screening or batching."""
function build_static_worklists(leading_cs_pair)
    pair_first = Int(leading_cs_pair[1])
    pair_stop = Int(leading_cs_pair[2])
    npairs = pair_stop - pair_first
    npairs > 0 || error("at least one s/s shell pair is required")

    direct_ij = Int32[]
    direct_kl = Int32[]
    for ijcs in pair_first:(pair_stop - 1)
        for klcs in pair_first:ijcs
            push!(direct_ij, Int32(ijcs))
            push!(direct_kl, Int32(klcs))
        end
    end

    ifc_ij = Int32[]
    ifc_kl = Int32[]
    for ijcs in pair_first:(pair_stop - 1)
        for klcs in pair_first:(pair_stop - 1)
            push!(ifc_ij, Int32(ijcs))
            push!(ifc_kl, Int32(klcs))
        end
    end

    direct = (ijcs=direct_ij, klcs=direct_kl)
    ifc = (ijcs=ifc_ij, klcs=ifc_kl)
    @assert length(direct.ijcs) == npairs * (npairs + 1) ÷ 2
    @assert length(ifc.ijcs) == npairs * npairs
    return direct, ifc
end

"""Validate metadata bounds and prove that the active low-only helper is safe."""
function validate_low_path(
    label, work, csp_leading_ps_pair, csp_ics, csp_jcs, shel_atm,
    atom_x, atom_y, atom_z, psp_zeta, psp_xiza,
)
    max_t = -Inf
    product_count = 0
    for q in eachindex(work.ijcs)
        ijcs = Int(work.ijcs[q])
        klcs = Int(work.klcs[q])
        ics = Int(csp_ics[ijcs + 1])
        jcs = Int(csp_jcs[ijcs + 1])
        kcs = Int(csp_ics[klcs + 1])
        lcs = Int(csp_jcs[klcs + 1])
        iat = Int(shel_atm[ics + 1])
        jat = Int(shel_atm[jcs + 1])
        kat = Int(shel_atm[kcs + 1])
        lat = Int(shel_atm[lcs + 1])

        ax, ay, az = atom_x[iat + 1], atom_y[iat + 1], atom_z[iat + 1]
        bax = atom_x[jat + 1] - ax
        bay = atom_y[jat + 1] - ay
        baz = atom_z[jat + 1] - az
        cx, cy, cz = atom_x[kat + 1], atom_y[kat + 1], atom_z[kat + 1]
        dcx = atom_x[lat + 1] - cx
        dcy = atom_y[lat + 1] - cy
        dcz = atom_z[lat + 1] - cz
        acx, acy, acz = ax - cx, ay - cy, az - cz

        ij_begin = Int(csp_leading_ps_pair[ijcs + 1])
        ij_stop = Int(csp_leading_ps_pair[ijcs + 2])
        kl_begin = Int(csp_leading_ps_pair[klcs + 1])
        kl_stop = Int(csp_leading_ps_pair[klcs + 2])
        ij_stop - ij_begin == 9 || error(
            "$label shell pair $ijcs does not contain nine primitive pairs",
        )
        kl_stop - kl_begin == 9 || error(
            "$label shell pair $klcs does not contain nine primitive pairs",
        )

        for ab in ij_begin:(ij_stop - 1)
            zeta = psp_zeta[ab + 1]
            xiza = psp_xiza[ab + 1]
            pcx = acx + xiza * bax
            pcy = acy + xiza * bay
            pcz = acz + xiza * baz
            for cd in kl_begin:(kl_stop - 1)
                eta = psp_zeta[cd + 1]
                sqrho = sqrt(1.0 / (zeta + eta))
                rho = sqrho * sqrho
                xizc = psp_xiza[cd + 1]
                pqx = pcx - xizc * dcx
                pqy = pcy - xizc * dcy
                pqz = pcz - xizc * dcz
                t = rho * (pqx * pqx + pqy * pqy + pqz * pqz)
                isfinite(t) || error("$label produced a non-finite Boys T")
                max_t = max(max_t, t)
                product_count += 1
            end
        end
    end

    expected = 81 * length(work.ijcs)
    product_count == expected || error(
        "$label visited $product_count products; expected $expected",
    )
    max_t <= BOYS_LOW_LIMIT || error(
        "$label violates the low-only helper contract: max T=$max_t > " *
        "$BOYS_LOW_LIMIT",
    )
    return max_t, product_count
end

device_work(work) = (ijcs=CuArray(work.ijcs), klcs=CuArray(work.klcs))

function packed_density(Ds, nao)
    result = zeros(Float64, nao * (nao + 1) ÷ 2)
    for i in 0:(nao - 1), j in 0:i
        result[packed_host(i, j) + 1] = Ds[flat_host(i, j, nao) + 1]
    end
    return result
end

function run_static_mixed_pipeline(event_dir)
    CUDA.functional() || error("CUDA.jl cannot access a CUDA device")
    meta = read_meta(event_dir)
    get(meta, "kind", "") == "direct_stage" || error(
        "expected one H2/STO-3G direct_stage capture event",
    )

    nao = meta_i(meta, "nao")
    nao == 2 || error("static-mixed workload requires nao=2; got $nao")
    leading_cs_pair = read_raw(Int32, event_dir, "leading_cs_pair")
    csp_leading_ps_pair = read_raw(Int32, event_dir, "csp_leading_ps_pair")
    csp_ics = read_raw(Int32, event_dir, "csp_ics")
    csp_jcs = read_raw(Int32, event_dir, "csp_jcs")
    shel_atm = read_raw(Int32, event_dir, "shel_atm")
    shel_ini = read_raw(Int32, event_dir, "shel_ini")
    atom_x = read_raw(Float64, event_dir, "atom_x")
    atom_y = read_raw(Float64, event_dir, "atom_y")
    atom_z = read_raw(Float64, event_dir, "atom_z")
    psp_zeta = read_raw(Float64, event_dir, "psp_zeta")
    psp_dkps = read_raw(Float64, event_dir, "psp_dkps")
    psp_xiza = read_raw(Float64, event_dir, "psp_xiza")
    Ds = read_raw(Float64, event_dir, "Ds")
    fmt_table = read_raw(Float64, event_dir, "fmt_table")

    direct_host, ifc_host = build_static_worklists(leading_cs_pair)
    direct_max_t, direct_products = validate_low_path(
        "direct", direct_host, csp_leading_ps_pair, csp_ics, csp_jcs,
        shel_atm, atom_x, atom_y, atom_z, psp_zeta, psp_xiza,
    )
    ifc_max_t, ifc_products = validate_low_path(
        "IFC", ifc_host, csp_leading_ps_pair, csp_ics, csp_jcs,
        shel_atm, atom_x, atom_y, atom_z, psp_zeta, psp_xiza,
    )

    direct_work = device_work(direct_host)
    ifc_work = device_work(ifc_host)
    n_direct = length(direct_host.ijcs)
    n_ifc = length(ifc_host.ijcs)
    n2 = nao * nao
    ntri = nao * (nao + 1) ÷ 2

    common_device = (
        csp_leading_ps_pair=CuArray(csp_leading_ps_pair),
        csp_ics=CuArray(csp_ics),
        csp_jcs=CuArray(csp_jcs),
        shel_atm=CuArray(shel_atm),
        shel_ini=CuArray(shel_ini),
        atom_x=CuArray(atom_x), atom_y=CuArray(atom_y), atom_z=CuArray(atom_z),
        psp_zeta=CuArray(psp_zeta),
        psp_dkps=CuArray(psp_dkps),
        psp_xiza=CuArray(psp_xiza),
        fmt_table=CuArray(fmt_table),
        fmt_step=meta_f(meta, "fmt_step"),
        fmt_inv_step=meta_f(meta, "fmt_inv_step"),
        fmt_max_m1=meta_i(meta, "fmt_max_m1"),
    )

    G_b = CUDA.zeros(Float64, Int(n_direct) * n2)
    unused_Gkl = CUDA.zeros(Float64, 0)
    G = CUDA.zeros(Float64, n2)
    direct_data = merge(common_device, (
        nao=nao, x_coef=meta_f(meta, "x_coef"),
        Ds=CuArray(Ds), G_b=G_b,
    ))

    @cuda threads=STATIC_MIXED_THREADS blocks=Int(n_direct) gpu_Gmat_clr!(
        G_b, unused_Gkl, nao, 0,
    )
    synchronize()
    @cuda threads=STATIC_MIXED_THREADS blocks=cld(Int(n_direct), STATIC_MIXED_THREADS) gpu_twoint_direct_ssss_static_mixed!(
        direct_data, direct_work, n_direct,
    )
    synchronize()
    @cuda threads=STATIC_MIXED_THREADS blocks=Int(n_direct) gpu_Gmat_add!(
        G, G_b, nao,
    )
    synchronize()

    V = CUDA.zeros(Float64, ntri)
    VP = CUDA.zeros(Float64, ntri)
    ifc_data = (
        csp_leading_ps_pair_frg=common_device.csp_leading_ps_pair,
        csp_ics_frg=common_device.csp_ics,
        csp_jcs_frg=common_device.csp_jcs,
        shel_atm_frg=common_device.shel_atm,
        shel_ini_frg=common_device.shel_ini,
        atom_x_frg=common_device.atom_x,
        atom_y_frg=common_device.atom_y,
        atom_z_frg=common_device.atom_z,
        psp_zeta_frg=common_device.psp_zeta,
        psp_dkps_frg=common_device.psp_dkps,
        psp_xiza_frg=common_device.psp_xiza,
        csp_leading_ps_pair_mon=common_device.csp_leading_ps_pair,
        csp_ics_mon=common_device.csp_ics,
        csp_jcs_mon=common_device.csp_jcs,
        shel_atm_mon=common_device.shel_atm,
        shel_ini_mon=common_device.shel_ini,
        atom_x_mon=common_device.atom_x,
        atom_y_mon=common_device.atom_y,
        atom_z_mon=common_device.atom_z,
        psp_zeta_mon=common_device.psp_zeta,
        psp_dkps_mon=common_device.psp_dkps,
        psp_xiza_mon=common_device.psp_xiza,
        D_mon=CuArray(packed_density(Ds, nao)),
        V_frg=V,
        fmt_table=common_device.fmt_table,
        fmt_step=common_device.fmt_step,
        fmt_inv_step=common_device.fmt_inv_step,
        fmt_max_m1=common_device.fmt_max_m1,
    )

    @cuda threads=STATIC_MIXED_THREADS blocks=1 gpu_ifc4c_ClearVfrg!(nao, V)
    synchronize()
    @cuda threads=STATIC_MIXED_THREADS blocks=cld(Int(n_ifc), STATIC_MIXED_THREADS) gpu_ifc4c_os_ssss_static_mixed!(
        ifc_data, ifc_work, n_ifc,
    )
    synchronize()
    @cuda threads=STATIC_MIXED_THREADS blocks=1 gpu_ifc4c_PsumVfrg!(
        nao, V, VP,
    )
    synchronize()

    @printf("Static-mixed low-only OpenFMO characterization workload\n")
    @printf("  direct: %d quartets, %d products, max T=%.8f\n",
            n_direct, direct_products, direct_max_t)
    @printf("  IFC:    %d quartets, %d products, max T=%.8f\n",
            n_ifc, ifc_products, ifc_max_t)
    @printf("  ||G||_2  = %.12e\n", norm(Array(G)))
    @printf("  ||VP||_2 = %.12e\n", norm(Array(VP)))
    return (G=Array(G), VP=Array(VP))
end

function usage()
    println(stderr, "usage: julia run_static_mixed_pipeline.jl DIRECT_EVENT_DIR")
    println(stderr, "DIRECT_EVENT_DIR must be an H2/STO-3G direct_stage capture.")
end

if abspath(PROGRAM_FILE) == @__FILE__
    if length(ARGS) != 1 || ARGS[1] in ("-h", "--help")
        usage()
        exit(length(ARGS) == 1 ? 0 : 2)
    end
    run_static_mixed_pipeline(abspath(ARGS[1]))
end

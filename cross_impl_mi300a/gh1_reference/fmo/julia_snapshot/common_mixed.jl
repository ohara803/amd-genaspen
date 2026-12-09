# OpenFMO indices remain zero based until the final Julia array access.
@inline function get0(a, i)
    return @inbounds a[Int(i) + 1]
end

@inline function set0!(a, i, x)
    @inbounds a[Int(i) + 1] = x
    return nothing
end

@inline function add0!(a, i, x)
    @inbounds a[Int(i) + 1] += x
    return nothing
end

@inline function packed0(i, j)
    i, j = Int(i), Int(j)
    return div(i * i + i, 2) + j
end

@inline function flat0(i, j, n)
    return Int(i) * Int(n) + Int(j)
end

# Low-path specialization of the m=0 OpenFMO gpu_fmt helper.  The executable
# pipeline validates T <= 36 for every primitive product before launching a
# GPU kernel, so the active kernel source contains only the table path.
@inline function gpu_boys0_mixed(
    fmt_table, step, inv_step, max_m1, t, coefficient,
)
    ts = trunc(Int, 0.5 + t * inv_step)
    d = Float64(ts) * step - t
    pos = ts * Int(max_m1)
    f0 = get0(fmt_table, pos)
    f1 = get0(fmt_table, pos + 1)
    f2 = get0(fmt_table, pos + 2)
    f3 = get0(fmt_table, pos + 3)
    return coefficient * (
        ((f3 * (1.0 / 6.0) * d + f2 * 0.5) * d + f1) * d + f0
    )

    # High-T asymptotic path retained for provenance, but deliberately not
    # compiled in this fixed low-T characterization variant:
    #
    # t_inv = 0.5 / t
    # return coefficient * sqrt((pi * 0.5) * t_inv)
end

# OpenFMO's primitive contraction with pair counts supplied by the shell-pair
# metadata.  Unlike static-low, the loop bounds are not hard-coded here.
@inline function gpu_twoint_core_ssss_static_mixed(
    nijps, ijps0, zeta_ab, dkab, xiza_ab, bax, bay, baz,
    nklps, klps0, eta_cd, dkcd, xizc_cd, dcx, dcy, dcz,
    acx, acy, acz, fmt_table, fmt_step, fmt_inv_step, fmt_max_m1,
)
    nijps, ijps0 = Int(nijps), Int(ijps0)
    nklps, klps0 = Int(nklps), Int(klps0)
    ssss = 0.0
    for ijps in 0:(nijps - 1)
        ab = ijps0 + ijps
        zeta = get0(zeta_ab, ab)
        dkab_value = get0(dkab, ab)
        xiza = get0(xiza_ab, ab)
        pcx = acx + xiza * bax
        pcy = acy + xiza * bay
        pcz = acz + xiza * baz

        for klps in 0:(nklps - 1)
            cd = klps0 + klps
            eta = get0(eta_cd, cd)
            dk = dkab_value * get0(dkcd, cd)
            sqrho = sqrt(1.0 / (zeta + eta))
            coefficient = sqrho * dk
            rho = sqrho * sqrho
            xizc = get0(xizc_cd, cd)
            pqx = pcx - xizc * dcx
            pqy = pcy - xizc * dcy
            pqz = pcz - xizc * dcz
            t = rho * (pqx * pqx + pqy * pqy + pqz * pqz)
            ssss += gpu_boys0_mixed(
                fmt_table, fmt_step, fmt_inv_step, fmt_max_m1, t,
                coefficient,
            )
        end
    end
    return ssss
end

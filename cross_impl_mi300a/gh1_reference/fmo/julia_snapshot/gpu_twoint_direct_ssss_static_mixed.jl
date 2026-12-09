# Static ownership replaces only OpenFMO's dynamic work queues.  Each useful
# thread owns one already-accepted quartet; no Schwarz or ERI screening is
# present.  Pair counts, symmetry logic, integral core, and six G updates use
# the production equations.
function gpu_twoint_direct_ssss_static_mixed!(d, w, nquartets)
    nquartets, nao = Int(nquartets), Int(d.nao)
    q0 = (Int(blockIdx().x) - 1) * blockDim().x + threadIdx().x - 1
    if q0 < nquartets
        ijcs = get0(w.ijcs, q0)
        klcs = get0(w.klcs, q0)
        ijps0 = get0(d.csp_leading_ps_pair, ijcs)
        nijps = get0(d.csp_leading_ps_pair, ijcs + 1) - ijps0
        klps0 = get0(d.csp_leading_ps_pair, klcs)
        nklps = get0(d.csp_leading_ps_pair, klcs + 1) - klps0

        ics = get0(d.csp_ics, ijcs)
        jcs = get0(d.csp_jcs, ijcs)
        kcs = get0(d.csp_ics, klcs)
        lcs = get0(d.csp_jcs, klcs)
        iat = get0(d.shel_atm, ics)
        jat = get0(d.shel_atm, jcs)
        kat = get0(d.shel_atm, kcs)
        lat = get0(d.shel_atm, lcs)
        iao = get0(d.shel_ini, ics)
        jao = get0(d.shel_ini, jcs)
        kao = get0(d.shel_ini, kcs)
        lao = get0(d.shel_ini, lcs)

        ax = get0(d.atom_x, iat)
        ay = get0(d.atom_y, iat)
        az = get0(d.atom_z, iat)
        bax = get0(d.atom_x, jat) - ax
        bay = get0(d.atom_y, jat) - ay
        baz = get0(d.atom_z, jat) - az
        cx = get0(d.atom_x, kat)
        cy = get0(d.atom_y, kat)
        cz = get0(d.atom_z, kat)
        dcx = get0(d.atom_x, lat) - cx
        dcy = get0(d.atom_y, lat) - cy
        dcz = get0(d.atom_z, lat) - cz
        acx = ax - cx
        acy = ay - cy
        acz = az - cz

        ssss = gpu_twoint_core_ssss_static_mixed(
            nijps, ijps0, d.psp_zeta, d.psp_dkps, d.psp_xiza,
            bax, bay, baz,
            nklps, klps0, d.psp_zeta, d.psp_dkps, d.psp_xiza,
            dcx, dcy, dcz, acx, acy, acz,
            d.fmt_table, d.fmt_step, d.fmt_inv_step, d.fmt_max_m1,
        )

        ijao = packed0(iao, jao)
        klao = packed0(kao, lao)
        coefficient = 1.0
        if iao == jao
            coefficient *= 0.5
        end
        if kao == lao
            coefficient *= 0.5
        end
        if ijao == klao
            coefficient *= 0.5
        end
        x = coefficient * ssss
        x4 = 4.0 * x
        x *= -d.x_coef

        ij = flat0(iao, jao, nao)
        ik = flat0(iao, kao, nao)
        il = flat0(iao, lao, nao)
        jk = flat0(jao, kao, nao)
        jl = flat0(jao, lao, nao)
        kl = flat0(kao, lao, nao)
        gbase = q0 * nao * nao

        add0!(d.G_b, gbase + ik, x * get0(d.Ds, jl))
        add0!(d.G_b, gbase + il, x * get0(d.Ds, jk))
        add0!(d.G_b, gbase + jk, x * get0(d.Ds, il))
        add0!(d.G_b, gbase + jl, x * get0(d.Ds, ik))
        add0!(d.G_b, gbase + kl, x4 * get0(d.Ds, ij))
        add0!(d.G_b, gbase + ij, x4 * get0(d.Ds, kl))
    end
    return nothing
end

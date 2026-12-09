# IFC counterpart of the fixed accepted-quartet schedule.  The production
# density coefficient is computed from AO equality instead of being supplied
# as a precomputed worklist value.  Atomic accumulation is required because
# static quartet ownership replaces OpenFMO's block reduction.
function gpu_ifc4c_os_ssss_static_mixed!(d, w, nquartets)
    nquartets = Int(nquartets)
    q0 = (Int(blockIdx().x) - 1) * blockDim().x + threadIdx().x - 1
    if q0 < nquartets
        ijcs = get0(w.ijcs, q0)
        klcs = get0(w.klcs, q0)
        ijps0 = get0(d.csp_leading_ps_pair_frg, ijcs)
        nijps = get0(d.csp_leading_ps_pair_frg, ijcs + 1) - ijps0
        klps0 = get0(d.csp_leading_ps_pair_mon, klcs)
        nklps = get0(d.csp_leading_ps_pair_mon, klcs + 1) - klps0

        ics = get0(d.csp_ics_frg, ijcs)
        jcs = get0(d.csp_jcs_frg, ijcs)
        kcs = get0(d.csp_ics_mon, klcs)
        lcs = get0(d.csp_jcs_mon, klcs)
        iat = get0(d.shel_atm_frg, ics)
        jat = get0(d.shel_atm_frg, jcs)
        kat = get0(d.shel_atm_mon, kcs)
        lat = get0(d.shel_atm_mon, lcs)
        iao = get0(d.shel_ini_frg, ics)
        jao = get0(d.shel_ini_frg, jcs)
        kao = get0(d.shel_ini_mon, kcs)
        lao = get0(d.shel_ini_mon, lcs)

        ax = get0(d.atom_x_frg, iat)
        ay = get0(d.atom_y_frg, iat)
        az = get0(d.atom_z_frg, iat)
        bax = get0(d.atom_x_frg, jat) - ax
        bay = get0(d.atom_y_frg, jat) - ay
        baz = get0(d.atom_z_frg, jat) - az
        cx = get0(d.atom_x_mon, kat)
        cy = get0(d.atom_y_mon, kat)
        cz = get0(d.atom_z_mon, kat)
        dcx = get0(d.atom_x_mon, lat) - cx
        dcy = get0(d.atom_y_mon, lat) - cy
        dcz = get0(d.atom_z_mon, lat) - cz
        acx = ax - cx
        acy = ay - cy
        acz = az - cz

        ssss = gpu_twoint_core_ssss_static_mixed(
            nijps, ijps0,
            d.psp_zeta_frg, d.psp_dkps_frg, d.psp_xiza_frg,
            bax, bay, baz,
            nklps, klps0,
            d.psp_zeta_mon, d.psp_dkps_mon, d.psp_xiza_mon,
            dcx, dcy, dcz, acx, acy, acz,
            d.fmt_table, d.fmt_step, d.fmt_inv_step, d.fmt_max_m1,
        )

        coefficient = ifelse(kao == lao, 1.0, 2.0)
        kl = packed0(kao, lao)
        ij = packed0(iao, jao)
        contribution = coefficient * get0(d.D_mon, kl) * ssss
        CUDA.atomic_add!(pointer(d.V_frg, ij + 1), contribution)
    end
    return nothing
end

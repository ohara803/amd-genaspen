#include "static_mixed.cuh"

__global__ void gpu_ifc4c_os_ssss_static_mixed(
    StaticMixedIFCData d, StaticMixedIFCWork w, int64_t nquartets) {
    const int64_t q =
        (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= nquartets) return;

    const int32_t ijcs = w.ijcs[q];
    const int32_t klcs = w.klcs[q];
    const int32_t ijps0 = d.csp_leading_ps_pair_frg[ijcs];
    const int32_t nijps = d.csp_leading_ps_pair_frg[ijcs + 1] - ijps0;
    const int32_t klps0 = d.csp_leading_ps_pair_mon[klcs];
    const int32_t nklps = d.csp_leading_ps_pair_mon[klcs + 1] - klps0;

    const int32_t ics = d.csp_ics_frg[ijcs];
    const int32_t jcs = d.csp_jcs_frg[ijcs];
    const int32_t kcs = d.csp_ics_mon[klcs];
    const int32_t lcs = d.csp_jcs_mon[klcs];
    const int32_t iat = d.shel_atm_frg[ics];
    const int32_t jat = d.shel_atm_frg[jcs];
    const int32_t kat = d.shel_atm_mon[kcs];
    const int32_t lat = d.shel_atm_mon[lcs];
    const int32_t iao = d.shel_ini_frg[ics];
    const int32_t jao = d.shel_ini_frg[jcs];
    const int32_t kao = d.shel_ini_mon[kcs];
    const int32_t lao = d.shel_ini_mon[lcs];

    const double ax = d.atom_x_frg[iat];
    const double ay = d.atom_y_frg[iat];
    const double az = d.atom_z_frg[iat];
    const double bax = d.atom_x_frg[jat] - ax;
    const double bay = d.atom_y_frg[jat] - ay;
    const double baz = d.atom_z_frg[jat] - az;
    const double cx = d.atom_x_mon[kat];
    const double cy = d.atom_y_mon[kat];
    const double cz = d.atom_z_mon[kat];
    const double dcx = d.atom_x_mon[lat] - cx;
    const double dcy = d.atom_y_mon[lat] - cy;
    const double dcz = d.atom_z_mon[lat] - cz;
    const double acx = ax - cx;
    const double acy = ay - cy;
    const double acz = az - cz;

    const double ssss = gpu_twoint_core_ssss_static_mixed(
        nijps, ijps0,
        d.psp_zeta_frg, d.psp_dkps_frg, d.psp_xiza_frg,
        bax, bay, baz,
        nklps, klps0,
        d.psp_zeta_mon, d.psp_dkps_mon, d.psp_xiza_mon,
        dcx, dcy, dcz, acx, acy, acz,
        d.fmt_table, d.fmt_step, d.fmt_inv_step, d.fmt_max_m1);

    const double coefficient = (kao == lao) ? 1.0 : 2.0;
    const int64_t kl = packed0(kao, lao);
    const int64_t ij = packed0(iao, jao);
    const double contribution = coefficient * d.D_mon[kl] * ssss;
    atomicAdd(&d.V_frg[ij], contribution);
}

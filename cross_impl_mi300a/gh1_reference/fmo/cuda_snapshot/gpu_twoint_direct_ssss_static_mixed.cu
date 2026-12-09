#include "static_mixed.cuh"

// Static ownership removes screening and the dynamic work queue only.  Pair
// counts, symmetry decisions, the integral core, and all six G updates retain
// the OpenFMO equations used by the Julia static-mixed counterpart.
__global__ void gpu_twoint_direct_ssss_static_mixed(
    StaticMixedDirectData d, StaticMixedDirectWork w, int64_t nquartets) {
    const int64_t q =
        (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= nquartets) return;

    const int32_t ijcs = w.ijcs[q];
    const int32_t klcs = w.klcs[q];
    const int32_t ijps0 = d.csp_leading_ps_pair[ijcs];
    const int32_t nijps = d.csp_leading_ps_pair[ijcs + 1] - ijps0;
    const int32_t klps0 = d.csp_leading_ps_pair[klcs];
    const int32_t nklps = d.csp_leading_ps_pair[klcs + 1] - klps0;

    const int32_t ics = d.csp_ics[ijcs];
    const int32_t jcs = d.csp_jcs[ijcs];
    const int32_t kcs = d.csp_ics[klcs];
    const int32_t lcs = d.csp_jcs[klcs];
    const int32_t iat = d.shel_atm[ics];
    const int32_t jat = d.shel_atm[jcs];
    const int32_t kat = d.shel_atm[kcs];
    const int32_t lat = d.shel_atm[lcs];
    const int32_t iao = d.shel_ini[ics];
    const int32_t jao = d.shel_ini[jcs];
    const int32_t kao = d.shel_ini[kcs];
    const int32_t lao = d.shel_ini[lcs];

    const double ax = d.atom_x[iat];
    const double ay = d.atom_y[iat];
    const double az = d.atom_z[iat];
    const double bax = d.atom_x[jat] - ax;
    const double bay = d.atom_y[jat] - ay;
    const double baz = d.atom_z[jat] - az;
    const double cx = d.atom_x[kat];
    const double cy = d.atom_y[kat];
    const double cz = d.atom_z[kat];
    const double dcx = d.atom_x[lat] - cx;
    const double dcy = d.atom_y[lat] - cy;
    const double dcz = d.atom_z[lat] - cz;
    const double acx = ax - cx;
    const double acy = ay - cy;
    const double acz = az - cz;

    const double ssss = gpu_twoint_core_ssss_static_mixed(
        nijps, ijps0, d.psp_zeta, d.psp_dkps, d.psp_xiza,
        bax, bay, baz,
        nklps, klps0, d.psp_zeta, d.psp_dkps, d.psp_xiza,
        dcx, dcy, dcz, acx, acy, acz,
        d.fmt_table, d.fmt_step, d.fmt_inv_step, d.fmt_max_m1);

    const int64_t ijao = packed0(iao, jao);
    const int64_t klao = packed0(kao, lao);
    double symmetry = 1.0;
    if (iao == jao) symmetry *= 0.5;
    if (kao == lao) symmetry *= 0.5;
    if (ijao == klao) symmetry *= 0.5;
    double x = symmetry * ssss;
    const double x4 = 4.0 * x;
    x *= -d.x_coef;

    const int64_t ij = flat0(iao, jao, d.nao);
    const int64_t ik = flat0(iao, kao, d.nao);
    const int64_t il = flat0(iao, lao, d.nao);
    const int64_t jk = flat0(jao, kao, d.nao);
    const int64_t jl = flat0(jao, lao, d.nao);
    const int64_t kl = flat0(kao, lao, d.nao);
    const int64_t gbase = q * d.nao * d.nao;

    d.G_b[gbase + ik] += x * d.Ds[jl];
    d.G_b[gbase + il] += x * d.Ds[jk];
    d.G_b[gbase + jk] += x * d.Ds[il];
    d.G_b[gbase + jl] += x * d.Ds[ik];
    d.G_b[gbase + kl] += x4 * d.Ds[ij];
    d.G_b[gbase + ij] += x4 * d.Ds[kl];
}

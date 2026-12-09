#pragma once

#include <cuda_runtime.h>
#include <stdint.h>

struct StaticMixedDirectWork {
    const int32_t *ijcs;
    const int32_t *klcs;
};

struct StaticMixedDirectData {
    int64_t nao;
    double x_coef;
    const int32_t *csp_leading_ps_pair;
    const int32_t *csp_ics;
    const int32_t *csp_jcs;
    const int32_t *shel_atm;
    const int32_t *shel_ini;
    const double *atom_x;
    const double *atom_y;
    const double *atom_z;
    const double *psp_zeta;
    const double *psp_dkps;
    const double *psp_xiza;
    const double *fmt_table;
    double fmt_step;
    double fmt_inv_step;
    int64_t fmt_max_m1;
    const double *Ds;
    double *G_b;
};

struct StaticMixedIFCWork {
    const int32_t *ijcs;
    const int32_t *klcs;
};

struct StaticMixedIFCData {
    const int32_t *csp_leading_ps_pair_frg;
    const int32_t *csp_ics_frg;
    const int32_t *csp_jcs_frg;
    const int32_t *shel_atm_frg;
    const int32_t *shel_ini_frg;
    const double *atom_x_frg;
    const double *atom_y_frg;
    const double *atom_z_frg;
    const double *psp_zeta_frg;
    const double *psp_dkps_frg;
    const double *psp_xiza_frg;

    const int32_t *csp_leading_ps_pair_mon;
    const int32_t *csp_ics_mon;
    const int32_t *csp_jcs_mon;
    const int32_t *shel_atm_mon;
    const int32_t *shel_ini_mon;
    const double *atom_x_mon;
    const double *atom_y_mon;
    const double *atom_z_mon;
    const double *psp_zeta_mon;
    const double *psp_dkps_mon;
    const double *psp_xiza_mon;

    const double *D_mon;
    double *V_frg;
    const double *fmt_table;
    double fmt_step;
    double fmt_inv_step;
    int64_t fmt_max_m1;
};

// Match Julia Int address arithmetic; metadata arrays remain int32_t.
__device__ __forceinline__ int64_t packed0(int64_t i, int64_t j) {
    return ((i * i + i) >> 1) + j;
}

__device__ __forceinline__ int64_t flat0(int64_t i, int64_t j, int64_t n) {
    return i * n + j;
}

// Active low-T table path.  The fixed input is validated on the host before
// launch.  The production high-T expression is kept as inactive provenance:
//   const double t_inv = 0.5 / t;
//   return coefficient * sqrt((M_PI * 0.5) * t_inv);
__device__ __forceinline__ double gpu_boys0_static_mixed(
    const double *fmt_table, double step, double inv_step, int64_t max_m1,
    double t, double coefficient) {
    const int64_t ts = (int64_t)trunc(0.5 + t * inv_step);
    const double d = (double)ts * step - t;
    const int64_t pos = ts * max_m1;
    const double f0 = fmt_table[pos];
    const double f1 = fmt_table[pos + 1];
    const double f2 = fmt_table[pos + 2];
    const double f3 = fmt_table[pos + 3];
    return coefficient *
        (((f3 * (1.0 / 6.0) * d + f2 * 0.5) * d + f1) * d + f0);
}

__device__ __forceinline__ double gpu_twoint_core_ssss_static_mixed(
    int64_t nijps, int64_t ijps0, const double *zeta_ab,
    const double *dkab, const double *xiza_ab,
    double bax, double bay, double baz,
    int64_t nklps, int64_t klps0, const double *eta_cd,
    const double *dkcd, const double *xizc_cd,
    double dcx, double dcy, double dcz,
    double acx, double acy, double acz, const double *fmt_table,
    double fmt_step, double fmt_inv_step, int64_t fmt_max_m1) {
    double ssss = 0.0;
    for (int64_t ijps = 0; ijps < nijps; ++ijps) {
        const int64_t ab = ijps0 + ijps;
        const double zeta = zeta_ab[ab];
        const double dkab_value = dkab[ab];
        const double xiza = xiza_ab[ab];
        const double pcx = acx + xiza * bax;
        const double pcy = acy + xiza * bay;
        const double pcz = acz + xiza * baz;

        for (int64_t klps = 0; klps < nklps; ++klps) {
            const int64_t cd = klps0 + klps;
            const double eta = eta_cd[cd];
            const double dk = dkab_value * dkcd[cd];
            const double sqrho = sqrt(1.0 / (zeta + eta));
            const double coefficient = sqrho * dk;
            const double rho = sqrho * sqrho;
            const double xizc = xizc_cd[cd];
            const double pqx = pcx - xizc * dcx;
            const double pqy = pcy - xizc * dcy;
            const double pqz = pcz - xizc * dcz;
            const double t = rho *
                (pqx * pqx + pqy * pqy + pqz * pqz);
            ssss += gpu_boys0_static_mixed(
                fmt_table, fmt_step, fmt_inv_step, fmt_max_m1, t,
                coefficient);
        }
    }
    return ssss;
}

// One translation unit for the six real kernels, never the analysis adapters.
#include "gpu_Gmat_clr.cu"
#include "gpu_twoint_direct_ssss_static_mixed.cu"
#include "gpu_Gmat_add.cu"
#include "gpu_ifc4c_ClearVfrg.cu"
#include "gpu_ifc4c_os_ssss_static_mixed.cu"
#include "gpu_ifc4c_PsumVfrg.cu"

cudaError_t launch_static_mixed_kernel(
    int kernel, StaticMixedDirectData direct, StaticMixedDirectWork dw,
    int64_t nd, StaticMixedIFCData ifc, StaticMixedIFCWork iw, int64_t ni,
    double *G, double *VP, cudaStream_t stream = 0) {
    const unsigned nt = 128;
    switch (kernel) {
    case 0: gpu_Gmat_clr<<<(unsigned)nd,nt,0,stream>>>(direct.G_b,nullptr,direct.nao,0); break;
    case 1: gpu_twoint_direct_ssss_static_mixed<<<(unsigned)((nd+nt-1)/nt),nt,0,stream>>>(direct,dw,nd); break;
    case 2: gpu_Gmat_add<<<(unsigned)nd,nt,0,stream>>>(G,direct.G_b,direct.nao); break;
    case 3: gpu_ifc4c_ClearVfrg<<<1,nt,0,stream>>>(direct.nao,ifc.V_frg); break;
    case 4: gpu_ifc4c_os_ssss_static_mixed<<<(unsigned)((ni+nt-1)/nt),nt,0,stream>>>(ifc,iw,ni); break;
    case 5: gpu_ifc4c_PsumVfrg<<<1,nt,0,stream>>>(direct.nao,ifc.V_frg,VP); break;
    default: return cudaErrorInvalidValue;
    }
    // Future high-only launch alternatives remain inactive. They require a
    // separately validated high-T workload and must replace, not add to, low.
    // gpu_twoint_direct_ssss_static_high<<<...>>>(...);
    // gpu_ifc4c_os_ssss_static_high<<<...>>>(...);
    return cudaGetLastError();
}

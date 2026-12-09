// Native CUDA execution and event timing. Inputs are binary exports of the
// fixed nonbatch host generator; no Julia GPU kernel is used by this program.
#include "static_mixed_pipeline.cu"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

#define CHECK(call) do { cudaError_t e=(call); if(e!=cudaSuccess) throw std::runtime_error(std::string(#call)+": "+cudaGetErrorString(e)); } while(0)
const char* names[]={"gmat_clr","direct","gmat_add","ifc_clear","ifc","ifc_psum"};

std::string query(const char* command) {
    FILE* f=popen(command,"r");if(!f)throw std::runtime_error("popen failed");
    std::string s;char b[4096];while(fgets(b,sizeof(b),f))s+=b;
    if(pclose(f)!=0)throw std::runtime_error("nvidia-smi failed");return s;
}
double temperature(){return std::stod(query("nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader,nounits"));}
void exclusive(){
    std::istringstream s(query("nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader,nounits"));
    long pid;while(s>>pid)if(pid!=getpid())throw std::runtime_error("Other GPU compute process present: "+std::to_string(pid));
}
double thermal_gate(double baseline){
    int stable=0;
    for(int t=0;t<180;++t){
        double v=temperature();stable=v<=baseline+3?stable+1:0;
        std::cout<<"[THERMAL] wait="<<t<<" temperature="<<v<<" baseline="<<baseline<<std::endl;
        if(stable>=2)return v;
        std::this_thread::sleep_for(std::chrono::seconds(1));
    }throw std::runtime_error("thermal gate timeout");
}
template<class T> std::vector<T> read_array(const std::string& dir,const std::string& name){
    std::ifstream f(dir+"/"+name+".bin",std::ios::binary|std::ios::ate);
    if(!f)throw std::runtime_error("missing input "+name);
    auto bytes=f.tellg();if(bytes<0 || size_t(bytes)%sizeof(T))throw std::runtime_error("invalid input size");
    std::vector<T> v(size_t(bytes)/sizeof(T));f.seekg(0);f.read(reinterpret_cast<char*>(v.data()),bytes);
    if(!f)throw std::runtime_error("short input "+name);return v;
}
struct Allocation {
    std::vector<void*> pointers;
    ~Allocation(){for(void* p:pointers)cudaFree(p);}
    template<class T>T* zeros(size_t n){
        T* p=nullptr;CHECK(cudaMalloc(&p,n*sizeof(T)));pointers.push_back(p);CHECK(cudaMemset(p,0,n*sizeof(T)));return p;
    }
    template<class T>T* upload(const std::vector<T>& v){
        T* p=zeros<T>(v.size());CHECK(cudaMemcpy(p,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice));return p;
    }
};
struct State {
    Allocation allocation;
    int64_t n,p,nd,ni;size_t bytes,gb_bytes;
    StaticMixedDirectData d{};StaticMixedDirectWork dw{};
    StaticMixedIFCData f{};StaticMixedIFCWork iw{};
    double *G,*VP,*saved_v;std::string directory;
    explicit State(const std::string& dir):directory(dir){
        std::map<std::string,double> meta;std::ifstream m(dir+"/meta.txt");std::string line;
        while(std::getline(m,line)){auto pos=line.find('=');meta[line.substr(0,pos)]=std::stod(line.substr(pos+1));}
        n=meta.at("N");p=meta.at("P");nd=meta.at("Q");ni=meta.at("I");
        if(n<2 || n>100 || p!=n*(n+1)/2 || nd!=p*(p+1)/2 || ni!=p*p || !(meta.at("low_T_bound")<=36))
            throw std::runtime_error("invalid fixed workload metadata");
        gb_bytes=size_t(nd)*n*n*sizeof(double);
        // Conservative extra allowance covers every small input, worklist and replay buffer.
        bytes=gb_bytes+size_t(nd+ni)*8+size_t(p)*1024+size_t(16)*1024*1024;
        size_t free,total;CHECK(cudaMemGetInfo(&free,&total));
        std::cout<<"[PREFLIGHT] N="<<n<<" G_b_bytes="<<gb_bytes<<" required_bound="<<bytes<<" free="<<free<<std::endl;
        if(bytes+(size_t(1)<<30)>free)throw std::runtime_error("less than 1 GiB memory reserve");
        auto ints=[&](const char* k){return allocation.upload(read_array<int32_t>(dir,k));};
        auto doubles=[&](const char* k){return allocation.upload(read_array<double>(dir,k));};
        d.nao=n;d.x_coef=meta.at("x_coef");d.fmt_step=meta.at("fmt_step");
        d.fmt_inv_step=meta.at("fmt_inv_step");d.fmt_max_m1=meta.at("fmt_max_m1");
        d.csp_leading_ps_pair=ints("csp_leading_ps_pair");d.csp_ics=ints("csp_ics");d.csp_jcs=ints("csp_jcs");
        d.shel_atm=ints("shel_atm");d.shel_ini=ints("shel_ini");
        d.atom_x=doubles("atom_x");d.atom_y=doubles("atom_y");d.atom_z=doubles("atom_z");
        d.psp_zeta=doubles("psp_zeta");d.psp_dkps=doubles("psp_dkps");d.psp_xiza=doubles("psp_xiza");
        d.fmt_table=doubles("fmt_table");d.Ds=doubles("Ds");d.G_b=allocation.zeros<double>(size_t(nd)*n*n);
        dw={ints("direct_ijcs"),ints("direct_klcs")};iw={ints("ifc_ijcs"),ints("ifc_klcs")};
        f.csp_leading_ps_pair_frg=f.csp_leading_ps_pair_mon=d.csp_leading_ps_pair;
        f.csp_ics_frg=f.csp_ics_mon=d.csp_ics;f.csp_jcs_frg=f.csp_jcs_mon=d.csp_jcs;
        f.shel_atm_frg=f.shel_atm_mon=d.shel_atm;f.shel_ini_frg=f.shel_ini_mon=d.shel_ini;
        f.atom_x_frg=f.atom_x_mon=d.atom_x;f.atom_y_frg=f.atom_y_mon=d.atom_y;f.atom_z_frg=f.atom_z_mon=d.atom_z;
        f.psp_zeta_frg=f.psp_zeta_mon=d.psp_zeta;f.psp_dkps_frg=f.psp_dkps_mon=d.psp_dkps;
        f.psp_xiza_frg=f.psp_xiza_mon=d.psp_xiza;f.fmt_table=d.fmt_table;
        f.fmt_step=d.fmt_step;f.fmt_inv_step=d.fmt_inv_step;f.fmt_max_m1=d.fmt_max_m1;
        f.D_mon=doubles("D_mon");f.V_frg=allocation.zeros<double>(p);
        VP=allocation.zeros<double>(p);saved_v=allocation.zeros<double>(p);G=allocation.zeros<double>(n*n);
        CHECK(cudaDeviceSynchronize());
    }
    void launch(int k){CHECK(launch_static_mixed_kernel(k,d,dw,nd,f,iw,ni,G,VP));}
    void prepare(int k){
        CHECK(cudaMemset(d.G_b,0,gb_bytes));CHECK(cudaMemset(G,0,n*n*8));
        CHECK(cudaMemset(f.V_frg,0,p*8));CHECK(cudaMemset(VP,0,p*8));
        for(int j=0;j<k;++j)launch(j);
        if(k==5)CHECK(cudaMemcpy(saved_v,f.V_frg,p*8,cudaMemcpyDeviceToDevice));
        CHECK(cudaDeviceSynchronize());
    }
    void restore(int k){
        if(k==0 || k==1)CHECK(cudaMemset(d.G_b,0,gb_bytes));
        if(k==3 || k==4)CHECK(cudaMemset(f.V_frg,0,p*8));
        if(k==5){CHECK(cudaMemcpy(f.V_frg,saved_v,p*8,cudaMemcpyDeviceToDevice));CHECK(cudaMemset(VP,0,p*8));}
        CHECK(cudaDeviceSynchronize());
    }
};
double compare(const std::vector<double>& actual,const std::vector<double>& expected){
    if(actual.size()!=expected.size())throw std::runtime_error("reference size mismatch");
    double worst=0;
    for(size_t i=0;i<actual.size();++i){
        double err=std::abs(actual[i]-expected[i]);worst=std::max(worst,err);
        if(!std::isfinite(actual[i]) || err>1e-11+1e-10*std::abs(expected[i]))
            throw std::runtime_error("numerical validation failed at "+std::to_string(i)+" error="+std::to_string(err));
    }return worst;
}
std::vector<double> download(const double* p,size_t n){std::vector<double> v(n);CHECK(cudaMemcpy(v.data(),p,n*8,cudaMemcpyDeviceToHost));return v;}
double validate(State& s,int kernel){
    double worst=0;
    if(kernel==1){
        auto qs=read_array<int64_t>(s.directory,"check_direct_q");auto expected=read_array<double>(s.directory,"check_direct_rows");
        for(size_t j=0;j<qs.size();++j){
            auto actual=download(s.d.G_b+qs[j]*s.n*s.n,s.n*s.n);
            std::vector<double> ref(expected.begin()+j*s.n*s.n,expected.begin()+(j+1)*s.n*s.n);
            worst=std::max(worst,compare(actual,ref));
        }
    }else if(kernel==2){
        auto g=download(s.G,s.n*s.n);
        if(!std::all_of(g.begin(),g.end(),[](double x){return std::isfinite(x);}) ||
            std::all_of(g.begin(),g.end(),[](double x){return x==0;}))throw std::runtime_error("invalid G output");
        if(s.n==4)worst=compare(g,read_array<double>(s.directory,"check_full_G"));
    }else if(kernel==5){
        auto v=download(s.VP,s.p),cleared=download(s.f.V_frg,s.p);
        if(!std::all_of(cleared.begin(),cleared.end(),[](double x){return x==0;}))throw std::runtime_error("V not cleared");
        auto ids=read_array<int64_t>(s.directory,"check_ifc_i");auto expected=read_array<double>(s.directory,"check_ifc_values");
        std::vector<double> selected;for(auto i:ids)selected.push_back(v[i]);worst=compare(selected,expected);
        if(s.n==4)worst=std::max(worst,compare(v,read_array<double>(s.directory,"check_full_VP")));
    }
    return worst;
}
int main(int argc,char** argv){
    try{
        if(argc!=3)throw std::runtime_error("usage: run_nonbatch_pipeline INPUT_DIR OUTPUT_CSV");
        exclusive();cudaDeviceProp prop;CHECK(cudaGetDeviceProperties(&prop,0));
        if(prop.major!=9 || prop.minor!=0)throw std::runtime_error("expected detected sm_90 GPU");
        std::cout<<"[DEVICE] "<<prop.name<<" warp="<<prop.warpSize<<" total="<<prop.totalGlobalMem<<std::endl;
        double baseline=temperature();State s(argv[1]);
        std::ifstream exists(argv[2]);if(exists.good())throw std::runtime_error("refusing to overwrite measurement");
        std::ofstream output(argv[2]);if(!output)throw std::runtime_error("cannot open output");
        output<<"N,kernel,samples,median_ms,min_ms,max_ms,sample1_ms,sample2_ms,sample3_ms,sample4_ms,sample5_ms,sample6_ms,sample7_ms,temp_baseline_C,temp_before_C,temp_after_C,G_b_bytes,sampled_reference_max_abs\n";
        output<<std::setprecision(17);
        for(int k=0;k<6;++k){
            exclusive();s.prepare(k);
            for(int w=0;w<2;++w){s.restore(k);s.launch(k);CHECK(cudaDeviceSynchronize());}
            double before=thermal_gate(baseline);std::vector<double> times;
            for(int j=0;j<7;++j){
                s.restore(k);cudaEvent_t start,end;CHECK(cudaEventCreate(&start));CHECK(cudaEventCreate(&end));
                CHECK(cudaEventRecord(start));s.launch(k);CHECK(cudaEventRecord(end));CHECK(cudaEventSynchronize(end));
                float ms;CHECK(cudaEventElapsedTime(&ms,start,end));CHECK(cudaEventDestroy(start));CHECK(cudaEventDestroy(end));
                if(!(ms>0 && ms<10000))throw std::runtime_error("invalid or >10s single-launch time");
                times.push_back(ms);std::cout<<"[SAMPLE] N="<<s.n<<" kernel="<<names[k]<<" sample="<<j+1<<" ms="<<std::setprecision(10)<<ms<<std::endl;
            }
            double after=temperature(),error=validate(s,k);auto sorted=times;std::sort(sorted.begin(),sorted.end());
            output<<s.n<<','<<names[k]<<",7,"<<sorted[3]<<','<<sorted.front()<<','<<sorted.back();
            for(double t:times)output<<','<<t;
            output<<','<<baseline<<','<<before<<','<<after<<','<<s.gb_bytes<<','<<error<<'\n';output.flush();
            std::cout<<"[RESULT] "<<names[k]<<" median_ms="<<sorted[3]<<" validation="<<error<<std::endl;
        }
        return 0;
    }catch(const std::exception& e){std::cerr<<"ERROR: "<<e.what()<<std::endl;return 1;}
}

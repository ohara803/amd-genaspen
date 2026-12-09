length(ARGS) == 5 || error(
    "usage: lulesh_campaign_entry.jl MAIN_SPLIT PLAN SAMPLER RAW_DIR OUTPUT_CSV")

# Load the unchanged GH1 application and its AMDGPU dependencies at top level.
# Julia 1.12 otherwise rejects calls into packages loaded by a function-local
# include because of stricter world-age handling.
include(ARGS[1])
load_backend!("hip")
include(joinpath(@__DIR__, "lulesh_component_campaign.jl"))
exit(Base.invokelatest(run_lulesh_campaign_loaded, ARGS))

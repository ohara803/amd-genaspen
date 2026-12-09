include(joinpath(ARGS[1], "nonbatch_workload.jl"))

function write_raw(path, values)
    open(path, "w") do io
        write(io, values)
    end
end

function main()
    length(ARGS) == 4 || error("usage: fmo_export_inputs.jl PORT_DIR SEED_DIR N OUT_DIR")
    seed, n, output = ARGS[2], parse(Int, ARGS[3]), ARGS[4]
    h, direct, ifc, bound = nonbatch_host_input(seed, n)
    mkpath(output)
    for key in (
        :csp_leading_ps_pair, :csp_ics, :csp_jcs, :shel_atm, :shel_ini,
        :atom_x, :atom_y, :atom_z, :psp_zeta, :psp_dkps, :psp_xiza,
        :fmt_table, :Ds,
    )
        write_raw(joinpath(output, "$(key).bin"), getproperty(h, key))
    end
    write_raw(joinpath(output, "direct_ijcs.bin"), direct.ijcs)
    write_raw(joinpath(output, "direct_klcs.bin"), direct.klcs)
    write_raw(joinpath(output, "ifc_ijcs.bin"), ifc.ijcs)
    write_raw(joinpath(output, "ifc_klcs.bin"), ifc.klcs)
    write_raw(joinpath(output, "D_mon.bin"), packed_density(h.Ds, n))
    p = n * (n + 1) ÷ 2
    q = p * (p + 1) ÷ 2
    i = p * p
    open(joinpath(output, "meta.txt"), "w") do io
        for (key, value) in (
            "N" => n, "P" => p, "Q" => q, "I" => i,
            "low_T_bound" => bound, "x_coef" => h.x_coef,
            "fmt_step" => h.fmt_step, "fmt_inv_step" => h.fmt_inv_step,
            "fmt_max_m1" => h.fmt_max_m1,
        )
            println(io, key, "=", value)
        end
    end
end

main()

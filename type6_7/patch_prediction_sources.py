#!/usr/bin/env python3
"""Apply the MI300A Type6/Type7 routing patch to a job-local GenASPEN copy."""

from __future__ import annotations

import argparse
from pathlib import Path


def replace_once(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"{label}: expected one match, found {count}")
    return text.replace(old, new, 1)


def patch_runtime(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    text = replace_once(
        text,
        "    double extra_stream_access,\n"
        "    double logical_threads,",
        "    double extra_stream_access,\n"
        "    double triangular_access,\n"
        "    double logical_threads,",
        "Type2 triangular argument declaration",
    )
    text = replace_once(
        text,
        "        double mem_xstream =\n"
        "            get_any_machine_property(mach, socket, \"memory\", \"mem_xstream\");",
        "        double mem_xstream =\n"
        "            get_any_machine_property(mach, socket, \"memory\", \"mem_xstream\");\n"
        "        double mm_xtri =\n"
        "            get_any_machine_property(mach, socket, \"memory\", \"mm_xtri\");",
        "Type2 triangular coefficient",
    )
    text = replace_once(
        text,
        "             + (store_regular * mm_xs)\n"
        "             + (extra_stream_access * mem_xstream))",
        "             + (store_regular * mm_xs)\n"
        "             + (extra_stream_access * mem_xstream)\n"
        "             + (triangular_access * mm_xtri))",
        "Type2 triangular expression",
    )
    text = replace_once(
        text,
        "                  << \" + \" << extra_stream_access << \" * \" << mem_xstream\n"
        "                  << \" ) / \" << bandwidth << endl;",
        "                  << \" + \" << extra_stream_access << \" * \" << mem_xstream\n"
        "                  << \" + \" << triangular_access << \" * \" << mm_xtri\n"
        "                  << \" ) / \" << bandwidth << endl;",
        "Type2 triangular diagnostic",
    )
    text = replace_once(
        text,
        "    total_execution_time =\n"
        "        execution_time_for_memory_access(\n",
        "    // A Type2 execute block is triangular when its parallelism is\n"
        "    // n^2(n+1)/2 or n^2(n-1)/2.  The rule is structural and shared;\n"
        "    // it does not inspect application or kernel names.\n"
        "    double triangular_access = 0.0;\n"
        "    if (access_type == 2 && problem_size > 0.0)\n"
        "    {\n"
        "        const double upper =\n"
        "            problem_size * problem_size * (problem_size + 1.0) / 2.0;\n"
        "        const double lower =\n"
        "            problem_size * problem_size * (problem_size - 1.0) / 2.0;\n"
        "        const double larger = upper > lower ? upper : lower;\n"
        "        const double tolerance = 1.0 + 1.0e-12 * larger;\n"
        "        if (fabs(block_parallelism - upper) <= tolerance ||\n"
        "            fabs(block_parallelism - lower) <= tolerance)\n"
        "            triangular_access = block_parallelism;\n"
        "    }\n\n"
        "    total_execution_time =\n"
        "        execution_time_for_memory_access(\n",
        "Type2 triangular structural detection",
    )
    text = replace_once(
        text,
        "            extra_stream_access,\n"
        "            logical_threads,",
        "            extra_stream_access,\n"
        "            triangular_access,\n"
        "            logical_threads,",
        "Type2 triangular argument call",
    )
    text = replace_once(
        text,
        "double predict_sparse_ridge_runtime(ASTAppModel *app,\n"
        "                                    ASTMachModel *mach,\n"
        "                                    std::string socket);",
        "double predict_sparse_ridge_runtime(ASTAppModel *app,\n"
        "                                    ASTMachModel *mach,\n"
        "                                    std::string socket,\n"
        "                                    int model_type);",
        "runtime declaration",
    )
    text = replace_once(
        text,
        "predict_sparse_ridge_runtime(ASTAppModel *app,\n"
        "                             ASTMachModel *mach,\n"
        "                             std::string socket)\n"
        "{\n"
        "    const double logical_threads =",
        "predict_sparse_ridge_runtime(ASTAppModel *app,\n"
        "                             ASTMachModel *mach,\n"
        "                             std::string socket,\n"
        "                             int model_type)\n"
        "{\n"
        "    const std::string prefix =\n"
        "        model_type == 7 ? \"lulesh_ridge\" : \"sparse_ridge\";\n"
        "    const double logical_threads =",
        "runtime definition",
    )
    names = (
        "intercept_ms", "warp", "flop", "load", "store", "bytes_per_warp",
        "flops_per_warp", "arith_intensity", "store_fraction",
        "load_store_ratio",
    )
    for name in names:
        text = replace_once(
            text, f'"sparse_ridge_{name}"', f'prefix + "_{name}"',
            f"runtime property {name}",
        )
    text = replace_once(
        text,
        '    std::cout << "Sparse Ridge 9-feature runtime model" << std::endl;',
        '    std::cout << "Type" << model_type\n'
        '              << " Ridge 9-feature runtime model" << std::endl;',
        "runtime route message",
    )
    text = replace_once(
        text,
        '    std::cout << " Sparse Ridge runtime [ms] : "\n'
        '              << runtime_ms << std::endl;',
        '    std::cout << " Type" << model_type << " Ridge runtime [ms] : "\n'
        '              << runtime_ms << std::endl;',
        "runtime result message",
    )
    text = replace_once(
        text,
        "    const SparseRuntimeAccessInfo sparse_info =\n"
        "        get_sparse_runtime_access_info(app);\n\n"
        "    if (sparse_info.has_sparse &&\n"
        "        !sparse_info.has_matrix &&\n"
        "        sparse_info.stencil_dim < 2)\n"
        "    {\n"
        "        const double sparse_runtime_ms =\n"
        "            predict_sparse_ridge_runtime(app, mach, socket);",
        "    const SparseRuntimeAccessInfo sparse_info =\n"
        "        get_sparse_runtime_access_info(app);\n"
        "    const int explicit_model_type =\n"
        "        (int)get_application_param(app, \"runtime_model_type\");\n\n"
        "    if ((explicit_model_type == 6 || explicit_model_type == 7) ||\n"
        "        (sparse_info.has_sparse &&\n"
        "         !sparse_info.has_matrix &&\n"
        "         sparse_info.stencil_dim < 2))\n"
        "    {\n"
        "        const int model_type =\n"
        "            explicit_model_type == 7 ? 7 : 6;\n"
        "        const double sparse_runtime_ms =\n"
        "            predict_sparse_ridge_runtime(app, mach, socket, model_type);",
        "runtime routing",
    )
    text = replace_once(
        text,
        "    // std::cout << \" Total memory access: \" << total_memory_access << \"\\n\";\n"
        "    return total_memory_access;\n",
        "    if (explicit_model_type == 0)\n"
        "    {\n"
        "        const double flop_seconds_per_flop =\n"
        "            get_any_machine_property(\n"
        "                mach, socket, \"memory\",\n"
        "                \"type0_flop_seconds_per_flop\");\n"
        "        if (flop_seconds_per_flop < 0.0)\n"
        "        {\n"
        "            std::cerr << \"Invalid Type0 FLOP-time coefficient\"\n"
        "                      << std::endl;\n"
        "            return -1.0;\n"
        "        }\n"
        "        total_memory_access +=\n"
        "            app->Count(\"flops\") * flop_seconds_per_flop * 1000.0;\n"
        "        const int lulesh_regular_model =\n"
        "            (int)get_application_param(app, \"lulesh_regular_model\");\n"
        "        if (lulesh_regular_model == 1)\n"
        "        {\n"
        "            const double multiplier =\n"
        "                get_any_machine_property(\n"
        "                    mach, socket, \"memory\",\n"
        "                    \"lulesh_regular_multiplier\");\n"
        "            if (multiplier <= 0.0)\n"
        "            {\n"
        "                std::cerr << \"Invalid LULESH regular multiplier\"\n"
        "                          << std::endl;\n"
        "                return -1.0;\n"
        "            }\n"
        "            total_memory_access *= multiplier;\n"
        "            std::cout << \"LULESH regular Type0 multiplier\"\n"
        "                      << std::endl;\n"
        "        }\n"
        "    }\n\n"
        "    // std::cout << \" Total memory access: \" << total_memory_access << \"\\n\";\n"
        "    return total_memory_access;\n",
        "Type0 FLOP-time correction",
    )
    path.write_text(text, encoding="utf-8")


def patch_power(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    text = replace_once(
        text,
        "int get_access_type(ASTAppModel *app)\n{\n    AccessInfo info;",
        "int get_access_type(ASTAppModel *app)\n{\n"
        "    const int explicit_model_type =\n"
        "        (int)get_application_param(app, \"power_model_type\");\n"
        "    if (explicit_model_type == 6 || explicit_model_type == 7)\n"
        "        return explicit_model_type;\n\n"
        "    AccessInfo info;",
        "power routing override",
    )
    replacements = (
        ("if (access_type == 6)", "if (access_type == 6 || access_type == 7)"),
        ("Invalid Type-6 power feature denominator",
         "Invalid extended power feature denominator"),
        ("Type-6 extended power coefficient not found",
         "Extended power coefficient not found"),
        ("Invalid Type-6 power prediction", "Invalid extended power prediction"),
        ('cout << " Type-6 9-feature power model" << endl;',
         'cout << " Type-" << access_type\n'
         '             << " 9-feature power model" << endl;'),
    )
    for index, (old, new) in enumerate(replacements):
        text = replace_once(text, old, new, f"power replacement {index}")
    path.write_text(text, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("genaspen_root", type=Path)
    args = parser.parse_args()
    prediction = args.genaspen_root/"aspen/tools/prediction"
    runtime = prediction/"gpu_runtime_prediction.cpp"
    power = prediction/"gpu_power_prediction.cpp"
    patch_runtime(runtime)
    patch_power(power)
    print(f"patched {runtime}")
    print(f"patched {power}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

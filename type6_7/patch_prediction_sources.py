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
        "    if (get_application_param(app, \"runtime_affine_model\") > 0.0)\n"
        "    {\n"
        "        const double logical_threads =\n"
        "            get_application_param(app, \"cuda_logical_threads\");\n"
        "        const double intercept_ms =\n"
        "            get_application_param(app, \"runtime_intercept_ms\");\n"
        "        const double per_thread_ms =\n"
        "            get_application_param(app, \"runtime_per_thread_ms\");\n"
        "        const double affine_runtime_ms =\n"
        "            intercept_ms + per_thread_ms * logical_threads;\n"
        "        if (logical_threads <= 0.0 || intercept_ms < 0.0 ||\n"
        "            per_thread_ms < 0.0 || !std::isfinite(affine_runtime_ms) ||\n"
        "            affine_runtime_ms <= 0.0)\n"
        "        {\n"
        "            std::cerr << \"Invalid calibrated affine runtime\"\n"
        "                      << std::endl;\n"
        "            return -1.0;\n"
        "        }\n"
        "        std::cout << \"Calibrated affine runtime model\" << std::endl;\n"
        "        std::cout << \" Affine runtime [ms] : \"\n"
        "                  << affine_runtime_ms << std::endl;\n"
        "        return affine_runtime_ms;\n"
        "    }\n\n"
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

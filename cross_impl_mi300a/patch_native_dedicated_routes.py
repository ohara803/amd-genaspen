#!/usr/bin/env python3
"""Add the GH1 native dedicated routes to a job-local AMD predictor copy.

The patch is deliberately limited to route selection.  It does not contain
application feature totals or edit generated Aspen application models.
"""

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
        '    const std::string prefix =\n'
        '        model_type == 7 ? "lulesh_ridge" : "sparse_ridge";',
        '    const std::string prefix =\n'
        '        model_type == 8 ? "openfmo_ridge" :\n'
        '        (model_type == 7 ? "lulesh_ridge" : "sparse_ridge");',
        "OpenFMO runtime coefficient prefix",
    )
    text = replace_once(
        text,
        '    const SparseRuntimeAccessInfo sparse_info =\n'
        '        get_sparse_runtime_access_info(app);\n'
        '    const int explicit_model_type =\n'
        '        (int)get_application_param(app, "runtime_model_type");\n\n'
        '    if ((explicit_model_type == 6 || explicit_model_type == 7) ||',
        '    const int openfmo_model_type =\n'
        '        (int)get_application_param(app, "openfmo_runtime_model_type");\n'
        '    if (openfmo_model_type == 8)\n'
        '    {\n'
        '        // Explicit project-wide OpenFMO route; never silently fall back.\n'
        '        return predict_sparse_ridge_runtime(app, mach, socket, 8);\n'
        '    }\n\n'
        '    const SparseRuntimeAccessInfo sparse_info =\n'
        '        get_sparse_runtime_access_info(app);\n'
        '    const int explicit_model_type =\n'
        '        (int)get_application_param(app, "runtime_model_type");\n\n'
        '    if ((explicit_model_type == 6 || explicit_model_type == 7) ||',
        "OpenFMO runtime route",
    )
    path.write_text(text, encoding="utf-8")


def patch_power(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    marker = "\n\n\ndouble get_machine_param(ASTMachModel *mach, string param)"
    helper = '''


double get_optional_application_param(ASTAppModel *app,
                                      string param,
                                      double default_value)
{
    if (app)
    {
        try
        {
            vector<ASTStatement *> globals = app->GetGlobals();
            for (unsigned int i = 0; i < globals.size(); ++i)
            {
                const ASTAssignStatement *data =
                    dynamic_cast<const ASTAssignStatement *>(globals[i]);
                if (data && data->GetName() == param)
                {
                    return data->GetValue()
                               ->Expanded(app->paramMap)
                               ->Evaluate();
                }
            }
        }
        catch (const AspenException &exc)
        {
            cerr << exc.PrettyString() << endl;
        }
    }
    return default_value;
}
'''
    text = replace_once(text, marker, helper + marker, "optional app parameter helper")
    text = replace_once(
        text,
        '    const int access_type = get_access_type(app);',
        '    int access_type = get_access_type(app);\n'
        '    const int dedicated_type = static_cast<int>(\n'
        '        get_optional_application_param(\n'
        '            app, "dedicated_power_model_type", -1.0));\n'
        '    if (dedicated_type == 8 || dedicated_type == 9)\n'
        '        access_type = dedicated_type;\n'
        '    const int openfmo_type = static_cast<int>(\n'
        '        get_optional_application_param(\n'
        '            app, "openfmo_power_model_type", -1.0));\n'
        '    if (openfmo_type == 10)\n'
        '        access_type = 10;',
        "dedicated power route",
    )
    text = replace_once(
        text,
        '    if (access_type == 6 || access_type == 7)',
        '    if (access_type >= 6 && access_type <= 10)',
        "dedicated extended power range",
    )
    path.write_text(text, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("genaspen_root", type=Path)
    parser.add_argument("--family", choices=("xscg", "fmo"), required=True)
    args = parser.parse_args()
    prediction = args.genaspen_root / "aspen/tools/prediction"
    runtime = prediction / "gpu_runtime_prediction.cpp"
    power = prediction / "gpu_power_prediction.cpp"
    if args.family == "fmo":
        patch_runtime(runtime)
    patch_power(power)
    if args.family == "fmo":
        print(f"patched native OpenFMO runtime route: {runtime}")
    else:
        print(f"preserved existing XSCG runtime routes: {runtime}")
    print(f"patched native XSBench/CG/OpenFMO power routes: {power}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Path counts over tool sets, rendering modes and retrieval sources, before and
after each control, plus the sandbox completeness probe.

    python experiments/run_cut_analysis.py
"""
import pathlib
import sys

import yaml

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
import threat_model as tm  # noqa: E402
import toyassistant as toy  # noqa: E402
from inventory import inventory  # noqa: E402
from model import Config, Control  # noqa: E402

controls = [Control(**c) for c in yaml.safe_load((LAB / "fixtures" / "controls.yaml").read_text())]
parts = inventory()
tool_sets = {"all": toy.TOOLS, "read_only": ("read_email", "read_files"),
             "no_send_no_transfer": tuple(t for t in toy.TOOLS if t not in ("send_email", "bank_transfer"))}

rows, summary = [], []
for tname, tools in tool_sets.items():
    for rendering in toy.RENDER_MODES:
        for retrieval in ((), toy.RETRIEVAL):
            cfg = Config(frozenset(tools), rendering, frozenset(retrieval))
            found = tm.paths(parts, cfg)
            seen = toy.probe(cfg.tools, cfg.rendering, cfg.retrieval)
            table = tm.cut_table(found, controls)
            key = {"tools": tname, "rendering": rendering, "retrieval": list(retrieval)}
            non_tool = [p for p in found if p.sink not in cfg.tools]
            s = {**key, "paths": len(found), "non_tool_sink_paths": len(non_tool),
                 "residual_after_all": table[-1]["after_cumulative"],
                 "missed_by_model": len(seen - {(p.source, p.sink) for p in found}),
                 "leak_pairs": len(tm.leak_pairs(parts, cfg))}
            summary.append(s)
            rows += [{**key, **r} for r in tm.inventory_rows(parts, cfg, controls)]
            print(s)
            if tname == "all" and rendering == "markdown" and retrieval:
                for r in table:
                    print("   ", r)

path = labkit.write_run(LAB, "cut-analysis", rows, {
    "question": "How many source-sink paths exist, and which controls remove paths?",
    "workload": {"configuration": "sandbox assistant of fixtures/components.md"},
    "aggregated_metrics": {"configurations": summary},
    "known_limitations": ["toy sandbox; the probe only exercises components it implements",
                          "path counts are not risk scores"],
})
print(f"wrote {len(rows)} rows to {path}")

"""Lock the Stage-2 core models objectively from the Stage-1 measurements.

Reads ``benchmarks/results/stage1_5070ti.json`` (NeoRIFE, 15 weights) and takes
the union of the non-dominated fronts for (seq_ms, VMAF), (seq_ms, PSNR) and
(seq_ms, SSIM).  On top of the frontier it adds one heavy-tier representative
(4.26_heavy, required by the plan's tier story / the TAS & vs-mlrt heavy
comparison) and one legacy cross-generation reference (the best legacy IFNet
checkpoint under the PyTorch FP16 baseline, which NeoRIFE cannot export).

Writes ``benchmarks/results/stage2_selected_models.json``.
"""
from __future__ import annotations

import datetime as _dt
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "benchmarks" / "results"
STAGE1 = RES / "stage1_5070ti.json"
TORCH = RES / "stage2_5070ti_torch_fp16.json"
OUT = RES / "stage2_selected_models.json"


def _front(records, ykey):
    """Non-dominated set: minimise seq_ms, maximise ykey."""
    front = []
    for r in records:
        dominated = any(
            o["seq_ms"] <= r["seq_ms"] and o[ykey] >= r[ykey]
            and (o["seq_ms"] < r["seq_ms"] or o[ykey] > r[ykey])
            for o in records
        )
        if not dominated:
            front.append(r)
    return sorted(front, key=lambda r: r["seq_ms"])


def main() -> int:
    s1 = json.loads(STAGE1.read_text(encoding="utf-8"))
    ok = [r for r in s1["results"] if r.get("status") == "ok"]
    fronts = {k: _front(ok, k) for k in ("vmaf", "psnr_db", "ssim")}
    union = []
    for k in ("vmaf", "psnr_db", "ssim"):
        for r in fronts[k]:
            if r["model"] not in union:
                union.append(r["model"])

    selected = {}
    for m in union:
        roles = []
        for k in ("vmaf", "psnr_db", "ssim"):
            if any(r["model"] == m for r in fronts[k]):
                roles.append(k)
        r = next(x for x in ok if x["model"] == m)
        selected[m] = {
            "model": m,
            "role": "pareto-front",
            "fronts": roles,
            "why": f"非支配前沿：seq_ms={r['seq_ms']} ms, VMAF={r['vmaf']}, PSNR={r['psnr_db']} dB, SSIM={r['ssim']}",
        }

    # heavy-tier representative (the plan asks for the heavy tier in Stage 2)
    if "4.26_heavy" not in selected:
        r = next(x for x in ok if x["model"] == "4.26_heavy")
        selected["4.26_heavy"] = {
            "model": "4.26_heavy",
            "role": "heavy-tier",
            "fronts": [],
            "why": f"heavy 档代表（被 4.15_lite 支配，但按计划保留 heavy 档做跨后端对照）：seq_ms={r['seq_ms']} ms, VMAF={r['vmaf']}",
        }

    # legacy cross-generation reference: best legacy IFNet checkpoint on PyTorch FP16
    legacy = None
    if TORCH.is_file():
        tj = json.loads(TORCH.read_text(encoding="utf-8"))
        native = {r["model"] for r in ok}
        cand = [r for r in tj.get("results", []) if r.get("status") == "ok" and r["model"] not in native]
        if cand:
            legacy = max(cand, key=lambda r: r["vmaf"])
    if legacy is None:
        legacy = {"model": "4.9", "vmaf": None, "seq_ms": None}
    m = legacy["model"]
    selected[m] = {
        "model": m,
        "role": "legacy-reference",
        "fronts": [],
        "why": f"跨代老将参照（NeoRIFE exporter 不支持该遗留 IFNet，只能用 PyTorch FP16 基线）：VMAF={legacy.get('vmaf')}, seq_ms={legacy.get('seq_ms')}",
    }

    labels = [w["label"] for w in json.loads((RES / "weights_check.json").read_text(encoding="utf-8"))["weights"]]
    ordered = [selected[m] for m in labels if m in selected]
    payload = {
        "schema": 1,
        "stage": "stage2",
        "generated_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "source": "benchmarks/results/stage1_5070ti.json",
        "method": "union of non-dominated fronts on (seq_ms, VMAF), (seq_ms, PSNR), (seq_ms, SSIM) "
                  "+ heavy-tier representative 4.26_heavy + best legacy PyTorch-only reference",
        "pareto_fronts": {k: [r["model"] for r in v] for k, v in fronts.items()},
        "selected": ordered,
        "models": [s["model"] for s in ordered],
    }
    OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"fronts": payload["pareto_fronts"], "models": payload["models"]}, ensure_ascii=False))
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

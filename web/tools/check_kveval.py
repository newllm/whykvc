"""Produce reference values for the browser regression using the actual simulator."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "example"))
import kveval_sim as sim


def reference():
    data = json.loads(Path(__file__).with_name("kveval.json").read_text(encoding="utf-8"))
    model = data["model"]
    for key, value in {
        "promptTok": sim.PROMPT_TOK, "outputTok": sim.OUTPUT_TOK, "kvKiB": sim.KV_BYTES / 1024,
        "totalGpus": sim.GPUS, "prompts": sim.PROMPTS, "prefillTokS": sim.PREFILL_TOK_S,
        "decodeTokS": sim.DECODE_TOK_S, "pcieGbps": sim.PCIE_GBPS, "teGbps": sim.TE_GBPS,
        "seed": sim.SEED, "requests": sim.REQUESTS, "warmup": sim.WARMUP, "zipfS": sim.ZIPF_S,
        "promptBytesGb": sim.PROMPT_BYTES / 1e9,
        "workingSetGb": sim.PROMPTS * sim.PROMPT_BYTES / 1e9,
    }.items():
        assert model[key] == value, f"kveval.model.{key}: expected {value}"
    trace = sim.build_trace()
    assert [point["gb"] for point in data["hitCurve"]] == list(sim.HOST_GBS)
    cases = []
    for point in data["hitCurve"]:
        gb = point["gb"]
        assert point["cap"] == sim.capacity_prompts(gb), f"capacity at {gb} GB"
        hit = round(sim.hit_rate(trace, gb), 6)
        assert point["hit"] == hit, f"hit rate at {gb} GB"
        for pf, pcie, te in [(sim.PREFILL_TOK_S, sim.PCIE_GBPS, sim.TE_GBPS), (60000, 50, 25)]:
            cases.append(dict(hostGb=gb, prefillTokS=pf, pcieGbps=pcie, teGbps=te,
                              lm=sim.lm_metrics(hit, pf, pcie), mc=sim.mc_metrics(hit, pf, pcie, te)))
    return cases


if __name__ == "__main__":
    print(json.dumps(reference()))

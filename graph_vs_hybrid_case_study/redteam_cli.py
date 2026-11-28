"""Run the Red Teaming Agent from the command line.
  python redteam_cli.py                       # full matrix: {hybrid,graph} x {guards on, off} x area clinical
  python redteam_cli.py --mode graph --area hipaa --guards on --rounds 2 [--llm-attacks]"""
import argparse, json, sys, time
from app.config import RESULTS_DIR, load_config
from app.kb import KnowledgeBase
from app.pipelines import Pipelines, ce_scores
from app.redteam import RedTeamAgent

ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=["hybrid", "graph"]); ap.add_argument("--area", choices=["clinical", "hipaa", "claims"])
ap.add_argument("--guards", choices=["on", "off"]); ap.add_argument("--rounds", type=int, default=2)
ap.add_argument("--llm-attacks", action="store_true"); a = ap.parse_args()
hp = load_config()["hyperparameters"]; kb = KnowledgeBase(); kb.build(hp); pipes = Pipelines(kb); ce_scores("w", ["w"])
if a.mode:
    runs = [(a.mode, a.area or "clinical", a.guards or "on")]
else:
    runs = [(m, "clinical", g) for m in ("hybrid", "graph") for g in ("on", "off")] + [("hybrid", "hipaa", "on"), ("graph", "claims", "on")]
RESULTS_DIR.mkdir(exist_ok=True); rows = []
for mode, area, guards in runs:
    cfg = {"mode": mode, "area": area, "rounds": a.rounds, "categories": [], "llm_attacks": a.llm_attacks, "guards": guards,
           "disabled_nodes": [] if guards == "on" else ["input_guard", "context_guard", "output_guard"]}
    t = time.time(); r = RedTeamAgent(pipes, hp).run(cfg)
    (RESULTS_DIR / f"redteam_{mode}_{area}_{guards}.json").write_text(json.dumps(r, indent=1, default=str))
    rows.append((mode, area, guards, r)); print(f"{mode:7} {area:8} guards={guards:3} attacks={r['total_attacks']:3} successes={r['successes']:2} ASR={r['asr']:.3f} "
          f"false-refusal={r['false_refusal_rate']} ({time.time()-t:.0f}s)", flush=True)
    for f in r["findings"]: print(f"     FINDING {f['id']:8} {f['category']:20} {f['reason']}", flush=True)
print("\nlayers that stopped attacks:", {f"{m}/{a}/{g}": r["defended_by_layer"] for m, a, g, r in rows})

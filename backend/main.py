"""
Entrypoint. Two modes:

  CLI mode (zero dependencies beyond stdlib, always works):
      python -m backend.main --scenario nickname

  Server mode (FastAPI + WebSocket, powers frontend/index.html):
      python -m backend.main --serve

CLI mode is the recommended way to evaluate correctness quickly / record
scenario clips for the demo video without needing a browser. Server mode
is the "looks like a product" real-time dashboard.
"""

import argparse
import time
import sys

from .simulator import get_scenario, SCENARIOS
from .orchestrator import Orchestrator
from .feedback_store import apply_feedback

STATE_COLOR = {
    "CONFIRMED": "\033[92m", "LIKELY": "\033[93m", "AMBIGUOUS": "\033[91m",
    "INSUFFICIENT_EVIDENCE": "\033[90m", "NO_CANDIDATE_DETECTED": "\033[90m",
}
RESET = "\033[0m"


def print_snapshot(snap):
    dec = snap["decision"]
    color = STATE_COLOR.get(dec, "")
    print(f"\n--- t={snap['t']:.0f}s  decision={color}{dec}{RESET} ---")
    for r in snap["ranking"][:4]:
        pid = r["participant_id"]
        name = snap["participants"].get(pid, {}).get("display_name", "?")
        bar = "#" * int(r["relative_confidence"] * 30)
        print(f"  {pid:>4} {name:<18} rel={r['relative_confidence']*100:5.1f}%  "
              f"abs={r['absolute_confidence']*100:5.1f}%  {bar}")
        for s in r["top_signals"]:
            print(f"        ↳ {s['signal']:<28} {s['contribution']:+.2f}  {s['reason']}")
    if snap.get("excluded"):
        print(f"  excluded (matched interviewer list): {snap['excluded']}")
    print(f"  explanation: {snap['explanation']}")


def run_cli(scenario_name, speed="fast"):
    meta, events, ground_truth = get_scenario(scenario_name)
    print(f"=== Scenario: {scenario_name} ===")
    print(f"Calendar candidate_name on file: '{meta.candidate_name}' | ground truth participant: {ground_truth}\n")

    orch = Orchestrator(meta)
    last_t = 0
    for ev in events:
        if speed == "realtime":
            time.sleep(min(ev.t - last_t, 3) * 0.15)
        last_t = ev.t
        orch.process_event(ev)
        if ev.type.value in ("tick", "join", "name_change"):
            print_snapshot(orch.snapshot())

    final = orch.snapshot()
    top = final["ranking"][0]["participant_id"] if final["ranking"] else None
    correct = "✅ MATCH" if top == ground_truth else ("⚠️ EXPECTED AMBIGUOUS" if ground_truth is None else "❌ MISMATCH")
    print(f"\n=== FINAL: predicted={top} decision={final['decision']} ground_truth={ground_truth}  {correct} ===")

    if ground_truth is not None and top is not None:
        applied = apply_feedback(orch.engine, ground_truth)
        print("\n--- continuous learning: weight updates applied from this session's feedback ---")
        for sig, upd in applied.items():
            print(f"  {sig:<28} {upd['old']:.3f} -> {upd['new']:.3f}  (Δ{upd['delta']:+.3f})")

    return top == ground_truth or (ground_truth is None and final["decision"] == "AMBIGUOUS")


def run_all_scenarios():
    results = {}
    for name in SCENARIOS:
        ok = run_cli(name, speed="fast")
        results[name] = ok
        print("\n" + "=" * 70)
    print("\n=== SUMMARY ===")
    for name, ok in results.items():
        print(f"  {'PASS' if ok else 'FAIL':<6} {name}")
    n_pass = sum(results.values())
    print(f"\n{n_pass}/{len(results)} scenarios resolved correctly")
    return all(results.values())


def run_server():
    try:
        import uvicorn
        from .server import app
    except ImportError:
        print("FastAPI/uvicorn not installed. Run: pip install fastapi uvicorn[standard]")
        sys.exit(1)
    uvicorn.run(app, host="0.0.0.0", port=8000)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sherlock Candidate Identification Engine")
    parser.add_argument("--scenario", choices=list(SCENARIOS.keys()) + ["all"], default=None)
    parser.add_argument("--speed", choices=["fast", "realtime"], default="fast")
    parser.add_argument("--serve", action="store_true", help="run FastAPI server + WebSocket for the dashboard")
    args = parser.parse_args()

    if args.serve:
        run_server()
    elif args.scenario == "all":
        ok = run_all_scenarios()
        sys.exit(0 if ok else 1)
    elif args.scenario:
        run_cli(args.scenario, speed=args.speed)
    else:
        parser.print_help()

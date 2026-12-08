import sys, json, os
from agent.env import Environment
from agent.agent import EmergencyAgent
from agent.cli import render, interactive

def train():
    from agent import ml, dl
    i = ml.train_and_evaluate(); print("ML best:", i["best"], {k: round(v["f1_macro"], 3) for k, v in i["results"].items()})
    j = dl.train_and_evaluate(); print("GRU F1:", round(j["gru"]["f1_macro"], 3), "| snapshot RF baseline:", round(j["snapshot_rf_baseline"]["f1_macro"], 3))

def scenario(path, out=None):
    sc = json.load(open(path)); ag = EmergencyAgent(Environment.from_json(sc))
    steps, events = ag.run_scenario(sc)
    txt = [render(steps[0]), "", f"--- simulated execution before events: {ag.done_before_events} ---"]
    for e in events: txt.append(f"EVENT {e['event']['type']}: " + json.dumps({k: v for k, v in e['event'].items() if k != 'type'})[:120] + f"\n   monitor -> {e['reasons'] or 'plan still valid'}")
    for s in steps[1:]: txt += ["", render(s)]
    t = "\n".join(txt); print(t)
    if out: open(out, "w").write(t); json.dump(steps, open(out.replace(".txt", ".json"), "w"), indent=1, default=str)
    return ag, steps, events

if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "demo"
    if cmd == "train": train()
    elif cmd == "demo":
        for n in ("full", "dynamic_icu", "deterioration"):
            print("#" * 30, n); scenario(f"data/scenario_{n}.json", f"results/run_{n}.txt")
    elif cmd == "scenario": scenario(sys.argv[2])
    elif cmd == "interactive": interactive(Environment.load(sys.argv[2] if len(sys.argv) > 2 else "data/scenario_full.json"))

"""Generates all figures / numeric results used in the report -> results/"""
import json, random, time, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from agent.search import Problem, Req, uniform_cost, a_star, greedy_priority
from agent.env import Environment
from agent.agent import EmergencyAgent
from agent.logic import unify, fmt

PAL = ["#1b2a49", "#e4572e", "#17bebb", "#ffc914", "#76b041"]
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

def ml_figs():
    r = json.load(open("models/ml_report.json")); names = list(r["results"])
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.3))
    x = np.arange(len(names)); w = .27
    for i, (k, lab) in enumerate([("accuracy", "Accuracy"), ("f1_macro", "Macro-F1"), ("recall_critical", "Recall (Critical)")]):
        ax[0].bar(x + (i - 1) * w, [r["results"][n][k] for n in names], w, label=lab, color=PAL[i])
    ax[0].set_xticks(x); ax[0].set_xticklabels([n.replace("Regression", "Reg.").replace("Decision", "Dec.") for n in names], rotation=20); ax[0].set_ylim(0.4, 1); ax[0].legend(fontsize=8, frameon=False); ax[0].set_title("Block 3a - model comparison (test set)")
    cm = np.array(r["results"][r["best"]]["confusion"]); ax[1].imshow(cm, cmap="Blues")
    for i in range(4):
        for j in range(4): ax[1].text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    L = ["Low", "Med", "High", "Crit"]; ax[1].set_xticks(range(4)); ax[1].set_xticklabels(L); ax[1].set_yticks(range(4)); ax[1].set_yticklabels(L)
    ax[1].set_xlabel("predicted"); ax[1].set_ylabel("true"); ax[1].set_title(f"{r['best']} confusion matrix")
    plt.tight_layout(); plt.savefig("results/fig_ml.png", dpi=170); plt.close()
    d = json.load(open("models/dl_report.json")); h = np.array(d["history"])
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    ax[0].plot(h[:, 0], h[:, 1], color=PAL[0], label="train loss (last batch)"); ax[0].plot(h[:, 0], h[:, 2], color=PAL[1], label="validation loss"); ax[0].set_xlabel("epoch"); ax[0].legend(frameon=False, fontsize=8); ax[0].set_title("GRU learning curve")
    ks = ["accuracy", "f1_macro", "recall_critical"]; x = np.arange(3)
    ax[1].bar(x - .18, [d["snapshot_rf_baseline"][k] for k in ks], .36, color=PAL[2], label="Random Forest on last snapshot")
    ax[1].bar(x + .18, [d["gru"][k] for k in ks], .36, color=PAL[1], label="GRU on 8-step sequence")
    ax[1].set_xticks(x); ax[1].set_xticklabels(["Accuracy", "Macro-F1", "Recall Crit."]); ax[1].set_ylim(.5, 1); ax[1].legend(frameon=False, fontsize=8); ax[1].set_title("Does temporal context help?")
    plt.tight_layout(); plt.savefig("results/fig_dl.png", dpi=170); plt.close()

def random_problem(n, rng):
    lv = rng.choices(["Low", "Medium", "High", "Critical"], [.3, .3, .2, .2], k=n)
    bed = {"Low": "ROOM", "Medium": "ER", "High": "ER", "Critical": "ICU"}
    reqs = [Req(f"P{i+1}", l, rng.uniform(.7, 1), bed[l], "Cardiology" if l in ("High", "Critical") and rng.random() < .6 else "General",
                "Oxygen" if l == "Critical" else None) for i, l in enumerate(lv)]
    beds = {"ICU1": "ICU", "ER1": "ER", "ER2": "ER", "ROOM1": "ROOM", "ROOM2": "ROOM", "ROOM3": "ROOM"}
    docs = {"D1": "Cardiology", "D2": "General", "D3": "General"}
    return Problem(reqs, beds, docs, {"O1": "Oxygen", "O2": "Oxygen"})

def search_bench():
    rng = random.Random(7); out = {}
    for n in range(3, 9):
        rows = {k: [] for k in ("UCS", "A*", "Greedy")}
        for _ in range(15):
            pr = random_problem(n, rng)
            for name, fn in (("UCS", uniform_cost), ("A*", a_star), ("Greedy", greedy_priority)):
                r = fn(pr); rows[name].append((r["cost"], r["expanded"], r["time"]))
        out[n] = {k: dict(cost=float(np.mean([x[0] for x in v])), expanded=float(np.mean([x[1] for x in v])), time_ms=float(np.mean([x[2] for x in v]) * 1000)) for k, v in rows.items()}
        out[n]["greedy_gap_pct"] = float(np.mean([(g[0] - a[0]) / max(a[0], 1e-9) * 100 for g, a in zip(rows["Greedy"], rows["A*"])]))
        out[n]["greedy_suboptimal_frac"] = float(np.mean([g[0] > a[0] + 1e-6 for g, a in zip(rows["Greedy"], rows["A*"])]))
        out[n]["ucs_equals_astar_cost"] = bool(all(abs(u[0] - a[0]) < 1e-6 for u, a in zip(rows["UCS"], rows["A*"])))
    json.dump(out, open("results/search_benchmark.json", "w"), indent=1)
    ns = list(out)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    for k, c in zip(("UCS", "A*"), (PAL[1], PAL[0])): ax[0].plot(ns, [out[n][k]["expanded"] for n in ns], "o-", color=c, label=k)
    ax[0].set_yscale("log"); ax[0].set_xlabel("number of patients"); ax[0].set_ylabel("expanded states (log)"); ax[0].legend(frameon=False); ax[0].set_title("Search effort: UCS vs A*")
    ax[1].bar(np.array(ns) - .2, [out[n]["greedy_suboptimal_frac"] * 100 for n in ns], .4, color=PAL[3]); ax[1].set_xlabel("number of patients"); ax[1].set_ylabel("% instances where greedy is worse"); ax[1].set_title("Optimality gap of the greedy baseline")
    plt.tight_layout(); plt.savefig("results/fig_search.png", dpi=170); plt.close()
    return out

def logic_traces():
    from agent.rules import make_kb
    ag = EmergencyAgent(Environment.load("data/scenario_full.json")); ag.cycle()
    kb0 = make_kb()                                   # KB WITHOUT derived facts: only observations + ML/DL evidence
    for f, o in ag.kb.origin.items():
        if o in ("observed", "ML", "DL"): kb0.tell(f, o)
    ag.kb = kb0
    L = ["== Unification examples =="]
    for a, b in [(("RequiresSpecialist", "?x", "Cardiology"), ("RequiresSpecialist", "P1", "Cardiology")),
                 (("HasSymptom", "?x", "?s"), ("HasSymptom", "P1", "ChestPain")),
                 (("RequiresSpecialist", "?x", "Cardiology"), ("RequiresSpecialist", "P2", "General")),
                 (("F", "?x", ("g", "?x")), ("F", ("g", "?y"), "?y"))]:
        L.append(f"unify({fmt(a)}, {fmt(b)}) = {unify(a, b)}")
    for goal in [("RequiresICU", "P1"), ("RequiresICU", "P3"), ("RequiresSpecialist", "P1", "Cardiology")]:
        ok, tr = ag.kb.resolve_query(goal); L += ["", f"== Resolution refutation: {fmt(goal)}? -> {ok} =="] + tr
    ok, tr = ag.kb.ask(("RequiresICU", "P1")); L += ["", "== Backward chaining (SLD) for RequiresICU(P1) =="] + tr[:14]
    L += ["", "== Provenance of selected KB facts =="] + [f"{fmt(f)}  [{o}]" for f, o in sorted(ag.kb.origin.items(), key=str) if f[0] in ("ML_Risk", "DL_Risk", "Confident", "CriticalRisk", "RequiresICU")]
    open("results/logic_traces.txt", "w").write("\n".join(L)); return "\n".join(L)

def pop_trace():
    ag = EmergencyAgent(Environment.load("data/scenario_full.json")); o = ag.cycle()
    open("results/pop_trace.txt", "w").write("\n".join(o["pop_trace"]))

if __name__ == "__main__":
    ml_figs(); b = search_bench(); print(json.dumps({n: {k: (round(v, 2) if isinstance(v, float) else v) for k, v in d.items() if k in ("greedy_gap_pct", "greedy_suboptimal_frac", "ucs_equals_astar_cost")} | {"ucs_exp": round(d["UCS"]["expanded"], 1), "astar_exp": round(d["A*"]["expanded"], 1)} for n, d in b.items()}, indent=0))
    print(logic_traces()[:2500]); pop_trace()

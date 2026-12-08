"""Large-scale scenarios + performance evaluation.   python scale_benchmark.py [quick]
1. generates synthetic hospitals (surge conditions: fewer beds than patients) -> data/scale/hospital_nXX.json
2. A. full-pipeline stage timings vs hospital size      B. search strategies (UCS / A* / greedy / windowed A*) vs size
3. C. dynamic stress test: random events on the complete agent, replanning latency
Results -> results/scale_results.json and figures results/fig_scale_*.png"""
import json, math, time, random, sys, multiprocessing as mp, warnings
import numpy as np
warnings.filterwarnings("ignore")
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from agent.env import Environment, Patient
from agent.ml import gen_snapshot_dataset, MLRiskModel
from agent.dl import DLRiskModel
from agent.rules import make_kb, ingest_evidence, LEVEL_RANK
from agent.search import Problem, Req, uniform_cost, a_star, greedy_priority
from agent.planning import build_problem, pop, graphplan, validate_sequence
from agent.agent import EmergencyAgent

QUICK = len(sys.argv) > 1 and sys.argv[1] == "quick"
PAL = ["#1b2a49", "#e4572e", "#17bebb", "#ffc914", "#76b041", "#8d5a97"]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

# ---------------------------------------------------------------- 1. generator
def gen_hospital(n, seed):
    rng = np.random.default_rng(seed); X, _ = gen_snapshot_dataset(n=n, seed=seed + 1000)
    pats = []
    for i, (age, hr, sbp, spo2, temp, rr, ch, sob, ab) in enumerate(X):
        sy = [s for s, f in zip(["ChestPain", "ShortnessOfBreath", "AbdominalPain"], (ch, sob, ab)) if f]
        hist = []
        if rng.random() < .4:                                         # deteriorating trajectory ending at the current vitals
            for t in range(8):
                k = 7 - t; hist.append(dict(hr=float(hr - 3.5 * k), sbp=float(sbp + 4 * k), spo2=float(min(100, spo2 + .7 * k)), rr=float(max(8, rr - .6 * k)), temp=float(temp)))
        pats.append(dict(pid=f"P{i+1}", age=int(age), hr=float(hr), sbp=float(sbp), spo2=float(spo2), temp=float(temp), rr=float(rr), symptoms=sy, history=hist))
    r = lambda f: max(1, round(n * f))
    docs = [dict(did=f"D{i+1}", specialty="Cardiology" if i % 4 == 0 else "General") for i in range(max(2, r(.2)))]
    beds = [dict(bid=f"ICU{i+1}", btype="ICU") for i in range(r(.10))] + [dict(bid=f"ER{i+1}", btype="ER") for i in range(r(.35))] + [dict(bid=f"ROOM{i+1}", btype="ROOM") for i in range(r(.35))]
    eq = [dict(eid=f"O{i+1}", etype="Oxygen") for i in range(r(.12))]
    return dict(patients=pats, doctors=docs, beds=beds, equipment=eq)

# ---------------------------------------------------------------- helpers
def _worker(conn, fn, arg):
    try: conn.send(fn(arg))
    except Exception as e: conn.send({"error": repr(e)})
def timed(fn, arg, timeout):
    """Run fn(arg) in a forked process; returns result dict or {'timeout': True}."""
    ctx = mp.get_context("fork"); a, b = ctx.Pipe(); p = ctx.Process(target=_worker, args=(b, fn, arg)); p.start()
    if a.poll(timeout): out = a.recv()
    else: out = {"timeout": True}
    p.terminate(); p.join(); return out

def requirements(kb, env, ev):
    reqs = []
    for pid in env.patients:
        F = {f for f in kb.facts if len(f) > 1 and f[1] == pid}
        lvl = "Critical" if ("CriticalRisk", pid) in F else "High" if ("HighRisk", pid) in F else "Medium" if ("MediumRisk", pid) in F else "Low"
        probs = [v[1] for v in ev[pid].values() if v[0] == lvl]
        bed = "ICU" if ("RequiresBed", pid, "ICU") in F else "ER" if ("RequiresBed", pid, "ER") in F else "ROOM"
        specs = [f[2] for f in F if f[0] == "RequiresSpecialist"]; eqs = [f[2] for f in F if f[0] == "RequiresEquipment"]
        reqs.append(Req(pid, lvl, max(probs) if probs else .8, bed, "Cardiology" if "Cardiology" in specs else (specs[0] if specs else "General"), eqs[0] if eqs else None))
    return reqs

def windowed_astar(prob, k=6):
    """Scalable heuristic: order patients by severity, solve optimally (A*) one window of k patients at a time."""
    t0 = time.perf_counter(); order = sorted(range(prob.n), key=lambda i: -prob.reqs[i].W); used = set(); asg = {}; cost = 0.0
    for s in range(0, prob.n, k):
        idx = order[s:s + k]
        sub = Problem([prob.reqs[i] for i in idx], {b: c for b, c in prob.beds.items() if b not in used}, {d: c for d, c in prob.docs.items() if d not in used}, {e: c for e, c in prob.eq.items() if e not in used})
        r = a_star(sub); cost += r["cost"]
        for i, a in zip(idx, r["assignment"]): asg[i] = a; used |= {x for x in a[1:] if x}
    return dict(cost=cost, assignment=tuple(asg[i] for i in range(prob.n)), time=time.perf_counter() - t0)

def run_search(args):
    name, prob = args
    r = {"UCS": uniform_cost, "A*": a_star, "Greedy": greedy_priority, "Windowed": windowed_astar}[name](prob)
    return dict(cost=r["cost"], expanded=r.get("expanded"), time=r["time"], assignment=r["assignment"])

def run_pop(args):
    ops, init, goal = args; t0 = time.perf_counter(); r = pop(ops, init, goal)
    if not r: return dict(ok=False, time=time.perf_counter() - t0)
    seq, _, st = r; return dict(ok=validate_sequence(seq, init, goal)[0], steps=len(seq), nodes=st["nodes"], threats=st["threats_resolved"], time=time.perf_counter() - t0)

def run_gp(args):
    ops, init, goal = args; t0 = time.perf_counter(); r = graphplan(ops, init, goal)
    return dict(ok=bool(r), layers=len(r[0]) if r else None, time=time.perf_counter() - t0)

# ---------------------------------------------------------------- A. full pipeline stages
def pipeline(n, seed, ml, dl, plan_to=30, search_to=12):
    env = Environment.from_json(gen_hospital(n, seed)); kb = make_kb(); row = dict(n=n, seed=seed); t = time.perf_counter()
    for f in env.to_facts(): kb.tell(f, "observed")
    row["t_facts"] = time.perf_counter() - t; t = time.perf_counter(); ev = {}
    for p in env.patients.values():
        l, pr, d = ml.predict(p); ingest_evidence(kb, p.pid, "ML", l, pr); ev[p.pid] = dict(ML=(l, pr))
        if len(p.history) >= 3: l, pr, d = dl.predict(p); ingest_evidence(kb, p.pid, "DL", l, pr); ev[p.pid]["DL"] = (l, pr)
    row["t_models"] = time.perf_counter() - t; t = time.perf_counter(); kb.forward_chain(); row["t_logic"] = time.perf_counter() - t; row["facts"] = len(kb.facts)
    t = time.perf_counter(); reqs = requirements(kb, env, ev); row["t_req"] = time.perf_counter() - t
    row["levels"] = {l: sum(r.level == l for r in reqs) for l in LEVEL_RANK}
    prob = Problem(reqs, {b.bid: b.btype for b in env.beds.values()}, {d.did: d.specialty for d in env.doctors.values()}, {q.eid: q.etype for q in env.equipment.values()})
    g = run_search(("Greedy", prob)); w = run_search(("Windowed", prob)); row["greedy"] = {k: g[k] for k in ("cost", "time")}; row["windowed"] = {k: w[k] for k in ("cost", "time")}
    alloc = w["assignment"]
    waiting = list(env.patients); free = list(prob.beds) + list(prob.docs) + list(prob.eq); crit = [r.pid for r in reqs if r.level == "Critical"]
    ops, init, goal = build_problem(alloc, crit, waiting, free); row["n_ops"] = len(ops)
    row["viol_critical_no_icu"] = sum(1 for r, a in zip(reqs, alloc) if r.level == "Critical" and not (a[1] or "").startswith("ICU"))
    row["deferred"] = sum(1 for a in alloc if a[1] is None)
    row["pop"] = timed(run_pop, (ops, init, goal), plan_to); row["graphplan"] = timed(run_gp, (ops, init, goal), plan_to)
    return row

# ---------------------------------------------------------------- B. search scaling
def search_scaling(sizes, seeds, ml, dl, to):
    rows, dead = [], set()
    for n in sizes:
        for seed in seeds:
            env = Environment.from_json(gen_hospital(n, seed)); kb = make_kb()
            for f in env.to_facts(): kb.tell(f, "observed")
            ev = {}
            for p in env.patients.values():
                l, pr, d = ml.predict(p); ingest_evidence(kb, p.pid, "ML", l, pr); ev[p.pid] = dict(ML=(l, pr))
                if len(p.history) >= 3: l, pr, d = dl.predict(p); ingest_evidence(kb, p.pid, "DL", l, pr); ev[p.pid]["DL"] = (l, pr)
            kb.forward_chain(); reqs = requirements(kb, env, ev)
            prob = Problem(reqs, {b.bid: b.btype for b in env.beds.values()}, {d.did: d.specialty for d in env.doctors.values()}, {q.eid: q.etype for q in env.equipment.values()})
            row = dict(n=n, seed=seed)
            for name in ("Greedy", "Windowed", "A*", "UCS"):
                if (name, seed) in dead: row[name] = {"timeout": True, "skipped": True}; continue
                r = timed(run_search, (name, prob), to); row[name] = {k: v for k, v in r.items() if k != "assignment"}
                if r.get("timeout"): dead.add((name, seed))
            rows.append(row); print("search", n, seed, {k: (round(v.get("time", -1), 2) if not v.get("timeout") else "TO") for k, v in row.items() if isinstance(v, dict)}, flush=True)
    return rows

# ---------------------------------------------------------------- C. dynamic stress test
def dynamic_stress(n_events, seed=3):
    rng = random.Random(seed); base = gen_hospital(5, seed); ag = EmergencyAgent(Environment.from_json(base)); ag.cycle("initial"); ag.execute(2)
    pool = gen_hospital(40, seed + 7)["patients"]; nxt = 0; rows = []
    for k in range(n_events):
        kind = rng.choices(["arrival", "down", "up", "deteriorate"], [.35, .2, .2, .25])[0]; env = ag.env; ev = None
        if kind == "arrival" and len(env.patients) < 9:
            p = dict(pool[nxt]); nxt += 1; p["pid"] = f"N{k}"; ev = dict(type="new_patient", patient=p)
        elif kind == "down":
            c = [b.bid for b in env.beds.values() if b.available] + [d.did for d in env.doctors.values() if d.available]; ev = dict(type="resource_down", id=rng.choice(c)) if len(c) > 3 else None
        elif kind == "up":
            c = [b.bid for b in env.beds.values() if not b.available] + [d.did for d in env.doctors.values() if not d.available]; ev = dict(type="resource_up", id=rng.choice(c)) if c else None
        else:
            pid = rng.choice(list(env.patients)); p = env.patients[pid]
            ev = dict(type="measurement", pid=pid, hr=p.hr + 14, sbp=p.sbp - 9, spo2=p.spo2 - 3, rr=p.rr + 3, temp=p.temp)
        if ev is None: continue
        t0 = time.perf_counter(); reasons = ag.handle_event(ev); row = dict(k=k, kind=ev["type"], reasons=len(reasons), replanned=False, n_patients=len(env.patients))
        if reasons:
            out = ag.cycle("replan"); row.update(replanned=True, latency=time.perf_counter() - t0, valid=out["plan_valid"][0], violations=len(out["violations"]), plan_len=len(out["plan"]), astar_expanded=out["search"]["A*"]["expanded"], ucs_expanded=out["search"]["UCS"]["expanded"])
        else: row["latency"] = time.perf_counter() - t0
        rows.append(row); print("event", k, ev["type"], "replanned" if row["replanned"] else "kept", round(row["latency"], 3), flush=True)
    return rows

# ---------------------------------------------------------------- figures
def figures(R):
    A = R["pipeline"]; ns = sorted({r["n"] for r in A}); avg = lambda key, n: np.mean([(r[key] if not isinstance(r[key], dict) else r[key].get("time", np.nan)) for r in A if r["n"] == n and not (isinstance(r[key], dict) and r[key].get("timeout"))] or [np.nan])
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for key, lab, c in [("t_facts", "facts", PAL[4]), ("t_models", "ML + DL inference", PAL[2]), ("t_logic", "forward chaining", PAL[1]), ("t_req", "requirements", PAL[3])]:
        ax[0].plot(ns, [avg(key, n) for n in ns], "o-", label=lab, color=c)
    for key, lab, c in [("greedy", "greedy search", PAL[5]), ("windowed", "windowed A*", PAL[0])]: ax[0].plot(ns, [avg(key, n) for n in ns], "s--", label=lab, color=c)
    ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_xlabel("patients"); ax[0].set_ylabel("seconds"); ax[0].legend(frameon=False, fontsize=7); ax[0].set_title("Pipeline stages vs hospital size")
    for key, lab, c in [("pop", "POP", PAL[1]), ("graphplan", "Graphplan", PAL[0])]:
        ys = [avg(key, n) for n in ns]; ax[1].plot(ns, ys, "o-", label=lab, color=c)
        for n, y in zip(ns, ys):
            if np.isnan(y): ax[1].annotate("timeout", (n, ax[1].get_ylim()[1] * .5 if False else 1e1), color=c, fontsize=7, ha="center")
    ax[1].set_xscale("log"); ax[1].set_yscale("log"); ax[1].set_xlabel("patients"); ax[1].set_ylabel("seconds"); ax[1].legend(frameon=False); ax[1].set_title("Planners (NaN = timed out)")
    plt.tight_layout(); plt.savefig("results/fig_scale_pipeline.png", dpi=170); plt.close()
    S = R["search"]; ns = sorted({r["n"] for r in S}); fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    def stat(name, n, key):
        v = [r[name][key] for r in S if r["n"] == n and not r[name].get("timeout") and r[name].get(key) is not None]; return np.mean(v) if v else np.nan
    for name, c in zip(("UCS", "A*", "Windowed", "Greedy"), (PAL[1], PAL[0], PAL[2], PAL[3])): ax[0].plot(ns, [stat(name, n, "time") for n in ns], "o-", color=c, label=name)
    ax[0].set_yscale("log"); ax[0].set_xlabel("patients"); ax[0].set_ylabel("seconds (log)"); ax[0].legend(frameon=False); ax[0].set_title("Search time (gaps = timeout)")
    for name, c in (("Windowed", PAL[2]), ("Greedy", PAL[3])):
        gaps = []
        for n in ns:
            g = [(r[name]["cost"] - r["A*"]["cost"]) / max(r["A*"]["cost"], 1e-9) * 100 for r in S if r["n"] == n and not r["A*"].get("timeout") and not r[name].get("timeout")]
            gaps.append(np.mean(g) if g else np.nan)
        ax[1].plot(ns, gaps, "o-", color=c, label=name)
    ax[1].set_xlabel("patients"); ax[1].set_ylabel("cost above optimal (%)"); ax[1].legend(frameon=False); ax[1].set_title("Solution quality vs A* optimum")
    plt.tight_layout(); plt.savefig("results/fig_scale_search.png", dpi=170); plt.close()
    D = [r for r in R["dynamic"] if r["replanned"]]; fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    ax[0].bar(range(len(D)), [r["latency"] for r in D], color=[PAL[1] if r["kind"] == "new_patient" else PAL[0] for r in D]); ax[0].set_xlabel("replanning event #"); ax[0].set_ylabel("latency (s)"); ax[0].set_title("Replanning latency (orange = new patient)")
    ax[1].hist([r["latency"] for r in D], bins=10, color=PAL[2]); ax[1].set_xlabel("latency (s)"); ax[1].set_ylabel("events"); ax[1].set_title("Distribution")
    plt.tight_layout(); plt.savefig("results/fig_scale_dynamic.png", dpi=170); plt.close()

if __name__ == "__main__":
    sizes_pipe = [5, 10, 20, 40] if QUICK else [5, 10, 20, 40, 80, 160]; sizes_search = [4, 6, 8, 10, 12, 16, 20] if QUICK else [4, 6, 8, 10, 12, 16, 20, 30, 50, 100]
    for n in sizes_pipe: json.dump(gen_hospital(n, 0), open(f"data/scale/hospital_n{n:03d}.json", "w"))
    ml, dl = MLRiskModel(), DLRiskModel(); R = {}
    R["pipeline"] = []
    for n in sizes_pipe:
        for seed in ([0, 1] if n <= 40 else [0]):
            row = pipeline(n, seed, ml, dl); R["pipeline"].append(row); print("pipeline", n, seed, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items() if k.startswith("t_")}, "pop", row["pop"].get("time", "TO"), "gp", row["graphplan"].get("time", "TO"), flush=True)
    R["search"] = search_scaling(sizes_search, [0, 1, 2], ml, dl, 12)
    R["dynamic"] = dynamic_stress(12 if QUICK else 30)
    json.dump(R, open("results/scale_results.json", "w"), indent=1, default=str); figures(R); print("DONE")

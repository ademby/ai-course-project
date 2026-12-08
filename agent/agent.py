"""Block 6 - The integrated agent: perceive -> learn(evidence) -> reason -> search -> plan -> monitor -> replan."""
import json
from .env import Environment, Patient
from .logic import fmt
from .rules import make_kb, ingest_evidence, LEVEL_RANK
from .ml import MLRiskModel
from .dl import DLRiskModel
from .search import Problem, Req, uniform_cost, a_star, greedy_priority
from .planning import build_problem, pop, graphplan, validate_sequence

DERIVED = {"HighRisk", "MediumRisk", "CriticalRisk", "RequiresUrgentEvaluation", "RequiresICU", "RequiresBed",
           "RequiresSpecialist", "RequiresEquipment"}

class EmergencyAgent:
    def __init__(self, env: Environment, model_dir="models"):
        self.env, self.ml, self.dl = env, MLRiskModel(f"{model_dir}/ml_model.joblib"), DLRiskModel(f"{model_dir}/dl_gru.npz")
        self.kb = make_kb(); self.plan = None; self.cycles = []; self.executed = 0
        self.evidence = {}

    # ---------- one full perception-to-plan cycle ----------
    def cycle(self, trigger="initial"):
        env, kb = self.env, self.kb
        out = dict(trigger=trigger, env=env.summary())
        # 1. environment -> symbolic facts
        kb.facts, kb.origin = set(), {}
        for f in env.to_facts(): kb.tell(f, "observed")
        # 2. learned evidence -> KB
        ev = {}
        for p in env.patients.values():
            ml_l, ml_p, ml_d = self.ml.predict(p)
            ingest_evidence(kb, p.pid, "ML", ml_l, ml_p); ev[p.pid] = dict(ML=(ml_l, ml_p, ml_d))
            if len(p.history) >= 3:
                dl_l, dl_p, dl_d = self.dl.predict(p)
                ingest_evidence(kb, p.pid, "DL", dl_l, dl_p); ev[p.pid]["DL"] = (dl_l, dl_p, dl_d)
        self.evidence = ev; out["evidence"] = ev
        # 3. deduction
        trace = kb.forward_chain()
        out["inference_trace"] = [(fmt(h), r, [fmt(b) for b in body]) for h, r, body in trace]
        # 4. requirements derived BY THE KB (not hand-inserted)
        reqs = []
        for pid, p in env.patients.items():
            F = {f for f in kb.facts if len(f) > 1 and f[1] == pid}
            lvl = "Critical" if ("CriticalRisk", pid) in F else "High" if ("HighRisk", pid) in F else "Medium" if ("MediumRisk", pid) in F else "Low"
            probs = [v[1] for src, v in ev[pid].items() if v[0] == lvl]
            prob = max(probs) if probs else 0.8
            bed = "ICU" if ("RequiresBed", pid, "ICU") in F else "ER" if ("RequiresBed", pid, "ER") in F else "ROOM"
            specs = [f[2] for f in F if f[0] == "RequiresSpecialist"]
            spec = "Cardiology" if "Cardiology" in specs else (specs[0] if specs else "General")
            eqs = [f[2] for f in F if f[0] == "RequiresEquipment"]
            reqs.append(Req(pid, lvl, prob, bed, spec, eqs[0] if eqs else None))
        reqs.sort(key=lambda r: -LEVEL_RANK[r.level]) if False else None
        out["requirements"] = [vars(r) for r in reqs]
        # 5. search
        beds = {b.bid: b.btype for b in env.beds.values() if b.available}
        docs = {d.did: d.specialty for d in env.doctors.values() if d.available}
        eqp = {q.eid: q.etype for q in env.equipment.values() if q.available}
        prob = Problem(reqs, beds, docs, eqp)
        res = {}
        for name, fn in (("UCS", uniform_cost), ("A*", a_star), ("Greedy", greedy_priority)):
            r = fn(prob); res[name] = {k: v for k, v in r.items() if k != "assignment"}
        best = a_star(prob)
        out["search"] = res; out["allocation"] = best["assignment"]; out["alloc_cost"] = best["cost"]
        out["violations"] = self._violations(reqs, best["assignment"])
        # 6. planning
        waiting = [p.pid for p in env.patients.values() if p.status == "waiting"]
        free = list(beds) + list(docs) + list(eqp)
        crit = [r.pid for r in reqs if r.level == "Critical"]
        ops, init, goal = build_problem(best["assignment"], crit, waiting, free)
        tr = []
        pr = pop(ops, init, goal, trace=tr)
        gp = graphplan(ops, init, goal)
        if pr:
            seq, pp, st = pr; ok, msg = validate_sequence(seq, init, goal)
            out["plan"] = [a.name for a in seq]; out["pop_stats"] = st; out["plan_valid"] = (ok, msg); out["pop_trace"] = tr
        else: out["plan"], out["plan_valid"] = [], (False, "POP failed")
        out["graphplan"] = [[a.name for a in layer] for layer in gp[0]] if gp else None
        out["graphplan_stats"] = gp[1] if gp else None
        self.plan = dict(seq=pr[0] if pr else [], init=init, goal=goal, alloc=best["assignment"], reqs=reqs,
                         resources=set(free), patients=set(env.patients))
        self.executed = 0
        self.cycles.append(out)
        return out

    def _violations(self, reqs, alloc):
        v = []
        for r, (pid, b, d, e) in zip(reqs, alloc):
            if b is None: v.append(f"{pid} ({r.level}) DEFERRED - no suitable bed: escalate / transfer to another facility")
            elif r.level == "Critical" and not b.startswith("ICU"): v.append(f"{pid} is Critical but allocated {b} (ICU unavailable)")
            if b and r.specialty == "Cardiology" and d is None: v.append(f"{pid} needs Cardiology but no doctor free")
        return v

    # ---------- execution & monitoring ----------
    def execute(self, k):
        """Pretend to execute the first k actions of the current plan (simulated world)."""
        self.executed = min(self.executed + k, len(self.plan["seq"])); return [a.name for a in self.plan["seq"][:self.executed]]

    def monitor(self):
        """Is the current plan still valid in the (possibly changed) environment? Returns list of reasons."""
        reasons, env, pl = [], self.env, self.plan
        for pid in env.patients:
            if pid not in pl["patients"]: reasons.append(f"new patient {pid} is not covered by the plan")
        used = {x for (_, b, d, e) in pl["alloc"] for x in (b, d, e) if x}
        for rid in used:
            op = any(c.get(rid) and c[rid].available for c in (env.beds, env.doctors, env.equipment))
            if not op: reasons.append(f"resource {rid} used by the plan is no longer available")
        for p in env.patients.values():                      # risk drift (new measurements)
            if p.pid in pl["patients"] and len(p.history) >= 3:
                new = self.dl.predict(p)[0]; old = next((r.level for r in pl["reqs"] if r.pid == p.pid), None)
                if new != old and old is not None: reasons.append(f"risk of {p.pid} changed {old} -> {new} (DL re-evaluation)")
        # also: remaining plan must still be executable from the current simulated state
        s = set(pl["init"])
        for a in pl["seq"][:self.executed]: s = (s - a.dele) | a.add
        for a in pl["seq"][self.executed:]:
            if not a.pre <= s: reasons.append(f"action {a} would violate its preconditions"); break
            s = (s - a.dele) | a.add
        return reasons

    def handle_event(self, ev):
        e = self.env
        if ev["type"] == "new_patient": e.add_patient(Patient(**ev["patient"]))
        elif ev["type"] == "resource_down": e.set_resource(ev["id"], False)
        elif ev["type"] == "resource_up": e.set_resource(ev["id"], True)
        elif ev["type"] == "measurement": e.add_measurement(ev["pid"], **{k: v for k, v in ev.items() if k not in ("type", "pid")})
        reasons = self.monitor()
        return reasons

    def run_scenario(self, scenario, execute_before_events=2):
        """scenario: {'events': [...]} - first cycle, partial execution, then events, then replanning."""
        steps = [self.cycle("initial")]
        done = self.execute(execute_before_events)
        self.done_before_events = done
        events = []
        for ev in scenario.get("events", []):
            reasons = self.handle_event(ev); events.append(dict(event=ev, reasons=reasons))
        reasons_all = self.monitor()
        if reasons_all: steps.append(self.cycle("replan: " + "; ".join(reasons_all)))
        return steps, events

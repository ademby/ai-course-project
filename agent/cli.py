"""Interface: JSON scenarios + a small interactive shell. Converts user input into the Environment (and hence KB facts)."""
import json, sys
from .env import Environment, Patient
from .agent import EmergencyAgent

def render(o):
    L = [f"=== CYCLE ({o['trigger']}) ===", "Environment: " + o["env"], "", "[Evidence from learning models]"]
    for pid, e in o["evidence"].items():
        L.append(f"  {pid}: " + " | ".join(f"{s}: {v[0]} ({v[1]:.2f})" for s, v in e.items()))
    L += ["", "[Logical conclusions (forward chaining, new facts)]"]
    for h, r, b in o["inference_trace"]:
        if h.split("(")[0] in ("CriticalRisk", "HighRisk", "MediumRisk", "RequiresICU", "RequiresUrgentEvaluation", "RequiresSpecialist", "RequiresBed", "RequiresEquipment"):
            L.append(f"  {h:42s} <= {r}")
    L += ["", "[Requirements handed to Search]"] + [f"  {r['pid']}: level={r['level']}({r['prob']:.2f}) bed={r['bed']} specialist={r['specialty']} equip={r['equipment']}" for r in o["requirements"]]
    L += ["", "[Search] allocation chosen by A*  (cost %.2f)" % o["alloc_cost"]] + [f"  {a}" for a in o["allocation"]]
    for n, s in o["search"].items(): L.append(f"    {n:7s} cost={s['cost']:.2f} expanded={s['expanded']} generated={s['generated']} time={s['time']*1000:.2f}ms")
    if o["violations"]: L += ["  !! constraint violations: "] + [f"     - {v}" for v in o["violations"]]
    L += ["", f"[Plan - POP] valid={o['plan_valid'][0]}  stats={o.get('pop_stats')}"] + [f"  {i+1:2d}. {a}" for i, a in enumerate(o["plan"])]
    if o["graphplan"]: L += ["[Plan - Graphplan layers] (parallel actions per time step)"] + [f"  t{i+1}: " + ", ".join(l) for i, l in enumerate(o["graphplan"])]
    return "\n".join(L)

def interactive(env):
    ag = EmergencyAgent(env); print("commands: plan | status | add | down ID | up ID | meas PID HR SBP SPO2 | why GOAL | quit")
    while True:
        try: cmd = input("agent> ").split()
        except EOFError: break
        if not cmd: continue
        c = cmd[0]
        if c == "quit": break
        elif c == "plan": print(render(ag.cycle("manual")))
        elif c == "status": print(env.summary()); print(ag.monitor() if ag.plan else "no plan yet")
        elif c == "down": print(ag.handle_event(dict(type="resource_down", id=cmd[1])))
        elif c == "up": print(ag.handle_event(dict(type="resource_up", id=cmd[1])))
        elif c == "meas": print(ag.handle_event(dict(type="measurement", pid=cmd[1], hr=float(cmd[2]), sbp=float(cmd[3]), spo2=float(cmd[4]))))
        elif c == "add":
            f = {k: input(f"  {k}: ") for k in ("pid", "age", "hr", "sbp", "spo2", "temp", "rr", "symptoms(comma)")}
            p = Patient(f["pid"], int(f["age"]), float(f["hr"]), float(f["sbp"]), float(f["spo2"]), float(f["temp"]), float(f["rr"]), [s for s in f["symptoms(comma)"].split(",") if s])
            print(ag.handle_event(dict(type="new_patient", patient=p.__dict__)))
        elif c == "why":
            ok, tr = ag.kb.resolve_query(_parse(" ".join(cmd[1:]))); print("\n".join(tr))
        if ag.plan and c in ("down", "up", "meas", "add"): print("(type 'plan' to re-plan if reasons were listed)")

def _parse(s):
    name, args = s.rstrip(")").split("("); return tuple([name] + [a.strip() for a in args.split(",")])

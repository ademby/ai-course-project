"""Web interface (standard library only): python ui_server.py  ->  http://localhost:8000
Shows the agent's evidence, logic, allocation and plan, and lets you trigger the dynamic events."""
import json, sys, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from agent.env import Environment
from agent.agent import EmergencyAgent
from agent.rules import make_kb
from agent.cli import render

BASE = "data/scenario_full.json"
EV = {"p4": json.load(open("data/scenario_dynamic_icu.json"))["events"][0],
      "icu_down": json.load(open("data/scenario_dynamic_icu.json"))["events"][1],
      "deteriorate": json.load(open("data/scenario_deterioration.json"))["events"]}
LOCK = threading.Lock()
S = {}

def reset():
    S["agent"] = EmergencyAgent(Environment.load(BASE)); S["timeline"] = []; S["last"] = None

def env_view(ag):
    e = ag.env
    return dict(patients=[dict(pid=p.pid, age=p.age, hr=p.hr, sbp=p.sbp, spo2=p.spo2, temp=p.temp, rr=p.rr, symptoms=p.symptoms, n_meas=len(p.history)) for p in e.patients.values()],
                doctors=[vars(d) for d in e.doctors.values()], beds=[vars(b) for b in e.beds.values()], equipment=[vars(q) for q in e.equipment.values()])

def state():
    ag = S["agent"]; return dict(env=env_view(ag), last=S["last"], timeline=S["timeline"], has_plan=ag.plan is not None)

def run_cycle(trigger):
    ag = S["agent"]; out = ag.cycle(trigger); S["last"] = out
    S["timeline"].append(dict(kind="cycle", text=f"Cycle ({trigger[:140]}): cost {out['alloc_cost']:.2f}, plan of {len(out['plan'])} actions, valid={out['plan_valid'][0]}"))

def apply_event(name):
    ag = S["agent"]
    if ag.plan is None: return dict(error="Run the agent first.")
    evs = EV[name] if isinstance(EV[name], list) else [EV[name]]
    reasons = []
    for ev in evs:
        reasons = ag.handle_event(ev); S["timeline"].append(dict(kind="event", text=f"EVENT {ev['type']} {json.dumps({k: v for k, v in ev.items() if k in ('id', 'pid')} | ({'pid': ev['patient']['pid']} if 'patient' in ev else {}))} -> " + ("; ".join(reasons) if reasons else "plan still valid")))
    reasons = ag.monitor()
    if reasons: run_cycle("replan: " + "; ".join(reasons))
    return {}

def why(goal):
    ag = S["agent"]; kb0 = make_kb()
    for f, o in ag.kb.origin.items():
        if o in ("observed", "ML", "DL"): kb0.tell(f, o)
    name, args = goal.rstrip(")").split("("); ok, tr = kb0.resolve_query(tuple([name] + [a.strip() for a in args.split(",")]))
    return dict(proved=ok, trace=tr)

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _send(self, obj, ctype="application/json"):
        body = (obj if isinstance(obj, str) else json.dumps(obj, default=str)).encode()
        self.send_response(200); self.send_header("Content-Type", ctype + "; charset=utf-8"); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
    def do_GET(self):
        if self.path == "/api/state":
            with LOCK: self._send(state())
        else: self._send(open("ui/index.html", encoding="utf-8").read(), "text/html")
    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0)); data = json.loads(self.rfile.read(n) or b"{}")
        with LOCK:
            err = {}
            if self.path == "/api/reset": reset()
            elif self.path == "/api/run":
                run_cycle("manual run"); S["agent"].execute(2)
            elif self.path == "/api/event": err = apply_event(data["name"])
            elif self.path == "/api/why": return self._send(why(data["goal"]))
            self._send({**state(), **err})

if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    reset(); print(f"Emergency agent UI on http://localhost:{port}  (Ctrl+C to stop)")
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()

import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from agent.logic import unify, KnowledgeBase, Rule
from agent.env import Environment
from agent.agent import EmergencyAgent
from agent.search import Problem, Req, uniform_cost, a_star
from agent.planning import build_problem, pop, graphplan, validate_sequence, Op

def test_unify():
    assert unify(("R", "?x", "C"), ("R", "P1", "C")) == {"?x": "P1"}
    assert unify(("R", "?x", "C"), ("R", "P2", "G")) is None
    assert unify(("F", "?x", ("g", "?x")), ("F", ("g", "?y"), "?y")) is None      # occurs check

def test_deduction_and_resolution():
    kb = KnowledgeBase([Rule("r1", [("A", "?x")], ("B", "?x")), Rule("r2", [("B", "?x")], ("C", "?x"))]); kb.tell(("A", "k"))
    assert kb.resolve_query(("C", "k"))[0] and not kb.resolve_query(("C", "z"))[0]
    kb.forward_chain(); assert ("C", "k") in kb.facts

def test_search_optimal():
    reqs = [Req("P1", "Critical", .9, "ICU", "Cardiology", "Oxygen"), Req("P2", "Medium", .8, "ER", "General"), Req("P3", "Low", .9, "ROOM", "General")]
    pr = Problem(reqs, {"ICU1": "ICU", "ER1": "ER", "R1": "ROOM"}, {"D1": "Cardiology", "D2": "General"}, {"O1": "Oxygen"})
    assert abs(uniform_cost(pr)["cost"] - a_star(pr)["cost"]) < 1e-9

def test_plans_valid():
    ops, init, goal = build_problem([("P1", "ICU1", "D1", "O1"), ("P2", None, None, None)], ["P1"], ["P1", "P2"], ["ICU1", "D1", "O1"])
    seq, _, _ = pop(ops, init, goal); assert validate_sequence(seq, init, goal)[0]
    layers, _ = graphplan(ops, init, goal); flat = [a for l in layers for a in l]; assert validate_sequence(flat, init, goal)[0]
    bad = [seq[-1]] + seq[:-1]; assert not validate_sequence(bad, init, goal)[0]    # reordered plan must be rejected

def test_dynamic_replan():
    sc = json.load(open("data/scenario_dynamic_icu.json")); ag = EmergencyAgent(Environment.from_json(sc))
    steps, events = ag.run_scenario(sc)
    assert len(steps) == 2 and any("ICU1" in r for r in events[-1]["reasons"])
    assert all("ICU1" not in str(a) for a in steps[1]["allocation"]) and steps[1]["plan_valid"][0]

if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"): f(); print("PASS", n)

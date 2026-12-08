"""Block 4 - Resource allocation as state-space search: Uniform-Cost Search, A*, (+ greedy baseline).
State  = (k, used_resources, assignments): the first k patients (arrival order) have been decided.
Action = Allocate(p, bed-class|None, doctor-class|None, equipment-class|None)  or Defer(p) (bed None).
Cost   = severity-weighted penalty for mismatch / missing / waiting resources (see report)."""
import heapq, itertools, time
from dataclasses import dataclass

BASE_W = {"Low": 5, "Medium": 15, "High": 40, "Critical": 100}

@dataclass
class Req:
    pid: str; level: str; prob: float; bed: str; specialty: str; equipment: str = None
    @property
    def W(self): return BASE_W[self.level] * (0.5 + 0.5 * self.prob)

def bed_cost(req, btype):
    W = req.W
    if btype is None: return 2.0 * W
    table = {"ICU": {"ICU": 0, "ER": .8 * W, "ROOM": 1.2 * W},
             "ER": {"ER": 0, "ROOM": .4 * W, "ICU": 1e6},
             "ROOM": {"ROOM": 0, "ER": 2, "ICU": 1e6}}
    return table[req.bed][btype]

def doc_cost(req, spec):
    W = req.W
    if spec is None: return .5 * W
    if spec == req.specialty: return 0
    return .25 * W if req.specialty != "General" else 2

def eq_cost(req, et):
    if req.equipment is None: return 0
    return 0 if et == req.equipment else .3 * req.W

def option_cost(req, b, d, e):
    if b is None: return 2.0 * req.W
    return bed_cost(req, b) + doc_cost(req, d) + eq_cost(req, e)

class Problem:
    def __init__(self, reqs, beds, doctors, equipment):
        self.reqs, self.beds, self.docs, self.eq = reqs, dict(beds), dict(doctors), dict(equipment)  # id -> class
        self.n = len(reqs)
    initial = property(lambda s: (0, frozenset(), ()))
    def free_classes(self, pool, used):
        seen = {}
        for rid, cls in pool.items():
            if rid not in used and cls not in seen: seen[cls] = rid
        return seen                                   # class -> representative free id
    def actions(self, state):
        k, used, _ = state; req = self.reqs[k]
        fb, fd, fe = (self.free_classes(self.beds, used), self.free_classes(self.docs, used), self.free_classes(self.eq, used))
        acts = [(None, None, None)]                   # Defer
        for bc in fb:
            for dc in list(fd) + [None]:
                ecs = [c for c in fe if c == req.equipment] + [None] if req.equipment else [None]
                for ec in ecs: acts.append((bc, dc, ec))
        out = []
        for bc, dc, ec in acts:
            ids = (fb.get(bc), fd.get(dc), fe.get(ec)); nu = used | {i for i in ids if i}
            c = option_cost(req, bc, dc, ec)
            out.append(((k + 1, frozenset(nu), state[2] + ((req.pid,) + ids,)), c))
        return out
    def goal_test(self, state): return state[0] == self.n
    def h(self, state):
        """Admissible & consistent: each remaining patient's best cost ignoring contention among them."""
        k, used, _ = state
        fb, fd, fe = (self.free_classes(self.beds, used), self.free_classes(self.docs, used), self.free_classes(self.eq, used))
        tot = 0
        for req in self.reqs[k:]:
            best = 2.0 * req.W
            for bc in fb:
                for dc in list(fd) + [None]:
                    for ec in ([c for c in fe if c == req.equipment] + [None]) if req.equipment else [None]:
                        best = min(best, option_cost(req, bc, dc, ec))
            tot += best
        return tot

def best_first(prob, use_h):
    t0 = time.perf_counter(); cnt = itertools.count()
    s0 = prob.initial; pq = [(prob.h(s0) if use_h else 0, next(cnt), 0.0, s0)]
    best_g, expanded, generated = {s0[:2]: 0.0}, 0, 1
    while pq:
        f, _, g, s = heapq.heappop(pq)
        if g > best_g.get(s[:2], 1e18) + 1e-9: continue
        if prob.goal_test(s):
            return dict(cost=g, assignment=s[2], expanded=expanded, generated=generated, time=time.perf_counter() - t0)
        expanded += 1
        for s2, c in prob.actions(s):
            g2 = g + c; key = s2[:2]
            if g2 < best_g.get(key, 1e18) - 1e-9:
                best_g[key] = g2; generated += 1
                heapq.heappush(pq, (g2 + (prob.h(s2) if use_h else 0), next(cnt), g2, s2))
    return None

def uniform_cost(prob): return best_first(prob, False)
def a_star(prob): return best_first(prob, True)

def greedy_priority(prob):
    """Baseline: serve patients in priority order, each takes the locally cheapest option (no look-ahead)."""
    t0 = time.perf_counter(); order = sorted(range(prob.n), key=lambda i: -prob.reqs[i].W)
    used, asg, cost = frozenset(), {}, 0.0
    for i in order:
        req = prob.reqs[i]; st = (i, used, ())
        # reuse action generator on a fake state index
        prob2 = prob; k_save = i
        fb, fd, fe = (prob.free_classes(prob.beds, used), prob.free_classes(prob.docs, used), prob.free_classes(prob.eq, used))
        best = (2.0 * req.W, (None, None, None))
        for bc in fb:
            for dc in list(fd) + [None]:
                for ec in ([c for c in fe if c == req.equipment] + [None]) if req.equipment else [None]:
                    c = option_cost(req, bc, dc, ec)
                    if c < best[0]: best = (c, (bc, dc, ec))
        bc, dc, ec = best[1]; ids = (fb.get(bc), fd.get(dc), fe.get(ec))
        used = used | {x for x in ids if x}; asg[i] = (req.pid,) + ids; cost += best[0]
    return dict(cost=cost, assignment=tuple(asg[i] for i in range(prob.n)), expanded=prob.n, generated=prob.n, time=time.perf_counter() - t0)

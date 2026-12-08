"""Block 5 - Planning. Two planners:
  * POP  (partial-order / plan-space planning: agenda, causal links, threats, demotion/promotion, backtracking)
  * Graphplan (planning graph with mutexes + backward extraction -> layered plan)
Operators are STRIPS-style with preconditions / add / delete lists. The allocation chosen by Search fixes the
operator arguments, so the planner works on *ground* operators (binding constraints B are therefore trivial)."""
import itertools, time
from dataclasses import dataclass

@dataclass(frozen=True)
class Op:
    name: str
    pre: frozenset
    add: frozenset
    dele: frozenset = frozenset()
    def __str__(self): return self.name

def mk(name, pre, add, dele=()): return Op(name, frozenset(pre), frozenset(add), frozenset(dele))

def build_problem(allocation, critical, patients_waiting, free_resources):
    """allocation: tuples (pid, bed|None, doctor|None, equip|None) from Search. Returns (ops, init, goal)."""
    ops, goal = [], set()
    init = {("PatientWaiting", p) for p in patients_waiting} | {("Available", r) for r in free_resources}
    init |= {("CriticalRisk", p) for p in critical}
    for pid, b, d, e in allocation:
        if b is None:
            ops.append(mk(f"Enqueue({pid})", [("PatientWaiting", pid)], [("Queued", pid)])); goal.add(("Queued", pid)); continue
        rb_pre = [("PatientWaiting", pid), ("Available", b)]
        if b.startswith("ICU"): rb_pre.append(("CriticalRisk", pid))
        ops.append(mk(f"ReserveBed({pid},{b})", rb_pre, [("BedReserved", pid, b)], [("Available", b)]))
        tr_pre = [("BedReserved", pid, b)]
        if d:
            ops.append(mk(f"AssignDoctor({pid},{d})", [("PatientWaiting", pid), ("Available", d)], [("DoctorAssigned", pid, d)], [("Available", d)]))
            ops.append(mk(f"UrgentEvaluation({pid},{d})", [("DoctorAssigned", pid, d)], [("Evaluated", pid)]))
            tr_pre.append(("Evaluated", pid))
        ops.append(mk(f"Transfer({pid},{b})", tr_pre, [("InBed", pid, b)], [("PatientWaiting", pid)]))
        mon_pre = [("InBed", pid, b)]
        if e:
            ops.append(mk(f"AssignEquipment({pid},{e})", [("Available", e)], [("EquipmentAssigned", pid, e)], [("Available", e)]))
            mon_pre.append(("EquipmentAssigned", pid, e))
        ops.append(mk(f"StartMonitoring({pid},{b})", mon_pre, [("Monitored", pid)]))
        if d:
            ops.append(mk(f"Reevaluate({pid},{d})", [("Monitored", pid), ("DoctorAssigned", pid, d)], [("Reevaluated", pid)]))
            goal.add(("Reevaluated", pid))
        else: goal.add(("Monitored", pid))
    return ops, frozenset(init), frozenset(goal)

# ---------------------------------------------------------------- POP (partial-order planner)
START = Op("Start", frozenset(), frozenset())
FINISH = Op("Finish", frozenset(), frozenset())

class Plan:
    def __init__(self, acts, order, links, agenda):
        self.acts, self.order, self.links, self.agenda = acts, order, links, agenda   # acts: list[Op]
    def copy(self): return Plan(list(self.acts), set(self.order), set(self.links), list(self.agenda))
    def before(self, a, b):             # transitive closure query: a <* b ?
        seen, st = set(), [a]
        while st:
            x = st.pop()
            for (u, v) in self.order:
                if u == x and v not in seen:
                    if v == b: return True
                    seen.add(v); st.append(v)
        return False
    def consistent_add(self, a, b):     # adding a<b keeps a strict partial order iff no b<*a
        return a != b and not self.before(b, a)

def pop(ops, init, goal, max_nodes=20000, trace=None):
    """Returns (plan_steps_linearised, partial_plan, stats) or None."""
    stats = dict(nodes=0, threats_resolved=0, backtracks=0)
    start = Op("Start", frozenset(), frozenset(init)); finish = Op("Finish", frozenset(goal), frozenset())
    acts = [start, finish]; order = {(0, 1)}
    agenda = [(1, p) for p in sorted(goal, key=str)]
    def log(m):
        if trace is not None: trace.append(m)
    def threats(plan, link, k):
        i, p, j = link; a = plan.acts[k]
        return k not in (i, j) and p in a.dele and plan.consistent_add(i, k) and plan.consistent_add(k, j) \
            and not plan.before(k, i) and not plan.before(j, k)
    def resolve(plan, new_links, new_acts):
        """Yield plans where every threat involving a new link / new action is resolved (demote | promote)."""
        pend = [(l, k) for l in plan.links for k in range(len(plan.acts))
                if threats(plan, l, k) and (l in new_links or k in new_acts)]
        if not pend: yield plan; return
        (i, p, j), k = pend[0]
        for kind in ("demote", "promote"):
            q = plan.copy()
            a, b = (k, i) if kind == "demote" else (j, k)
            if q.consistent_add(a, b):
                q.order.add((a, b)); stats["threats_resolved"] += 1
                log(f"  threat: {q.acts[k]} deletes {p} on link {q.acts[i]}->{q.acts[j]}  => {kind} ({q.acts[a]} < {q.acts[b]})")
                yield from resolve(q, new_links, new_acts)
    def rec(plan):
        stats["nodes"] += 1
        if stats["nodes"] > max_nodes: return None
        if not plan.agenda: return plan
        (j, p) = plan.agenda[0]; rest = plan.agenda[1:]
        cands = [(i, False) for i, a in enumerate(plan.acts) if i != j and p in a.add and plan.consistent_add(i, j)]
        cands += [(o, True) for o in ops if p in o.add and all(o is not a for a in plan.acts)]
        cands.sort(key=lambda c: (c[0] != 0 if not c[1] else 2, 0))        # prefer Start, then existing, then new ops
        for c, is_new in cands:
            q = plan.copy(); q.agenda = list(rest)
            if is_new:
                q.acts.append(c); i = len(q.acts) - 1
                q.order |= {(0, i), (i, 1)}
                q.agenda += [(i, pp) for pp in sorted(c.pre, key=str)]
                log(f"add action {c} to achieve {p} for {q.acts[j]}")
            else:
                i = c; log(f"reuse {q.acts[i]} to achieve {p} for {q.acts[j]}")
            if not q.consistent_add(i, j): continue
            q.order.add((i, j)); link = (i, p, j); q.links.add(link)
            for q2 in resolve(q, {link}, {i} if is_new else set()):
                r = rec(q2)
                if r: return r
            stats["backtracks"] += 1
        return None
    res = rec(Plan(acts, order, set(), agenda))
    if not res: return None
    return linearise(res), res, stats

def linearise(plan):
    """Topological sort (any linear order consistent with the partial order is a valid execution sequence)."""
    n = len(plan.acts); indeg = [0] * n; adj = [[] for _ in range(n)]
    for u, v in plan.order: adj[u].append(v); indeg[v] += 1
    ready = sorted([i for i in range(n) if indeg[i] == 0]); out = []
    while ready:
        x = ready.pop(0); out.append(x)
        for y in adj[x]:
            indeg[y] -= 1
            if indeg[y] == 0: ready.append(y)
    return [plan.acts[i] for i in out if plan.acts[i].name not in ("Start", "Finish")]

def validate_sequence(seq, init, goal):
    """STRIPS simulation: every precondition must hold when the action is executed."""
    s = set(init)
    for a in seq:
        if not a.pre <= s: return False, f"precondition of {a} violated: missing {sorted(a.pre - s, key=str)}"
        s = (s - a.dele) | a.add
    if not set(goal) <= s: return False, f"goal not reached: missing {sorted(set(goal) - s, key=str)}"
    return True, "valid"

# ---------------------------------------------------------------- Graphplan (planning graph)
def dependent(a, b):
    return bool(a.dele & (b.pre | b.add)) or bool(b.dele & (a.pre | a.add))

def graphplan(ops, init, goal, max_levels=20):
    t0 = time.perf_counter()
    noop = lambda p: Op(f"noop{p}", frozenset([p]), frozenset([p]))
    P = [frozenset(init)]; A = [None]; mP = [set()]; mA = [None]
    goal = frozenset(goal)
    def expand():
        Pi = P[-1]
        acts = [o for o in ops if o.pre <= Pi and not any(frozenset((x, y)) in mP[-1] for x, y in itertools.combinations(sorted(o.pre, key=str), 2))]
        acts += [noop(p) for p in Pi]
        mut = set()
        for a, b in itertools.combinations(acts, 2):
            if dependent(a, b) or any(frozenset((x, y)) in mP[-1] for x in a.pre for y in b.pre if x != y):
                mut.add(frozenset((a.name, b.name)))
        newP = frozenset(p for a in acts for p in a.add)
        mp = set()
        for p, q in itertools.combinations(sorted(newP, key=str), 2):
            ap = [a for a in acts if p in a.add]; aq = [a for a in acts if q in a.add]
            if all(frozenset((a.name, b.name)) in mut or a.name == b.name and False for a in ap for b in aq) \
               and not any(p in a.add and q in a.add for a in acts):
                mp.add(frozenset((p, q)))
        A.append(acts); mA.append(mut); P.append(newP); mP.append(mp)
    def goal_ok(i): return goal <= P[i] and not any(frozenset(pq) in mP[i] for pq in itertools.combinations(sorted(goal, key=str), 2))
    nogood = {}
    def extract(g, i):
        if i == 0: return [] if g <= P[0] else None
        key = (g, i)
        if key in nogood: return None
        gl = sorted(g, key=str)
        def pick(idx, chosen):
            if idx == len(gl):
                pre = frozenset(p for a in chosen for p in a.pre)
                sub = extract(pre, i - 1)
                return None if sub is None else sub + [[a for a in chosen if not a.name.startswith("noop")]]
            p = gl[idx]
            if any(p in a.add for a in chosen): return pick(idx + 1, chosen)
            for a in sorted([a for a in A[i] if p in a.add], key=lambda a: a.name.startswith("noop") is False):
                if all(frozenset((a.name, b.name)) not in mA[i] for b in chosen):
                    r = pick(idx + 1, chosen + [a])
                    if r is not None: return r
            return None
        r = pick(0, [])
        if r is None: nogood[key] = True
        return r
    for lvl in range(max_levels + 1):
        if goal_ok(lvl):
            r = extract(goal, lvl)
            if r is not None:
                return [l for l in r if l], dict(levels=lvl, time=time.perf_counter() - t0)
        if lvl > 0 and P[-1] == P[-2] and mP[-1] == mP[-2]: return None
        expand()
    return None

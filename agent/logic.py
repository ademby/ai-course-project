"""Block 2 - Unification, forward/backward deduction, first-order resolution refutation (with traces).
Variables are strings starting with '?'. Atoms are tuples ('Pred', t1, ...). A literal is (sign, atom);
a clause is a frozenset of literals."""
import itertools

def is_var(t): return isinstance(t, str) and t.startswith("?")

def walk(t, s):
    while is_var(t) and t in s: t = s[t]
    return t

def occurs(v, t, s):
    t = walk(t, s)
    if t == v: return True
    return isinstance(t, tuple) and any(occurs(v, x, s) for x in t)

def unify(a, b, s=None):
    """Most general unifier with occurs check; returns dict or None."""
    s = {} if s is None else s
    a, b = walk(a, s), walk(b, s)
    if a == b: return s
    if is_var(a): return None if occurs(a, b, s) else {**s, a: b}
    if is_var(b): return None if occurs(b, a, s) else {**s, b: a}
    if isinstance(a, tuple) and isinstance(b, tuple) and len(a) == len(b):
        for x, y in zip(a, b):
            s = unify(x, y, s)
            if s is None: return None
        return s
    return None

def subst(t, s):
    t = walk(t, s)
    return tuple(subst(x, s) for x in t) if isinstance(t, tuple) else t

def fmt(a):
    if isinstance(a, tuple): return f"{a[0]}({','.join(fmt(x) for x in a[1:])})"
    return str(a)

_ctr = itertools.count(1)
def rename(t):
    n = next(_ctr)
    def r(t):
        if is_var(t): return f"{t}_{n}"
        return tuple(r(x) for x in t) if isinstance(t, (tuple, list)) else t
    return r(t)

class Rule:
    def __init__(self, name, body, head):
        self.name, self.body, self.head = name, [tuple(b) for b in body], tuple(head)
    def __str__(self): return f"{self.name}: " + " AND ".join(fmt(b) for b in self.body) + " -> " + fmt(self.head)

class KnowledgeBase:
    def __init__(self, rules=None):
        self.facts, self.rules = set(), list(rules or [])
        self.origin = {}        # fact -> 'observed' | 'ML' | 'DL' | rule name
    def tell(self, fact, origin="observed"):
        fact = tuple(fact)
        if fact not in self.facts: self.facts.add(fact); self.origin[fact] = origin
    def retract_pred(self, preds):
        self.facts = {f for f in self.facts if f[0] not in preds}
        self.origin = {f: o for f, o in self.origin.items() if f in self.facts}

    # ----- forward chaining (deduction) -----
    def match_body(self, body, s, facts):
        if not body: yield s; return
        for f in facts:
            if f[0] != body[0][0] or len(f) != len(body[0]): continue
            s2 = unify(body[0], f, dict(s))
            if s2 is not None: yield from self.match_body(body[1:], s2, facts)
    def forward_chain(self):
        trace, changed = [], True
        while changed:
            changed = False
            for r in self.rules:
                for s in list(self.match_body(r.body, {}, list(self.facts))):
                    h = subst(r.head, s)
                    if h not in self.facts:
                        self.facts.add(h); self.origin[h] = r.name; changed = True
                        trace.append((h, r.name, [subst(b, s) for b in r.body]))
        return trace

    # ----- backward chaining (SLD) -----
    def backward(self, goal, depth=0, s=None, trace=None, maxd=12):
        s = {} if s is None else s
        trace = [] if trace is None else trace
        if depth > maxd: return
        g = subst(goal, s)
        for f in list(self.facts):
            s2 = unify(g, f, dict(s))
            if s2 is not None:
                trace.append("  " * depth + f"{fmt(g)}  <- fact {fmt(f)}")
                yield s2
        for r in self.rules:
            body, head = rename((r.body, r.head))
            s2 = unify(g, tuple(head), dict(s))
            if s2 is None: continue
            trace.append("  " * depth + f"{fmt(g)}  <- rule {r.name}")
            def prove(goals, s3):
                if not goals: yield s3; return
                for s4 in self.backward(tuple(goals[0]), depth + 1, s3, trace, maxd):
                    yield from prove(goals[1:], s4)
            yield from prove(list(body), s2)

    def ask(self, goal):
        trace = []
        for s in self.backward(tuple(goal), trace=trace): return True, trace
        return False, trace

    # ----- resolution refutation -----
    def clauses(self):
        cl = [frozenset([(True, f)]) for f in self.facts]
        for r in self.rules:
            cl.append(frozenset([(False, b) for b in r.body] + [(True, r.head)]))
        return cl

    def resolve_query(self, goal, max_steps=20000):
        """Refutation: add NOT goal, derive empty clause. Set-of-support strategy, shortest clause first."""
        goal = tuple(goal)
        kb = self.clauses()
        neg = frozenset([(False, goal)])
        sos, used, steps = [neg], [], 0
        parents = {neg: (None, None, None)}
        seen = {neg}
        def std(c):
            n = next(_ctr)
            def r(t):
                if is_var(t): return f"{t}#{n}"
                return tuple(r(x) for x in t) if isinstance(t, tuple) else t
            return frozenset((sg, r(a)) for sg, a in c)
        while sos and steps < max_steps:
            sos.sort(key=len)
            c1 = sos.pop(0); used.append(c1)
            for c2 in sorted(kb + used, key=len):
                c2s = std(c2)
                for (s1, a1) in c1:
                    for (s2, a2) in c2s:
                        if s1 == s2 or a1[0] != a2[0]: continue
                        mgu = unify(a1, a2)
                        if mgu is None: continue
                        steps += 1
                        res = frozenset((sg, subst(a, mgu)) for sg, a in ((c1 - {(s1, a1)}) | (c2s - {(s2, a2)})))
                        if res in seen: continue
                        if any((True, a) in res and (False, a) in res for _, a in res): continue
                        seen.add(res); parents[res] = (c1, c2, mgu)
                        if not res: return True, self._trace(res, parents, goal, steps)
                        sos.append(res)
        return False, [f"No refutation found after {steps} resolution steps: {fmt(goal)} is not entailed."]

    def _trace(self, empty, parents, goal, steps):
        def cs(c): return "[]" if not c else "{" + " v ".join(("" if sg else "~") + fmt(a) for sg, a in sorted(c, key=str)) + "}"
        lines, seen = [f"Goal: {fmt(goal)}  (negated goal added; {steps} resolution attempts)"], set()
        def walk_(c):
            p1, p2, mgu = parents.get(c, (None, None, None))
            if p1 is None or c in seen: return
            seen.add(c); walk_(p1); walk_(p2)
            lines.append(f"  {cs(p1)}  +  {cs(p2)}  ==>  {cs(c)}")
        walk_(empty)
        lines.append("Empty clause derived  =>  KB |= " + fmt(goal))
        return lines

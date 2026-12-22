"""Exact target recovery with grouped sensors, erasures and arbitrary errors."""
from functools import lru_cache
from itertools import combinations
import re
import sympy as s


def check(ok, why):
    if not ok:
        raise ValueError(why)


def scalar(v):
    if type(v) is int:
        return s.Integer(v)
    check(type(v) is str and re.fullmatch(r'-?(?:0|[1-9][0-9]*)(?:/[1-9][0-9]*)?',v),
          "expected integer or fraction")
    a,_,b = v.partition("/")
    return s.Rational(int(a), int(b or 1))


def matrix(rows, n):
    check(type(rows) is list and len(rows)>0 and all(type(r) is list and len(r)==n
                                                   for r in rows), "bad dimensions")
    return s.Matrix([[scalar(x) for x in row] for row in rows])


def rows(m):
    return [[str(x) for x in row] for row in m.tolist()]


def vector(m):
    return list(map(str, m))


def stack(ms,n):
    return s.Matrix.vstack(*ms) if ms else s.zeros(0,n)


def subsets(names,k):
    return combinations(names, min(k,len(names)))


def without(names,deleted):
    return tuple(x for x in names if x not in deleted)


class Problem:
    def __init__(self,r):
        check(type(r) is dict and {'target','sensors'}<=r.keys()<=
              {'target','sensors','errors','erasures'}, "unexpected request")
        t = r['target']
        check(type(t) is list and t and type(t[0]) is list and t[0],"missing target")
        self.n = len(t[0])
        self.T = matrix(t,self.n)
        check(not self.T.is_zero_matrix, "zero target excluded")
        self.e,self.h = r.get('errors',0),r.get('erasures',0)
        check(all(type(d) is int and d>=0 for d in (self.e,self.h)),"bad fault counts")
        self.d = self.e*2+self.h
        self.ops,self.cost,self.base = {},{},[]
        sensors = r['sensors']
        check(type(sensors) is list and len(sensors)<=16,"at most 16 blocks")
        for item in sensors:
            check(type(item) is dict and set(item)=={'id','rows','cost'},"sensor schema")
            i,c = item['id'],item['cost']
            check(type(i) is str and i and i not in self.ops and type(c) is int and c>=0,
                  "unique nonempty id and nonnegative integer cost required")
            self.ops[i] = matrix(item['rows'],self.n)
            self.cost[i] = c
            if c==0:
                self.base.append(i)
        self.names = tuple(sorted(self.ops))
        self.base = tuple(sorted(self.base))
        self.options = without(self.names,self.base)
        check(len(self.options)<=12,"at most 12 optional blocks")

    def A(self,ids):
        return stack([self.ops[i] for i in ids],self.n)

    def price(self,ids):
        return sum(self.cost[i] for i in ids)

    def order(self):
        opts = self.options
        return sorted((tuple(sorted(self.base+c)) for j in range(len(opts)+1)
                       for c in combinations(opts,j)),key=lambda a:(self.price(a),len(a),a))

    def statistics(self):
        a = self.A(self.base)
        k = a.nullspace()
        b = s.Matrix.hstack(*k) if k else s.zeros(self.n,0)
        tk = self.T*b
        gains = {}
        for i in self.options:
            ck = self.ops[i]*b
            gains[i] = {'state':ck.rank(),'target':tk.rank()+ck.rank()-tk.col_join(ck).rank()}
        return dict(base=list(self.base),kernel_basis=[vector(v) for v in k],
                    state_ambiguity=len(k),target_ambiguity=tk.rank(),single_gains=gains)


def _failure(p,ids,obstruction):
    for lost in subsets(ids,p.d):
        v = obstruction(without(ids,lost))
        if v is not None:
            return {'chosen':list(ids),'deleted':list(lost),'witness':vector(v)}
    return None


def _left(T,A):
    # Restrict to an independent subset of the surviving rows.
    idx = list(A.T.rref()[1])
    l = s.zeros(T.rows,A.rows)
    if idx:
        part = A[idx,:].T.gauss_jordan_solve(T.T)[0].T
        for j,k in enumerate(idx):
            l[:,k] = part[:,j]
    return l


def build(request):
    p = Problem(request)

    @lru_cache(None)
    def obstruction(ids):
        return next((v for v in p.A(ids).nullspace() if not (p.T*v).is_zero_matrix),None)

    result = dict(schema='linear/1',baseline=p.statistics(),deletion_budget=p.d)
    bad = _failure(p,p.names,obstruction)
    if bad:
        return dict(result,status='impossible',failures=[bad])
    # A failing superset certifies all subsets. Only keep maximal failed designs.
    failures = []
    for ids in p.order():
        bad = _failure(p,ids,obstruction)
        if bad is None:
            rec = [{'deleted':list(d),'L':rows(_left(p.T,p.A(without(ids,d))))}
                   for d in subsets(ids,p.d)]
            return dict(result,status='optimal',chosen=list(ids),cost=p.price(ids),
                        reconstructions=rec,failures=failures)
        failures = [b for b in failures if not set(b['chosen'])<=set(ids)] + [bad]
    raise RuntimeError('lost feasible design')


def verify(request,result):
    p = Problem(request)
    check(type(result) is dict and result.get('schema')=='linear/1',"unknown schema")
    status = result.get('status')
    check(status in ('optimal','impossible'),"bad status")
    fields = {'schema','status','baseline','failures','deletion_budget'}
    if status=='optimal':
        fields.update({'chosen','cost','reconstructions'})
    check(set(result)==fields and result['deletion_budget']==p.d and
          type(result['deletion_budget']) is int,"result fields")
    import json
    check(json.dumps(result['baseline'],sort_keys=True)==json.dumps(p.statistics(),sort_keys=True),
          "wrong baseline diagnostics")
    # Verify the baseline target defect by an independent rank identity.
    a = p.A(p.base)
    check(a.col_join(p.T).rank()-a.rank()==result['baseline']['target_ambiguity'],
          "baseline target rank")
    designs = p.order()
    need = [p.names]
    if status=='optimal':
        chosen = result['chosen']
        check(type(chosen) is list and tuple(chosen) in designs and
              type(result['cost']) is int and p.price(chosen)==result['cost'],"bad design")
        need = designs[:designs.index(tuple(chosen))]
        rec = result['reconstructions']
        cuts = list(subsets(chosen,p.d))
        check(type(rec) is list and len(rec)==len(cuts),"incomplete deletion cover")
        for d,r in zip(cuts,rec):
            check(type(r) is dict and set(r)=={'deleted','L'} and r['deleted']==list(d),
                  "omitted or substituted cut")
            A = p.A(without(chosen,d))
            L = matrix(r['L'],A.rows)
            check(L*A==p.T,"reconstruction identity failed")
    failed = result['failures']
    check(type(failed) is list,"missing lower bounds")
    covers = []
    for f in failed:
        check(type(f) is dict and set(f)=={'chosen','deleted','witness'} and
              type(f['chosen']) is list and type(f['deleted']) is list and
              tuple(f['chosen']) in need,"invalid lower bound design")
        c,d = f['chosen'],f['deleted']
        check(all(type(i) is str for i in d) and d==sorted(set(d)) and set(d)<=set(c) and len(d)<=p.d,"bad fault support")
        v = matrix([f['witness']],p.n).T
        check((p.A(without(c,d))*v).is_zero_matrix and not (p.T*v).is_zero_matrix,
              "collision not demonstrated")
        covers.append(set(c))
    check(all(any(set(c)<=C for C in covers) for c in need),"missing optimality witness")


def decode(request,result,observations):
    """Return the unique target and one compatible state, under the fault promise."""
    verify(request,result)
    check(result['status']=='optimal',"no decoder available")
    p = Problem(request)
    chosen = result['chosen']
    check(type(observations) is dict and observations.keys()<=set(chosen) and
          len(chosen)-len(observations)<=p.h,"unknown or too many missing channels")
    ys = {i:matrix([v],p.ops[i].rows).T for i,v in observations.items()}
    present = sorted(ys)
    for discard in subsets(present,p.e):
        keep = without(present,discard)
        A = p.A(keep)
        y = stack([ys[i] for i in keep],1)
        try:
            x,free = A.gauss_jordan_solve(y)
        except ValueError:
            continue
        x = x.xreplace({t:0 for t in free})
        mismatches = [i for i in present if p.ops[i]*x!=ys[i]]
        if len(mismatches)<=p.e:
            return dict(target=vector(p.T*x),compatible_state=vector(x),mismatches=mismatches)
    raise ValueError('no state consistent with the declared error budget')


def examples():
    def sensor(i,r,c):
        return dict(id=i,rows=r,cost=c)
    return {
        "linear-synergy":dict(target=[[1,0,0,0]],sensors=[
            sensor('anchor',[[0,0,1,0]],0),sensor('mix',[[1,1,0,0]],1),
            sensor('nuisance',[[0,1,0,0]],1),sensor('direct',[[1,0,0,0]],5)]),
        "linear-faults":dict(target=[[1,0,0],[0,1,0]],errors=1,erasures=1,
            sensors=[sensor('s'+str(i),[[1,i,0]],i+1) for i in range(6)]),
        "linear-impossible":dict(target=[[1,0]],errors=1,
            sensors=[sensor('a',[[1,1],[0,1]],2),sensor('b',[[1,0]],1)]),
    }

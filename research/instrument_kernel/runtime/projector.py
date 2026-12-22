"""Certified rational spectral cut and exact CRT lift over QQ[x]."""

from fractions import Fraction
import re

import sympy as sp

_X, _Y = sp.symbols("x y")
_FIELDS = {"P", "N", "D", "inner", "rho", "outer", "q"}


def _check(ok, msg):
    if not ok:
        raise ValueError(msg)


def _rational(v):
    if type(v) is int:
        return sp.Integer(v)
    _check(type(v) is str and re.fullmatch(r"-?(?:0|[1-9][0-9]*)(?:/[1-9][0-9]*)?", v),
           "expected an integer or rational string")
    f = Fraction(v)
    return sp.Rational(f.numerator, f.denominator)


def _poly(data):
    _check(type(data) is list and data, "expected descending coefficient list")
    c = [_rational(v) for v in data]
    _check(len(c) == 1 or c[0] != 0, "leading zero")
    return sp.Poly.from_list(c, _X, domain=sp.QQ)


def _coeff(p):
    return [str(t) for t in p.all_coeffs()]


def _validate(request):
    _check(type(request) is dict and set(request) == _FIELDS
           and all(type(k) is str for k in request), "wrong projector request fields")
    p, n, d = (_poly(request[key]) for key in ("P", "N", "D"))
    _check(2 <= p.degree() <= 64 and p.LC() == 1
           and all(c.q == 1 for c in p.all_coeffs()), "need monic integral P of degree 2..64")
    _check(not d.is_zero and d.gcd(p).is_one, "map denominator has a spectral pole")
    a, r, b = (_rational(request[key]) for key in ("inner", "rho", "outer"))
    _check(0 < a < r < b, "need 0 < inner < rho < outer")
    q = request["q"]
    _check(type(q) is int and 1 <= q <= 512, "q must be an integer from 1 to 512")
    return p, n.rem(p), d.rem(p), a, r, b, q


def _matrix(u, p):
    """Columns of multiplication by u in the ascending monomial basis."""
    cols = []
    for _ in range(p.degree()):
        cols.append([u.nth(i) for i in range(p.degree())])
        u = (u * _X).rem(p)
    return sp.Matrix(cols).T


def _image(n, d, p, checking):
    if checking:
        image = sp.resultant(p.as_expr(), _Y * d.as_expr() - n.as_expr(), _X)
        return sp.Poly(image, _Y, domain=sp.QQ).monic()
    phi = (n * d.invert(p)).rem(p)
    return sp.Poly.from_list(_matrix(phi, p).charpoly().all_coeffs(), _Y, domain=sp.QQ)


def _count(poly, radius):
    """Strict Pellet inequality on Graeffe iterates, counting multiplicity."""
    for depth in range(9):
        c = poly.all_coeffs()[::-1]
        weights = [abs(v) * radius**i for i, v in enumerate(c)]
        k = weights.index(max(weights))
        if 2 * weights[k] > sum(weights):
            return {"count": k, "depth": depth}
        if depth < 8:
            even = sp.Poly.from_list(c[::2][::-1], _Y, domain=sp.QQ)
            odd = sp.Poly.from_list(c[1::2][::-1], _Y, domain=sp.QQ)
            poly = (even**2 - odd**2 * _Y).monic()
            radius = radius**2
    raise ValueError("strict gap witness unavailable at depths 0..8")


def _tracer(p, checking):
    degree = p.degree()
    if checking:
        return lambda u: _matrix(u.rem(p), p).trace()
    # Newton sums of the full spectrum give Tr(m_u) for any residue u.
    c = p.all_coeffs()
    sums = [sp.Integer(degree)]
    for j in range(1, degree):
        sums.append(-j * c[j] - sum(c[i] * sums[j-i] for i in range(1, j)))
    return lambda u: sum(t * s for t, s in zip(u.rem(p).all_coeffs()[::-1], sums))


def _intervals(moments):
    coeff = [(sp.S.One, sp.S.One)]
    rows = []
    for j in range(1, len(moments) + 1):
        lo = hi = sp.S.Zero
        for i in range(1, j + 1):
            products = [s * c for s in moments[i-1] for c in coeff[j-i]]
            lo -= max(products)
            hi -= min(products)
        pair = lo / j, hi / j
        coeff.append(pair)
        rows.append({"interval": [str(x) for x in pair],
                     "integers": [int(sp.ceiling(pair[0])), int(sp.floor(pair[1]))]})
    return rows


def _powmod(u, q, p):
    v = p.one
    while q:
        if q & 1:
            v = (v * u).rem(p)
        u = (u * u).rem(p)
        q >>= 1
    return v


def _witness(result, key, degree):
    _check(key in result, "missing " + key)
    u = _poly(result[key])
    _check(u.degree() < degree, "unreduced " + key)
    return u


def _run(request, supplied=None):
    checking = supplied is not None
    p, n, d, a, r, b, q = _validate(request)
    degree = p.degree()
    image = _image(n, d, p, checking)
    inner, outer = _count(image, a), _count(image, b)
    k = inner["count"]
    _check(0 < k < degree and outer["count"] == k, "need a nontrivial certified annular split")
    num = _powmod(d.mul_ground(r), q, p)
    den = num - _powmod(n, q, p)
    if checking:
        u = _witness(supplied, "filter", degree)
        _check((u * den - num).rem(p).is_zero, "filter congruence failed")
    else:
        u = (num * den.invert(p)).rem(p)
    trace = _tracer(p, checking)
    eps_in = a**q / (r**q - a**q)
    eps_out = r**q / (b**q - r**q)
    bound = k * eps_in + (degree - k) * eps_out
    radius = 1 + max(abs(c) for c in p.all_coeffs()[1:])
    moments = []
    v = u
    for j in range(1, k + 1):
        v = (v * _X).rem(p)
        center = trace(v)
        error = bound * radius**j
        moments.append((center - error, center + error))
    rows = _intervals(moments)
    out = {"image": _coeff(image), "inner": inner, "outer": outer,
           "filter": _coeff(u), "filter_defect": _coeff((u*u - u).rem(p)),
           "errors": [str(eps_in), str(eps_out)], "cauchy_radius": str(radius),
           "moments": [[str(t) for t in pair] for pair in moments],
           "coefficients": rows}
    ranges = [row["integers"] for row in rows]
    if any(lo > hi for lo, hi in ranges):
        return dict(out, status="obstructed", reason="empty_integer_interval")
    if any(lo < hi for lo, hi in ranges):
        return dict(out, status="unresolved", reason="ambiguous_coefficients")
    f = _poly([1] + [lo for lo, _ in ranges])
    g, rem = p.div(f)
    out["candidate"] = _coeff(f)
    if not rem.is_zero:
        return dict(out, status="obstructed", reason="nondivisor")
    if not g.gcd(f).is_one:
        return dict(out, status="obstructed", reason="split_primary_block")
    if checking:
        e = _witness(supplied, "candidate_idempotent", degree)
    else:
        e = (g * g.invert(f)).rem(p)
    _check(e.rem(f).is_one and e.rem(g).is_zero and (e*e - e).rem(p).is_zero,
           "CRT witness failed")
    out["candidate_idempotent"] = _coeff(e)
    t = trace(u * e)
    err = k * max(eps_in, eps_out)
    # Number of selected roots shared with f, with algebraic multiplicity.
    low = max(0, 2*k-degree, int(sp.ceiling(t - err)))
    high = min(k, int(sp.floor(t + err)))
    _check(low <= high, "inconsistent overlap interval")
    out["overlap"] = {"trace": str(t), "error": str(err), "integers": [low, high]}
    if high < k:
        return dict(out, status="obstructed", reason="wrong_ownership")
    if low != k:
        return dict(out, status="unresolved", reason="ambiguous_ownership")
    return dict(out, status="certified", factor=_coeff(f), complement=_coeff(g),
                projector=_coeff(e))


def _same(a, b):
    if type(a) is not type(b):
        return False
    if type(a) is dict:
        return (all(type(key) is str for key in a) and a.keys() == b.keys()
                and all(_same(a[key], b[key]) for key in b))
    if type(a) is list:
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return a == b


def build(request: dict) -> dict:
    """Produce a certificate, an obstruction, or an unresolved enclosure."""
    return _run(request)


def verify(request: dict, result: dict) -> None:
    """Check supplied residues by congruences, recomputing image and traces independently."""
    _check(type(result) is dict, "expected a projector result")
    expected = _run(request, result)
    _check(_same(result, expected), "projector certificate differs from exact deductions")


def examples() -> dict:
    base = {"P": [1, 0, 0, 0, -4], "N": [1, 0, -2], "D": [1],
            "inner": 1, "rho": 2, "outer": 3, "q": 16}
    return {
        "projector-interlaced": base,
        "projector-half-plane": {"P": [1, 0, -15, -10, 24], "N": [1, "1/2"],
                                 "D": [1, "-1/2"], "inner": "51/70", "rho": 1,
                                 "outer": "63/50", "q": 64},
        "projector-primary": dict(base, P=[1, 0, -2, 0, -4, 0, 8], q=48),
        "projector-obstruction": {"P": [1, -3, 1], "N": [1, 0], "D": [1],
                                  "inner": "1/2", "rho": 1, "outer": 2, "q": 16},
        "projector-unresolved": dict(base, q=2),
    }

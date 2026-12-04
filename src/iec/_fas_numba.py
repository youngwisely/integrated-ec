"""The adjacency search of iec.fask compiled with numba: the same graph, the same counts in info and the same errors
as iec.fask.adjacency_search, which stays the reference.

Every p-value it computes is the reference's to the bit, because each step repeats the reference's arithmetic:
- R is the reference's corr(), computed in numpy and passed in;
- each set S is solved against R[S, [a, N]] with LAPACK's dgesv, the routine numpy's solve calls, with the same
  right-hand sides (the columns of a dgesv solution depend on the whole right-hand side); a 1 x 1 system is solved
  the way this LAPACK solves it, a multiply by the reciprocal or a division;
- the residuals add the products in the order of S, starting from 0, as numpy's einsum does;
- the p-value follows fisher_p, with the normal tail ported from Cephes ndtr, erf and erfc, which scipy.special.ndtr
  runs.
Whether numpy's einsum and scipy's ndtr fuse a multiply and an add into one rounding, and how dgesv solves a 1 x 1
system, depend on how numpy, scipy and LAPACK were built; _arith reads all three from numpy and scipy at first use.

Two shortcuts save time without changing any decision. A test with |r| well away from the cut-off is decided without
its p-value: p falls as |r| grows, and every |r| inside a narrow band around the cut-off gets its exact p-value (see
_band). And at depth 2 and beyond, a conditioning set whose tests all lie well outside that band, with R[S, S] and the
residual variances far from singular, is decided from a plain LU solve in place of dgesv (see _quick); every other set
is computed as above. The same tests are counted either way."""
import warnings

import numpy as np
from llvmlite import ir
from numba import njit, types
from numba.core import cgutils
from numba.extending import intrinsic

from .fask import CHUNK  # the reference's batch size: errors are raised for the same batch
SQRT1_2 = 0.70710678118654752440
MAXLOG = 7.09782712893383996732E2  # log(DBL_MAX)

# The normal tail below (the coefficients _P to _U and _erfc_tail to _ndtr) is a port of ndtr, erf and erfc from the
# Cephes Math Library by Stephen L. Moshier, as SciPy carries it (scipy/special/xsf/cephes/ndtr.h), whose original
# header reads: "Cephes Math Library Release 2.2: June, 1992. Copyright 1984, 1987, 1988, 1992 by Stephen L. Moshier".
# SciPy's licence:
#
#   Copyright (c) 2001-2002 Enthought, Inc. 2003-2024, SciPy Developers.
#   All rights reserved.
#
#   Redistribution and use in source and binary forms, with or without modification, are permitted provided that the
#   following conditions are met:
#
#   1. Redistributions of source code must retain the above copyright notice, this list of conditions and the
#      following disclaimer.
#
#   2. Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the
#      following disclaimer in the documentation and/or other materials provided with the distribution.
#
#   3. Neither the name of the copyright holder nor the names of its contributors may be used to endorse or promote
#      products derived from this software without specific prior written permission.
#
#   THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES,
#   INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
#   DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
#   SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
#   SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
#   WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE
#   USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
_P = np.array([2.46196981473530512524E-10, 5.64189564831068821977E-1, 7.46321056442269912687E0,
               4.86371970985681366614E1, 1.96520832956077098242E2, 5.26445194995477358631E2,
               9.34528527171957607540E2, 1.02755188689515710272E3, 5.57535335369399327526E2])
_Q = np.array([1.32281951154744992508E1, 8.67072140885989742329E1, 3.54937778887819891062E2,
               9.75708501743205489753E2, 1.82390916687909736289E3, 2.24633760818710981792E3,
               1.65666309194161350182E3, 5.57535340817727675546E2])
_R = np.array([5.64189583547755073984E-1, 1.27536670759978104416E0, 5.01905042251180477414E0,
               6.16021097993053585195E0, 7.40974269950448939160E0, 2.97886665372100240670E0])
_S = np.array([2.26052863220117276590E0, 9.39603524938001434673E0, 1.20489539808096656605E1,
               1.70814450747565897222E1, 9.60896809063285878198E0, 3.36907645100081516050E0])
_T = np.array([9.60497373987051638749E0, 9.00260197203842689217E1, 2.23200534594684319226E3,
               7.00332514112805075473E3, 5.55923013010394962768E4])
_U = np.array([3.35617141647503099647E1, 5.21357949780152679795E2, 4.59432382970980127987E3,
               2.26290000613890934246E4, 4.92673942608635921086E4])


@intrinsic
def _fma(typingctx, a, b, c):
    """a * b + c with one rounding (LLVM's fma)."""
    sig = types.float64(types.float64, types.float64, types.float64)

    def codegen(context, builder, signature, args):
        d = ir.DoubleType()
        f = cgutils.get_or_insert_function(builder.module, ir.FunctionType(d, [d, d, d]), 'llvm.fma.f64')
        return builder.call(f, args)
    return sig, codegen


@njit(cache=True, error_model='numpy')
def _mad(a, b, c, fused):
    return _fma(a, b, c) if fused else a * b + c


@njit(cache=True, error_model='numpy')
def _polevl(x, coef, fused):
    ans = coef[0]
    for i in range(1, len(coef)):
        ans = _mad(ans, x, coef[i], fused)
    return ans


@njit(cache=True, error_model='numpy')
def _p1evl(x, coef, fused):
    ans = x + coef[0]
    for i in range(1, len(coef)):
        ans = _mad(ans, x, coef[i], fused)
    return ans


@njit(cache=True, error_model='numpy')
def _erfc_tail(a, fused):
    """Cephes erfc for |a| >= 1."""
    z = -a * a
    if z < -MAXLOG:
        return 2.0 if a < 0 else 0.0
    z = np.exp(z)
    x = -a if a < 0.0 else a
    if x < 8.0:
        p = _polevl(x, _P, fused)
        q = _p1evl(x, _Q, fused)
    else:
        p = _polevl(x, _R, fused)
        q = _p1evl(x, _S, fused)
    y = (z * p) / q
    if a < 0:
        y = 2.0 - y
    if y != 0.0:
        return y
    return 2.0 if a < 0 else 0.0


@njit(cache=True, error_model='numpy')
def _erf_nonneg(x, fused):
    """Cephes erf for x >= 0."""
    if x > 1.0:
        return 1.0 - _erfc_tail(x, fused)
    z = x * x
    return x * _polevl(z, _T, fused) / _p1evl(z, _U, fused)


@njit(cache=True, error_model='numpy')
def _erf(x, fused):
    # Cephes calls erf and erfc on each other; written here without recursion, which numba's cache cannot load
    if x != x:
        return np.nan
    if x < 0.0:
        return -_erf_nonneg(-x, fused)
    return _erf_nonneg(x, fused)


@njit(cache=True, error_model='numpy')
def _erfc(a, fused):
    if a != a:
        return np.nan
    x = -a if a < 0.0 else a
    if x < 1.0:
        return 1.0 - _erf(a, fused)
    return _erfc_tail(a, fused)


@njit(cache=True, error_model='numpy')
def _ndtr(a, fused):
    """The standard normal distribution function, as scipy.special.ndtr computes it."""
    if a != a:
        return np.nan
    x = a * SQRT1_2
    z = abs(x)
    if z < 1.0:
        return _mad(0.5, _erf(x, fused), 0.5, fused)
    y = 0.5 * _erfc(z, fused)
    if x > 0:
        y = 1.0 - y
    return y


@njit(cache=True, error_model='numpy')
def ndtr_array(x, fused):
    out = np.empty(x.shape[0])
    for i in range(x.shape[0]):
        out[i] = _ndtr(x[i], fused)
    return out


@njit(cache=True, error_model='numpy')
def _pvalue(r, n, k, fused):
    """fisher_p for one partial correlation."""
    a = abs(r)
    z = np.sqrt(np.float64(n - 3 - k)) * 0.5 * (np.log(1 + a) - np.log(1 - a))
    return 2 * (1 - _ndtr(z, fused))


@njit(cache=True, error_model='numpy')
def pvalue_array(r, n, k, fused):
    out = np.empty(r.shape[0])
    for i in range(r.shape[0]):
        out[i] = _pvalue(r[i], n, k, fused)
    return out


@njit(cache=True, error_model='numpy')
def _band(n, k, alpha, fused):
    """(lo, hi) in |r| such that the reference decides p > alpha for |r| < lo and p <= alpha for hi < |r| <= 1, with
    p at least 1e-4 (relative) away from alpha outside [lo, hi]. The computed p near alpha is within 1e-6 (relative) of
    the exact one for alpha >= 1e-9, and the exact p falls with |r|, so no |r| outside the band can be decided
    differently from its computed p. Returns (-1, 2), no shortcut, where that argument does not hold."""
    if not (1e-9 <= alpha < 0.5) or n - 3 - k < 1:
        return -1.0, 2.0
    # p(0) = 1 > alpha and p(1) = 0 < alpha; find the edges by bisection on the computed p
    up, down = alpha * (1 + 1e-4), alpha * (1 - 1e-4)
    lo0, lo1 = 0.0, 1.0  # p(lo0) >= up > p(lo1)
    hi0, hi1 = 0.0, 1.0  # p(hi0) > down >= p(hi1)
    for _ in range(200):
        m = 0.5 * (lo0 + lo1)
        if _pvalue(m, n, k, fused) >= up:
            lo0 = m
        else:
            lo1 = m
        m = 0.5 * (hi0 + hi1)
        if _pvalue(m, n, k, fused) <= down:
            hi1 = m
        else:
            hi0 = m
    if not (_pvalue(lo0, n, k, fused) >= up and _pvalue(hi1, n, k, fused) <= down and lo0 < hi1):
        return -1.0, 2.0
    return lo0, hi1


@intrinsic
def _call8(typingctx, fn, a1, a2, a3, a4, a5, a6, a7, a8):
    """Calls the C function at address fn with eight pointer arguments (given as integer addresses). The address
    comes in at run time, so the compiled search can be cached."""
    sig = types.void(fn, a1, a2, a3, a4, a5, a6, a7, a8)

    def codegen(context, builder, signature, args):
        vp = ir.IntType(8).as_pointer()
        fnty = ir.FunctionType(ir.VoidType(), [vp] * 8)
        f = builder.inttoptr(args[0], fnty.as_pointer())
        builder.call(f, [builder.inttoptr(x, vp) for x in args[1:]])
        return context.get_dummy_value()
    return sig, codegen


@njit(cache=True, error_model='numpy')
def _partials(R, a, nbra, m, K, Af, ipiv, lp, RSV, Bf, Ra, Dg, rr, fused_dot, solve1, dgesv):
    """The partial correlations rr[c] of a with each neighbour nbra[c] given the set K, by the reference's steps.
    Ra and Dg hold R[a, nbra] and the diagonal of R at nbra; lp[1] is 1 + m. Returns True for a singular R[K, K]."""
    d = K.shape[0]
    for i in range(d):
        ki = K[i]
        for j in range(d):
            Af[i + j * d] = R[ki, K[j]]
        RSV[i] = R[ki, a]
        for c in range(m):
            RSV[i + (c + 1) * d] = R[ki, nbra[c]]
    if d == 1 and solve1 != 0:
        # a 1 x 1 system, solved as this LAPACK's dgesv solves it (read from numpy's solve, see _arith)
        if Af[0] == 0.0:
            return True
        if solve1 == 1:
            inv = 1.0 / Af[0]
            for i in range(m + 1):
                Bf[i] = RSV[i] * inv
        else:
            for i in range(m + 1):
                Bf[i] = RSV[i] / Af[0]
    else:
        for i in range(d * (m + 1)):
            Bf[i] = RSV[i]
        # LAPACK dgesv, as numpy's solve calls it: n = d, nrhs = 1 + len(N)
        _call8(dgesv, lp.ctypes.data, lp[1:].ctypes.data, Af.ctypes.data, lp.ctypes.data, ipiv.ctypes.data,
               Bf.ctypes.data, lp.ctypes.data, lp[3:].ctypes.data)
        if lp[3] != 0:  # an exactly singular R[S, S]; numpy's solve raises LinAlgError here
            return True
    s = 0.0
    for i in range(d):
        s = _mad(RSV[i], Bf[i], s, fused_dot)
    raa = R[a, a] - s
    # the partial correlation of a with every neighbour (a first pass without branches, so that it
    # compiles to vector code); the einsum sums of the reference start at 0 and add in order of S
    if d == 1:
        for c in range(m):
            rbb = Dg[c] - _mad(RSV[c + 1], Bf[c + 1], 0.0, fused_dot)
            rab = Ra[c] - _mad(RSV[0], Bf[c + 1], 0.0, fused_dot)
            rr[c] = rab / np.sqrt(raa * rbb)
    else:
        for c in range(m):
            s1 = 0.0
            s2 = 0.0
            o = (c + 1) * d
            for i in range(d):
                s1 = _mad(RSV[o + i], Bf[o + i], s1, fused_dot)
                s2 = _mad(RSV[i], Bf[o + i], s2, fused_dot)
            rr[c] = (Ra[c] - s2) / np.sqrt(raa * (Dg[c] - s1))
    return False


@njit(cache=True, error_model='numpy', inline='always')
def _lu_solve(M, perm, b, x, y, d):
    """x = A^-1 b from the partial-pivoting LU of A in M (row-major, unit lower part below the diagonal)."""
    for i in range(d):
        y[i] = b[perm[i]]
    for i in range(d):
        s = y[i]
        for j in range(i):
            s -= M[i, j] * y[j]
        y[i] = s
    for i in range(d - 1, -1, -1):
        s = y[i]
        for j in range(i + 1, d):
            s -= M[i, j] * x[j]
        x[i] = s / M[i, i]


ROOM = 1e-6  # relative room around the band and below |r| = 1 for a decision taken from the quick solve
KAPPA = 50.0  # largest condition number of R[S, S] for the quick solve
VMIN = 0.02  # smallest residual variance for the quick solve


@njit(cache=True, error_model='numpy')
def _quick(R, a, nbra, m, K, inS, M, perm, work, Ra, Dg, rr, rv, lo, hi):
    """The partial correlations of a with its neighbours given K from a plain LU solve in place of dgesv. Returns True,
    with rr filled, only when every test of the set lands well outside the band [lo, hi], below |r| = 1 - 1e-3, and
    R[K, K] (condition number at most KAPPA) and the residual variances (at least VMIN) are well away from singular.
    Then the quick r differs from the reference's by far less than the room left (forward error about
    KAPPA^2 * d * 1e-16 / VMIN), so the reference takes the same decision, counts no test near alpha and meets no NaN
    or singular solve. Otherwise the caller computes the set exactly."""
    d = K.shape[0]
    anorm = 0.0
    for j in range(d):
        s = 0.0
        for i in range(d):
            v = R[K[i], K[j]]
            M[i, j] = v
            s += abs(v)
        anorm = max(anorm, s)
    for i in range(d):
        perm[i] = i
    for k in range(d):
        q = k
        big = abs(M[k, k])
        for i in range(k + 1, d):
            if abs(M[i, k]) > big:
                big = abs(M[i, k])
                q = i
        if not big > 0.0:
            return False
        if q != k:
            for j in range(d):
                t = M[k, j]
                M[k, j] = M[q, j]
                M[q, j] = t
            t2 = perm[k]
            perm[k] = perm[q]
            perm[q] = t2
        for i in range(k + 1, d):
            el = M[i, k] / M[k, k]
            M[i, k] = el
            for j in range(k + 1, d):
                M[i, j] -= el * M[k, j]
    b, x, y = work[0], work[1], work[2]
    Ainv = work[3:]
    inorm = 0.0
    for j in range(d):
        for i in range(d):
            b[i] = 1.0 if i == j else 0.0
        _lu_solve(M, perm, b, x, y, d)
        s = 0.0
        for i in range(d):
            Ainv[i, j] = x[i]
            s += abs(x[i])
        inorm = max(inorm, s)
    if not anorm * inorm <= KAPPA:
        return False
    # x0 = R[K, K]^-1 R[K, a], then for each neighbour b: W = R[K, K]^-1 R[K, b] (a branch-free pass)
    x0 = y
    for i in range(d):
        s = 0.0
        for j in range(d):
            s += Ainv[i, j] * R[K[j], a]
        x0[i] = s
    raa = R[a, a]
    for i in range(d):
        raa -= R[K[i], a] * x0[i]
    if not raa >= VMIN:
        return False
    if d == 2:  # the common case, unrolled
        i00, i01, i10, i11 = Ainv[0, 0], Ainv[0, 1], Ainv[1, 0], Ainv[1, 1]
        h0, h1 = R[K[0], a], R[K[1], a]
        R0, R1 = R[K[0]], R[K[1]]
        for c in range(m):
            bc = nbra[c]
            g0, g1 = R0[bc], R1[bc]
            w0 = i00 * g0 + i01 * g1
            w1 = i10 * g0 + i11 * g1
            rbb = Dg[c] - g0 * w0 - g1 * w1
            rv[c] = rbb
            rr[c] = (Ra[c] - h0 * w0 - h1 * w1) / np.sqrt(raa * rbb)
    for c in range(m if d != 2 else 0):
        bc = nbra[c]
        rbb = Dg[c]
        rab = Ra[c]
        for i in range(d):
            w = 0.0
            for j in range(d):
                w += Ainv[i, j] * R[K[j], bc]
            rbb -= R[K[i], bc] * w
            rab -= R[K[i], a] * w
        rv[c] = rbb
        rr[c] = rab / np.sqrt(raa * rbb)
    lo2, hi2 = lo * (1 - ROOM), hi * (1 + ROOM)
    for c in range(m):
        if inS[c]:
            continue
        ar = abs(rr[c])
        if not (rv[c] >= VMIN and (ar < lo2 or hi2 < ar < 1 - 1e-3)):
            return False
    return True


@njit(cache=True, error_model='numpy')
def _search(R, n, alpha, stable, max_depth, fused_dot, fused_ndtr, solve1, shortcut, dgesv):
    """Returns (A, tests, near_alpha, error): error 0 none, 1 a singular R[S, S], 2 a NaN p-value. The counts are those
    of the batches finished before an error, as in the reference."""
    p = R.shape[0]
    A = np.zeros((p, p), np.bool_)
    lo, hi = _band(n, 0, alpha, fused_ndtr) if shortcut else (-1.0, 2.0)
    for i in range(p):  # marginal pass, entry by entry as the reference does on the whole matrix
        for j in range(p):
            if i != j:
                ar = abs(R[i, j])
                if ar < lo:
                    A[i, j] = False
                elif hi < ar and ar <= 1.0:
                    A[i, j] = True
                else:
                    A[i, j] = _pvalue(R[i, j], n, 0, fused_ndtr) <= alpha
    tests = 0
    near = 0
    deg = np.zeros(p, np.int64)
    pos = np.zeros((p, p), np.int64)
    d = 1
    while d <= max_depth:
        for a in range(p):
            deg[a] = 0
            for b in range(p):
                if A[a, b]:
                    deg[a] += 1
        go = False
        for a in range(p):
            if deg[a] > d:
                go = True
        if not go:
            break
        dmax = 0
        for a in range(p):
            dmax = max(dmax, deg[a])
        if shortcut:
            lo, hi = _band(n, d, alpha, fused_ndtr)
        else:
            lo, hi = -1.0, 2.0
        quick = shortcut and lo > 1e-3  # (lo is about z / sqrt(n); the room around it stays far above rounding)
        words = (dmax + 63) // 64
        # frozen neighbour lists, the column of each neighbour, and the stored independent sets
        nbr = np.zeros((p, max(dmax, 1)), np.int64)
        for a in range(p):
            c = 0
            for b in range(p):
                if A[a, b]:
                    nbr[a, c] = b
                    pos[a, b] = c
                    c += 1
        cap = 1024
        Kst = np.zeros((cap, d), np.int64)
        Bst = np.zeros((cap, max(words, 1)), np.uint64)
        nst = 0
        first = np.zeros(p, np.int64)
        last = np.zeros(p, np.int64)
        Af = np.zeros(d * d)  # R[S, S], column-major, overwritten by its LU factors
        ipiv = np.zeros(d, np.int32)
        lp = np.zeros(4, np.int32)  # n = lda = ldb = d, nrhs, info
        lp[0] = d
        idx = np.zeros(d, np.int64)
        K = np.zeros(d, np.int64)
        inS = np.zeros(max(dmax, 1), np.bool_)
        Mq = np.zeros((d, d))
        perm = np.zeros(d, np.int64)
        work = np.zeros((3 + d, d))
        rv = np.zeros(max(dmax, 1))
        rr = np.zeros(max(dmax, 1))
        Ra = np.zeros(max(dmax, 1))
        Dg = np.zeros(max(dmax, 1))
        bits = np.zeros(max(words, 1), np.uint64)
        for a in range(p):
            m = deg[a]
            first[a] = nst
            last[a] = nst
            if m - 1 < d:
                continue
            nv = m + 1
            RSV = np.zeros(d * nv)  # R[S, [a, N]], column-major
            for c in range(m):
                Ra[c] = R[a, nbr[a, c]]
                Dg[c] = R[nbr[a, c], nbr[a, c]]
            Bf = np.zeros(d * nv)  # the same, overwritten by the solution W
            lp[1] = nv
            step = max(1, CHUNK // (nv * d))
            for i in range(d):
                idx[i] = i
            more = True
            ctests = 0
            cnear = 0
            cnan = False
            inchunk = 0
            while more:
                for i in range(d):
                    K[i] = nbr[a, idx[i]]
                for c in range(m):
                    inS[c] = False
                for i in range(d):
                    inS[idx[i]] = True
                # a set whose tests are all clear-cut is decided from a quick solve; any other set gets the
                # reference's dgesv (a 1 x 1 system is exact without it)
                if not (d >= 2 and quick and _quick(R, a, nbr[a], m, K, inS, Mq, perm, work, Ra, Dg, rr, rv, lo, hi)):
                    if _partials(R, a, nbr[a], m, K, Af, ipiv, lp, RSV, Bf, Ra, Dg, rr, fused_dot, solve1, dgesv):
                        return A, tests, near, 1
                ctests += m - d
                # clear-cut tests first, without branches: independent below lo, dependent above hi (up to |r| = 1)
                nband = 0
                for w in range(words):
                    word = np.uint64(0)
                    for c in range(w * 64, min(m, w * 64 + 64)):
                        ar = abs(rr[c])
                        word |= np.uint64(ar < lo) << np.uint64(c - w * 64)
                        nband += not (ar < lo or (hi < ar and ar <= 1.0))
                    bits[w] = word
                for i in range(d):  # b in S is not a test (the reference sets its p to 0)
                    c = idx[i]
                    bits[c >> 6] &= ~(np.uint64(1) << np.uint64(c & 63))
                    ar = abs(rr[c])
                    nband -= not (ar < lo or (hi < ar and ar <= 1.0))
                if nband:  # tests in the band, or NaN: the exact p-value decides
                    for c in range(m):
                        if inS[c]:
                            continue
                        r = rr[c]
                        ar = abs(r)
                        if ar < lo or (hi < ar and ar <= 1.0):
                            continue
                        pv = _pvalue(r, n, d, fused_ndtr)
                        if pv != pv:
                            cnan = True
                        if abs(pv / alpha - 1) < 1e-9:
                            cnear += 1
                        if pv > alpha:
                            bits[c >> 6] |= np.uint64(1) << np.uint64(c & 63)
                any_ind = False
                for w in range(words):
                    any_ind |= bits[w] != 0
                if any_ind:
                    if nst == cap:
                        cap *= 2
                        K2 = np.zeros((cap, d), np.int64)
                        K2[:nst] = Kst[:nst]
                        Kst = K2
                        B2 = np.zeros((cap, Bst.shape[1]), np.uint64)
                        B2[:nst] = Bst[:nst]
                        Bst = B2
                    for i in range(d):
                        Kst[nst, i] = K[i]
                    for w in range(words):
                        Bst[nst, w] = bits[w]
                    nst += 1
                # next subset in lexicographic order
                i = d - 1
                while i >= 0 and idx[i] == m - d + i:
                    i -= 1
                if i < 0:
                    more = False
                else:
                    idx[i] += 1
                    for j in range(i + 1, d):
                        idx[j] = idx[j - 1] + 1
                inchunk += 1
                if inchunk == step or not more:  # the end of one of the reference's batches
                    if cnan:
                        return A, tests, near, 2
                    tests += ctests
                    near += cnear
                    ctests = 0
                    cnear = 0
                    inchunk = 0
            last[a] = nst
        # the walk over pairs in order, deleting at once
        for x in range(p):
            for y in range(x + 1, p):
                if A[x, y] and (_deletes(x, y, A, first, last, Kst, Bst, pos, stable)
                                or _deletes(y, x, A, first, last, Kst, Bst, pos, stable)):
                    A[x, y] = False
                    A[y, x] = False
        d += 1
    return A, tests, near, 0


@njit(cache=True, error_model='numpy')
def _deletes(a, b, A, first, last, Kst, Bst, pos, stable):
    """Some set stored for a made a and b independent and (stable=False) still lies inside the live adj(a)."""
    if first[a] == last[a]:
        return False
    c = pos[a, b]
    w = c >> 6
    bit = np.uint64(1) << np.uint64(c & 63)
    d = Kst.shape[1]
    for r in range(first[a], last[a]):
        if Bst[r, w] & bit:
            if stable:
                return True
            inside = True
            for i in range(d):
                if not A[a, Kst[r, i]]:
                    inside = False
                    break
            if inside:
                return True
    return False


@njit(cache=True, error_model='numpy')
def _dot_rows(X, Y, fused):
    out = np.empty(X.shape[0])
    for m in range(X.shape[0]):
        s = 0.0
        for i in range(X.shape[1]):
            s = _mad(X[m, i], Y[m, i], s, fused)
        out[m] = s
    return out


_ARITH = None


def _arith():
    """(fused_dot, fused_ndtr, solve1, exact): whether numpy's einsum sums and scipy's ndtr fuse multiply-adds, how
    numpy's solve solves a 1 x 1 system (1 reciprocal, 2 division, 0 neither: call LAPACK), and whether every probe was
    matched to the bit: the sums at widths 1-17, 63 and 200, the normal tail, the 1 x 1 solve with 2, 17, 64 and 359
    right-hand sides, and the p-values of whole conditioning sets of 1 to 6 areas against 5, 37 and 120 neighbours,
    against iec.fask's own arithmetic. Raises what importing scipy's LAPACK or compiling raises."""
    global _ARITH
    if _ARITH is None:
        from scipy.special import ndtr
        from .fask import _chunk_p, corr
        rng = np.random.default_rng(20261029)
        exact = True
        # einsum's sums, in the three forms the reference uses (on the layouts it uses them)
        miss = [0, 0]
        for d in list(range(1, 18)) + [63, 200]:
            X = rng.standard_normal((500, d, 9))
            Y = rng.standard_normal((500, d, 9))
            refs = (np.einsum('md,md->m', X[:, :, 0], Y[:, :, 0]),
                    np.einsum('mdv,mdv->mv', X[:, :, 1:], Y[:, :, 1:]).ravel(),
                    np.einsum('md,mdv->mv', X[:, :, 0], Y[:, :, 1:]).ravel())
            Xt = X.transpose(0, 2, 1)
            Yt = Y.transpose(0, 2, 1)
            X0 = np.repeat(X[:, None, :, 0], 8, axis=1)
            pairs = ((X[:, :, 0], Y[:, :, 0]), (Xt[:, 1:].reshape(-1, d), Yt[:, 1:].reshape(-1, d)),
                     (X0.reshape(-1, d), Yt[:, 1:].reshape(-1, d)))
            for k, fused in enumerate((True, False)):
                for ref, (a, b) in zip(refs, pairs):
                    miss[k] += int((_dot_rows(np.ascontiguousarray(a), np.ascontiguousarray(b), fused) != ref).sum())
        fused_dot = miss[0] <= miss[1]
        exact &= min(miss) == 0
        # the normal tail, over the range of z the search meets
        z = np.concatenate([rng.normal(0, 3, 20000), rng.uniform(4, 6, 20000), np.linspace(-40, 40, 8001)])
        miss = [int((ndtr_array(z, fused) != ndtr(z)).sum()) for fused in (True, False)]
        fused_ndtr = miss[0] <= miss[1]
        exact &= min(miss) == 0
        # a 1 x 1 system with several right-hand sides: one way of solving it for every count
        ways = set()
        for nrhs in (2, 17, 64, 359):
            u = rng.uniform(0.5, 1.5, (4000, 1, 1))
            b = rng.uniform(-1, 1, (4000, 1, nrhs))
            W = np.linalg.solve(u, b)
            ways.add(1 if np.array_equal(W, b * (1 / u)) else 2 if np.array_equal(W, b / u) else 0)
        solve1 = ways.pop() if len(ways) == 1 else 0
        exact &= not ways
        # whole tests: the solve of R[S, S], the residuals and the p-value, on well-conditioned R
        dgesv = _dgesv_address()
        for m in (5, 37, 120):
            T = 4 * m + 200
            R = corr(rng.standard_normal((T, m + 1)))
            N = np.arange(1, m + 1, dtype=np.int64)
            for d in range(1, 7):
                if d >= m:
                    continue
                K = np.array([np.sort(rng.choice(N, d, replace=False)) for _ in range(25)], dtype=np.int64)
                ref = _chunk_p(R, T, 0, N, K)[0]
                got, singular = _pvalues_kernel(R, T, 0, N, K, bool(fused_dot), bool(fused_ndtr), solve1,
                                                dgesv)
                exact &= not singular and np.array_equal(got.view(np.int64), ref.view(np.int64))
        _ARITH = (bool(fused_dot), bool(fused_ndtr), solve1, bool(exact))
    return _ARITH


_COMPILED = False  # the search has been compiled and run once in this process


def ready():
    """Whether the compiled search repeats this numpy and scipy build's arithmetic to the bit (see _arith), after
    compiling the search and running it once on a small problem. Raises what importing scipy's LAPACK, compiling or
    probing raises; iec.fask's backend='auto' then falls back to the numpy reference."""
    global _COMPILED
    fused_dot, fused_ndtr, solve1, exact = _arith()
    if not _COMPILED:
        from .fask import corr
        R = corr(np.random.default_rng(0).standard_normal((60, 5)))
        _search(R, 60, 0.5, False, 5, fused_dot, fused_ndtr, solve1, True, _dgesv_address())
        _COMPILED = True
    return exact


@njit(cache=True, error_model='numpy')
def _pvalues_kernel(R, n, a, N, Ks, fused_dot, fused_ndtr, solve1, dgesv):
    m, d = N.shape[0], Ks.shape[1]
    P = np.zeros((Ks.shape[0], m))
    Af, ipiv, lp = np.zeros(d * d), np.zeros(d, np.int32), np.zeros(4, np.int32)
    lp[0], lp[1] = d, m + 1
    RSV, Bf = np.zeros(d * (m + 1)), np.zeros(d * (m + 1))
    Ra, Dg, rr = np.zeros(m), np.zeros(m), np.zeros(m)
    for c in range(m):
        Ra[c] = R[a, N[c]]
        Dg[c] = R[N[c], N[c]]
    for row in range(Ks.shape[0]):
        K = Ks[row].copy()
        if _partials(R, a, N, m, K, Af, ipiv, lp, RSV, Bf, Ra, Dg, rr, fused_dot, solve1, dgesv):
            return P, True
        for c in range(m):
            inS = False
            for i in range(d):
                inS |= K[i] == N[c]
            P[row, c] = 0.0 if inS else _pvalue(rr[c], n, d, fused_ndtr)
    return P, False


def pvalues(R, n, a, N, K):
    """The p-values the search computes for a against each b in N given each row S of K (0 where b is in S), as
    iec.fask._tests computes them before comparing with alpha. For tests."""
    fused_dot, fused_ndtr, solve1, _ = _arith()
    P, singular = _pvalues_kernel(np.ascontiguousarray(R, dtype=float), int(n), int(a),
                                  np.ascontiguousarray(N, dtype=np.int64), np.ascontiguousarray(K, dtype=np.int64),
                                  fused_dot, fused_ndtr, solve1, _dgesv_address())
    if singular:
        raise np.linalg.LinAlgError('Singular matrix')
    return P


def _dgesv_address():
    from numba.extending import get_cython_function_address
    return get_cython_function_address('scipy.linalg.cython_lapack', 'dgesv')


def adjacency_search(R, n, alpha=1e-6, stable=False, max_depth=1000, info=None, shortcut=True):
    """iec.fask.adjacency_search on the correlation matrix R = iec.fask.corr(X) of an n-row X."""
    fused_dot, fused_ndtr, solve1, exact = _arith()
    if not exact:
        warnings.warn("the compiled adjacency search cannot repeat this numpy and scipy build's arithmetic to the bit, "
                      "so a test within rounding of alpha may be decided differently; backend='python' runs the "
                      'reference', RuntimeWarning, stacklevel=3)
    R = np.ascontiguousarray(R, dtype=float)
    depth = int(np.floor(min(max_depth, R.shape[0]))) if max_depth >= 1 else 0
    A, tests, near, err = _search(R, int(n), float(alpha), bool(stable), depth, fused_dot, fused_ndtr, solve1,
                                  bool(shortcut), _dgesv_address())
    if info is not None:
        info['tests'] = info.get('tests', 0) + int(tests)
        info['near_alpha'] = info.get('near_alpha', 0) + int(near)
    if err == 1:
        raise np.linalg.LinAlgError('Singular matrix')
    if err == 2:
        raise FloatingPointError('NaN p-value in the adjacency search')
    return A

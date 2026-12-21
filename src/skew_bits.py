"""Skew-symmetric LABS search on the card with the signs as bits (N <= 127: two 64-bit words). The same bound and
node counts as skew_fast.c: with V the -1 positions and S the set positions at the depth,
c_k = known_k - 2 popcount((V xor V >> k) & S & S >> k), checked from the highest even lag down with an early stop.
No per-node arrays: the whole search state is in registers."""
import time

import numpy as np

KERNEL = r"""
#define NN %(N)d
#define HALF %(H)d
#define CC %(C)d
#define NL %(NL)d
typedef unsigned long long u64;
__device__ __forceinline__ void shr(u64 a0, u64 a1, int k, u64 &r0, u64 &r1) {
    if (k >= 64) { r0 = a1 >> (k - 64); r1 = 0; }
    else if (k == 0) { r0 = a0; r1 = a1; }
    else { r0 = (a0 >> k) | (a1 << (64 - k)); r1 = a1 >> k; }
}
__device__ __forceinline__ void setbit(u64 &a0, u64 &a1, int i) { if (i < 64) a0 |= 1ull << i; else a1 |= 1ull << (i - 64); }
__device__ __forceinline__ void clrbit(u64 &a0, u64 &a1, int i) { if (i < 64) a0 &= ~(1ull << i); else a1 &= ~(1ull << (i - 64)); }

extern "C" __global__ void search(const signed char *front, const long long count, const int d0, const int best,
                                  const short *fk, const short *known, const u64 *smask,
                                  unsigned long long *nodes, int *found)
{
    long long q = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= count) return;
    u64 v0 = 0, v1 = 0;                                   // bit i set: s[i] = -1
    for (int j = 0; j < d0; j++) {
        int bm = front[q * d0 + j] < 0, p = NN - 1 - j, bp = bm ^ ((CC - j) & 1);
        if (bm) setbit(v0, v1, j);
        if (bp) setbit(v0, v1, p);
    }
    u64 t1 = 0, t2 = 0, cnt = 0;
#ifdef BYDEPTH
    unsigned long long cd[HALF + 1];
    for (int i = 0; i <= HALF; i++) cd[i] = 0;
#endif
    int m = d0;
    while (1) {
        u64 bit = 1ull << m;
        if ((t2 & bit) || (m == 0 && (t1 & bit))) {
            if (m == d0) break;
            t1 &= ~bit; t2 &= ~bit;
            m--;
            clrbit(v0, v1, m); clrbit(v0, v1, NN - 1 - m);
            continue;
        }
        int bm;
        if (!(t1 & bit)) { t1 |= bit; bm = 0; } else { t2 |= bit; bm = 1; }
        int p = NN - 1 - m, bp = bm ^ ((CC - m) & 1);
        clrbit(v0, v1, m); clrbit(v0, v1, p);
        if (bm) setbit(v0, v1, m);
        if (bp) setbit(v0, v1, p);
        int mm = m + 1;
        u64 s0 = smask[2 * mm], s1 = smask[2 * mm + 1];
        const short *f = fk + mm * NL, *kn = known + mm * NL;
        int E = 0;
        for (int t = NL - 1; t >= 0; t--) {
            int k = 2 * (t + 1);
            u64 a0, a1, b0, b1;
            shr(v0, v1, k, a0, a1);
            shr(s0, s1, k, b0, b1);
            int dis = __popcll((v0 ^ a0) & s0 & b0) + __popcll((v1 ^ a1) & s1 & b1);
            int c = kn[t] - 2 * dis;
            int b;
#ifdef MOD4
            { int lo = c - f[t], hi = c + f[t];             // C_k = N (mod 4) for even k
              b = lo > 0 ? lo + (((NN & 3) - lo) & 3) : (hi < 0 ? -(hi - ((hi - (NN & 3)) & 3)) : 1); }
#else
            b = abs(c) - f[t];
            if (b < 1) b = 1;
#endif
            E += b * b;
            if (E >= best && mm < HALF) break;
        }
        if (mm == HALF) {
            cnt++;
#ifdef BYDEPTH
            cd[mm]++;
#endif
            if (E < best) atomicMin(found, E);
            continue;                                     // next value at m (bits reset on the next pass)
        }
        if (E < best) {
            cnt++;
#ifdef BYDEPTH
            cd[mm]++;
#endif
            m = mm;
            continue;
        }
    }
    atomicAdd(&nodes[0], cnt);
#ifdef BYDEPTH
    for (int i = d0 + 1; i <= HALF; i++) if (cd[i]) atomicAdd(&nodes[i], cd[i]);
#endif
}
"""


def tables(N: int):
    H, NL = (N + 1) // 2, (N - 1) // 2
    fk = np.zeros((H + 1, NL), np.int16)
    kn = np.zeros((H + 1, NL), np.int16)
    sm = np.zeros((H + 1, 2), np.uint64)
    for m in range(H + 1):
        setp = np.zeros(N, bool)
        setp[:m] = True; setp[N - m:] = True
        if m == H:
            setp[:] = True
        for t in range(NL):
            k = 2 * (t + 1)
            known = int((setp[: N - k] & setp[k:]).sum())
            kn[m, t] = known; fk[m, t] = (N - k) - known
        w = [0, 0]
        for i in np.flatnonzero(setp):
            w[i >> 6] |= 1 << (int(i) & 63)
        sm[m] = w
    return fk, kn, sm


_cache = {}


def kernel(N: int, bydepth: bool, mod4: bool = False):
    import cupy as cp
    key = (N, bydepth, mod4)
    if key not in _cache:
        src = KERNEL % {"N": N, "H": (N + 1) // 2, "C": (N - 1) // 2, "NL": (N - 1) // 2}
        if bydepth:
            src = "#define BYDEPTH 1\n" + src
        if mod4:
            src = "#define MOD4 1\n" + src
        _cache[key] = cp.RawKernel(src, "search")
    return _cache[key]


def run(N: int, best: int, d0: int, front: np.ndarray | None = None, block: int = 128, batch: int = 1 << 21,
        bydepth: bool = False, mod4: bool = False, alt: bool = False) -> dict:
    """alt: also use the alternation s_i -> (-1)^i s_i (for a skew-symmetric sequence the same map as reversal; it
    keeps every even-lag correlation and flips s_0 s_1), keeping only the frontier rows with s_1 = s_0 = +1."""
    import cupy as cp
    import skew
    assert N <= 127
    H = (N + 1) // 2
    t0 = time.perf_counter()
    if front is None:
        front = np.ascontiguousarray(skew.frontier(N, d0, best)[:, :d0]).astype(np.int8)
    if alt:
        assert d0 >= 2
        front = np.ascontiguousarray(front[front[:, 1] == front[:, 0]])
    t_front = time.perf_counter() - t0
    fk, kn, sm = (cp.asarray(a) for a in tables(N))
    nodes = cp.zeros(H + 1, cp.uint64)
    found = cp.full(1, best, cp.int32)
    k = kernel(N, bydepth, mod4)
    t1 = time.perf_counter()
    for a in range(0, len(front), batch):
        part = cp.asarray(front[a:a + batch])
        cnt = len(part)
        k(((cnt + block - 1) // block,), (block,), (part, np.int64(cnt), np.int32(d0), np.int32(best), fk, kn, sm, nodes, found))
    cp.cuda.Device().synchronize()
    t_card = time.perf_counter() - t1
    nd = cp.asnumpy(nodes).astype(np.int64)
    below = int(nd[0])
    return {"N": N, "best": best, "d0": d0, "mod4": mod4, "alt": alt, "found": int(found.get()[0]), "nodes_below": below,
            "by_depth": nd[1:].tolist() if bydepth else None, "frontier": len(front), "front_s": round(t_front, 2),
            "card_s": round(t_card, 2), "rate": below / max(t_card, 1e-9)}


WARP_KERNEL = r"""
#define NN %(N)d
#define HALF %(H)d
#define CC %(C)d
#define NL %(NL)d
typedef unsigned long long u64;
__device__ __forceinline__ void shr(u64 a0, u64 a1, int k, u64 &r0, u64 &r1) {
    if (k >= 64) { r0 = a1 >> (k - 64); r1 = 0; }
    else { r0 = (a0 >> k) | (a1 << (64 - k)); r1 = a1 >> k; }
}
__device__ __forceinline__ void setbit(u64 &a0, u64 &a1, int i) { if (i < 64) a0 |= 1ull << i; else a1 |= 1ull << (i - 64); }
__device__ __forceinline__ void clrbit(u64 &a0, u64 &a1, int i) { if (i < 64) a0 &= ~(1ull << i); else a1 &= ~(1ull << (i - 64)); }

// one warp a frontier task; lane l owns the even lags 2(l+1) and 2(l+33); the warp's control flow is uniform
extern "C" __global__ void search_warp(const signed char *front, const long long count, const int d0, const int best,
                                       const short *fk, const short *known, const u64 *smask,
                                       unsigned long long *nodes, int *found)
{
    const int lane = threadIdx.x & 31;
    long long q = ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (q >= count) return;
    const int ta = lane, tb = lane + 32;          // lag indices (k = 2(t + 1))
    const int ka = 2 * (ta + 1), kb = 2 * (tb + 1);
    const bool ha = ta < NL, hb = tb < NL;
    u64 v0 = 0, v1 = 0;
    for (int j = 0; j < d0; j++) {
        int bm = front[q * d0 + j] < 0, p = NN - 1 - j, bp = bm ^ ((CC - j) & 1);
        if (bm) setbit(v0, v1, j);
        if (bp) setbit(v0, v1, p);
    }
    u64 t1 = 0, t2 = 0, cnt = 0;
    int m = d0;
    while (1) {
        u64 bit = 1ull << m;
        if ((t2 & bit) || (m == 0 && (t1 & bit))) {
            if (m == d0) break;
            t1 &= ~bit; t2 &= ~bit;
            m--;
            clrbit(v0, v1, m); clrbit(v0, v1, NN - 1 - m);
            continue;
        }
        int bm;
        if (!(t1 & bit)) { t1 |= bit; bm = 0; } else { t2 |= bit; bm = 1; }
        int p = NN - 1 - m, bp = bm ^ ((CC - m) & 1);
        clrbit(v0, v1, m); clrbit(v0, v1, p);
        if (bm) setbit(v0, v1, m);
        if (bp) setbit(v0, v1, p);
        int mm = m + 1;
        int E = 0;
        if (ha) {
            u64 a0, a1;
            shr(v0, v1, ka, a0, a1);
            const u64 *pm = smask + 2 * (mm * NL + ta);
            int dis = __popcll((v0 ^ a0) & pm[0]) + __popcll((v1 ^ a1) & pm[1]);
            int c = known[mm * NL + ta] - 2 * dis, f = fk[mm * NL + ta], b;
#ifdef MOD4
            { int lo = c - f, hi = c + f; b = lo > 0 ? lo + (((NN & 3) - lo) & 3) : (hi < 0 ? -(hi - ((hi - (NN & 3)) & 3)) : 1); }
#else
            b = abs(c) - f; if (b < 1) b = 1;
#endif
            E += b * b;
        }
        if (hb) {
            u64 a0, a1;
            shr(v0, v1, kb, a0, a1);
            const u64 *pm = smask + 2 * (mm * NL + tb);
            int dis = __popcll((v0 ^ a0) & pm[0]) + __popcll((v1 ^ a1) & pm[1]);
            int c = known[mm * NL + tb] - 2 * dis, f = fk[mm * NL + tb], b;
#ifdef MOD4
            { int lo = c - f, hi = c + f; b = lo > 0 ? lo + (((NN & 3) - lo) & 3) : (hi < 0 ? -(hi - ((hi - (NN & 3)) & 3)) : 1); }
#else
            b = abs(c) - f; if (b < 1) b = 1;
#endif
            E += b * b;
        }
        E = __reduce_add_sync(0xffffffffu, E);
        if (mm == HALF) {
            cnt++;
            if (E < best && lane == 0) atomicMin(found, E);
            continue;
        }
        if (E < best) { cnt++; m = mm; continue; }
    }
    if (lane == 0) atomicAdd(&nodes[0], cnt);
}
"""


def run_warp(N: int, best: int, d0: int, front: np.ndarray | None = None, warps: int = 4, batch: int = 1 << 21,
             mod4: bool = True, alt: bool = True) -> dict:
    """As run(), one warp a frontier task (lanes over lags)."""
    import cupy as cp
    import skew
    assert N <= 127 and (N - 1) // 2 <= 64
    t0 = time.perf_counter()
    if front is None:
        front = np.ascontiguousarray(skew.frontier(N, d0, best)[:, :d0]).astype(np.int8)
    if alt:
        front = np.ascontiguousarray(front[front[:, 1] == front[:, 0]])
    t_front = time.perf_counter() - t0
    key = ("warp", N, mod4)
    if key not in _cache:
        src = WARP_KERNEL % {"N": N, "H": (N + 1) // 2, "C": (N - 1) // 2, "NL": (N - 1) // 2}
        if mod4:
            src = "#define MOD4 1\n" + src
        _cache[key] = cp.RawKernel(src, "search_warp")
    k = _cache[key]
    fk, kn, _ = tables(N)
    fk, kn, sm = cp.asarray(fk), cp.asarray(kn), cp.asarray(pair_masks(N))
    nodes = cp.zeros(1, cp.uint64)
    found = cp.full(1, best, cp.int32)
    t1 = time.perf_counter()
    for a in range(0, len(front), batch):
        part = cp.asarray(front[a:a + batch])
        cnt = len(part)
        k(((cnt + warps - 1) // warps,), (32 * warps,), (part, np.int64(cnt), np.int32(d0), np.int32(best), fk, kn, sm, nodes, found))
    cp.cuda.Device().synchronize()
    t_card = time.perf_counter() - t1
    below = int(nodes.get()[0])
    return {"N": N, "best": best, "d0": d0, "mod4": mod4, "alt": alt, "found": int(found.get()[0]), "nodes_below": below,
            "frontier": len(front), "front_s": round(t_front, 2), "card_s": round(t_card, 2), "rate": below / max(t_card, 1e-9)}



def pair_masks(N: int) -> np.ndarray:
    """P[m, t] = S_m & (S_m >> k), k = 2(t + 1), as two 64-bit words: the positions i with i and i + k both set."""
    H, NL = (N + 1) // 2, (N - 1) // 2
    out = np.zeros((H + 1, NL, 2), np.uint64)
    for m in range(H + 1):
        setp = np.zeros(N, bool)
        setp[:m] = True; setp[N - m:] = True
        if m == H:
            setp[:] = True
        for t in range(NL):
            k = 2 * (t + 1)
            both = np.zeros(N, bool)
            both[: N - k] = setp[: N - k] & setp[k:]
            w = [0, 0]
            for i in np.flatnonzero(both):
                w[i >> 6] |= 1 << (int(i) & 63)
            out[m, t] = w
    return out


def deepen(N: int, best: int, prefixes: np.ndarray, d1: int, mod4: bool = True) -> np.ndarray:
    """The kept descendants at depth d1 of sign prefixes (int8 rows of one depth), with the kernels' bound."""
    fk, kn, _ = tables(N)
    C, NL, r = (N - 1) // 2, (N - 1) // 2, N & 3
    P = np.asarray(prefixes, np.int8)
    for m in range(P.shape[1], d1):
        B = len(P)
        kids = np.zeros((2 * B, m + 1), np.int8)
        kids[:, :m] = np.repeat(P, 2, axis=0)
        kids[:, m] = np.tile(np.array([1, -1], np.int8), B)
        full = np.zeros((2 * B, N), np.int32)
        for j in range(m + 1):
            v = kids[:, j].astype(np.int32)
            full[:, j] = v
            full[:, N - 1 - j] = -v if (C - j) & 1 else v
        mm = m + 1
        E = np.zeros(2 * B, np.int64)
        for t in range(NL):
            k = 2 * (t + 1)
            c = (full[:, : N - k] * full[:, k:]).sum(1)
            f = int(fk[mm, t])
            if mod4:
                lo, hi = c - f, c + f
                b = np.where(lo > 0, lo + ((r - lo) & 3), np.where(hi < 0, -(hi - ((hi - r) & 3)), 1))
            else:
                b = np.maximum(np.abs(c) - f, 1)
            E += b * b
        P = kids[E < best]
    return np.ascontiguousarray(P)


def chain_tables(N: int) -> np.ndarray:
    """Per depth m and even lag k = 2(t + 1), the 2016 chains of skew_fast.c's tight bound in bit form. The chains
    i, i + k, ... meet the free middle [m, N - m) in q or q + 1 consecutive elements; a chain with set elements on
    both sides (closed) has its free-touching terms' product fixed by its two ends a and b = a + (q' + 1) k. Row
    (int64): [nopen, n1, cnt1, d1, A1lo, A1hi, n2, cnt2, d2, A2lo, A2hi], class 1 and 2 the two free counts, n their
    term counts, cnt their numbers of closed chains, d the end offset, A the bit masks of the left ends."""
    H, NL = (N + 1) // 2, (N - 1) // 2
    out = np.zeros((H + 1, NL, 11), np.int64)
    for m in range(H):
        for t in range(NL):
            k = 2 * (t + 1)
            cls = {}
            nopen = 0
            for j in range(min(k, N)):
                pos = list(range(j, N, k))
                fr = [i for i, p in enumerate(pos) if m <= p < N - m]
                if not fr:
                    continue
                first, last = fr[0], fr[-1]
                ha, hb = first > 0, last < len(pos) - 1
                nn = (last - first) + ha + hb
                if nn == 0:
                    continue
                if ha and hb:
                    a = pos[first - 1]
                    c = cls.setdefault(nn, [0, 0, 0])
                    c[0] += 1
                    if a < 64:
                        c[1] |= 1 << a
                    else:
                        c[2] |= 1 << (a - 64)
                else:
                    nopen += nn
            assert len(cls) <= 2, (m, k, cls)
            row = [nopen]
            for nn in sorted(cls):
                c = cls[nn]
                row += [nn, c[0], nn * k, np.int64(np.uint64(c[1]).view(np.int64)), np.int64(np.uint64(c[2]).view(np.int64))]
            row += [0] * (11 - len(row))
            out[m, t] = row
    return out


TIGHT_KERNEL = r"""
#define NN %(N)d
#define HALF %(H)d
#define CC %(C)d
#define NL %(NL)d
typedef unsigned long long u64;
__device__ __forceinline__ void shr(u64 a0, u64 a1, int k, u64 &r0, u64 &r1) {
    if (k >= 128) { r0 = 0; r1 = 0; }
    else if (k >= 64) { r0 = a1 >> (k - 64); r1 = 0; }
    else if (k == 0) { r0 = a0; r1 = a1; }
    else { r0 = (a0 >> k) | (a1 << (64 - k)); r1 = a1 >> k; }
}
__device__ __forceinline__ void setbit(u64 &a0, u64 &a1, int i) { if (i < 64) a0 |= 1ull << i; else a1 |= 1ull << (i - 64); }
__device__ __forceinline__ void clrbit(u64 &a0, u64 &a1, int i) { if (i < 64) a0 &= ~(1ull << i); else a1 &= ~(1ull << (i - 64)); }

// the term of one lag: least |C| with C = c + u, u over the chain range, C = N (mod 4)
__device__ __forceinline__ int lagterm(u64 v0, u64 v1, int mm, int t, const short *known, const u64 *pairs, const long long *ch) {
    const int k = 2 * (t + 1);
    u64 a0, a1;
    shr(v0, v1, k, a0, a1);
    const u64 *pm = pairs + 2 * (mm * NL + t);
    int c = known[mm * NL + t] - 2 * (__popcll((v0 ^ a0) & pm[0]) + __popcll((v1 ^ a1) & pm[1]));
    const long long *r = ch + 11 * (mm * NL + t);
    int nopen = (int)r[0], umin = -nopen, umax = nopen;
    #pragma unroll
    for (int z = 0; z < 2; z++) {
        const long long *q = r + 1 + 5 * z;
        int n = (int)q[0], cnt = (int)q[1];
        if (cnt == 0) continue;
        u64 b0, b1;
        shr(v0, v1, (int)q[2], b0, b1);
        int diff = __popcll((v0 ^ b0) & (u64)q[3]) + __popcll((v1 ^ b1) & (u64)q[4]);
        int same = cnt - diff;
        umax += n * cnt - 2 * diff;
        umin += -n * cnt + 2 * ((n & 1) ? same : diff);
    }
    int lo = c + umin, hi = c + umax, rr = NN & 3;
    if (((lo - rr) & 3) != 0) lo += 2;
    if (((hi - rr) & 3) != 0) hi -= 2;
    if (lo > hi) return 1 << 12;
    if (lo > 0) return lo;
    if (hi < 0) return -hi;
    return 1;
}

extern "C" __global__ void search_tight(const signed char *front, const long long count, const int d0, const int best,
                                        const short *known, const u64 *pairs, const long long *ch,
                                        unsigned long long *nodes, int *found)
{
    const int lane = threadIdx.x & 31;
    long long q = ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (q >= count) return;
    const int ta = lane, tb = lane + 32;
    const bool ha = ta < NL, hb = tb < NL;
    u64 v0 = 0, v1 = 0;
    for (int j = 0; j < d0; j++) {
        int bm = front[q * d0 + j] < 0, p = NN - 1 - j, bp = bm ^ ((CC - j) & 1);
        if (bm) setbit(v0, v1, j);
        if (bp) setbit(v0, v1, p);
    }
    u64 t1 = 0, t2 = 0, cnt = 0;
    int m = d0;
    while (1) {
        u64 bit = 1ull << m;
        if ((t2 & bit) || (m == 0 && (t1 & bit))) {
            if (m == d0) break;
            t1 &= ~bit; t2 &= ~bit;
            m--;
            clrbit(v0, v1, m); clrbit(v0, v1, NN - 1 - m);
            continue;
        }
        int bm;
        if (!(t1 & bit)) { t1 |= bit; bm = 0; } else { t2 |= bit; bm = 1; }
        int p = NN - 1 - m, bp = bm ^ ((CC - m) & 1);
        clrbit(v0, v1, m); clrbit(v0, v1, p);
        if (bm) setbit(v0, v1, m);
        if (bp) setbit(v0, v1, p);
        int mm = m + 1;
        int E = 0, b;
        if (ha) { b = lagterm(v0, v1, mm, ta, known, pairs, ch); E += b * b; }
        if (hb) { b = lagterm(v0, v1, mm, tb, known, pairs, ch); E += b * b; }
        E = __reduce_add_sync(0xffffffffu, E);
        if (mm == HALF) {
            cnt++;
            if (E < best && lane == 0) atomicMin(found, E);
            continue;
        }
        if (E < best) { cnt++; m = mm; continue; }
    }
    if (lane == 0) atomicAdd(&nodes[0], cnt);
}
"""


def run_tight(N: int, best: int, d0: int, front: np.ndarray | None = None, warps: int = 4, batch: int = 1 << 21,
              alt: bool = True) -> dict:
    """As run_warp(), with the 2016 chain bound (and C_k = N mod 4) in place of the free-product bound."""
    import cupy as cp
    import skew
    assert N <= 127
    t0 = time.perf_counter()
    if front is None:
        front = np.ascontiguousarray(skew.frontier(N, d0, best)[:, :d0]).astype(np.int8)
    if alt:
        front = np.ascontiguousarray(front[front[:, 1] == front[:, 0]])
    t_front = time.perf_counter() - t0
    key = ("tight", N)
    if key not in _cache:
        src = TIGHT_KERNEL % {"N": N, "H": (N + 1) // 2, "C": (N - 1) // 2, "NL": (N - 1) // 2}
        _cache[key] = cp.RawKernel(src, "search_tight")
    k = _cache[key]
    _, kn, _ = tables(N)
    kn, pm, ch = cp.asarray(kn), cp.asarray(pair_masks(N)), cp.asarray(chain_tables(N))
    nodes = cp.zeros(1, cp.uint64)
    found = cp.full(1, best, cp.int32)
    t1 = time.perf_counter()
    for a in range(0, len(front), batch):
        part = cp.asarray(front[a:a + batch])
        cnt = len(part)
        k(((cnt + warps - 1) // warps,), (32 * warps,), (part, np.int64(cnt), np.int32(d0), np.int32(best), kn, pm, ch, nodes, found))
    cp.cuda.Device().synchronize()
    t_card = time.perf_counter() - t1
    below = int(nodes.get()[0])
    return {"N": N, "best": best, "d0": d0, "alt": alt, "found": int(found.get()[0]), "nodes_below": below,
            "frontier": len(front), "front_s": round(t_front, 2), "card_s": round(t_card, 2), "rate": below / max(t_card, 1e-9)}



BOX_KERNEL = r"""
#define NN %(N)d
#define HALF %(H)d
#define CC %(C)d
#define NL %(NL)d
#define LANE0 (HALF - 32)                 // lane L holds the free sign of position LANE0 + L
typedef unsigned long long u64;
__device__ __forceinline__ void shr(u64 a0, u64 a1, int k, u64 &r0, u64 &r1) {
    if (k >= 128) { r0 = 0; r1 = 0; }
    else if (k >= 64) { r0 = a1 >> (k - 64); r1 = 0; }
    else if (k == 0) { r0 = a0; r1 = a1; }
    else { r0 = (a0 >> k) | (a1 << (64 - k)); r1 = a1 >> k; }
}
__device__ __forceinline__ void setbit(u64 &a0, u64 &a1, int i) { if (i < 64) a0 |= 1ull << i; else a1 |= 1ull << (i - 64); }
__device__ __forceinline__ void clrbit(u64 &a0, u64 &a1, int i) { if (i < 64) a0 &= ~(1ull << i); else a1 &= ~(1ull << (i - 64)); }
__device__ __forceinline__ int getbit(u64 a0, u64 a1, int i) { return i < 64 ? (int)((a0 >> i) & 1) : (int)((a1 >> (i - 64)) & 1); }
__device__ __forceinline__ float wsum(float x) {
    for (int o = 16; o; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
    return x;
}
__device__ __forceinline__ float wmax(float x) {
    for (int o = 16; o; o >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, o));
    return x;
}

// the chain term (as search_tight) and the set-set sum c of one lag
__device__ __forceinline__ int lagterm(u64 v0, u64 v1, int mm, int t, const short *known, const u64 *pairs, const long long *ch, int &cout) {
    const int k = 2 * (t + 1);
    u64 a0, a1;
    shr(v0, v1, k, a0, a1);
    const u64 *pm = pairs + 2 * (mm * NL + t);
    int c = known[mm * NL + t] - 2 * (__popcll((v0 ^ a0) & pm[0]) + __popcll((v1 ^ a1) & pm[1]));
    cout = c;
    const long long *r = ch + 11 * (mm * NL + t);
    int nopen = (int)r[0], umin = -nopen, umax = nopen;
    #pragma unroll
    for (int z = 0; z < 2; z++) {
        const long long *q = r + 1 + 5 * z;
        int n = (int)q[0], cnt = (int)q[1];
        if (cnt == 0) continue;
        u64 b0, b1;
        shr(v0, v1, (int)q[2], b0, b1);
        int diff = __popcll((v0 ^ b0) & (u64)q[3]) + __popcll((v1 ^ b1) & (u64)q[4]);
        int same = cnt - diff;
        umax += n * cnt - 2 * diff;
        umin += -n * cnt + 2 * ((n & 1) ? same : diff);
    }
    int lo = c + umin, hi = c + umax, rr = NN & 3;
    if (((lo - rr) & 3) != 0) lo += 2;
    if (((hi - rr) & 3) != 0) hi -= 2;
    if (lo > hi) return 1 << 12;
    if (lo > 0) return lo;
    if (hi < 0) return -hi;
    return 1;
}

// sign of a set position, 0 for a free or outside one
__device__ __forceinline__ int sgn(u64 v0, u64 v1, int x, int mm) {
    if (x < 0 || x >= NN) return 0;
    if (x >= mm && x < NN - mm) return 0;
    return 1 - 2 * getbit(v0, v1, x);
}

// phi*(lam) for phi(x) = max(|x| - Q, b)^2: |lam| (Q + b) - b^2 for |lam| <= 2b, else |lam| Q + lam^2 / 4
__device__ __forceinline__ float phistar(float lam, float Q, float b) {
    float a = fabsf(lam);
    return a <= 2.f * b ? a * (Q + b) - b * b : a * Q + 0.25f * lam * lam;
}

// add (sign = +1) or remove (-1) the contributions of set position x with value sig to this lane's rows of A:
// a_kj = s(j - k) + s(j + k) + mu_j (s(jp - k) + s(jp + k)), jp = N - 1 - j, s = 0 at free positions
__device__ __forceinline__ void apply_pos(signed char (*A)[NL], int x, int sig, int sign, int ta, int tb) {
    #pragma unroll
    for (int z = 0; z < 2; z++) {
        int t = z ? tb : ta;
        if (t >= NL) continue;
        int k = 2 * (t + 1), d = sign * sig;
        int j;
        j = x + k;               if (j >= LANE0 && j < HALF) A[j - LANE0][t] += d;
        j = x - k;               if (j >= LANE0 && j < HALF) A[j - LANE0][t] += d;
        // a partner above the centre maps to its mirror lane, strictly below the centre (the centre itself is direct)
        j = NN - 1 - x - k;      if (j >= LANE0 && j < HALF - 1) A[j - LANE0][t] += (((CC - j) & 1) ? -d : d);
        j = NN - 1 - x + k;      if (j >= LANE0 && j < HALF - 1) A[j - LANE0][t] += (((CC - j) & 1) ? -d : d);
    }
}

extern "C" __global__ void __launch_bounds__(128, BOXMINB) search_box(const signed char *front, const long long count, const int d0, const int best,
                                      const int dbox, const int iters, const float thr, const int emin,
                                      const short *known, const u64 *pairs, const long long *ch,
                                      unsigned long long *nodes, unsigned long long *stats, int *found)
{
    __shared__ signed char As[4][32][NL];        // As[w][L][t]: transposed, stride NL bytes (odd words: no bank conflicts)
    __shared__ float Gs[4][NL + 4];
    __shared__ float Ys[4][32];
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    long long q = ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (q >= count) return;
    const int ta = lane, tb = lane + 32;
    const bool ha = ta < NL, hb = tb < NL;
    u64 v0 = 0, v1 = 0;
    for (int j = 0; j < d0; j++) {
        int bm = front[q * d0 + j] < 0, p = NN - 1 - j, bp = bm ^ ((CC - j) & 1);
        if (bm) setbit(v0, v1, j);
        if (bp) setbit(v0, v1, p);
    }
    float y = 0.0f;                                  // this lane's free sign, relaxed; kept between nodes (warm start)
    float u = 1.0f, sig2 = 0.0f;                     // power-iteration vector and estimate, also kept
    float la = 0.f, lb2 = 0.f;                       // the last multipliers of this lane's lags (warm dual certificate)
    for (int L = 0; L < 32; L++) { if (ha) As[w][L][ta] = 0; if (hb) As[w][L][tb] = 0; }
    int ad = 0;                                      // A holds the set positions [0, ad) and their mirrors
    u64 apv = 0;                                     // with these values (bit i: s_i = -1 when applied)
    u64 t1 = 0, t2 = 0, cnt = 0, nbox = 0, nboxcut = 0, nit = 0, hits = 0, nwarm = 0;
    int m = d0;
    while (1) {
        u64 bit = 1ull << m;
        if ((t2 & bit) || (m == 0 && (t1 & bit))) {
            if (m == d0) break;
            t1 &= ~bit; t2 &= ~bit;
            m--;
            clrbit(v0, v1, m); clrbit(v0, v1, NN - 1 - m);
            continue;
        }
        int bm;
        if (!(t1 & bit)) { t1 |= bit; bm = 0; } else { t2 |= bit; bm = 1; }
        int p = NN - 1 - m, bp = bm ^ ((CC - m) & 1);
        clrbit(v0, v1, m); clrbit(v0, v1, p);
        if (bm) setbit(v0, v1, m);
        if (bp) setbit(v0, v1, p);
        int mm = m + 1;
        int ca = 0, cb = 0, ba = 0, bb = 0, E = 0;
        if (ha) { ba = lagterm(v0, v1, mm, ta, known, pairs, ch, ca); E += ba * ba; }
        if (hb) { bb = lagterm(v0, v1, mm, tb, known, pairs, ch, cb); E += bb * bb; }
        E = __reduce_add_sync(0xffffffffu, E);
        if (mm == HALF) {
            cnt++;
            if (E < best) { hits++; if (lane == 0) atomicMin(found, E); }
            continue;
        }
        if (E >= best) continue;
        if (mm >= dbox && E >= emin) {
            // the box bound: free signs y in [-1, 1]; C_k = c_k + s_k + a_k.y + (Q_k free-free products)
            nbox++;
            const int pos = LANE0 + lane, act = pos >= mm;
            const int mu = ((CC - pos) & 1) ? -1 : 1, pp = NN - 1 - pos;
            float xa_c = 0.f, xb_c = 0.f, qa = 0.f, qb = 0.f;
            {                                              // bring A to the set positions [0, mm)
                int i0 = ad < mm ? ad : mm;
                u64 mism = (apv ^ v0) & ((i0 >= 64) ? ~0ull : ((1ull << i0) - 1));
                if (mism) i0 = __ffsll((long long)mism) - 1;
                for (int i = ad - 1; i >= i0; i--) {
                    int sg = ((apv >> i) & 1) ? -1 : 1, ip = NN - 1 - i, sgp = ((CC - i) & 1) ? -sg : sg;
                    apply_pos(As[w], i, sg, -1, ta, tb);
                    if (ip != i) apply_pos(As[w], ip, sgp, -1, ta, tb);
                }
                for (int i = i0; i < mm; i++) {
                    int sg = ((v0 >> i) & 1) ? -1 : 1, ip = NN - 1 - i, sgp = ((CC - i) & 1) ? -sg : sg;
                    apply_pos(As[w], i, sg, 1, ta, tb);
                    if (ip != i) apply_pos(As[w], ip, sgp, 1, ta, tb);
                }
                apv = (apv & ((i0 >= 64) ? ~0ull : ((1ull << i0) - 1))) | (v0 & ((mm >= 64) ? ~0ull : ((1ull << mm) - 1)) & ~((i0 >= 64) ? ~0ull : ((1ull << i0) - 1)));
                ad = mm;
            }
            #pragma unroll
            for (int z = 0; z < 2; z++) {
                int t = z ? tb : ta;
                if (t >= NL) continue;
                int k = 2 * (t + 1);
                int jstar = CC - k / 2;                    // positions jstar and N-1-jstar are k apart: y^2 = 1
                float sv = (jstar >= mm) ? (((CC - jstar) & 1) ? -1.f : 1.f) : 0.f;
                int fw = NN - 2 * mm - k;
                float Q = (float)((fw > 0 ? fw : 0) - (jstar >= mm ? 1 : 0));
                if (z) { xb_c = (float)cb + sv; qb = Q; } else { xa_c = (float)ca + sv; qa = Q; }
            }
            __syncwarp();
            if (!act) y = 0.f;
#if WARM
            {                                              // the certificate at the previous call's multipliers
                if (ha) Gs[w][ta] = la; if (hb) Gs[w][tb] = lb2;
                __syncwarp();
                float col = 0.f;
                if (act) for (int t = 0; t < NL; t++) col += As[w][lane][t] * Gs[w][t];
                float part = (ha ? la * xa_c - phistar(la, qa, (float)ba) : 0.f) + (hb ? lb2 * xb_c - phistar(lb2, qb, (float)bb) : 0.f)
                             - (act ? fabsf(col) : 0.f);
                __syncwarp();
                if (wsum(part) >= thr) { nboxcut++; nwarm++; continue; }
            }
#endif
            // step size: ETA / (2 sigma^2), sigma estimated by power iterations on A^T A (any step keeps the bound valid)
            if (!act) u = 0.f;
            if (wsum(u * u) < 1e-6f) u = act ? 1.f : 0.f;
            for (int pi = 0; pi < POWER; pi++) {
                Ys[w][lane] = u; __syncwarp();
                float za = 0.f, zb = 0.f;
                if (ha) for (int L = 0; L < 32; L++) za += As[w][L][ta] * Ys[w][L];
                if (hb) for (int L = 0; L < 32; L++) zb += As[w][L][tb] * Ys[w][L];
                if (ha) Gs[w][ta] = za; if (hb) Gs[w][tb] = zb;
                __syncwarp();
                float v = 0.f;
                if (act) for (int t = 0; t < NL; t++) v += As[w][lane][t] * Gs[w][t];
                __syncwarp();
                float nu = sqrtf(wsum(u * u)), nv = sqrtf(wsum(v * v));
                sig2 = nv / fmaxf(nu, 1e-6f);
                u = v / fmaxf(nv, 1e-6f);
            }
            float eta = ETA / (2.f * fmaxf(sig2, 1.f));
            int cut = 0;
            for (int it = 0; it < iters; it++) {
                nit++;
                Ys[w][lane] = y; __syncwarp();
                float phi = 0.f;
                if (ha) {
                    float x = xa_c; for (int L = 0; L < 32; L++) x += As[w][L][ta] * Ys[w][L];
                    float ex = fabsf(x) - qa, e = fmaxf(ex, (float)ba);
                    phi += e * e; Gs[w][ta] = (ex > (float)ba) ? 2.f * ex * copysignf(1.f, x) : 0.f;
                }
                if (hb) {
                    float x = xb_c; for (int L = 0; L < 32; L++) x += As[w][L][tb] * Ys[w][L];
                    float ex = fabsf(x) - qb, e = fmaxf(ex, (float)bb);
                    phi += e * e; Gs[w][tb] = (ex > (float)bb) ? 2.f * ex * copysignf(1.f, x) : 0.f;
                }
                __syncwarp();
                float g = 0.f;
                if (act) for (int t = 0; t < NL; t++) g += As[w][lane][t] * Gs[w][t];
                __syncwarp();
                float lb = wsum(phi - (act ? g * y + fabsf(g) : 0.f));
                if (ha) la = Gs[w][ta]; if (hb) lb2 = Gs[w][tb];
                if (lb >= thr) { cut = 1; break; }
                if (act) y = fminf(1.f, fmaxf(-1.f, y - eta * g));
            }
            if (cut) { nboxcut++; continue; }
        }
        cnt++; m = mm;
    }
    if (lane == 0) {
        atomicAdd(&nodes[0], cnt);
        atomicAdd(&stats[0], nbox); atomicAdd(&stats[1], nboxcut); atomicAdd(&stats[2], nit); atomicAdd(&stats[3], hits); atomicAdd(&stats[4], nwarm);
    }
}
"""


def run_box(N: int, best: int, d0: int, front: np.ndarray | None = None, dbox: int | None = None, iters: int = 8,
            emin: int = 0, alt: bool = True, batch: int = 1 << 20, minb: int = 6, power: int = 1, eta: float = 1.5,
            warm: bool = False) -> dict:
    """run_tight() with the box bound at depths >= dbox: the free signs relaxed to [-1, 1] across all lags at once
    (mirror ties kept), each lag's term max(|c_k + a_k.y| - Q_k, chain term)^2, minimised by projected gradient
    and certified at every iterate by the Frank-Wolfe gap (valid for any y). A skew-symmetric energy is
    (N - 1) / 2 (mod 8) (every even-lag C_k is odd), so with E* the largest such value below best, a node is cut when
    the certificate exceeds E* + 0.5 (the half absorbs float rounding). `hits`: leaves with energy below best (equal to the plain search's
    count when the bound is sound)."""
    import cupy as cp
    import skew
    H = (N + 1) // 2
    assert N <= 127 and H >= 32
    dbox = H - 17 if dbox is None else dbox           # N = 121: depth 44, the measured best (box cuts ~86 % there)
    dbox = max(dbox, H - 32)
    r = ((N - 1) // 2) % 8
    estar = (best - 1) - (((best - 1) - r) % 8)
    t0 = time.perf_counter()
    if front is None:
        front = np.ascontiguousarray(skew.frontier(N, d0, best)[:, :d0]).astype(np.int8)
    if alt:
        front = np.ascontiguousarray(front[front[:, 1] == front[:, 0]])
    t_front = time.perf_counter() - t0
    key = ("box", N, minb, power, eta, warm)
    if key not in _cache:
        src = f"#define BOXMINB {minb}\n#define POWER {power}\n#define ETA {eta:.6f}f\n#define WARM {int(warm)}\n" + BOX_KERNEL % {"N": N, "H": H, "C": (N - 1) // 2, "NL": (N - 1) // 2}
        _cache[key] = cp.RawKernel(src, "search_box")
    k = _cache[key]
    _, kn, _ = tables(N)
    kn, pm, ch = cp.asarray(kn), cp.asarray(pair_masks(N)), cp.asarray(chain_tables(N))
    nodes = cp.zeros(1, cp.uint64)
    stats = cp.zeros(5, cp.uint64)
    found = cp.full(1, best, cp.int32)
    t1 = time.perf_counter()
    for a in range(0, len(front), batch):
        part = cp.asarray(front[a:a + batch])
        cnt = len(part)
        k(((cnt + 3) // 4,), (128,), (part, np.int64(cnt), np.int32(d0), np.int32(best), np.int32(dbox), np.int32(iters),
                                       np.float32(estar + 0.5), np.int32(emin), kn, pm, ch, nodes, stats, found))
    cp.cuda.Device().synchronize()
    t_card = time.perf_counter() - t1
    st = cp.asnumpy(stats).astype(np.int64)
    return {"N": N, "best": best, "estar": estar, "d0": d0, "dbox": dbox, "iters": iters, "emin": emin, "found": int(found.get()[0]),
            "nodes_below": int(nodes.get()[0]), "box_calls": int(st[0]), "box_cuts": int(st[1]), "box_iters": int(st[2]),
            "hits": int(st[3]), "warm_cuts": int(st[4]), "frontier": len(front), "front_s": round(t_front, 2), "card_s": round(t_card, 2)}

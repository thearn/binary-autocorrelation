"""Development copy of general_gpu.py (N = 67 speed work): per-subtree node counts and warp clocks for steady-state
throughput, the lex-leader symmetry filter on the frontier, frontier expansion to a deeper start depth.

General LABS (no symmetry assumed beyond the group of order 8) on the card: the 1996 search that fixes one element
at each end per level, the published combined bound (free products, parity, and C_k = N - C_{N-k} mod 4 when the
partner lag is complete) at every node, and from depth dbox the box bound (as skew_bits.BOX_KERNEL, without mirror
ties). One warp searches one frontier subtree depth-first; the signs are two 64-bit words (bit i set: s_i = -1) and
each set-set lag sum is one popcount against a tabled mask of set pairs. Energies are floor(N/2) mod 4, so with E*
the largest such value below best a node is cut when the box certificate reaches E* + 0.5 (the half absorbs float
rounding, as in the skew-symmetric kernel)."""
import time

import numpy as np

_cache: dict = {}

KERNEL = r"""
#define NN %(N)d
#define DD %(D)d                          // levels: level m sets positions m and N-1-m
#define NL %(NL)d                         // lags 1..N-1, t = k - 1
#define W0 %(W0)d                         // lane L holds the free position W0 + L in the box bound
typedef unsigned long long u64;
__device__ __forceinline__ void shr(u64 a0, u64 a1, int k, u64 &r0, u64 &r1) {
    if (k >= 128) { r0 = 0; r1 = 0; }
    else if (k >= 64) { r0 = a1 >> (k - 64); r1 = 0; }
    else if (k == 0) { r0 = a0; r1 = a1; }
    else { r0 = (a0 >> k) | (a1 << (64 - k)); r1 = a1 >> k; }
}
__device__ __forceinline__ void setb(u64 &a0, u64 &a1, int i, int v) {
    if (i < 64) { a0 = (a0 & ~(1ull << i)) | ((u64)v << i); } else { a1 = (a1 & ~(1ull << (i - 64))) | ((u64)v << (i - 64)); }
}
__device__ __forceinline__ int getb(u64 a0, u64 a1, int i) { return i < 64 ? (int)((a0 >> i) & 1) : (int)((a1 >> (i - 64)) & 1); }
__device__ __forceinline__ float wsum(float x) {
    for (int o = 16; o; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
    return x;
}
// set-set sum of lag k = t + 1 at mm set elements per end
__device__ __forceinline__ int csum(u64 v0, u64 v1, int mm, int t, const short *np_, const u64 *pm) {
    u64 a0, a1;
    shr(v0, v1, t + 1, a0, a1);
    const u64 *m = pm + 2 * (mm * NL + t);
    return np_[mm * NL + t] - 2 * (__popcll((v0 ^ a0) & m[0]) + __popcll((v1 ^ a1) & m[1]));
}
// sign of position x: 0 when outside or free
__device__ __forceinline__ int sg(u64 v0, u64 v1, int x, int mm) {
    if (x < 0 || x >= NN || (x >= mm && x < NN - mm)) return 0;
    return 1 - 2 * getb(v0, v1, x);
}

#ifndef INCA
#define INCA 0
#endif
#ifndef MOM
#define MOM 0
#endif
#ifndef GIVEUP
#define GIVEUP 0
#endif
// As row of this lane (free position pos): add sign sx of set position x at lag |pos - x|
__device__ __forceinline__ void addpos(signed char *row, int pos, int x, int sx) {
    const int k = pos > x ? pos - x : x - pos;
    if (k >= 1 && k <= NL) row[k - 1] += (signed char)sx;
}
__device__ __forceinline__ float yat(const float *Y, int x) {   // y of position x in the lane window, 0 outside
    const int L = x - W0;
    return (L >= 0 && L < 32) ? Y[L] : 0.f;
}
extern "C" __global__ void __launch_bounds__(128, MINB) search(const signed char *front, const long long count, const int d0,
        const int best, const int pthr, const int dbox, const int iters, const float thr,
        const short *np_, const u64 *pm, unsigned long long *nodes, unsigned long long *stats, int *found,
        unsigned long long *per_nodes, long long *per_clk)
{
    __shared__ signed char As[4][32][NL];
    __shared__ float Gs[4][NL + 2];
    __shared__ float Ys[4][32];
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const long long q = ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (q >= count) return;
    const long long clk0 = clock64();
    u64 v0 = 0, v1 = 0;
    for (int j = 0; j < d0; j++) {                       // row: s_0..s_{d0-1}, then s_{N-1}..s_{N-d0}
        setb(v0, v1, j, front[q * 2 * d0 + j] < 0);
        setb(v0, v1, NN - 1 - j, front[q * 2 * d0 + d0 + j] < 0);
    }
    int ch[DD + 1];
#if INCA
    {
        const int pos = W0 + lane;
        for (int t = 0; t < NL; t++) As[w][lane][t] = (signed char)(sg(v0, v1, pos - t - 1, d0) + sg(v0, v1, pos + t + 1, d0));
        __syncwarp();
    }
#endif
    float y = 0.f, u = 1.f, sig2 = 1.f;
    u64 cnt = 0, nbox = 0, ncut = 0, nit = 0, hits = 0;
    int m = d0;
    ch[m] = 0;
    while (1) {
        const int p = m, pq = NN - 1 - m, nch = (p == pq) ? 2 : 4;
        if (ch[m] >= nch) {
            if (m == d0) break;
#if INCA
            {   // leave the node at depth m: remove level m-1's two positions from As
                const int pos = W0 + lane, x1 = m - 1, x2 = NN - m;
                addpos(As[w][lane], pos, x1, -(1 - 2 * getb(v0, v1, x1)));
                if (x2 != x1) addpos(As[w][lane], pos, x2, -(1 - 2 * getb(v0, v1, x2)));
                __syncwarp();
            }
#endif
            m--; continue;
        }
        const int ci = ch[m]++;
        setb(v0, v1, p, ci & 1);
        if (pq != p) setb(v0, v1, pq, ci >> 1);
        const int mm = m + 1;
        // the combined bound, lags t = lane, lane + 32, lane + 64
        int cz[3], bz[3], E = 0;
        #pragma unroll
        for (int z = 0; z < 3; z++) {
            const int t = lane + 32 * z;
            cz[z] = 0; bz[z] = 0;
            if (t >= NL) continue;
            const int k = t + 1, c = csum(v0, v1, mm, t, np_, pm);
            int v = abs(c) - ((NN - k) - np_[mm * NL + t]);
            const int par = (NN - k) & 1;
            if (v < par) v = par;
            if (k <= mm) {                                // C_{N-k} complete: C_k = N - C_{N-k} (mod 4)
                const int c2 = csum(v0, v1, mm, NN - k - 1, np_, pm);
                const int r = (((NN - c2) %% 4) + 4) %% 4, wv = r < 4 - r ? r : 4 - r;
                if (wv > v) v = wv;
            }
            cz[z] = c; bz[z] = v; E += v * v;
        }
        E = __reduce_add_sync(0xffffffffu, E);
        if (mm == DD) {                                   // a complete sequence: E is its energy
            cnt++;
            if (E < best) { hits++; if (lane == 0) atomicMin(found, E); }
            continue;
        }
        if (E > pthr) continue;
        if (mm >= dbox) {
            nbox++;
            const int F = NN - 2 * mm, pos = W0 + lane, act = pos >= mm && pos < NN - mm;
#if INCA
            const float sp = (float)(1 - 2 * getb(v0, v1, p)), sq = (float)(1 - 2 * getb(v0, v1, pq));
            const int kp = pos - p - 1, kq = pq - pos - 1;   // this lane's lag indices to the two new positions
#else
            for (int t = 0; t < NL; t++) {
                const int k = t + 1;
                As[w][lane][t] = act ? (signed char)(sg(v0, v1, pos - k, mm) + sg(v0, v1, pos + k, mm)) : 0;
            }
            __syncwarp();
#endif
            if (!act) { y = 0.f; u = 0.f; }
            if (wsum(u * u) < 1e-6f) u = act ? 1.f : 0.f;
            for (int pi = 0; pi < POWER; pi++) {          // sigma^2 of A by power iteration (any step keeps the bound valid)
                Ys[w][lane] = u; __syncwarp();
                #pragma unroll
                for (int z = 0; z < 3; z++) {
                    const int t = lane + 32 * z;
                    if (t >= NL) continue;
                    float s = 0.f; for (int L = 0; L < 32; L++) s += As[w][L][t] * Ys[w][L];
                    Gs[w][t] = s;
                }
                __syncwarp();
                float vv = 0.f;
                if (act) for (int t = 0; t < NL; t++) vv += As[w][lane][t] * Gs[w][t];
                __syncwarp();
                const float nu = sqrtf(wsum(u * u)), nv = sqrtf(wsum(vv * vv));
                sig2 = nv / fmaxf(nu, 1e-6f);
                u = vv / fmaxf(nv, 1e-6f);
            }
            const float eta = ETA / (2.f * fmaxf(sig2, 1.f));
            int cut = 0;
#if MOM
            float yo = y;
#endif
            for (int it = 0; it < iters; it++) {
                nit++;
#if MOM
                const float zz = act ? fminf(1.f, fmaxf(-1.f, y + ((float)it / (float)(it + 3)) * (y - yo))) : 0.f;
#else
                const float zz = y;
#endif
                Ys[w][lane] = zz; __syncwarp();
                float phi = 0.f;
                #pragma unroll
                for (int z = 0; z < 3; z++) {
                    const int t = lane + 32 * z;
                    if (t >= NL) continue;
                    float x = (float)cz[z];
                    for (int L = 0; L < 32; L++) x += As[w][L][t] * Ys[w][L];
#if INCA
                    x += sp * (yat(Ys[w], p + t + 1) + yat(Ys[w], p - t - 1)) + sq * (yat(Ys[w], pq + t + 1) + yat(Ys[w], pq - t - 1));
#endif
                    const int fq = F - (t + 1);
                    const float Q = (float)(fq > 0 ? fq : 0), ex = fabsf(x) - Q, e = fmaxf(ex, (float)bz[z]);
                    phi += e * e;
                    Gs[w][t] = (ex > (float)bz[z]) ? 2.f * ex * copysignf(1.f, x) : 0.f;
                }
                __syncwarp();
                float g = 0.f;
                if (act) for (int t = 0; t < NL; t++) g += As[w][lane][t] * Gs[w][t];
#if INCA
                if (act) g += sp * Gs[w][kp] + sq * Gs[w][kq];
#endif
                __syncwarp();
#if GIVEUP
                const float tphi = wsum(phi);
                const float lb = tphi - wsum(act ? g * zz + fabsf(g) : 0.f);
                if (lb >= thr) { cut = 1; break; }
                if (tphi < thr) break;                    // the relaxation's value at zz is below thr: no certificate can cut
#else
                const float lb = wsum(phi - (act ? g * zz + fabsf(g) : 0.f));
                if (lb >= thr) { cut = 1; break; }
#endif
#if MOM
                yo = y;
#endif
                if (act) y = fminf(1.f, fmaxf(-1.f, zz - eta * g));
            }
            if (cut) { ncut++; continue; }
        }
        cnt++;
#if INCA
        {
            const int pos = W0 + lane;
            addpos(As[w][lane], pos, p, 1 - 2 * getb(v0, v1, p));
            if (pq != p) addpos(As[w][lane], pos, pq, 1 - 2 * getb(v0, v1, pq));
            __syncwarp();
        }
#endif
        m = mm; ch[m] = 0;
    }
    if (lane == 0) {
        per_nodes[q] = cnt; per_clk[q] = clock64() - clk0;
        atomicAdd(&nodes[0], cnt);
        atomicAdd(&stats[0], nbox); atomicAdd(&stats[1], ncut); atomicAdd(&stats[2], nit); atomicAdd(&stats[3], hits);
    }
}
"""


def tables(N: int):
    """npairs[mm, t] (set-set pairs of lag t + 1 with mm elements set at each end) and their masks (two words)."""
    D = (N + 1) // 2
    NL = N - 1
    npairs = np.zeros((D + 1, NL), np.int16)
    masks = np.zeros((D + 1, NL, 2), np.uint64)
    for mm in range(D + 1):
        st = np.array([i < mm or i >= N - mm for i in range(N)])
        for t in range(NL):
            k = t + 1
            idx = [i for i in range(N - k) if st[i] and st[i + k]]
            npairs[mm, t] = len(idx)
            for i in idx:
                masks[mm, t, i // 64] |= np.uint64(1) << np.uint64(i % 64)
    return npairs, masks


def estar_of(N: int, best: int, mod8: bool = True) -> int:
    """The largest energy below `best` that a length-N sequence can have: E = floor(N/2) (mod 4) always
    (Labs.Gen.energy_mod_four), and E = 3N/2 - 2 (mod 8) when N = 2 (mod 4) (Labs.Gen.energy_mod_eight)."""
    if mod8 and N % 4 == 2:
        r = (3 * N // 2 - 2) % 8
        return (best - 1) - (((best - 1) - r) % 8)
    r = (N // 2) % 4
    return (best - 1) - (((best - 1) - r) % 4)


def canonical4(N: int, a0, a1, b1, b0) -> bool:
    """(s_0, s_1, s_{N-2}, s_{N-1}) is the greatest of its 8 images (negation, alternation, reversal)."""
    imgs = []
    for rev in (False, True):
        u = (b0, b1, a1, a0) if rev else (a0, a1, b1, b0)
        for alt in (False, True):
            v = (u[0], -u[1], u[2] * (-1) ** (N - 2), u[3] * (-1) ** (N - 1)) if alt else u
            for neg in (1, -1):
                imgs.append(tuple(neg * x for x in v))
    return (a0, a1, b1, b0) == max(imgs)


def plain_bound(S: np.ndarray, mm: int) -> np.ndarray:
    """The combined bound of each row of S (n x N, 0 at free positions), mm set at each end (numpy, host)."""
    n, N = S.shape
    free = np.zeros(N, bool); free[mm:N - mm] = True
    C = np.stack([(S[:, :N - k].astype(np.int32) * S[:, k:]).sum(1) for k in range(1, N)], 1)
    E = np.zeros(n, np.int64)
    for k in range(1, N):
        f = int(np.sum(free[:N - k] | free[k:]))
        v = np.maximum(np.abs(C[:, k - 1]) - f, (N - k) & 1)
        if k <= mm:
            r = (N - C[:, N - k - 1]) % 4
            v = np.maximum(v, np.minimum(r, 4 - r))
        E += v.astype(np.int64) ** 2
    return E


def frontier(N: int, d0: int, pthr: int, sym: bool = True) -> np.ndarray:
    """Rows (s_0..s_{d0-1}, s_{N-1}..s_{N-d0}) of the nodes kept at depth d0 (s_0 = +1; with sym, canonical under
    the group of order 8 at depth 2)."""
    assert 2 <= d0 < (N + 1) // 2 and 2 * d0 < N
    S = np.zeros((1, N), np.int8)
    S[0, 0] = 1
    rows = []
    for b in (1, -1):
        T = S.copy(); T[0, N - 1] = b; rows.append(T)
    S = np.concatenate(rows)
    S = S[plain_bound(S, 1) <= pthr]
    for m in range(1, d0):
        parts = []
        for a in (1, -1):
            for b in (1, -1):
                T = S.copy(); T[:, m] = a; T[:, N - 1 - m] = b; parts.append(T)
        S = np.concatenate(parts)
        if m == 1 and sym:
            S = S[np.array([canonical4(N, r[0], r[1], r[N - 2], r[N - 1]) for r in S], bool)]
        S = S[plain_bound(S, m + 1) <= pthr]
    return np.ascontiguousarray(np.concatenate([S[:, :d0], S[:, ::-1][:, :d0]], 1)).astype(np.int8)


def run(N: int, best: int, d0: int, dbox: int | None = None, iters: int = 8, front: np.ndarray | None = None,
        sym: bool = True, pthr: int | None = None, batch: int = 1 << 20, minb: int = 6, power: int = 1,
        eta: float = 1.5, inca: int = 0, mom: int = 0, giveup: int = 0) -> dict:
    """Search below the depth-d0 frontier. pthr: keep a node when its combined bound is at most pthr (default E*;
    best - 1 reproduces labs_bb's rule). dbox: first depth of the box bound (None: off). hits: leaves below best."""
    import cupy as cp
    D = (N + 1) // 2
    W0 = (N - 32) // 2
    assert N <= 127
    estar = estar_of(N, best)
    pthr = estar if pthr is None else pthr
    if dbox is not None:
        dbox = max(dbox, N - 32 - W0, W0)                 # every free position must have a lane: [mm, N - mm) in [W0, W0 + 32)
    t0 = time.perf_counter()
    if front is None:
        front = frontier(N, d0, pthr, sym)
    t_front = time.perf_counter() - t0
    key = (N, minb, power, eta, inca, mom, giveup)
    if key not in _cache:
        src = f"#define INCA {inca}\n#define MOM {mom}\n#define GIVEUP {giveup}\n#define MINB {minb}\n#define POWER {power}\n#define ETA {eta:.6f}f\n" + KERNEL % {"N": N, "D": D, "NL": N - 1, "W0": W0}
        _cache[key] = cp.RawKernel(src, "search")
    k = _cache[key]
    npr, msk = tables(N)
    npr, msk = cp.asarray(npr), cp.asarray(msk)
    nodes = cp.zeros(1, cp.uint64); stats = cp.zeros(4, cp.uint64); found = cp.full(1, best, cp.int32)
    per_nodes = cp.zeros(len(front), cp.uint64); per_clk = cp.zeros(len(front), cp.int64)
    t1 = time.perf_counter()
    for a in range(0, len(front), batch):
        part = cp.asarray(front[a:a + batch]); cnt = len(part)
        k(((cnt + 3) // 4,), (128,), (part, np.int64(cnt), np.int32(d0), np.int32(best), np.int32(pthr),
                                       np.int32(dbox if dbox is not None else 10 ** 6), np.int32(iters),
                                       np.float32(estar + 0.5), npr, msk, nodes, stats, found,
                                       per_nodes[a:a + cnt], per_clk[a:a + cnt]))
    cp.cuda.Device().synchronize()
    t_card = time.perf_counter() - t1
    st = cp.asnumpy(stats).astype(np.int64)
    return {"N": N, "best": best, "estar": estar, "pthr": pthr, "d0": d0, "dbox": dbox, "iters": iters, "sym": sym,
            "found": int(found.get()[0]), "nodes_below": int(nodes.get()[0]), "box_calls": int(st[0]),
            "box_cuts": int(st[1]), "box_iters": int(st[2]), "hits": int(st[3]), "frontier": len(front),
            "front_s": round(t_front, 2), "card_s": round(t_card, 2),
            "per_nodes": cp.asnumpy(per_nodes), "per_clk": cp.asnumpy(per_clk)}


def images(N: int, row: np.ndarray, d: int) -> np.ndarray:
    """The 8 images of a frontier row (s_0..s_{d-1}, s_{N-1}..s_{N-d}) under negation, alternation and reversal,
    each written level by level as (s_m, s_{N-1-m}), m = 0..d-1 (the order the search sets them)."""
    L, R = row[:d].astype(np.int64), row[d:].astype(np.int64)
    m = np.arange(d)
    out = []
    for rev in (False, True):
        a, b = (R, L) if rev else (L, R)
        for alt in (False, True):
            a2, b2 = (a * (-1) ** m, b * (-1) ** (N - 1 - m)) if alt else (a, b)
            for neg in (1, -1):
                out.append(np.stack([neg * a2, neg * b2], 1).ravel())
    return np.array(out)


def lex_leader(N: int, front: np.ndarray, d: int) -> np.ndarray:
    """Mask of frontier rows that are the lexicographic greatest of their orbit. Key order: the first two levels as
    one block in canonical4's order (s_0, s_1, s_{N-2}, s_{N-1}), then level order (s_m before s_{N-1-m}). The group
    maps every level, and the block {0, 1, N-2, N-1}, onto itself, so the greatest image of a complete sequence has the
    greatest prefix of its prefix's orbit, and that prefix's first block is canonical4's choice: every orbit keeps a
    member. Vectorised over rows. Orbit coverage checked exhaustively at N = 20-26 (even and odd), depths 5-7. (The
    earlier pure level-order key disagreed with canonical4 at even N and dropped 75 % of orbits there.)"""
    L = front[:, :d].astype(np.int64); R = front[:, d:].astype(np.int64)
    m = np.arange(d)
    def key(a, b):                                       # the canonical4 block, then level order; values 0 or 2
        head = np.stack([a[:, 0], a[:, 1], b[:, 1], b[:, 0]], 1)
        tail = np.stack([a[:, 2:], b[:, 2:]], 2).reshape(len(a), 2 * (d - 2))
        return np.concatenate([head, tail], 1) + 1
    own = key(L, R)
    keep = np.ones(len(front), bool)
    for rev in (False, True):
        a, b = (R, L) if rev else (L, R)
        for alt in (False, True):
            a2, b2 = (a * (-1) ** m, b * (-1) ** (N - 1 - m)) if alt else (a, b)
            for neg in (1, -1):
                img = key(neg * a2, neg * b2)
                diff = img != own
                first = np.where(diff.any(1), diff.argmax(1), 0)
                greater = diff.any(1) & (img[np.arange(len(img)), first] > own[np.arange(len(own)), first])
                keep &= ~greater
    return keep


def expand(N: int, front: np.ndarray, d0: int, d1: int, pthr: int) -> np.ndarray:
    """Children of frontier rows from depth d0 to d1 under the combined bound (the kernel's rule), as rows at d1."""
    S = np.zeros((len(front), N), np.int8)
    S[:, :d0] = front[:, :d0]
    S[:, ::-1][:, :d0] = front[:, d0:]
    for m in range(d0, d1):
        parts = []
        for a in (1, -1):
            for b in (1, -1):
                T = S.copy(); T[:, m] = a; T[:, N - 1 - m] = b; parts.append(T)
        S = np.concatenate(parts)
        S = S[plain_bound(S, m + 1) <= pthr]
    return np.ascontiguousarray(np.concatenate([S[:, :d1], S[:, ::-1][:, :d1]], 1)).astype(np.int8)

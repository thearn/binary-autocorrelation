"""General LABS on the card with an integer box bound (dev, N = 67 speed work).

Same search as general_gpu.py (1996 scheme, combined bound at every node, box bound from depth dbox), with the box
iteration done in 8-bit integers:

- A (lags x free positions, entries s_{j-k} + s_{j+k} over set positions, in -2..2) is kept incrementally along the
  search path in two packed layouts: AC[l][t] holds A[4l..4l+3][t] (four lanes, one lag) for x = A y, and AR[L][u]
  holds A[L][4u..4u+3] (one lane, four lags) for g = A^T lambda. Both products are __dp4a, exact in int32.
- y is held as Y / 127 with Y an integer in [-127, 127]; x = c + A y is exact.
- The certificate is the Fenchel dual of the box function: for any lambda,
      sum_t phi_t(c_t + a_t . y) >= sum_t (lambda_t c_t - phi_t*(lambda_t)) - sum_j |(A^T lambda)_j|   on [-1, 1]^F,
  phi_t(x) = max(|x| - Q_t, b_t)^2, phi_t*(l) = |l| Q_t + l^2 / 4 when |l| > 2 b_t, else |l| (Q_t + b_t) - b_t^2.
  With lambda = s G, G an int8 vector (the gradient's multipliers rounded), every sum is an integer times s or s^2,
  so the bound is exact up to one double rounding: no float margin is needed beyond 1e-6. At lambda = the exact
  gradient multipliers it equals the Frank-Wolfe certificate of general_gpu.py (checked to 1e-13 in numpy).
- Options: MOM (momentum, t / (t + 3)), GIVEUP (stop when the box value at the current y is below thr: no
  certificate can then cut).
Per-subtree node counts and warp clocks are returned for steady-state throughput (as general_gpu2)."""
import time

import numpy as np

from general_gpu2 import tables, estar_of, canonical4, plain_bound, frontier, lex_leader, expand  # noqa: F401

_cache: dict = {}

KERNEL = r"""
#define NN %(N)d
#define DD %(D)d
#define NL %(NL)d
#define W0 %(W0)d
#ifndef LINK
#define LINK 0
#endif
#ifndef PROF
#define PROF 0
#endif
#ifndef SIBW
#define SIBW 0
#endif
#ifndef NTH8
#define NTH8 0
#endif
#ifndef INTRED
#define INTRED 0
#endif
#ifndef PEVERY
#define PEVERY 1
#endif
#ifndef LAMW
#define LAMW 0
#endif
#ifndef DLHI
#define DLHI 1000
#endif
#ifndef PERSIST
#define PERSIST 0
#endif
#ifndef TRELLIS
#define TRELLIS 0
#endif
#ifndef DTREL
#define DTREL 0
#endif
#ifndef BB
#define BB 0
#endif
#ifndef PD
#define PD 0
#endif
#ifndef TPASS
#define TPASS 3
#endif
#ifndef TPOW2
#define TPOW2 0
#endif
#ifndef YINH
#define YINH 0
#endif
#ifndef SPLITACC
#define SPLITACC 0
#endif
#ifndef IBB
#define IBB 0
#endif
#ifndef RCPG
#define RCPG 0
#endif
#ifndef FDUAL
#define FDUAL 0
#endif
#ifndef FASTDIV
#define FASTDIV 0
#endif
#ifndef SKIPZ2
#define SKIPZ2 0
#endif
#ifndef TRUNC
#define TRUNC 0
#endif
#ifndef TSKIP
#define TSKIP 0
#endif
#ifndef LAGT
#define LAGT 0
#endif
#if COSTMAP
#define CMB(v) (bbest = fmaxf(bbest, (float)(v)))   // the cost map: a box-dual cut records its value
#else
#define CMB(v) ((void)0)
#endif
#ifndef DEPTHS
#define DEPTHS 0
#endif
#ifndef EARLYGU
#define EARLYGU 0
#endif
#ifndef LACC
#define LACC 0
#endif
#ifndef BBLITE
#define BBLITE 0
#endif
#if LACC && !LAGT
#error LACC needs LAGT
#endif
#if BBLITE && (!FASTDIV || !INTRED)
#error BBLITE needs FASTDIV and INTRED
#endif
#if EARLYGU && (!GIVEUP || !INTRED)
#error EARLYGU needs GIVEUP and INTRED
#endif
#if LAGT && (!SKIPZ2 || !TSKIP || LINK || PD || !INTRED)
#error LAGT needs SKIPZ2, TSKIP, INTRED and no LINK/PD
#endif
#ifndef GRATEON
#define GRATEON 0
#define GRATE 0.f
#endif
#ifndef GSLACK
#define GSLACK 32.f
#endif
#if GRATEON && !FDUAL
#error GRATE needs FDUAL
#endif
#if TSKIP && !SKIPZ2
#error TSKIP needs SKIPZ2 (K2)
#endif
#define LMARGIN 0.25f
#if LAGT
// the box runs only at depth >= DBMIN, where lags k >= NN - DBMIN have no free terms: A keeps only lags t < NLB
#define NLB (NN - 1 - DBMIN)
#define NLP ((NLB + 3) & ~3)
#define AW (NLP / 4)
#else
#define NLB NL
#define NLP 68                            // lags padded to a multiple of four
#define AW 17                             // row words: 68 lags
#endif
typedef unsigned long long u64;
#if CH16
// 16-byte-chunk layouts (conflict-free LDS.128, consecutive lanes read consecutive 16 B): AC chunk j holds positions
// 16j..16j+15 of each lag; AR chunk c holds lags 16c..16c+15 of each lane's position row
#define ARC ((AW + 3) / 4)
#define ARN (128 * ARC)
#define GWN (4 * ARC)
#define ACIDX(lane, t) (((((lane) >> 4) * NLP + (t)) * 16) + (((lane) >> 2) & 3) * 4 + ((lane) & 3))
#define ARIDX(lane, t) ((((t) >> 4) * 512) + (lane) * 16 + (((t) >> 2) & 3) * 4 + ((t) & 3))
#define ARB(lane) ((lane) * 4)
#define ACB(t) ((t) * 4)
#else
#define ARN (32 * AW)
#define GWN AW
#define ACIDX(lane, t) ((((lane) >> 2) * NLP + (t)) * 4 + ((lane) & 3))
#define ARIDX(lane, t) (((lane) * AW + ((t) >> 2)) * 4 + ((t) & 3))
#define ARB(lane) ((lane) * AW)
#define ACB(t) (t)
#endif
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
__device__ __forceinline__ float wsumf(float x) {
    for (int o = 16; o; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
    return x;
}
__device__ __forceinline__ double wsumd(double x) {
    for (int o = 16; o; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
    return x;
}
__device__ __forceinline__ float wmaxf(float x) {
    for (int o = 16; o; o >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, o));
    return x;
}
__device__ __forceinline__ int csum(u64 v0, u64 v1, int mm, int t, const short *np_, const u64 *pm) {
    u64 a0, a1;
    shr(v0, v1, t + 1, a0, a1);
    const u64 *m = pm + 2 * (mm * NL + t);
    return np_[mm * NL + t] - 2 * (__popcll((v0 ^ a0) & m[0]) + __popcll((v1 ^ a1) & m[1]));
}
__device__ __forceinline__ int sg(u64 v0, u64 v1, int x, int mm) {
    if (x < 0 || x >= NN || (x >= mm && x < NN - mm)) return 0;
    return 1 - 2 * getb(v0, v1, x);
}
// add sign sx of set position x to this lane's row of A (both layouts)
__device__ __forceinline__ void addpos(signed char *AC, signed char *AR, int lane, int x, int sx) {
    const int pos = W0 + lane, k = pos > x ? pos - x : x - pos;
    if (k < 1 || k > NLB) return;
    const int t = k - 1;
    AC[ACIDX(lane, t)] += (signed char)sx;
    AR[ARIDX(lane, t)] += (signed char)sx;
}

#if TRELLIS
#define TINF __int_as_float(0x7f800000)
__device__ __forceinline__ int mod4(int x) { return ((x %% 4) + 4) %% 4; }
// max over C in r + 4Z with |C| >= b of lam C - C^2: the class points next to lam/2 and the two boundary points
// (exact in float when lam is a power-of-two multiple of an int8 and the values stay below 2^24 units)
__device__ __forceinline__ float psistar(float lam, int r, int b) {
    const float fr = (float)r, fb = (float)b;
    const float c0 = fr + 4.f * floorf((0.5f * lam - fr + 2.f) * 0.25f);
    float best = -TINF, C;
    C = c0 - 4.f; if (fabsf(C) >= fb) best = fmaxf(best, lam * C - C * C);
    C = c0;       if (fabsf(C) >= fb) best = fmaxf(best, lam * C - C * C);
    C = c0 + 4.f; if (fabsf(C) >= fb) best = fmaxf(best, lam * C - C * C);
    C = fr + 4.f * ceilf((fb - fr) * 0.25f);  best = fmaxf(best, lam * C - C * C);
    C = fr + 4.f * floorf((-fb - fr) * 0.25f); best = fmaxf(best, lam * C - C * C);
    return best;
}
// least lam q over q = Q (mod 2), |q| <= Q, (Q - q)/2 = d (mod 2), minus the box's -|lam| Q
__device__ __forceinline__ float qbonus(float l, int odd, int d) {
    return d == 0 ? 2.f * fmaxf(l, 0.f) * (float)odd : (l >= 0.f ? 2.f * l * (float)(1 - odd) : -2.f * l);
}
#endif

// int8 dot products by dp4a; SPLITACC keeps independent partial sums so the chain is not one serial dependency
#if CH16
__device__ __forceinline__ int dotAR(const int *ar, const int *g, const int n) {   // ar = &ARs[w][lane * 4]; all words
    int x0 = 0, x1 = 0, x2 = 0, x3 = 0;                // (words >= AW are zero in A and in G)
    #pragma unroll
    for (int c = 0; c < ARC; c++) {
        const int4 a = *(const int4 *)(ar + 128 * c), q = *(const int4 *)(g + 4 * c);
        x0 = __dp4a(a.x, q.x, x0); x1 = __dp4a(a.y, q.y, x1); x2 = __dp4a(a.z, q.z, x2); x3 = __dp4a(a.w, q.w, x3);
    }
    return (x0 + x1) + (x2 + x3);
}
__device__ __forceinline__ int dotAC(const int *ac, const int *y, const int lo, const int hi) {   // ac = &ACs[w][t * 4]
    const int4 a0 = *(const int4 *)(ac), a1 = *(const int4 *)(ac + 4 * NLP);
    const int4 y0 = *(const int4 *)(y), y1 = *(const int4 *)(y + 4);
    int p = __dp4a(a0.x, y0.x, 0), q = __dp4a(a0.y, y0.y, 0);
    p = __dp4a(a0.z, y0.z, p); q = __dp4a(a0.w, y0.w, q);
    p = __dp4a(a1.x, y1.x, p); q = __dp4a(a1.y, y1.y, q);
    p = __dp4a(a1.z, y1.z, p); q = __dp4a(a1.w, y1.w, q);
    return p + q;
}
#else
__device__ __forceinline__ int dotAR(const int *ar, const int *g, const int n) {   // words u < n only (rest zero)
#if SPLITACC
    int a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    #pragma unroll
    for (int u = 0; u + 3 < AW; u += 4) {
        if (u < n) a0 = __dp4a(ar[u], g[u], a0);
        if (u + 1 < n) a1 = __dp4a(ar[u + 1], g[u + 1], a1);
        if (u + 2 < n) a2 = __dp4a(ar[u + 2], g[u + 2], a2);
        if (u + 3 < n) a3 = __dp4a(ar[u + 3], g[u + 3], a3);
    }
    #pragma unroll
    for (int u = AW & ~3; u < AW; u++) if (u < n) a0 = __dp4a(ar[u], g[u], a0);
    return (a0 + a1) + (a2 + a3);
#else
    int a = 0;
    #pragma unroll
    for (int u = 0; u < AW; u++) if (u < n) a = __dp4a(ar[u], g[u], a);
    return a;
#endif
}
__device__ __forceinline__ int dotAC(const int *ac, const int *y, const int lo, const int hi) {   // ac[l * NLP], lo <= l < hi
#if SPLITACC
    int a0 = 0, a1 = 0;
    #pragma unroll
    for (int l = 0; l < 8; l += 2) {
        if (l >= lo && l < hi) a0 = __dp4a(ac[l * NLP], y[l], a0);
        if (l + 1 >= lo && l + 1 < hi) a1 = __dp4a(ac[(l + 1) * NLP], y[l + 1], a1);
    }
    return a0 + a1;
#else
    int a = 0;
    #pragma unroll
    for (int l = 0; l < 8; l++) if (l >= lo && l < hi) a = __dp4a(ac[l * NLP], y[l], a);
    return a;
#endif
}
#endif  // CH16

extern "C" __global__ void __launch_bounds__(128, MINB) search(const signed char *front, const long long count, const int d0,
        const int best, const int pthr, const int dbox, const int iters, const float thr,
        const short *np_, const u64 *pm, unsigned long long *nodes, unsigned long long *stats, int *found,
        unsigned long long *per_nodes, long long *per_clk, const int dlink, const int link_iters, const float rho,
        const float lgap)
{
    __shared__ __align__(16) int ACs[4][8 * NLP];
    __shared__ __align__(16) int ARs[4][ARN];
    __shared__ __align__(16) int Yw[4][8];
    __shared__ __align__(16) int Gw[4][GWN];
#if TRELLIS
    __shared__ signed char Cs[4][68], Bs[4][68];   // c_k and b_k of the node, by lag (for the trellis stages)
#if PAIRB
    __shared__ short PC[4][NL], PF[4][NL];          // PAIRB: each lag's fixed sum c_k and free-product count f_k
#endif
    __shared__ short Ls[4][NLP];                     // weighted running mean of the box multipliers, x16
#if CANDL
    __shared__ float Lf[4][NLP];                     // CANDL: weighted multiplier sums by lag (step 0 + candidate steps)
    __shared__ int Ci[4][32];                        // CANDL: the candidate lags, one per slot
#endif
#endif
#if LINK
    __shared__ float Ms[4][32], Qs[4][32];        // z is read from the int8 copy Yb (the tangent point)
    __shared__ float CT[128];                       // cos(pi n / 64)
    for (int i = threadIdx.x; i < 128; i += blockDim.x) CT[i] = cospif((float)i / 64.f);
    __syncthreads();
#endif
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
#if PERSIST
    // persistent warps: each takes the next subtree from a counter until none are left (no block waits on a slow warp)
    for (;;) {
    long long q = 0;
    if (lane == 0) q = (long long)atomicAdd(&stats[11], 1ull);
    q = __shfl_sync(0xffffffffu, q, 0);
    if (q >= count) break;
#else
    const long long q = ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (q >= count) return;
#endif
    const long long clk0 = clock64();
    signed char *AC = (signed char *)ACs[w], *AR = (signed char *)ARs[w];
    signed char *Yb = (signed char *)Yw[w], *Gb = (signed char *)Gw[w];
    u64 v0 = 0, v1 = 0;
    for (int j = 0; j < d0; j++) {
        setb(v0, v1, j, front[q * 2 * d0 + j] < 0);
        setb(v0, v1, NN - 1 - j, front[q * 2 * d0 + d0 + j] < 0);
    }
    {   // A at the root
        const int pos = W0 + lane;
        for (int t = 0; t < NLP; t++) AC[ACIDX(lane, t)] = 0;
#if CH16
        for (int c = 0; c < ARC; c++) for (int u = 0; u < 4; u++) ARs[w][c * 128 + lane * 4 + u] = 0;
#else
        for (int u = 0; u < AW; u++) ARs[w][lane * AW + u] = 0;
#endif
        __syncwarp();
        for (int t = 0; t < NLB; t++) {
            const signed char a = (signed char)(sg(v0, v1, pos - t - 1, d0) + sg(v0, v1, pos + t + 1, d0));
            AC[ACIDX(lane, t)] = a;
            AR[ARIDX(lane, t)] = a;
        }
        if (lane < GWN) Gw[w][lane] = 0;
        __syncwarp();
    }
    int ch[DD + 1];
#if LINK
    float mus[DD + 1];                              // this lane's theta multiplier at each depth of the path
    mus[d0] = 0.f;
#if SIBW
    float musib[DD + 1];                            // the last sibling's multipliers at each depth (this parent's)
    int sibok[DD + 1];
    for (int i = 0; i <= DD; i++) sibok[i] = 0;
#endif
    u64 nlink = 0, nlcut = 0, nlit = 0;
#endif
    int Y = 0;
    float u = 1.f, sig2 = 1.f;
#if LAMW
    int Gk[3] = {0, 0, 0};                          // the last box multipliers (int8) of this lane's lags, and scale
    float sck = 0.f;
#endif
    u64 cnt = 0, nbox = 0, ncut = 0, nit = 0, hits = 0, nlamw = 0, ntrel = 0, ntcut = 0, ntcut2 = 0;
#if PD || YINH
    // each node's final box y by depth; a child starts from its parent's
    signed char ystk[DD + 1];
#endif
#if PD
    float lstk[DD + 1][3];
#endif
#if YINH && LAMW
    int gstk[DD + 1];                               // the parent's last box G (3 int8 packed) and scale
    float sstk[DD + 1];
#endif
#if CB
    short mpstk[DD + 1][2];                         // CB: each expanded node's trellis multipliers (TSCL x mean), x16
#endif
#if PROF
    long long pset = 0, pit = 0, plk = 0, ptr = 0;
#if PROF == 2
    long long pph[6] = {0, 0, 0, 0, 0, 0};
#endif
#endif
#if DEPTHS
    unsigned int dcnt[DD + 1][6];
    for (int i = 0; i <= DD; i++) for (int j = 0; j < 6; j++) dcnt[i][j] = 0;
#endif
    int m = d0;
    ch[m] = 0;
    while (1) {
        const int p = m, pq = NN - 1 - m, nch = (p == pq) ? 2 : 4;
        if (ch[m] >= nch) {
            if (m == d0) break;
            const int x1 = m - 1, x2 = NN - m;          // leave the node at depth m
            addpos(AC, AR, lane, x1, -(1 - 2 * getb(v0, v1, x1)));
            if (x2 != x1) addpos(AC, AR, lane, x2, -(1 - 2 * getb(v0, v1, x2)));
            __syncwarp();
            m--; continue;
        }
        const int ci = ch[m]++;
        setb(v0, v1, p, ci & 1);
        if (pq != p) setb(v0, v1, pq, ci >> 1);
        const int mm = m + 1;
#if DEPTHS
        if (lane == 0) dcnt[mm][0]++;              // children generated at depth mm
#endif
        const int sp = 1 - 2 * getb(v0, v1, p), sq = 1 - 2 * getb(v0, v1, pq);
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
            if (k <= mm) {
                const int c2 = csum(v0, v1, mm, NN - k - 1, np_, pm);
                const int r = (((NN - c2) %% 4) + 4) %% 4, wv = r < 4 - r ? r : 4 - r;
                if (wv > v) v = wv;
            }
            cz[z] = c; bz[z] = v; E += v * v;
#if PAIRB
            PC[w][t] = (short)c; PF[w][t] = (short)((NN - k) - np_[mm * NL + t]);
#endif
        }
        E = __reduce_add_sync(0xffffffffu, E);
#if PAIRB
        // only where it can cut: the pair bound exceeds E by at most PBG on the nodes that matter (PBG gate)
        if (mm < DD && mm >= PBD && mm <= PBX && E <= pthr && E > pthr - PBG) {
            // pair bound (Czegel 2026, Thm 8): C_k in {c_k - f_k, ..., c_k + f_k} step 2 and C_k + C_{N-k} = N (mod 4),
            // so C_k^2 + C_{N-k}^2 >= min a^2 + b^2 over the two ranges with a + b = N (mod 4); lag N/2 alone (even N).
            // Every pair's minimum is at least the two lags' own minima, so it replaces the per-lag sum E when larger
            __syncwarp();
            int Ep = 0;
            #pragma unroll
            for (int z = 0; z < 2; z++) {
                const int k = lane + 32 * z + 1;
                if (2 * k > NN) continue;
                const int ca = PC[w][k - 1], fa = PF[w][k - 1];
                if (2 * k == NN) {                      // the middle lag: its own minimum over the range
                    const int lo = ca - fa, hi = ca + fa;
                    const int a = lo > 0 ? lo : (hi < 0 ? hi : (lo & 1));
                    Ep += a * a; continue;
                }
                const int cb = PC[w][NN - k - 1], fb = PF[w][NN - k - 1];
                const int la = ca - fa, ha = ca + fa, lb = cb - fb, hb = cb + fb;
                const int na = la > 0 ? la : (ha < 0 ? ha : (la & 1)), nb = lb > 0 ? lb : (hb < 0 ? hb : (lb & 1));
                int mk = 1 << 30;
                #pragma unroll
                for (int i = -2; i <= 2; i += 2) {
                    const int a = na + i;
                    if (a < la || a > ha) continue;
                    #pragma unroll
                    for (int j = -2; j <= 2; j += 2) {
                        const int b = nb + j;
                        if (b < lb || b > hb) continue;
                        if ((((a + b - NN) %% 4) + 4) %% 4 == 0) mk = min(mk, a * a + b * b);
                    }
                }
                if (mk == 1 << 30) mk = na * na + nb * nb;   // never taken (true values satisfy the class); safe
                Ep += mk;
            }
            Ep = __reduce_add_sync(0xffffffffu, Ep);
            if (Ep > E) E = Ep;
        }
#endif
        if (mm == DD) {
            cnt++;
            if (E < best) { hits++; if (lane == 0) atomicMin(found, E); }
            continue;
        }
        if (E > pthr) {
#if DEPTHS
            if (lane == 0) dcnt[mm][1]++;
#endif
            continue;
        }
        // the child's two positions enter A (removed again if the child is cut)
        addpos(AC, AR, lane, p, sp);
        if (pq != p) addpos(AC, AR, lane, pq, sq);
        __syncwarp();
#if LINK
        if (mm < dbox) mus[mm] = mus[m];
#endif
        if (mm >= dbox) {
            nbox++;
#if PROF
            const long long tb0 = clock64();
#endif
#if COSTMAP
            const long long tcm0 = clock64(); const int nit0 = nit;
#endif
            const int F = NN - 2 * mm, pos = W0 + lane, act = pos >= mm && pos < NN - mm;
#if TRUNC
            // lags k >= NN - mm have no free terms (zero rows of A); y is zero outside lanes [mm - W0, NN - mm - W0)
            const int nar = (NN - mm + 2) / 4, ylo = max(mm - W0, 0) / 4, yhi = (NN - mm - 1 - W0) / 4 + 1;
#else
            const int nar = AW, ylo = 0, yhi = 8;
#endif
            if (!act) { Y = 0; u = 0.f; }
#if YINH && !PD
            Y = (act && mm > dbox) ? (int)ystk[m] : 0;
#if LAMW
            if (mm > dbox) {
                const int pk = gstk[m];
                Gk[0] = (signed char)(pk & 255); Gk[1] = (signed char)((pk >> 8) & 255); Gk[2] = (signed char)((pk >> 16) & 255);
                sck = sstk[m];
            } else sck = 0.f;
#endif
#endif
#if CB
            // CB (round 6 s2): the parent's trellis multipliers m_p replace its last box multipliers in the LAMW test,
            // gate a trellis pass before any step, and seed the running mean (any multipliers give valid certificates)
            float mp0 = 0.f, mp1 = 0.f;
            if (mm > dbox) {
                mp0 = (float)mpstk[m][0] * (1.f / 16.f); mp1 = (float)mpstk[m][1] * (1.f / 16.f);
                const float lmx = wmaxf(fmaxf(fabsf(mp0), fabsf(mp1)));
                sck = lmx > 0.f ? lmx * (1.f / 127.f) : 0.f;
                const float rs = lmx > 0.f ? 127.f / lmx : 0.f;
                Gk[0] = (signed char)max(-127, min(127, __float2int_rn(mp0 * rs)));
                Gk[1] = (signed char)max(-127, min(127, __float2int_rn(mp1 * rs)));
                Gk[2] = 0;
            }
            float lamd = -1e30f;
#endif
#if PD
            float lamS[3];
            const bool cold = (mm == dbox);
            Y = (act && !cold) ? (int)ystk[m] : 0;
            #pragma unroll
            for (int z = 0; z < 3; z++) lamS[z] = cold ? 0.f : lstk[m][z];
            int Zx = Y;
#endif
            if (wsumf(u * u) < 1e-6f) u = act ? 1.f : 0.f;
            float Qz[3];
            #pragma unroll
            for (int z = 0; z < 3; z++) { const int fq = F - (lane + 32 * z + 1); Qz[z] = (float)(fq > 0 ? fq : 0); }
#if BUDG
            // lag budgets: a completion not yet excluded has E <= pthr, so C_k^2 <= pthr - (E - b_k^2); U_k is the largest
            // integer of the parity of N - k under that (never below b_k: a larger domain is always valid)
            float Uz[3];
            #pragma unroll
            for (int z = 0; z < 3; z++) {
                const int t = lane + 32 * z, rem = pthr - (E - bz[z] * bz[z]);
                int U = (int)sqrtf((float)max(rem, 0));
                while ((U + 1) * (U + 1) <= rem) U++;
                while (U > 0 && U * U > rem) U--;
                if (((U ^ (NN - (t + 1))) & 1) != 0) U--;
                Uz[z] = (float)max(U, bz[z]);
            }
#endif
            for (int pi = 0; pi < (((nbox - 1) & (PEVERY - 1)) == 0 ? POWER : 0); pi++) {   // sigma^2 refreshed every PEVERY calls          // sigma^2 of A (step size only), in the same integer form
                const float um = fmaxf(wmaxf(fabsf(u)), 1e-6f);
                Yb[lane] = (signed char)__float2int_rn(127.f * u / um);
                __syncwarp();
                float vz[3] = {0.f, 0.f, 0.f}, vm = 0.f;
                #pragma unroll
                for (int z = 0; z < 3; z++) {
#if SKIPZ2
                    if (z == 2) continue;           // lags 64, 65 are constant at depth >= 2: exact term K2
#endif
                    const int t = lane + 32 * z;
                    int s = 0;
                    if (t < NLB) {
                        #pragma unroll
                        s += dotAC(&ACs[w][ACB(t)], Yw[w], ylo, yhi);
                    }
                    vz[z] = (t < NLB) ? (float)s : 0.f; vm = fmaxf(vm, fabsf(vz[z]));
                }
                vm = fmaxf(wmaxf(vm), 1e-6f);
                #pragma unroll
                for (int z = 0; z < 3; z++) { const int t = lane + 32 * z; if (t < NLP) Gb[t] = (signed char)__float2int_rn(127.f * vz[z] / vm); }
                __syncwarp();
                int s2 = 0;
                #pragma unroll
#if CH16
                s2 = dotAR(&ARs[w][ARB(lane)], Gw[w], AW);
#else
                for (int uu = 0; uu < AW; uu++) s2 = __dp4a(ARs[w][lane * AW + uu], Gw[w][uu], s2);
#endif
                __syncwarp();
                const float vv = act ? (float)s2 * vm / 127.f : 0.f;   // (A^T A u) * um / 127, scale cancels below
                const float nu = sqrtf(wsumf(u * u)) / um * 127.f, nv = sqrtf(wsumf(vv * vv));
                sig2 = nv / fmaxf(nu, 1e-6f);
                u = vv / fmaxf(nv, 1e-6f);
            }
            const float eta = 127.f * ETA / (2.f * fmaxf(sig2, 1.f));
#if PROF
            const long long tb1 = clock64(); pset += tb1 - tb0;
#endif
            int cut = 0, gu = 0;                     // gu: the box gave up (TRGU skips the trellis then)
            float bbest = -1e30f;
#if GRATEON
            float b0d = 0.f;
#endif
#if LAGT
            // lags t >= NLB involve fixed signs only: bz = |c|, exact contribution bz^2 (lambda would give at most that)
            int k2l = 0;
            #pragma unroll
            for (int z = 0; z < 3; z++) { const int t = lane + 32 * z; if (t >= NLB && t < NL) k2l += bz[z] * bz[z]; }
            const int K2 = __reduce_add_sync(0xffffffffu, k2l);
#elif SKIPZ2
            // lags 64, 65 involve fixed signs only: bz = |c|, exact contribution bz^2 (lambda would give at most that)
            const int k2l = (lane < 2) ? bz[2] * bz[2] : 0;
            const int K2 = __shfl_sync(0xffffffffu, k2l, 0) + __shfl_sync(0xffffffffu, k2l, 1);
#if TRELLIS
            if (lane < 2) Ls[w][64 + lane] = (short)(32 * cz[2]);   // lambda = 2c: the trellis term is exact too
#endif
#else
            const int K2 = 0;
#endif
#if LAMW
            if (sck > 0.f) {                          // the previous call's multipliers, tested on this node first
                int i1 = 0, i2 = 0, i3 = 0;
                #pragma unroll
                for (int z = 0; z < 3; z++) {
#if SKIPZ2
                    if (z == 2) continue;           // lags 64, 65 are constant at depth >= 2: exact term K2
#endif
                    const int t = lane + 32 * z;
                    int G = 0;
                    if (t < NLB) {
                        G = Gk[z];
                        const int aG = abs(G), Q = (int)Qz[z], b = bz[z];
                        if (sck * (float)aG < 2.f * (float)b * (1.f - 1e-5f)) { i1 += G * cz[z] - aG * (Q + b); i3 += b * b; }
                        else { i1 += G * cz[z] - aG * Q; i2 += G * G; }
                    }
                    if (t < NLP) Gb[t] = (signed char)G;
                }
                __syncwarp();
                int gi = 0;
                #pragma unroll
                gi += dotAR(&ARs[w][ARB(lane)], Gw[w], nar);
                __syncwarp();
                if (act) i1 -= abs(gi);
                i1 = __reduce_add_sync(0xffffffffu, i1); i2 = __reduce_add_sync(0xffffffffu, i2);
                i3 = __reduce_add_sync(0xffffffffu, i3) + K2;
#if LAMWF
                // float, with the main loop's proved relative margin (no FP64 on the card)
                const float u1 = sck * (float)i1, u2 = 0.25f * sck * sck * (float)i2, u3 = (float)i3;
#if CB
                lamd = (u1 - u2) + u3;
#endif
                if ((u1 - u2) + u3 >= thr + FMARG * (1.f + 1e-5f * (fabsf(u1) + u2 + u3))) { cut = 1; nlamw++; CMB(thr + 0.5f);
#else
                const double dsc = (double)sck;
                if (dsc * (double)i1 - 0.25 * dsc * dsc * (double)i2 + (double)i3 >= (double)thr) { cut = 1; nlamw++; CMB(thr + 0.5f);
#endif
#if DEPTHS
                    if (lane == 0) dcnt[mm][2]++;
#endif
                }
            }
#endif                     // best box certificate (gates the linked bound)
#if CB
            int pre = (!cut && mm > dbox && lamd >= thr - CBD) ? 1 : 0;   // trellis on m_p before any box step
            if (pre) bbest = fmaxf(bbest, lamd);
#endif
#if TTL2
            // learned trellis calls (round 12): pz replaces pre as the k = 0 trellis decision; bbest keeps pre
            const int t2in = (!cut && mm > dbox && mm >= T2D0 && mm <= T2D1) ? 1 : 0;
            const int t2l = t2in ? t2lb(thr - lamd) : 0;
            int t2m = T2NONE;
            int pz = t2in ? (int)T2Z[(mm - T2D0) * 7 + t2l] : pre;
#define PZ pz
#define T2MAP(a, g) if (t2in) a = t2map(a, mm, it, thr - fmaxf(bbest, lamd), (g), t2l, t2m)
#else
#define PZ pre
#define T2MAP(a, g)
#endif
#if MOM
            int Yo = Y;
#endif
#if TRELLIS
            float scl = 0.f, wsm = 0.f;
#if LACC
            float lacc[2] = {0.f, 0.f};                // weighted sum of the multipliers, in registers until the trellis
#endif
#if CB
            wsm = (mm > dbox) ? (mm <= CBDS ? CBW2 : CBW) : 0.f;   // the parent's mean enters with weight CBW (SOM units); CBW2 at depth <= CBDS
            lacc[0] = wsm * mp0 * (1.f / TSCL); lacc[1] = wsm * mp1 * (1.f / TSCL);
#endif
            int gil = 0;
#endif
#if BB
            // Barzilai-Borwein step sizes (alternating BB1 / BB2, clamped to [0.2, 20] / L)
            const float Lb = 2.f * fmaxf(sig2, 1.f);
            float alpha = ETA / Lb, gp = 0.f;
#if IBB
            int gip = 0; float scp = 0.f;              // the previous step's integer A^T G and its scale
#endif
#if FASTDIV
            const float aLo = 0.2f / Lb, aHi = 100.f * aLo;   // once per call, not per step
#endif
            int Yp = 0;
#endif
#if PD
            const float tsg = 0.99f / sqrtf(fmaxf(sig2, 1e-6f));     // tau = sigma = 0.99 / |A|
            const int itn = cold ? 4 * iters : iters;
#else
            const int itn = (ITD && mm <= DSH) ? ITSH : iters;   // per-depth step count (ITD)
#if MB
            const bool mbon = (mm >= MBD);             // MB at these depths: MB 1 = McCormick primal + transfer in the
                                                       // step and certificate; MB 2 = passive (box loop unchanged, the
                                                       // transfer certificate only as an extra cut test)
#endif
            int K2e = K2;                              // constant part of the dual and of the box value
#if CANDL
            // after step 0, the lags that can carry a multiplier (slack > -CTAU) go in one 32-lane pass; lambda = 0
            // on the rest is valid (any lambda is), and their b^2 joins the constant
            int cm = 0, tc = 1000, cc = 0, cb = 0; float cQ = 0.f; float sl[2] = {-1e30f, -1e30f};
#endif
#endif
            // TCHK: the box runs in segments [itA, itB) with a trellis checkpoint after each (when the best dual is
            // within TCHM of thr); any multipliers are valid for the trellis, so a checkpoint never loses a cut
            int itA = 0, itB = TTAB ? itn : ((TCHK && TCK1 < itn) ? TCK1 : itn), itd = 0;
#if CB
            if (PZ) itB = 0;                           // a zero-step first segment: the trellis on m_p alone
#else
            const int pre = 0;
#endif
#if TTAB
            int tact = 0;                              // learned table action, looked up inside the step loop
#define TTL(g) ttl(mm, it, itn, thr - bbest, (g))
#endif
            do {
            for (int it = itA; it < itB && !cut; it++, itd++) {
                nit++;
#if TTAB
                gu = 0; tact = 0;
#endif
#if MOM
                const int Z = act ? max(-127, min(127, Y + __float2int_rn(((float)it / (float)(it + 3)) * (float)(Y - Yo)))) : 0;
#else
#if PD
                const int Z = Zx;                          // the extrapolated point 2 y_new - y_old
#else
                const int Z = Y;
#endif
#endif
#if PROF == 2
                long long tpp = clock64();
#endif
                Yb[lane] = (signed char)Z;
                __syncwarp();
                float lam[3], lmax = 0.f, phi = 0.f;
                #pragma unroll
                for (int z = 0; z < 3; z++) {
#if SKIPZ2
                    if (z == 2) continue;           // lags 64, 65 are constant at depth >= 2: exact term K2
#endif
#if CANDL
                    if (cm && z == 1) { lam[1] = 0.f; continue; }
                    const int t = cm ? tc : lane + 32 * z;
                    const int cv = cm ? cc : cz[z], bv = cm ? cb : bz[z]; const float Qv = cm ? cQ : Qz[z];
#else
                    const int t = lane + 32 * z;
                    const int cv = cz[z], bv = bz[z]; const float Qv = Qz[z];
#endif
                    int s = 0;
                    if (t < NLB) {
                        #pragma unroll
                        s += dotAC(&ACs[w][ACB(t)], Yw[w], ylo, yhi);
                    }
                    lam[z] = 0.f;
                    if (t < NLB) {
                        const float x = (float)cv + (float)s * (1.f / 127.f);
#if MB == 1
                        if (mbon) {
                            // McCormick range of the free-free products at y (MB): L = sum(-1 + |y_i + y_j|) >= -Q,
                            // U = sum(1 - |y_i - y_j|) <= Q over the pairs (i, i + t + 1) of free lanes
                            int Li = 0, Ui = 0;
                            const int k = t + 1, a0 = mm - W0;
                            for (int j = a0; j + k < a0 + F; j++) {
                                const int ya = Yb[j], yb = Yb[j + k];
                                Li += abs(ya + yb) - 127; Ui += 127 - abs(ya - yb);
                            }
                            const float lo = x + (float)Li * (1.f / 127.f), hi = x + (float)Ui * (1.f / 127.f);
                            const float e = fmaxf(fmaxf(fmaxf(lo, -hi), 0.f), (float)bv);
                            phi += e * e;
                            lam[z] = (lo > (float)bv) ? 2.f * lo : ((hi < -(float)bv) ? 2.f * hi : 0.f);
                            lmax = fmaxf(lmax, fabsf(lam[z]));
                            continue;
                        }
#endif
                        const float ex = fabsf(x) - Qv, e = fmaxf(ex, (float)bv);
                        phi += e * e;
#if CANDL
                        if (it == 0) sl[z] = ex - (float)bv;
#endif
#if PD
                        {   // lambda <- prox_{sigma phi*}(lambda + sigma x) = v - sigma prox_{phi/sigma}(v / sigma)
                            const float v = lamS[z] + tsg * x, aw = fabsf(v) / tsg, Qb = Qz[z] + (float)bz[z];
                            const float xp = aw <= Qb ? aw : fmaxf((2.f * Qz[z] + tsg * aw) / (2.f + tsg), Qb);
                            lamS[z] = v - tsg * copysignf(xp, v);
                            lam[z] = lamS[z];
                        }
#else
                        lam[z] = (ex > (float)bv) ? 2.f * ex * copysignf(1.f, x) : 0.f;
#endif
                        lmax = fmaxf(lmax, fabsf(lam[z]));
                    }
                }
#if PROF == 2
                { const long long tq = clock64(); pph[0] += tq - tpp; tpp = tq; }
#endif
#if EARLYGU
                // the dual never exceeds the box value at Z: below thr this step cannot cut, so stop before the dual
                if ((float)(__reduce_add_sync(0xffffffffu, (unsigned)(phi + 0.5f)) + K2) < thr - GSLACK) break;
#endif
#if INTRED
                // hardware integer max: any scale keeps the certificate valid, this one keeps |G| <= 127
                lmax = (float)__reduce_max_sync(0xffffffffu, (unsigned)ceilf(lmax * 16.f)) * (1.f / 16.f);
#else
                lmax = wmaxf(lmax);
#endif
#if TPOW2
                // power-of-two scale (|G| <= 127 still): the trellis pass on these multipliers reuses G and A^T G
                const float sc = fminf(fmaxf(exp2f(ceilf(log2f(fmaxf(lmax, 1e-30f) * (1.f / 127.f)))), 1.f / 256.f), 8.f);
#else
#if FASTDIV
                const float sc = fmaxf(lmax, 1e-6f) * (1.f / 127.f);   // any scale is valid: no exact division
#else
                const float sc = fmaxf(lmax, 1e-6f) / 127.f;     // lambda = sc * G, G int8
#endif
#endif
#if LAMW
                sck = sc;
#endif
#if TRELLIS
                scl = sc;
                {   // running mean of the multipliers with weights (it + 1)^3 (any multipliers give a valid certificate)
#if SCHED
                    const float wt = SOM[it < SCHN ? it : SCHN - 1];      // learned averaging weights (any are valid)
#else
                    const float wt = (float)((it + 1) * (it + 1) * (it + 1));
#endif
                    wsm += wt;
#if LACC
                    lacc[0] += wt * lam[0]; lacc[1] += wt * lam[1];
#elif FASTDIV
                    const float f = __fdividef(wt, wsm);
#else
                    const float f = wt / wsm;
#endif
#if !LACC
                    #pragma unroll
                    for (int z = 0; z < 3; z++) {
#if SKIPZ2
                    if (z == 2) continue;           // lags 64, 65 are constant at depth >= 2: exact term K2
#endif
                        const int t = lane + 32 * z;
                        if (t < NLB) {
                            const float old = (it == 0) ? 0.f : (float)Ls[w][t] * (1.f / 16.f);
                            const float nv = old + f * (lam[z] - old);
                            Ls[w][t] = (short)max(-32767, min(32767, __float2int_rn(16.f * nv)));
                        }
                    }
#endif
                }
#endif
                // dual value = sc I1 - sc^2 I2 / 4 + I3 with integer sums: lam = sc G, and per lag
                // phi*(lam) = sc|G|Q + sc^2 G^2/4 when sc|G| > 2b, else sc|G|(Q+b) - b^2 (the first is never smaller,
                // so it is taken unless sc|G| is clearly at most 2b: a float slip can only lower the bound)
#if PROF == 2
                { const long long tq = clock64(); pph[1] += tq - tpp; tpp = tq; }
#endif
                                int i1 = 0, i2 = 0, i3 = 0;
#if BUDG
                float gbl = 0.f;
#endif
#if RCPG
#if APXR
                float rsc; asm("rcp.approx.ftz.f32 %%0, %%1;" : "=f"(rsc) : "f"(sc));   // any integer G is valid with scale sc
#else
                const float rsc = __frcp_rn(sc);          // any G is a valid certificate: no exact division needed
#endif
#endif
                #pragma unroll
                for (int z = 0; z < 3; z++) {
#if SKIPZ2
                    if (z == 2) continue;           // lags 64, 65 are constant at depth >= 2: exact term K2
#endif
#if CANDL
                    if (cm && z == 1) continue;
                    const int t = cm ? tc : lane + 32 * z;
                    const int cv = cm ? cc : cz[z], bv = cm ? cb : bz[z]; const float Qv = cm ? cQ : Qz[z];
#else
                    const int t = lane + 32 * z;
                    const int cv = cz[z], bv = bz[z]; const float Qv = Qz[z];
#endif
                    int G = 0;
                    if (t < NLB) {
#if RCPG
                        G = max(-127, min(127, __float2int_rn(lam[z] * rsc)));
#else
                        G = max(-127, min(127, __float2int_rn(lam[z] / sc)));
#endif
#if LAMW
#if CANDL
                        if (!cm) Gk[z] = G;
#else
                        Gk[z] = G;
#endif
#endif
                        const int aG = abs(G), Q = (int)Qv, b = bv;
                        if (sc * (float)aG < 2.f * (float)b * (1.f - 1e-5f)) { i1 += G * cv - aG * (Q + b); i3 += b * b; }
                        else {
                            i1 += G * cv - aG * Q; i2 += G * G;
#if BUDG
                            // past the budget slope the capped conjugate is |lam|(Q + U) - U^2: the dual gains (|lam|/2 - U)^2
                            const float la = sc * (float)aG;
                            if (la > 2.f * Uz[z] * (1.f + 1e-5f)) { const float dd = 0.5f * la - Uz[z]; gbl += dd * dd; }
#endif
                        }
                    }
                    if (t < NLP) Gb[t] = (signed char)G;
                }
                __syncwarp();
#if PROF == 2
                { const long long tq = clock64(); pph[2] += tq - tpp; tpp = tq; }
#endif
                                int gi = 0;
                #pragma unroll
                gi += dotAR(&ARs[w][ARB(lane)], Gw[w], nar);
                __syncwarp();
#if TRELLIS
                gil = gi;
#endif
#if MB == 2
                int trp = 0;
#endif
#if MB
                if (mbon && act) {
                    // the transfer (Labs.Gen.mb_cut): integer n_e with |n_e| <= |G_k| on each free pair (i, i + k);
                    // sign j gets n_e as the pair's first sign and sgn(G_k) n_e as its second; the certificate's
                    // -sum |gi| becomes -sum |gi + (B^T n)_j|, exact in int32
                    const int a0 = mm - W0, yj = Yb[lane];
                    int tr = 0;
                    for (int k = 1; k < F; k++) {
                        const int G = Gb[k - 1];
                        if (G == 0) continue;
                        const int aG = abs(G);
                        if (lane + k < a0 + F) {               // pair (lane, lane + k): lane is the first sign
                            const int yo = Yb[lane + k];
                            const int v = G > 0 ? yj + yo : yj - yo;
                            tr += (v > 0) ? aG : ((v < 0) ? -aG : 0);
                        }
                        if (lane - k >= a0) {                  // pair (lane - k, lane): lane is the second sign
                            const int yo = Yb[lane - k];
                            const int v = G > 0 ? yo + yj : yo - yj;
                            const int n = (v > 0) ? aG : ((v < 0) ? -aG : 0);
                            tr += G > 0 ? n : -n;
                        }
                    }
#if MB == 1
                    gi += tr;
#else
                    trp = abs(gi) - abs(gi + tr);              // passive: the certificate's gain, used only if positive
#endif
                }
#endif
#if PROF == 2
                { const long long tq = clock64(); pph[3] += tq - tpp; tpp = tq; }
#endif
                                if (act) i1 -= abs(gi);
                i1 = __reduce_add_sync(0xffffffffu, i1); i2 = __reduce_add_sync(0xffffffffu, i2);
#if MB == 2
                if (mbon) { const int D = __reduce_add_sync(0xffffffffu, trp); if (D > 0) i1 += D; }   // max(box, MB)
#endif
                i3 = __reduce_add_sync(0xffffffffu, i3) + K2e;
#if FDUAL
                // float dual: |i| < 2^24 converts exactly; four roundings err < 4 * 2^-24 * (sum of |terms|),
                // so requiring a 1e-5 relative margin (plus 1) keeps every cut a proved one
                const float t1 = sc * (float)i1, t2 = 0.25f * sc * sc * (float)i2, t3 = (float)i3;
#if BUDG
                const float gb = wsumf(gbl);
                const float dual = ((t1 - t2) + t3) + gb;
                if (dual >= thr + FMARG * (1.f + 1e-5f * (fabsf(t1) + t2 + t3 + gb))) { cut = 1; CMB(dual); break; }
#else
                const float dual = (t1 - t2) + t3;
                if (dual >= thr + FMARG * (1.f + 1e-5f * (fabsf(t1) + t2 + t3))) { cut = 1; CMB(dual); break; }
#endif
                bbest = fmaxf(bbest, dual);
#if RAYC
                // the same multipliers scaled by t in [0, 1]: t sc I1 - t^2 sc^2 I2 / 4 + I3 is still a lower bound
                // (linear-branch lags stay linear, the quadratic branch bounds phi* above); best t gives I3 + I1^2/I2
                if (i1 > 0 && i2 > 0 && 2.f * (float)i1 <= sc * (float)i2) {
#if APXR
                    const float q = __fdividef((float)i1 * (float)i1, (float)i2), rv = q + t3;   // 2 ulp, inside the margin
#else
                    const float q = ((float)i1 * (float)i1) / (float)i2, rv = q + t3;
#endif
                    if (rv >= thr + FMARG * (1.f + 1e-5f * (q + fabsf(t3)))) { cut = 1; CMB(rv); break; }
                    bbest = fmaxf(bbest, rv);
                }
#endif
#if GRATEON
                // stop trying (never a cut) when the best dual, gaining at its average rate so far, cannot reach thr
                if (it == 0) b0d = dual;
                else if (bbest + (float)(itn - 1 - it) * GRATE * (bbest - b0d) / (float)it < thr) break;
#endif
#else
                const double dsc = (double)sc;
                const double dual = dsc * (double)i1 - 0.25 * dsc * dsc * (double)i2 + (double)i3;
                if (dual >= (double)thr) { cut = 1; CMB((float)dual); break; }
                bbest = fmaxf(bbest, (float)dual);
#endif
#if PROF == 2
                { const long long tq = clock64(); pph[4] += tq - tpp; tpp = tq; }
#endif
                #if GIVEUP
#if INTRED
#if !EARLYGU
                if ((float)(__reduce_add_sync(0xffffffffu, (unsigned)(phi + 0.5f)) + K2e) < thr - GSLACK) { gu = 1;
#if TTAB
                    tact = TTL(1); T2MAP(tact, 1); if (tact >= 2) { itB = it + 1; break; }   // stop as the record does: before the update
#else
                    break;
#endif
                }  // rounded: keep a slack (TTAB: the table decides after the step)
#endif
#else
                if (wsumf(phi) + (float)K2 < thr) break;              // the box value at Z is below thr: no certificate can cut
#endif
#endif
#if MOM
                Yo = Y;
#endif
#if PD
                {
                    const int Yn = act ? max(-127, min(127, Y - __float2int_rn(127.f * tsg * sc * (float)gi))) : 0;
                    Zx = act ? max(-127, min(127, 2 * Yn - Y)) : 0;
                    Y = Yn;
                }
#elif BB
                {
                    const float gcur = act ? sc * (float)gi : 0.f;
#if SCHED == 2
                    alpha = SMUL[it < SCHN ? it : SCHN - 1] / Lb;          // learned fixed steps: no BB sums
                    if (0) {
#else
                    if (it > 0) {
#endif
                        const float dy = (float)(Z - Yp) * (1.f / 127.f), dg = gcur - gp;
#if BBLITE
                        // BB1 needs sdd and syy, BB2 sdd and sgg; y lives on the int8 grid, so syy is an integer sum
                        float sdd = dy * dg, sgg = (it & 1) ? 0.f : dg * dg, syy = 0.f;
                        #pragma unroll
                        for (int o = 16; o > 0; o >>= 1) {
                            sdd += __shfl_xor_sync(0xffffffffu, sdd, o);
                            if (!(it & 1)) sgg += __shfl_xor_sync(0xffffffffu, sgg, o);
                        }
                        if (it & 1) { const int di = Z - Yp; syy = (float)__reduce_add_sync(0xffffffffu, (unsigned)(di * di)) * (1.f / 16129.f); }
                        if (sdd > 1e-12f) {
                            const float a = (it & 1) ? __fdividef(syy, sdd) : __fdividef(sdd, fmaxf(sgg, 1e-12f));
                            alpha = fminf(fmaxf(a, aLo), aHi);
                        }
#elif IBB
                        // BB sums from integer reductions: dz = Z - Yp is an int, g = sc * gi with gi an int, so
                        // sdd = (sc sum dz gi - scp sum dz gip) / 127 and syy = sum dz^2 / 127^2 exactly (|sum| < 2^28);
                        // only sgg (even steps) needs a float tree. The step only changes the iterate, never a bound.
                        const int dz = act ? Z - Yp : 0;
                        const int s1 = __reduce_add_sync(0xffffffffu, (unsigned)(dz * gi));
                        const int s2 = __reduce_add_sync(0xffffffffu, (unsigned)(dz * gip));
                        const float sdd = (sc * (float)s1 - scp * (float)s2) * (1.f / 127.f);
                        float a = 0.f;
                        if (it & 1) {
                            const float syy = (float)__reduce_add_sync(0xffffffffu, (unsigned)(dz * dz)) * (1.f / 16129.f);
                            a = __fdividef(syy, sdd);
                        } else {
                            const float sgg = wsumf(dg * dg);
                            a = __fdividef(sdd, fmaxf(sgg, 1e-12f));
                        }
                        if (sdd > 1e-12f) alpha = fminf(fmaxf(a, aLo), aHi);
#elif SPLITACC
                        float sdd = dy * dg, syy = dy * dy, sgg = dg * dg;   // three sums in one shuffle tree
                        #pragma unroll
                        for (int o = 16; o > 0; o >>= 1) {
                            sdd += __shfl_xor_sync(0xffffffffu, sdd, o); syy += __shfl_xor_sync(0xffffffffu, syy, o);
                            sgg += __shfl_xor_sync(0xffffffffu, sgg, o);
                        }
                        if (sdd > 1e-12f) {
#if FASTDIV
                            const float a = (it & 1) ? __fdividef(syy, sdd) : __fdividef(sdd, fmaxf(sgg, 1e-12f));
                            alpha = fminf(fmaxf(a, aLo), aHi);
#else
                            const float a = (it & 1) ? syy / sdd : sdd / fmaxf(sgg, 1e-12f);
                            alpha = fminf(fmaxf(a, 0.2f / Lb), 20.f / Lb);
#endif
                        }
#else
                        const float sdd = wsumf(dy * dg);
                        if (sdd > 1e-12f) {
                            const float a = (it & 1) ? wsumf(dy * dy) / sdd : sdd / fmaxf(wsumf(dg * dg), 1e-12f);
                            alpha = fminf(fmaxf(a, 0.2f / Lb), 20.f / Lb);
                        }
#endif
                    }
                    Yp = Z; gp = gcur;
#if IBB
                    gip = act ? gi : 0; scp = sc;
#endif
#if SCHED == 1
                    if (act) Y = max(-127, min(127, Z - __float2int_rn(127.f * alpha * SMUL[it < SCHN ? it : SCHN - 1] * gcur)));
#else
                    if (act) Y = max(-127, min(127, Z - __float2int_rn(127.f * alpha * gcur)));
#endif
                }
#else
                if (act) Y = max(-127, min(127, Z - __float2int_rn(eta * sc * (float)gi)));
#endif
#if PROF == 2
                { const long long tq = clock64(); pph[5] += tq - tpp; }
#endif
#if CANDL
                if (it == 0) {
                    const unsigned c0b = __ballot_sync(0xffffffffu, sl[0] > -CTAU), c1b = __ballot_sync(0xffffffffu, sl[1] > -CTAU);
                    if (__popc(c0b) + __popc(c1b) <= 32) {
                        const unsigned lt = (1u << lane) - 1u;
                        Ci[w][lane] = 1000;
                        __syncwarp();
                        if (sl[0] > -CTAU) Ci[w][__popc(c0b & lt)] = lane;
                        if (sl[1] > -CTAU) Ci[w][__popc(c0b) + __popc(c1b & lt)] = lane + 32;
                        __syncwarp();
                        tc = Ci[w][lane];
                        const int src = tc & 31, hi = tc >> 5;
                        const int c0 = __shfl_sync(0xffffffffu, cz[0], src), c1 = __shfl_sync(0xffffffffu, cz[1], src);
                        const int e0 = __shfl_sync(0xffffffffu, bz[0], src), e1 = __shfl_sync(0xffffffffu, bz[1], src);
                        const float q0 = __shfl_sync(0xffffffffu, Qz[0], src), q1 = __shfl_sync(0xffffffffu, Qz[1], src);
                        cc = hi ? c1 : c0; cb = hi ? e1 : e0; cQ = hi ? q1 : q0;
                        int nc = 0;
                        #pragma unroll
                        for (int z = 0; z < 2; z++) {
                            const int t = lane + 32 * z;
                            if (t < NLB && !(sl[z] > -CTAU)) nc += bz[z] * bz[z];
                            if (t < NLP) { Gb[t] = 0; Lf[w][t] = lacc[z]; }
                        }
                        K2e = K2 + (int)__reduce_add_sync(0xffffffffu, (unsigned)nc);
                        lacc[0] = 0.f; lacc[1] = 0.f;
                        __syncwarp();
                        cm = 1;
                    }
                }
#endif
#if TTAB
                if (!gu) { tact = TTL(0); T2MAP(tact, 0); }
                if (tact != 0) { itB = it + 1; break; }   // trellis and/or stop after this step
#endif
            }
#if CANDL && LAMW
            if (cm) {                                  // the last multipliers in the lane layout, for the children
                __syncwarp();
                #pragma unroll
                for (int z = 0; z < 2; z++) { const int t = lane + 32 * z; Gk[z] = (t < NLB) ? (int)Gb[t] : 0; }
            }
#endif
#if LACC
#if TTAB
            if (!cut && (tact == 1 || tact == 2 || PZ)) {
#else
            if (!cut) {
#endif
                const float rw = wsm > 0.f ? 16.f * TSCL / wsm : 0.f;   // TSCL: any scale of the multipliers is valid
#if CANDL
                if (cm) {
                    if (tc < NLB) Lf[w][tc] += lacc[0];
                    __syncwarp();
                    #pragma unroll
                    for (int z = 0; z < 2; z++) {
                        const int t = lane + 32 * z;
                        if (t < NLB) Ls[w][t] = (short)max(-32767, min(32767, __float2int_rn(Lf[w][t] * rw)));
                    }
                } else
#endif
                {
                    #pragma unroll
                    for (int z = 0; z < 2; z++) {
                        const int t = lane + 32 * z;
                        if (t < NLB) Ls[w][t] = (short)max(-32767, min(32767, __float2int_rn(lacc[z] * rw)));
                    }
                }
                __syncwarp();
            }
#endif
#if PROF
            const long long tb2 = clock64(); pit += tb2 - tb1;
#endif
#if TRELLIS
#if TTAB
            if (!cut && mm >= DTREL && F >= 2 && (tact == 1 || tact == 2 || PZ)) {
#else
            if (!cut && mm >= DTREL && F >= 2 && (pre || (!(TRGU && gu) && (!TCHK || itB >= itn || bbest >= thr - TCHM)))) {
#endif
                // mod-4 trellis certificate (src/trellis.py): every C_k (k > m) and every q_k lie in a class mod 4 fixed
                // by the chain P_r = XOR_{j<r}(z_j xor z_{N-1-j}); minimum over the chain = ordered 2x2 min-plus product
                ntrel++;
                #pragma unroll
                for (int z = 0; z < 3; z++) {
                    const int t = lane + 32 * z;
                    if (t < NL) { Cs[w][t] = (signed char)cz[z]; Bs[w][t] = (signed char)bz[z]; }
                }
                __syncwarp();
                const int H = F >> 1;
                const int Pm = mod4(mm - (int)Cs[w][NN - mm - 1]) >> 1;
#if PROF
                const long long ttr0 = clock64();
#endif
                for (int pass = 0; pass < 2 && !cut; pass++) {
                    if (!((TPASS >> pass) & 1)) continue;
                    // pass 0: the last box multipliers (scl * G, G still in Gb); pass 1: the weighted mean
                    float lv[3] = {0.f, 0.f, 0.f}, lmx = 0.f;
                    #pragma unroll
                    for (int z = 0; z < 3; z++) {
#if TSKIP
                        if (z == 2) continue;       // lags 64, 65: exact term K2 added to base
#endif
                        const int t = lane + 32 * z;
                        lv[z] = 0.f;
                        if (t < NLB) lv[z] = pass == 0 ? scl * (float)Gb[t] : (float)Ls[w][t] * (1.f / 16.f);
                        lmx = fmaxf(lmx, fabsf(lv[z]));
                    }
                    lmx = wmaxf(lmx);
                    // power-of-two scale: lam = sc2 * G2 exactly, so every value below is a multiple of u = min(sc2, 1)
                    float sc2 = exp2f(ceilf(log2f(fmaxf(lmx, 1e-30f) * (1.f / 127.f))));
                    sc2 = fminf(fmaxf(sc2, 1.f / 256.f), 8.f);
                    int G2[3], gt = 0;
                    if (TPOW2 && pass == 0) {              // the box's own G (power-of-two scale) and A^T G
                        sc2 = scl;
                        #pragma unroll
                        for (int z = 0; z < 3; z++) { const int t = lane + 32 * z; G2[z] = (t < NLB) ? (int)Gb[t] : 0; }
                        gt = gil;
                    } else {
                        __syncwarp();
#if TSKIP
                        const float rs2 = __frcp_rn(sc2);   // sc2 is a power of two: exact reciprocal
                        G2[2] = 0;
#endif
                        #pragma unroll
                        for (int z = 0; z < 3; z++) {
#if TSKIP
                            if (z == 2) continue;
                            const int t = lane + 32 * z;
                            G2[z] = (t < NLB) ? max(-127, min(127, __float2int_rn(lv[z] * rs2))) : 0;
#else
                            const int t = lane + 32 * z;
                            G2[z] = (t < NLB) ? max(-127, min(127, __float2int_rn(lv[z] / sc2))) : 0;
#endif
                            if (t < NLP) Gb[t] = (signed char)G2[z];
                        }
                        __syncwarp();
                        #pragma unroll
                        gt += dotAR(&ARs[w][ARB(lane)], Gw[w], nar);
                        __syncwarp();
                    }
#if TSKIP
                    float base = (lane == 0) ? (float)K2 : 0.f, ab = base;   // K2 < 2^23: exact in float
#else
                    float base = 0.f, ab = 0.f;
#endif
                    #pragma unroll
                    for (int z = 0; z < 3; z++) {
#if TSKIP
                        if (z == 2) continue;
#endif
                        const int t = lane + 32 * z, k = t + 1;
                        if (t < NLB) {
                            const float l = sc2 * (float)G2[z];
                            base += l * (float)cz[z] - fabsf(l) * Qz[z];
                            ab += fabsf(l) * ((float)abs(cz[z]) + Qz[z]);
                            if (k <= mm || k >= NN - mm) {
                                const int r = (k <= mm) ? mod4(NN - (int)Cs[w][NN - k - 1]) : mod4(cz[z]);
                                const float ps = psistar(l, r, bz[z]);
                                base -= ps; ab += fabsf(ps);
                            }
                        }
                    }
                    if ((F & 1) && lane == mm + H - W0) { base -= sc2 * (float)abs(gt); ab += sc2 * (float)abs(gt); }
                    // stage t = lane: pair (m + t, N - 1 - m - t), C lags m+1+t and N-m-1-t, q lags t+1 and F-1-t
                    const int l1 = min(max(mm + lane - W0, 0), 31), l2 = min(max(NN - 1 - mm - lane - W0, 0), 31);
                    const int g1 = __shfl_sync(0xffffffffu, gt, l1), g2 = __shfl_sync(0xffffffffu, gt, l2);
                    float M00 = 0.f, M01 = TINF, M10 = TINF, M11 = 0.f;
                    if (lane < H) {
                        const float w0 = -sc2 * (float)abs(g1 + g2), w1 = -sc2 * (float)abs(g1 - g2);
                        const int k1 = mm + 1 + lane, k2 = NN - k1, u1 = lane + 1, u2 = F - 1 - lane;
                        const float la1 = sc2 * (float)Gb[k1 - 1], la2 = sc2 * (float)Gb[k2 - 1];
                        const float lu1 = sc2 * (float)Gb[u1 - 1], lu2 = sc2 * (float)Gb[u2 - 1];
                        const int b1 = Bs[w][k1 - 1], b2 = Bs[w][k2 - 1];
                        float sP[2];
                        #pragma unroll
                        for (int P = 0; P < 2; P++) {
                            float v = -psistar(la1, mod4(NN - k1 - 2 * P), b1);
                            if (k2 != k1) v -= psistar(la2, mod4(NN - k2 - 2 * P), b2);
                            const int d = P ^ Pm;
                            v += qbonus(lu1, (F - u1) & 1, d);
                            if (u2 != u1) v += qbonus(lu2, (F - u2) & 1, d);
                            sP[P] = v;
                        }
                        M00 = w0 + sP[0]; M10 = w1 + sP[0]; M01 = w1 + sP[1]; M11 = w0 + sP[1];
                        ab += fabsf(w0) + fabsf(w1) + fabsf(sP[0]) + fabsf(sP[1]);
                    }
                    #pragma unroll
                    for (int o = 1; o < 32; o <<= 1) {       // lane 0 ends with M_0 (x) M_1 (x) ... in stage order
                        const float n00 = __shfl_down_sync(0xffffffffu, M00, o), n01 = __shfl_down_sync(0xffffffffu, M01, o);
                        const float n10 = __shfl_down_sync(0xffffffffu, M10, o), n11 = __shfl_down_sync(0xffffffffu, M11, o);
                        if ((lane & (2 * o - 1)) == 0) {
                            const float r00 = fminf(M00 + n00, M01 + n10), r01 = fminf(M00 + n01, M01 + n11);
                            const float r10 = fminf(M10 + n00, M11 + n10), r11 = fminf(M10 + n01, M11 + n11);
                            M00 = r00; M01 = r01; M10 = r10; M11 = r11;
                        }
                    }
                    const float trv = __shfl_sync(0xffffffffu, Pm == 0 ? fminf(M00, M01) : fminf(M10, M11), 0);
                    const float cert = wsumf(base) + trv, S = wsumf(ab);
                    const float u = fminf(sc2, 1.f);
#if TTL2
                    if (t2in) t2m = t2mb(thr - cert);
#endif
                    if (S < 8388608.f * u && cert >= thr) { cut = 1; ntcut++; if (pass == 1) ntcut2++;
#if DEPTHS
                        if (lane == 0) dcnt[mm][4]++;
#endif
                    }
                }
#if PROF
                ptr += clock64() - ttr0;
#endif
            }
#endif
#if TCHK
#if TTAB
            if (cut || tact >= 2 || itB >= itn) break;
            itA = itB; itB = itn; gu = 0; tact = 0;
#if CB
            pre = 0;
#endif
#if TTL2
            pz = 0;
#endif
#else
            if (cut || (!pre && itd < itB) || itB >= itn) break;     // cut, stopped early, or the last segment: done
            itA = itB; itB = (itB < TCK1 && TCK1 < itn) ? TCK1 : ((TCK2 > itB && TCK2 < itn) ? TCK2 : itn);
#if CB
            pre = 0;
#endif
#endif
            } while (1);
#else
            } while (0);
#endif
#if PD
            if (!cut) {
                ystk[mm] = (signed char)Y;
                #pragma unroll
                for (int z = 0; z < 3; z++) lstk[mm][z] = lamS[z];
            }
#elif YINH
            if (!cut) {
                ystk[mm] = (signed char)Y;
#if LAMW
                gstk[mm] = (Gk[0] & 255) | ((Gk[1] & 255) << 8) | ((Gk[2] & 255) << 16);
                sstk[mm] = sck;
#endif
#if CB
                {
                    const float rwp = wsm > 0.f ? 16.f * TSCL / wsm : 0.f;
                    mpstk[mm][0] = (short)max(-32767, min(32767, __float2int_rn(lacc[0] * rwp)));
                    mpstk[mm][1] = (short)max(-32767, min(32767, __float2int_rn(lacc[1] * rwp)));
                }
#endif
            }
#endif
#if LINK
            if (!cut && mm >= dlink && mm <= DLHI && thr - bbest <= lgap) {
                // linked bound: L(y, q) = sum_t max(|x_t + q_t|, b_t)^2 - 2 m.q + y'My - F m_0, M Toeplitz from mu >= 0;
                // certificate: sum_t (lam c - h*(lam)) - z'Mz - F m0 - sum_j |(A' lam)_j + 2 (Mz)_j| for any lam, z.
                nlink++;
#if SIBW
                if (ci == 0) sibok[mm] = 0;
                float mu = sibok[mm] ? musib[mm] : mus[m];
#else
                float mu = mus[m];
#endif
                float zf = act ? (float)Y / 127.f : 0.f;
                const float La = 2.f * (sig2 + 1.f);
#if INTRED
                float Lm = 0.f;
#endif
                for (int it = 0; it < link_iters; it++) {
                    nlit++;
                    float mk = 0.f;                             // m_k at lane k
#if NTH8
                    // 8 thetas, theta_g = pi (2g + 1) / 16, held by lanes 4g..4g+3 (all four carry mu_g)
                    #pragma unroll
                    for (int gg = 0; gg < 8; gg++) mk += __shfl_sync(0xffffffffu, mu, 4 * gg) * CT[(4 * lane * (2 * gg + 1)) & 127];
#if INTRED
                    const float smu = __shfl_sync(0xffffffffu, mk, 0);   // m_0 = sum of mu (cos 0 = 1)
#else
                    const float smu = 0.25f * wsumf(mu);
#endif
#else
                    #pragma unroll 8
                    for (int i = 0; i < 32; i++) mk += __shfl_sync(0xffffffffu, mu, i) * CT[(lane * (2 * i + 1)) & 127];
                    const float smu = wsumf(mu);
#endif
                    const float m0 = smu + 1e-4f * smu + 1e-6f;   // PSD margin on the free diagonal
                    Ms[w][lane] = (lane == 0) ? m0 : (lane < F ? mk : 0.f);
#if INTRED
                    if ((it & 3) == 0) Lm = 2.f * (m0 + 2.f * wsumf((lane >= 1 && lane < F) ? fabsf(mk) : 0.f));
                    else Lm = fmaxf(Lm, 2.f * m0);                 // step size only
#else
                    const float Lm = 2.f * (m0 + 2.f * wsumf((lane >= 1 && lane < F) ? fabsf(mk) : 0.f));
#endif
                    Yb[lane] = (signed char)__float2int_rn(127.f * zf);
                    zf = act ? (float)Yb[lane] * (1.f / 127.f) : 0.f;   // work at the quantised point
                    __syncwarp();
                    float mz = 0.f;
                    if (act) for (int L = 0; L < 32; L++) mz += Ms[w][abs(L - lane)] * ((float)Yb[L] * (1.f / 127.f));
#if !INTRED
                    const float zmz = wsumf(zf * mz);
#endif
                    float lam[3], lmax = 0.f;
                    float hw[3], hr[3];
                    #pragma unroll
                    for (int z = 0; z < 3; z++) {
                        const int t = lane + 32 * z, k = t + 1;
                        int s = 0;
                        #pragma unroll
                        s += dotAC(&ACs[w][ACB(t)], Yw[w], 0, 8);
                        lam[z] = 0.f; hw[z] = 0.f; hr[z] = 0.f;
                        if (t < NL) {
                            const float x = (float)cz[z] + (float)s * (1.f / 127.f);
                            const float wv = (k < F) ? Ms[w][k] : 0.f, r = (k < F) ? (float)(F - k) : 0.f, b = (float)bz[z];
                            const float zs = copysignf(fmaxf(fabsf(wv), b), wv);
                            const float zc = fminf(fmaxf(zs, x - r), x + r);
                            const int clipped = (zs < x - r) || (zs > x + r);
                            lam[z] = clipped ? ((fabsf(zc) > b) ? 2.f * zc : 0.f) : 2.f * wv;
                            if (k < F) Qs[w][k - 1] = zc - x;
                            hw[z] = wv; hr[z] = r;
                            lmax = fmaxf(lmax, fabsf(lam[z]));
                        }
                    }
#if INTRED
                    lmax = (float)__reduce_max_sync(0xffffffffu, (unsigned)ceilf(lmax * 16.f)) * (1.f / 16.f);
#else
                    lmax = wmaxf(lmax);
#endif
                    const float sc = fmaxf(lmax, 1e-6f) / 127.f;
                    float d1 = 0.f;                              // float sums: cut needs LMARGIN more (dev form)
                    #pragma unroll
                    for (int z = 0; z < 3; z++) {
                        const int t = lane + 32 * z;
                        int G = 0;
                        if (t < NL) {
                            G = __float2int_rn(lam[z] / sc);
                            const float l = sc * (float)G, al = fabsf(l), b = (float)bz[z];
                            const float ps = (al > 2.f * b * (1.f - 1e-5f)) ? 0.25f * l * l : al * b - b * b;   // phi*, Q = 0
                            d1 += l * (float)cz[z] - ps - hr[z] * fabsf(2.f * hw[z] - l);
                        }
                        if (t < NLP) Gb[t] = (signed char)G;
                    }
                    __syncwarp();
                    int gi = 0;
                    #pragma unroll
                    gi += dotAR(&ARs[w][ARB(lane)], Gw[w], AW);
                    const float gt = act ? sc * (float)gi + 2.f * mz : 0.f;
#if INTRED
                    const float dual = wsumf(d1 - (act ? fabsf(sc * (float)gi + 2.f * mz) + zf * mz : 0.f)) - (float)F * m0;
#else
                    const float dual = wsumf(d1 - (act ? fabsf(sc * (float)gi + 2.f * mz) : 0.f)) - zmz - (float)F * m0;
#endif
                    if (dual >= thr + LMARGIN) { cut = 1; nlcut++; break; }
                    // Polyak step on mu toward thr + 1 from this lane's theta = pi (lane + 1/2) / 32
#if NTH8
                    // four lanes share theta_g: each sums every fourth term, two shuffles combine them
                    const int a8 = 4 * (2 * (lane >> 2) + 1), sub = lane & 3;
                    float re = 0.f, im = 0.f, qc = 0.f;
                    for (int j = sub; j < F; j += 4) {
                        const float zj = (float)Yb[mm + j - W0] * (1.f / 127.f);
                        re += zj * CT[(j * a8) & 127]; im += zj * CT[(j * a8 - 32) & 127];
                    }
                    for (int k = 1 + sub; k < F; k += 4) qc += Qs[w][k - 1] * CT[(k * a8) & 127];
                    #pragma unroll
                    for (int o = 1; o <= 2; o <<= 1) {
                        re += __shfl_xor_sync(0xffffffffu, re, o); im += __shfl_xor_sync(0xffffffffu, im, o);
                        qc += __shfl_xor_sync(0xffffffffu, qc, o);
                    }
                    const float viol = re * re + im * im - (float)F - 2.f * qc;
                    const float vv = 0.25f * wsumf(viol * viol);
#else
                    float re = 0.f, im = 0.f;
                    const int a1 = 2 * lane + 1;
                    for (int j = F - 1; j >= 0; j--) {                 // Horner: sum_j z_j e^{i j theta}
                        const float zj = (float)Yb[mm + j - W0] * (1.f / 127.f);
                        const float c1 = CT[a1 & 127], s1 = CT[(a1 - 32) & 127];
                        const float nr = re * c1 - im * s1 + zj; im = re * s1 + im * c1; re = nr;
                    }
                    float qc = 0.f;
                    for (int k = 1; k < F; k++) qc += Qs[w][k - 1] * CT[(k * a1) & 127];
                    const float viol = re * re + im * im - (float)F - 2.f * qc;
                    const float vv = wsumf(viol * viol);
#endif
                    mu = fmaxf(0.f, mu + rho * ((float)thr + 1.f - (float)dual) / (vv + 1e-9f) * viol);
                    __syncwarp();
                    if (act) zf = fminf(1.f, fmaxf(-1.f, zf - gt / (La + Lm)));
                }
                mus[mm] = mu;                                  // the child's multipliers, if it is kept
#if SIBW
                musib[mm] = mu; sibok[mm] = 1;
#endif
#if PROF
                plk += clock64() - tb2;
#endif
                Y = act ? __float2int_rn(127.f * zf) : 0;
            } else {
                mus[mm] = mus[m];
            }
#endif
#if COSTMAP
            if (lane == 0) {
                // cost map: box-stage clocks per depth, and slack = thr - (best box dual) binned per depth, cut vs not
                // (a trellis cut can carry slack > 0: the box dual missed, the trellis certificate cut)
                const float sl = thr - bbest;
                const int bin = sl < -8.f ? 0 : sl < 0.f ? 1 : sl < 2.f ? 2 : sl < 4.f ? 3 : sl < 8.f ? 4 : sl < 16.f ? 5
                              : sl < 32.f ? 6 : sl < 64.f ? 7 : sl < 128.f ? 8 : 9;
                unsigned long long *cmb = stats + 24 + 6 * (DD + 1) + mm * 22;
                atomicAdd(&cmb[(cut ? 0 : 10) + bin], 1ull);
                atomicAdd(&cmb[20], (unsigned long long)(clock64() - tcm0));
                atomicAdd(&cmb[21], (unsigned long long)(nit - nit0));
            }
#endif
            if (cut) {
                ncut++;
#if DEPTHS
                if (lane == 0) dcnt[mm][3]++;          // any box-stage cut (pre-check, box steps, trellis)
#endif
                addpos(AC, AR, lane, p, -sp);
                if (pq != p) addpos(AC, AR, lane, pq, -sq);
                __syncwarp();
                continue;
            }
        }
        cnt++;
#if DEPTHS
        if (lane == 0) dcnt[mm][5]++;              // expanded
#endif
        m = mm; ch[m] = 0;
    }
    if (lane == 0) {
        per_nodes[q] = cnt; per_clk[q] = clock64() - clk0;
        atomicAdd(&nodes[0], cnt);
        atomicAdd(&stats[0], nbox); atomicAdd(&stats[1], ncut); atomicAdd(&stats[2], nit); atomicAdd(&stats[3], hits);
        atomicAdd(&stats[7], nlamw);
#if DEPTHS
        for (int i = 0; i <= DD; i++) for (int j = 0; j < 6; j++) if (dcnt[i][j]) atomicAdd(&stats[24 + 6 * i + j], (u64)dcnt[i][j]);
#endif
        atomicAdd(&stats[12], ntrel); atomicAdd(&stats[13], ntcut); atomicAdd(&stats[14], ntcut2);
#if LINK
        atomicAdd(&stats[4], nlink); atomicAdd(&stats[5], nlcut); atomicAdd(&stats[6], nlit);
#endif
#if PROF
        atomicAdd(&stats[8], (u64)pset); atomicAdd(&stats[9], (u64)pit); atomicAdd(&stats[10], (u64)plk);
        atomicAdd(&stats[15], (u64)ptr);
#if PROF == 2
        for (int i = 0; i < 6; i++) atomicAdd(&stats[16 + i], (u64)pph[i]);
#endif
#endif
    }
#if PERSIST
    __syncwarp();
    }
#endif
}
"""


def _ttab_src(ttab: str, D: int, iters: int, tck1: int, tck2: int, tchm: float, N: int = 67, absd: int = 0) -> str:
    """TTAB constant table: action per (depth 0..D, steps done 1..10, gap bin, give-up) from a JSON file
    (results/round6-ttab.json, learned at N0 = its "N"); depth is read from the leaf (the row with the same number of
    free signs, shift (N - N0 + 1) // 2) unless absd; states missing from it get the TCHK rule (give-up: stop; trellis at TCK1/TCK2 within
    TCHM; last step: trellis and stop)."""
    if not ttab:
        return "#define TTAB 0\n"
    import json as _json
    from pathlib import Path as _P
    doc = _json.loads(ttab if ttab.lstrip().startswith("{") else _P(ttab).read_text()); tab = doc["table"]   # inline or a file
    sh = 0 if absd else (N - int(doc.get("N", N)) + 1) // 2
    bins = (20.0, 40.0, 120.0, 1e30)
    out = []
    for d in range(D + 1):
        for k in range(1, 11):
            for gb in range(4):
                for gu in (0, 1):
                    a = tab.get(f"{d - sh},{k},{gb},{gu}")
                    if a is None:
                        lo = 0.0 if gb == 0 else bins[gb - 1]
                        a = 3 if gu else (2 if k >= iters else (1 if k in (tck1, tck2) and lo < tchm else 0))
                    out.append(int(a))
    masks = []
    for d in range(D + 1):
        lo = hi = 0
        for gb in range(4):
            for k in range(1, 11):
                a = out[((d * 10 + (k - 1)) * 4 + gb) * 2]
                if a != 0 or k >= iters:
                    bit = (gb & 1) * 10 + (k - 1)
                    if gb < 2:
                        lo |= 1 << bit
                    else:
                        hi |= 1 << bit
        masks += [lo, hi]
    return (f"#define TTAB 1\n#define TTD {D}\n__constant__ unsigned char TT[] = {{{', '.join(map(str, out))}}};\n"
            f"__constant__ unsigned int TM[] = {{{', '.join(str(x) + 'u' for x in masks)}}};\n"
            "__device__ __forceinline__ int ttl(int mm, int it, int itn, float gap, int g) {\n"
            "    const int gb = gap <= 20.f ? 0 : (gap <= 40.f ? 1 : (gap <= 120.f ? 2 : 3));\n"
            "    const int a = TT[((min(mm, TTD) * 10 + min(it, 9)) * 4 + gb) * 2 + g];\n"
            "    return (it >= itn - 1 && a < 2) ? a + 2 : a;\n}\n")


def _ttl2_src(ttl2: str) -> str:
    """TTL2 constant tables (round 12): the learned trellis-call bits beside TTAB, which keeps stop/continue. k = 0:
    T2Z[(depth, lamd bin)] says whether to run the trellis on m_p; k >= 1: a 2-bit code per (depth, steps done, gap bin,
    give-up, lamd bin, last-trellis-margin bin): 0 no trellis, 1 trellis, 2 the TTAB rule. Bins count the edges below
    the value (numpy searchsorted, side left). Any choice of trellis calls is sound: the table only schedules work."""
    if not ttl2:
        return "#define TTL2 0\n"
    import json as _json
    from pathlib import Path as _P
    doc = _json.loads(_P(ttl2).read_text())
    gapb, lamb, mbin = doc["gapb"], doc["lamb"], doc["mbin"]
    assert (len(gapb), len(lamb), len(mbin)) == (7, 6, 5)
    tab, fb, tab0 = doc["tab"], doc["fb"], doc["tab0"]
    ds = sorted({int(k.split(",")[0]) for k in tab0})
    d0, d1 = ds[0], ds[-1]
    z = [int(tab0.get(f"{d},{lb}", 0)) for d in range(d0, d1 + 1) for lb in range(7)]
    codes = []
    for d in range(d0, d1 + 1):
        for k in range(1, 11):
            for gb in range(8):
                for gu in (0, 1):
                    for lb in range(7):
                        for mb in range(7):
                            v = tab.get(f"{d},{k},{gb},{gu},{lb},{mb}")
                            if v is None:
                                v = fb.get(f"{d},{k},{gb},{gu},{lb}")
                            codes.append(2 if v is None else int(v))
    words = [0] * ((len(codes) + 15) // 16)
    for i, c in enumerate(codes):
        words[i >> 4] |= c << (2 * (i & 15))
    edges = lambda name, e: (f"__device__ __forceinline__ int {name}(float x) {{ return " +
                             " + ".join(f"(x > {float(v)!r}f)" for v in e) + "; }\n")
    return (f"#define TTL2 1\n#define T2D0 {d0}\n#define T2D1 {d1}\n#define T2NONE 6\n"
            f"__constant__ unsigned char T2Z[] = {{{', '.join(map(str, z))}}};\n"
            f"__constant__ unsigned int T2C[] = {{{', '.join(str(x) + 'u' for x in words)}}};\n"
            + edges("t2gb", gapb) + edges("t2lb", lamb) + edges("t2mb", mbin) +
            "__device__ __forceinline__ int t2map(int a, int mm, int it, float gap, int g, int lb, int mb) {\n"
            "    const int i = (((((mm - T2D0) * 10 + min(it, 9)) * 8 + t2gb(gap)) * 2 + g) * 7 + lb) * 7 + mb;\n"
            "    const int c = (T2C[i >> 4] >> (2 * (i & 15))) & 3;\n"
            "    const int b = c == 2 ? (a == 1 || a == 2) : c;\n"
            "    return a >= 2 ? (b ? 2 : 3) : (b ? 1 : 0);\n}\n")


def run(N: int, best: int, d0: int, dbox: int | None = None, iters: int = 8, front: np.ndarray | None = None,
        sym: bool = True, pthr: int | None = None, batch: int = 1 << 20, minb: int = 6, power: int = 1,
        eta: float = 1.5, mom: int = 0, giveup: int = 0, margin: float = 1e-3, dlink: int | None = None,
        link_iters: int = 24, rho: float = 0.05, prof: int = 0, lgap: float = 1e9, sibw: int = 0, nth8: int = 0, intred: int = 0, pevery: int = 1, lamw: int = 0, dlink_hi: int = 1000, persist: int = 0, trellis: int = 0,
        dtrel: int = 0, bb: int = 0, pd: int = 0, tpass: int = 3, tpow2: int = 0, yinh: int = 0, splitacc: int = 0, rcpg: int = 0, fdual: int = 0, fastdiv: int = 0, skipz2: int = 0, trunc: int = 0, tskip: int = 0, grate: float = 0.0, gslack: float = 32.0, lagt: int = 0, depths: int = 0, earlygu: int = 0, lacc: int = 0, bblite: int = 0,
        sched: int = 0, smul: tuple = (), som: tuple = (), fmarg: float = 1.0,
        itd: int = 0, dsh: int = 0, itsh: int = 8, lamwf: int = 0, trgu: int = 0, candl: int = 0, ctau: float = 2.0, rayc: int = 0,
        tscl: float = 1.0, tchk: int = 0, tck1: int = 4, tck2: int = 6, tchm: float = 40.0,
        ch16: int = 0, apxr: int = 0, budg: int = 0, ttab: str = "", ttab_abs: int = 0,
        cb: int = 0, cbw: float = 0.16, cbd: float = 20.0, cbw2: float = 0.64, cbds: int = 0, mb: int = 0, mbd: int = 24, costmap: int = 0, mod8: int = 1, pairb: int = 0, pbd: int = 0, pbx: int = 99, pbg: int = 100000, ttl2: str = "", ibb: int = 0) -> dict:
    """As general_gpu2.run; the cut threshold is E* + margin (the dual value is exact up to double rounding)."""
    import cupy as cp
    D = (N + 1) // 2
    W0 = (N - 32) // 2
    assert N <= 97
    estar = estar_of(N, best, bool(mod8))
    pthr = estar if pthr is None else pthr
    if dbox is not None:
        dbox = max(dbox, N - 32 - W0, W0)
        if skipz2:
            dbox = max(dbox, 2)                    # lags 64, 65 are constant only from depth 2
    if dbox is None:
        lagt = 0                                   # no box: nothing to truncate
    t0 = time.perf_counter()
    if front is None:
        front = frontier(N, d0, pthr, sym)
    t_front = time.perf_counter() - t0
    link = int(dlink is not None)
    key = (N, minb, power, eta, mom, giveup, link, prof, sibw, nth8, intred, pevery, lamw, dlink_hi, persist, trellis,
           dtrel, bb, pd, tpass, tpow2, yinh, splitacc, rcpg, fdual, fastdiv, skipz2, trunc, tskip, grate, gslack, lagt, dbox if lagt else 0, depths, earlygu, lacc, bblite, sched, tuple(smul), tuple(som), fmarg, itd, dsh, itsh, lamwf, trgu, candl, ctau, rayc, tscl, tchk, tck1, tck2, tchm, ch16, apxr, budg, ttab, ttab_abs, N, cb, cbw, cbd, cbw2, cbds, mb, mbd, costmap, pairb, pbd, pbx, pbg, ttl2, ibb)
    if key not in _cache:
        assert not sched or (bb and trellis and len(smul) == len(som) > 0)
        tabs = (f"#define SCHED {sched}\n#define SCHN {len(smul)}\n__constant__ float SMUL[] = {{{', '.join(repr(float(x)) + 'f' for x in smul)}}};\n"
                f"__constant__ float SOM[] = {{{', '.join(repr(float(x)) + 'f' for x in som)}}};\n") if sched else "#define SCHED 0\n"
        assert not candl or (lacc and skipz2 and trellis and lagt), "CANDL needs LACC, SKIPZ2, TRELLIS, LAGT"
        assert not rayc or fdual, "RAYC is written in the FDUAL branch"
        assert not budg or (fdual and not candl and not pd), "BUDG is written in the FDUAL branch, without CANDL/PD"
        assert not cb or (yinh and lamw and lamwf and lacc and trellis and tchk and tpass == 2 and not candl and not pd and cbw > 0), "CB needs YINH, LAMW(F), LACC, TRELLIS, TCHK, TPASS 2"
        assert not ttab or (tchk and lacc and trellis and giveup and intred and not earlygu and not grate and iters == 10), "TTAB replaces TCHK (10 steps)"
        assert not ttl2 or (ttab and cb and tpass == 2), "TTL2 schedules trellis calls beside TTAB + CB (mean pass)"
        assert not ibb or (bb and fastdiv and not bblite and sched != 2), "IBB replaces the BB sums (FASTDIV clamps)"
        assert not ch16 or (lagt and not trunc and N - 1 - dbox <= 64), "CH16: full-range dots, at most 16 A row words"
        assert not tchk or (trellis and lacc and not candl and not prof and not pd), "TCHK needs TRELLIS + LACC, no CANDL/PROF/PD"
        assert 0.0 < tscl <= 4.0
        assert fmarg >= 1.0                         # the float margin may only grow (soundness)
        src = tabs + f"#define FMARG {float(fmarg)!r}f\n#define ITD {itd}\n#define DSH {dsh}\n#define ITSH {itsh}\n#define LAMWF {lamwf}\n#define TRGU {trgu}\n#define CANDL {candl}\n#define CTAU {float(ctau)!r}f\n#define RAYC {rayc}\n#define TSCL {float(tscl)!r}f\n#define TCHK {tchk}\n#define TCK1 {tck1}\n#define TCK2 {tck2}\n#define TCHM {float(tchm)!r}f\n#define CH16 {ch16}\n#define APXR {apxr}\n#define BUDG {budg}\n#define CB {cb}\n#define CBW {float(cbw)!r}f\n#define CBD {float(cbd)!r}f\n#define CBW2 {float(cbw2)!r}f\n#define CBDS {int(cbds)}\n#define MB {int(mb)}\n#define MBD {int(mbd)}\n#define COSTMAP {int(costmap)}\n#define PAIRB {int(pairb)}\n#define PBD {int(pbd)}\n#define PBX {int(pbx)}\n#define PBG {int(pbg)}\n" + _ttab_src(ttab, D, iters, tck1, tck2, tchm, N, ttab_abs) + _ttl2_src(ttl2) + (f"#define LACC {lacc}\n#define BBLITE {bblite}\n#define EARLYGU {earlygu}\n#define DEPTHS {depths}\n#define LAGT {lagt}\n#define DBMIN {dbox if lagt else 0}\n#define GRATEON {int(grate > 0)}\n#define GRATE {float(grate)!r}f\n#define GSLACK {float(gslack)!r}f\n#define TSKIP {tskip}\n#define TRUNC {trunc}\n#define SKIPZ2 {skipz2}\n#define FASTDIV {fastdiv}\n#define FDUAL {fdual}\n#define RCPG {rcpg}\n#define SPLITACC {splitacc}\n#define IBB {int(ibb)}\n#define YINH {yinh}\n#define TPOW2 {tpow2}\n#define TPASS {tpass}\n#define PD {pd}\n#define BB {bb}\n#define TRELLIS {trellis}\n#define DTREL {dtrel}\n#define PERSIST {persist}\n#define DLHI {dlink_hi}\n#define LAMW {lamw}\n#define PEVERY {pevery}\n#define INTRED {intred}\n#define NTH8 {nth8}\n#define SIBW {sibw}\n#define PROF {prof}\n#define LINK {link}\n#define MOM {mom}\n#define GIVEUP {giveup}\n#define MINB {minb}\n#define POWER {power}\n"
               f"#define ETA {eta:.6f}f\n") + KERNEL % {"N": N, "D": D, "NL": N - 1, "W0": W0}
        _cache[key] = cp.RawKernel(src, "search")
    k = _cache[key]
    npr, msk = tables(N)
    npr, msk = cp.asarray(npr), cp.asarray(msk)
    nodes = cp.zeros(1, cp.uint64); stats = cp.zeros(24 + 6 * (D + 1) + (22 * (D + 1) if costmap else 0), cp.uint64); found = cp.full(1, best, cp.int32)
    per_nodes = cp.zeros(len(front), cp.uint64); per_clk = cp.zeros(len(front), cp.int64)
    t1 = time.perf_counter()
    for a in range(0, len(front), batch):
        part = cp.asarray(front[a:a + batch]); cnt = len(part)
        stats[11:12].fill(0)                      # the persistent warps' subtree counter
        nblk = (cnt + 3) // 4 if not persist else min((cnt + 3) // 4, persist)
        k((nblk,), (128,), (part, np.int64(cnt), np.int32(d0), np.int32(best), np.int32(pthr),
                                       np.int32(dbox if dbox is not None else 10 ** 6), np.int32(iters),
                                       np.float32(estar + margin), npr, msk, nodes, stats, found,
                                       per_nodes[a:a + cnt], per_clk[a:a + cnt],
                                       np.int32(dlink if dlink is not None else 10 ** 6), np.int32(link_iters),
                                       np.float32(rho), np.float32(lgap)))
    cp.cuda.Device().synchronize()
    t_card = time.perf_counter() - t1
    st = cp.asnumpy(stats).astype(np.int64)
    return {"N": N, "best": best, "estar": estar, "pthr": pthr, "d0": d0, "dbox": dbox, "iters": iters, "sym": sym,
            "found": int(found.get()[0]), "nodes_below": int(nodes.get()[0]), "box_calls": int(st[0]),
            "box_cuts": int(st[1]), "box_iters": int(st[2]), "hits": int(st[3]),
            "link_calls": int(st[4]), "link_cuts": int(st[5]), "link_iters": int(st[6]), "lamw_cuts": int(st[7]), "trel_calls": int(st[12]), "trel_cuts": int(st[13]), "trel_cuts_avg": int(st[14]), "clk_trel": int(st[15]), "clk_phase": [int(x) for x in st[16:22]],
            "depth": st[24:24 + 6 * (D + 1)].reshape(-1, 6).tolist() if depths else None,
            "costmap": st[24 + 6 * (D + 1):].reshape(-1, 22).tolist() if costmap else None,
            "clk_box_setup": int(st[8]), "clk_box_iter": int(st[9]), "clk_link": int(st[10]), "frontier": len(front),
            "front_s": round(t_front, 2), "card_s": round(t_card, 2),
            "per_nodes": cp.asnumpy(per_nodes), "per_clk": cp.asnumpy(per_clk)}

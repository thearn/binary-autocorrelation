// Skew-symmetric low autocorrelation binary sequences: N = 2n - 1 odd, s[c + l] = (-1)^l s[c - l] about the
// centre c = n - 1, so C_k = 0 for odd k and a sequence is its first n elements. Branch and bound sets
// s[0], s[1], ... (and with each its mirror), with the per-lag bound of free products: at a node with the m outer
// elements of both ends set, |C_k| >= max(|c_k| - f_k, 1) for even k (c_k the set-set products, f_k the others;
// C_k is odd). Plain and unoptimised (the bound is recomputed at every node): for counts, estimates and samples.
//
//   skew_exact(N, best, nodes_by_depth)             least energy below `best` (or `best`), nodes kept by depth
//   skew_estimate(N, best, dives, seed, est)        Knuth's estimate of the nodes kept at every depth
//   skew_sample(N, best, depth, samples, seed, weight, seqs)   kept nodes of one depth, with their weights
//   skew_energy(N, s)
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define MAXN 256

static int energy(int N, const int8_t *s) {
    int E = 0;
    for (int k = 1; k < N; k++) {
        int c = 0;
        for (int i = 0; i + k < N; i++) c += s[i] * s[i + k];
        E += c * c;
    }
    return E;
}

int skew_energy(int N, const int8_t *s) { return energy(N, s); }

// the bound of a node: the m outer elements of both ends are set (s[i] = 0 inside)
static int bound(int N, const int8_t *s, int m) {
    int E = 0;
    for (int k = 2; k < N; k += 2) {
        int c = 0, known = 0;
        for (int i = 0; i + k < N; i++) {
            int a = s[i], b = s[i + k];
            if (a && b) { c += a * b; known++; }
        }
        int f = (N - k) - known;
        int b = abs(c) - f;
        if (b < 1) b = 1;
        E += b * b;
    }
    (void)m;
    return E;
}

static void set(int N, int8_t *s, int j, int v) {
    int c = (N - 1) / 2;
    s[j] = (int8_t)v;
    int l = c - j;
    s[c + l] = (int8_t)((l & 1) ? -v : v);
}

static void unset(int N, int8_t *s, int j) {
    int c = (N - 1) / 2;
    s[j] = 0;
    s[2 * c - j] = 0;
}

static int g_best;
static int64_t *g_nodes;

static void dfs(int N, int8_t *s, int m) {
    int n = (N + 1) / 2;
    if (m == n) {
        int E = energy(N, s);
        if (E < g_best) g_best = E;
        return;
    }
    for (int v = 1; v >= -1; v -= 2) {
        if (m == 0 && v == -1) break;                       // the global sign
        set(N, s, m, v);
        if (m + 1 == n || bound(N, s, m + 1) < g_best) {
            g_nodes[m + 1]++;
            dfs(N, s, m + 1);
        }
        unset(N, s, m);
    }
}

// proof mode when `best` is the optimum + 1 and `improve` is 0: the reference energy stays fixed
static int g_improve;

static void dfs_fixed(int N, int8_t *s, int m, int best, int *found) {
    int n = (N + 1) / 2;
    if (m == n) {
        int E = energy(N, s);
        if (E < *found) *found = E;
        return;
    }
    for (int v = 1; v >= -1; v -= 2) {
        if (m == 0 && v == -1) break;
        set(N, s, m, v);
        if (m + 1 == n || bound(N, s, m + 1) < best) {
            g_nodes[m + 1]++;
            dfs_fixed(N, s, m + 1, best, found);
        }
        unset(N, s, m);
    }
}

int skew_exact(int N, int best, int improve, int64_t *nodes_by_depth) {
    int8_t s[MAXN];
    memset(s, 0, sizeof s);
    memset(nodes_by_depth, 0, sizeof(int64_t) * ((N + 1) / 2 + 1));
    g_nodes = nodes_by_depth;
    g_improve = improve;
    if (improve) {
        g_best = best;
        dfs(N, s, 0);
        return g_best;
    }
    int found = best;
    dfs_fixed(N, s, 0, best, &found);
    return found;
}

static uint64_t rng_state;
static uint64_t rng(void) {
    rng_state ^= rng_state << 13; rng_state ^= rng_state >> 7; rng_state ^= rng_state << 17;
    return rng_state;
}

// one random dive to `depth` (or to a dead end): returns the depth reached; w the product of the kept children
static int dive(int N, int best, int depth, int8_t *s, double *w, double *est) {
    int n = (N + 1) / 2;
    memset(s, 0, MAXN);
    *w = 1.0;
    for (int m = 0; m < depth && m < n; m++) {
        int keep[2], nk = 0;
        for (int v = 1; v >= -1; v -= 2) {
            if (m == 0 && v == -1) break;
            set(N, s, m, v);
            if (m + 1 == n || bound(N, s, m + 1) < best) keep[nk++] = v;
            unset(N, s, m);
        }
        if (!nk) return m;
        *w *= nk;
        if (est) est[m + 1] += *w;
        set(N, s, m, keep[nk == 2 ? (int)(rng() >> 33 & 1) : 0]);
    }
    return depth < n ? depth : n;
}

void skew_estimate(int N, int best, int dives, uint64_t seed, double *est) {
    int n = (N + 1) / 2;
    int8_t s[MAXN];
    double w;
    rng_state = seed * 0x9E3779B97F4A7C15ULL + 1;
    for (int d = 0; d <= n; d++) est[d] = 0.0;
    for (int t = 0; t < dives; t++) dive(N, best, n, s, &w, est);
    for (int d = 0; d <= n; d++) est[d] /= dives;
}

// kept nodes at `depth`: seqs is samples x N; weight 0 marks a dive that died before the depth
void skew_sample(int N, int best, int depth, int samples, uint64_t seed, double *weight, int8_t *seqs) {
    int8_t s[MAXN];
    double w;
    rng_state = seed * 0x9E3779B97F4A7C15ULL + 1;
    for (int t = 0; t < samples; t++) {
        int d = dive(N, best, depth, s, &w, 0);
        weight[t] = d == depth ? w : 0.0;
        memcpy(seqs + (size_t)t * N, s, (size_t)N);
    }
}

// every kept node of one depth (the frontier), in order: returns the count, or -1 when `cap` is too small
static int64_t fr_count, fr_cap;
static int8_t *fr_out;
static void frontier(int N, int8_t *s, int m, int depth, int best) {
    if (m == depth) {
        if (fr_count < fr_cap) memcpy(fr_out + (size_t)fr_count * N, s, (size_t)N);
        fr_count++;
        return;
    }
    for (int v = 1; v >= -1; v -= 2) {
        if (m == 0 && v == -1) break;
        set(N, s, m, v);
        if (bound(N, s, m + 1) < best) frontier(N, s, m + 1, depth, best);
        unset(N, s, m);
    }
}

int64_t skew_frontier(int N, int best, int depth, int8_t *out, int64_t cap) {
    int8_t s[MAXN];
    memset(s, 0, sizeof s);
    fr_count = 0; fr_cap = cap; fr_out = out;
    frontier(N, s, 0, depth, best);
    return fr_count <= cap ? fr_count : -1;
}

// the least energy below `best` among the completions of a node with its m outer elements set (or `best`);
// *nodes counts the nodes visited
static int64_t sub_nodes;
static void subtree(int N, int8_t *s, int m, int best, int *found) {
    int n = (N + 1) / 2;
    if (m == n) {
        int E = energy(N, s);
        if (E < *found) *found = E;
        return;
    }
    for (int v = 1; v >= -1; v -= 2) {
        set(N, s, m, v);
        if (m + 1 == n || bound(N, s, m + 1) < best) {
            sub_nodes++;
            subtree(N, s, m + 1, best, found);
        }
        unset(N, s, m);
    }
}

int skew_subtree(int N, int best, const int8_t *node, int m, int64_t *nodes) {
    int8_t s[MAXN];
    memset(s, 0, sizeof s);
    memcpy(s, node, (size_t)N);
    int found = best;
    sub_nodes = 0;
    subtree(N, s, m, best, &found);
    *nodes = sub_nodes;
    return found;
}

int skew_bound(int N, const int8_t *s) { return bound(N, s, 0); }

// ICPC 2026 Online Challenge 2, problem A (Codeforces 2291A): Multi-Agent Collaboration Routing
// Readable version of the final submission.
//
// Task: order N agents. Consecutive agents i, j earn S[i][j] and risk R[i][j]; every agent pays its input price
// for the tokens of everything before it. Precedence rules, position windows and a cost budget must hold.
//     score = 100 (Q + G) / U * exp(-Cost / B) * exp(-0.002 E)
// All searches below work on log(score), without constants:
//     log(Q + G) - Cost / B - 0.002 E
//
// Pipeline (4.9 s of CPU):
//     1. read the input and classify the gain matrix: regular, sparse or teams            main
//     2. regular and sparse: beam search guided by a relaxed probabilistic model          beamSearch
//        teams, or no usable beam: greedy starts, then a short annealing run              main
//     3. guided local search from the best route                                          guidedLocalSearch
//     4. recombine the prefixes of the local optima met on the way                        joinPrefixes
//     5. exact dynamic programme over small windows                                       windowDP
//
// Names, layout and comments differ from the submitted file, which was minified to fit the 64 KB source limit.
// Compiled with g++ 14.2 -std=c++20 -O2, this file gives the same machine code as the source it was made from.
// The numeric constants were tuned offline on generated inputs.
//
// Build: g++ -std=c++20 -O2 x54.cpp -o x54        (needs a CPU with AVX2 and FMA)
// Environment for tests: TL = CPU limit in seconds, WL = wall limit, SEED = random seed
#pragma GCC optimize("O2,fast-math")
#include <algorithm>
#include <array>
#include <bitset>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <functional>
#include <numeric>
#include <string>
#include <utility>
#include <vector>
#include <immintrin.h>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif
using namespace std;

// Windows only aligns the stack to 16 bytes, but GCC spills 32-byte AVX registers with aligned moves.
// These macros turn every aligned move into an unaligned one, which costs nothing on current CPUs.
asm(".macro vmovdqa a:vararg\nvmovdqu \\a\n.endm\n.macro vmovaps a:vararg\nvmovups \\a\n.endm\n.macro "
    "vmovapd a:vararg\nvmovupd \\a\n.endm");
typedef long long ll;

// ========================================================================================================
// Limits and settings of the annealing phase
// ========================================================================================================
// The PCT_ values are cumulative shares of the move types, in percent.
static double CPU_LIMIT = 4.90;
static double WALL_LIMIT = 8.0;
static double TEMP_START = .43, TEMP_END = 0.03;
static double TEMP_SHAPE = .8;
static int GUIDED_SWAP_PCT = 100;
static double overBudgetPenalty = 50.0;
static int PCT_GUIDED = 60, PCT_SHORT_SHIFT = 15, PCT_LONG_SHIFT = 15;
static int ANNEAL_CANDIDATES = 6;
static int CHECK_CANDIDATES = 1;
static int GAIN_CANDIDATES = 6;
static double polishGain = 0.1;

#ifdef _WIN32
static LARGE_INTEGER T_START, T_FREQ;

static inline double wallSec() {
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    return (double)(t.QuadPart - T_START.QuadPart) / (double)T_FREQ.QuadPart;
}
#else
static timespec T_START;

static inline double wallSec() {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)(t.tv_sec - T_START.tv_sec) + (double)(t.tv_nsec - T_START.tv_nsec) * 1e-9;
}
#endif

// CPU time is the budget that the judge measures. Wall time is only a safety net.
static double cpuSec() {
#ifdef _WIN32
    FILETIME c, e, k, u;
    GetProcessTimes(GetCurrentProcess(), &c, &e, &k, &u);
    ULARGE_INTEGER K, U;
    K.LowPart = k.dwLowDateTime;
    K.HighPart = k.dwHighDateTime;
    U.LowPart = u.dwLowDateTime;
    U.HighPart = u.dwHighDateTime;
    return (double)(K.QuadPart + U.QuadPart) * 1e-7;
#else
    timespec ts;
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
#endif
}

//@REGIME

// The three kinds of gain matrix:
//   REGULAR  gains spread over all links
//   SPARSE   few strong links in a weak background
//   TEAMS    groups of agents with strong links inside each group
enum { REGULAR = 0, SPARSE = 1, TEAMS = 2 };

static int regime;
#define isRegular() (!regime)
#define isSparse() (regime == SPARSE)
#define isTeams() (regime > SPARSE)
static uint64_t rs = 0x9E3779B97F4A7C15ULL;

static inline uint64_t rnd() {
    rs ^= rs << 13;
    rs ^= rs >> 7;
    rs ^= rs << 17;
    return rs;
}

static inline int rndi(int n) {
    return (int)((rnd() >> 32) * (uint64_t)n >> 32);
}

// Fast input.
static vector<char> ib;
static size_t ip = 0;

static void readAll() {
    static char tmp[1 << 16];
    size_t r;
    while ((r = fread(tmp, 1, sizeof tmp, stdin)) > 0) ib.insert(ib.end(), tmp, tmp + r);
    ib.push_back(0);
}

static inline void skipWs() {
    while (ib[ip] && (unsigned char)ib[ip] <= ' ') ++ip;
}

static ll readInt() {
    skipWs();
    bool neg = false;
    if (ib[ip] == '-') {
        neg = true;
        ++ip;
    }
    ll v = 0;
    while (ib[ip] >= '0' && ib[ip] <= '9') v = v * 10 + (ib[ip++] - '0');
    return neg ? -v : v;
}

static double readReal() {
    skipWs();
    ll a = 0;
    while (ib[ip] >= '0' && ib[ip] <= '9') a = a * 10 + (ib[ip++] - '0');
    double v = (double)a;
    if (ib[ip] == '.') {
        ++ip;
        ll f = 0, d = 1;
        while (ib[ip] >= '0' && ib[ip] <= '9') {
            f = f * 10 + (ib[ip++] - '0');
            d *= 10;
        }
        v += (double)f / (double)d;
    }
    return v;
}

// ========================================================================================================
// Instance and current route
// ========================================================================================================
// Real numbers have at most three decimals. s * 600 and r * 60000 fit 16 bits, so a link takes 4 bytes.
// Agent N is a dummy that stands before the first and after the last agent; its links are worth 0.
struct Link {
    float s, r;
};

static int N, W;

// L0: tokens of the request, B: cost budget.
// O: output tokens, Pin and Pout: prices. succ and pred: precedence rules. lo and hi: position window (from 1).
static ll L0, B;
static double invB;

struct PackedLink {
    uint16_t s, r;
};

static vector<PackedLink> links;
static vector<ll> O, Pin, Pout;
static vector<vector<int>> succ, pred;
static vector<int> lo, hi;
static double totalQ;

// The current route: perm[k] is the agent at position k, pos its inverse.
// prefOut and prefPrice are prefix sums of O and Pin. Moving block Y in front of the adjacent block X changes the cost by
// O(Y) Pin(X) - O(X) Pin(Y), so every move is priced in constant time.
static vector<int> perm, pos;
static vector<ll> prefOut, prefPrice;
static double curG, curE, invQG, curScore;
static ll curC;

static inline Link at(int a, int b) {
    const PackedLink v = links[(size_t)a * W + b];
    return Link{(float)v.s * (1.0f / 600.0f), (float)v.r * (1.0f / 60000.0f)};
}

// Annealing counts token cost costWeight times too high, plus a quadratic charge above the budget. The inflated cost
// keeps the search near cheap orders, which have the better local optima. Routes are recorded on the true score.
static int adaptiveCost = 1;
static double annealCostWeight = 3.0, overBudgetCurve = 200.0, costWeightStep = 1.015;
static double costWeight = 3.0;

static inline double fullScore(double G, double E, ll C) {
    double s = log(max(totalQ + G, 1e-12)) - annealCostWeight * (double)C * invB - 0.002 * E;
    if (adaptiveCost) {
        double ex = max(0.0, (double)C * invB - 1.0);
        s -= 0.5 * overBudgetCurve * ex * ex;
    } else if (C > B)
        s -= overBudgetPenalty * (double)(C - B) * invB;
    return s;
}

static inline double deltaScore(double dG, double dE, ll dC) {
    double x = dG * invQG, lg;
    if (fabs(x) < 0.02)
        lg = x * (1.0 - x * (0.5 - x * (1.0 / 3.0)));
    else
        lg = (x > -1.0 + 1e-12) ? log1p(x) : -1e9;
    double d = lg - annealCostWeight * (double)dC * invB - 0.002 * dE;
    ll nc = curC + dC;
    if (adaptiveCost) {
        if (nc > B || curC > B) {
            double e0 = max(0.0, (double)curC * invB - 1.0), e1 = max(0.0, (double)nc * invB - 1.0);
            d -= 0.5 * overBudgetCurve * (e1 * e1 - e0 * e0);
        }
    } else if (nc > B || curC > B)
        d -= overBudgetPenalty * (double)(max(0LL, nc - B) - max(0LL, curC - B)) * invB;
    return d;
}

// Bit k of tightHi (tightLo) is set when the agent at position k is at the end (start) of its window. A block can shift
// right only if no such agent lies in it, so the nearest set bit bounds how far a move can reach.
static uint64_t tightHi[9], tightLo[9];

static inline void tightRange(int a, int c) {
    for (int k = a; k <= c; ++k) {
        const int x = perm[k], w = k >> 6, b = k & 63;
        const uint64_t m = 1ULL << b;
        tightHi[w] = (tightHi[w] & ~m) | ((uint64_t)(hi[x] == k) << b);
        tightLo[w] = (tightLo[w] & ~m) | ((uint64_t)(lo[x] == k) << b);
    }
}

static inline int nextBit(const uint64_t* t, int i) {
    int w = i >> 6;
    if (w > 8) return 1000;
    uint64_t v = t[w] >> (i & 63) << (i & 63);
    while (!v) {
        if (++w > 8) return 1000;
        v = t[w];
    }
    return (w << 6) + __builtin_ctzll(v);
}

static inline int prevBit(const uint64_t* t, int i) {
    if (i < 0) return -1;
    int w = i >> 6;
    uint64_t v = t[w] << (63 - (i & 63)) >> (63 - (i & 63));
    while (!v) {
        if (--w < 0) return -1;
        v = t[w];
    }
    return (w << 6) + 63 - __builtin_clzll(v);
}

static bool trackTight = false;
static vector<Link> linkCache;

static inline void edgeRefresh(int from, int to) {
    for (int k = from; k <= to; ++k) linkCache[k] = at(perm[k], perm[k + 1]);
}

// Recompute everything from perm.
static void rebuild() {
    prefOut[0] = prefPrice[0] = 0;
    for (int k = 1; k <= N; ++k) {
        pos[perm[k]] = k;
        prefOut[k] = prefOut[k - 1] + O[perm[k]];
        prefPrice[k] = prefPrice[k - 1] + Pin[perm[k]];
    }
    curG = curE = 0;
    curC = 0;
    for (int k = 1; k <= N; ++k) {
        int a = perm[k];
        curC += Pin[a] * (L0 + prefOut[k - 1]) + Pout[a] * O[a];
        if (k < N) {
            curG += at(a, perm[k + 1]).s;
            curE += at(a, perm[k + 1]).r;
        }
    }
    invQG = 1.0 / max(totalQ + curG, 1e-12);
    curScore = fullScore(curG, curE, curC);
    if ((int)linkCache.size() < N + 2) linkCache.assign(N + 2, Link{0.f, 0.f});
    edgeRefresh(0, N);
    if (trackTight) tightRange(1, N);
}

// Full check of a route against the statement. Returns false if it breaks any rule, else its log score.
static bool evalOrder(const vector<int>& p, double& score, ll& cost) {
    vector<int> ps(N);
    for (int k = 1; k <= N; ++k) {
        int a = p[k];
        if (a < 0 || a >= N || ps[a] || k < lo[a] || k > hi[a]) return false;
        ps[a] = k;
    }
    for (int u = 0; u < N; ++u)
        for (int v : succ[u])
            if (ps[u] >= ps[v]) return false;
    ll ctx = L0, c = 0;
    double g = 0, e = 0;
    for (int k = 1; k <= N; ++k) {
        int a = p[k];
        c += Pin[a] * ctx + Pout[a] * O[a];
        ctx += O[a];
        if (k < N) {
            g += at(a, p[k + 1]).s;
            e += at(a, p[k + 1]).r;
        }
    }
    cost = c;
    if (c > B) return false;
    score = log(max(totalQ + g, 1e-12)) - (double)c * invB - 0.002 * e;
    return true;
}

// ========================================================================================================
// Starting routes for the path without a beam
// ========================================================================================================
// Earliest deadline first; ties go to the smaller O / Pin ratio (Smith's rule for the token cost).
static void buildInitial(vector<int>& out) {
    vector<int> indeg(N, 0), topo;
    for (int u = 0; u < N; ++u)
        for (int v : succ[u]) indeg[v]++;
    {
        vector<int> d = indeg, st;
        for (int i = 0; i < N; ++i)
            if (!d[i]) st.push_back(i);
        while (!st.empty()) {
            int u = st.back();
            st.pop_back();
            topo.push_back(u);
            for (int v : succ[u])
                if (--d[v] == 0) st.push_back(v);
        }
    }
    vector<int> L(lo.begin(), lo.end()), Rr(hi.begin(), hi.end());
    for (int u : topo)
        for (int v : succ[u]) L[v] = max(L[v], L[u] + 1);
    for (int t = (int)topo.size() - 1; t >= 0; --t) {
        int u = topo[t];
        for (int v : succ[u]) Rr[u] = min(Rr[u], Rr[v] - 1);
    }
    vector<int> d = indeg;
    vector<char> used(N, 0);
    out.assign(N + 2, N);
    for (int k = 1; k <= N; ++k) {
        int best = -1;
        for (int i = 0; i < N; ++i) {
            if (used[i] || d[i] || L[i] > k) continue;
            if (best < 0 || Rr[i] < Rr[best] ||
                (Rr[i] == Rr[best] && (__int128)O[i] * Pin[best] < (__int128)O[best] * Pin[i]))
                best = i;
        }
        if (best < 0)
            for (int i = 0; i < N; ++i)
                if (!used[i] && !d[i]) {
                    best = i;
                    break;
                }
        used[best] = 1;
        out[k] = best;
        for (int v : succ[best]) d[v]--;
    }
}

// Hungarian algorithm for a maximum assignment, O(m^3). ru and cv receive the dual prices.
static vector<int> maxAssignment(const vector<double>& w, int m, vector<double>* ru = nullptr,
                                 vector<double>* cv = nullptr) {
    const double INF = 1e18;
    vector<double> u(m + 1, 0), v(m + 1, 0), minv(m + 1);
    vector<int> p(m + 1, 0), way(m + 1, 0);
    vector<char> used(m + 1);
    for (int i = 1; i <= m; ++i) {
        p[0] = i;
        int j0 = 0;
        fill(minv.begin(), minv.end(), INF);
        fill(used.begin(), used.end(), 0);
        do {
            used[j0] = 1;
            int i0 = p[j0], j1 = 0;
            double delta = INF;
            const double* row = &w[(size_t)(i0 - 1) * m];
            for (int j = 1; j <= m; ++j)
                if (!used[j]) {
                    double cur = -row[j - 1] - u[i0] - v[j];
                    if (cur < minv[j]) {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if (minv[j] < delta) {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            for (int j = 0; j <= m; ++j)
                if (used[j]) {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else
                    minv[j] -= delta;
            j0 = j1;
        } while (p[j0] != 0);
        do {
            int j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
        } while (j0);
    }
    vector<int> sc(m);
    for (int j = 1; j <= m; ++j) sc[p[j] - 1] = j - 1;
    if (ru) *ru = u;
    if (cv) *cv = v;
    return sc;
}

// Topological order, and windows tightened along the precedence rules.
static void propagateBounds(vector<int>& topo, vector<int>& L, vector<int>& Rr) {
    vector<int> d(N, 0), st;
    for (int u = 0; u < N; ++u)
        for (int v : succ[u]) d[v]++;
    topo.clear();
    for (int i = 0; i < N; ++i)
        if (!d[i]) st.push_back(i);
    while (!st.empty()) {
        int u = st.back();
        st.pop_back();
        topo.push_back(u);
        for (int v : succ[u])
            if (--d[v] == 0) st.push_back(v);
    }
    L.assign(lo.begin(), lo.end());
    Rr.assign(hi.begin(), hi.end());
    for (int u : topo)
        for (int v : succ[u]) L[v] = max(L[v], L[u] + 1);
    for (int t = (int)topo.size() - 1; t >= 0; --t) {
        int u = topo[t];
        for (int v : succ[u]) Rr[u] = min(Rr[u], Rr[v] - 1);
    }
}

static int ASSIGN_WITH_RULES = 1;

// Best successor for every agent as an assignment problem, ignoring positions but avoiding links that can never occur.
// The cycles are then patched together, cheapest first, into one path.
static vector<int> assignmentPath() {
    int m = N + 1;
    double inv = 1.0 / max(totalQ + 70.0 * (N - 1), 1e-9);
    vector<double> w((size_t)m * m, 0.0);
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j)
            w[(size_t)i * m + j] = (i == j) ? -1e9 : at(i, j).s * inv - 0.002 * at(i, j).r;
    w[(size_t)N * m + N] = -1e9;
    if (ASSIGN_WITH_RULES) {
        vector<int> topo, L, Rr;
        propagateBounds(topo, L, Rr);
        vector<bitset<512>> reach(N), anc(N);
        for (int t = (int)topo.size() - 1; t >= 0; --t) {
            int u = topo[t];
            for (int v : succ[u]) {
                reach[u] |= reach[v];
                reach[u][v] = 1;
            }
        }
        for (int a = 0; a < N; ++a)
            for (int b = 0; b < N; ++b)
                if (reach[a][b]) anc[b][a] = 1;
        const double BAN = -1.0;
        for (int a = 0; a < N; ++a)
            for (int b = 0; b < N; ++b) {
                if (a == b) continue;
                bool ok = !reach[b][a] && L[a] + 1 <= Rr[b] && L[b] <= Rr[a] + 1;
                if (ok && reach[a][b] && (reach[a] & anc[b]).any()) ok = false;
                if (!ok) w[(size_t)a * m + b] += BAN;
            }
        for (int b = 0; b < N; ++b)
            if (L[b] > 1) w[(size_t)N * m + b] += BAN;
        for (int a = 0; a < N; ++a)
            if (Rr[a] < N) w[(size_t)a * m + N] += BAN;
    }
    vector<int> nx = maxAssignment(w, m);
    vector<int> cyc(m, -1);
    int nc = 0;
    for (int i = 0; i < m; ++i)
        if (cyc[i] < 0) {
            int x = i;
            while (cyc[x] < 0) {
                cyc[x] = nc;
                x = nx[x];
            }
            ++nc;
        }
    while (nc > 1) {
        double bestLoss = 1e18;
        int ba = -1, bb = -1;
        for (int a = 0; a < m; ++a) {
            int a2 = nx[a], ca = cyc[a];
            double wa = w[(size_t)a * m + a2];
            const double* rowA = &w[(size_t)a * m];
            for (int b = a + 1; b < m; ++b)
                if (cyc[b] != ca) {
                    int b2 = nx[b];
                    double loss = wa + w[(size_t)b * m + b2] - rowA[b2] - w[(size_t)b * m + a2];
                    if (loss < bestLoss) {
                        bestLoss = loss;
                        ba = a;
                        bb = b;
                    }
                }
        }
        int c0 = cyc[ba], c1 = cyc[bb];
        int a2 = nx[ba], b2 = nx[bb];
        nx[ba] = b2;
        nx[bb] = a2;
        for (int i = 0; i < m; ++i)
            if (cyc[i] == c1) cyc[i] = c0;
        --nc;
    }
    vector<int> path;
    for (int x = nx[N]; x != N; x = nx[x]) path.push_back(x);
    return path;
}

// First position j >= k such that the open agents due by j fill all slots k .. j: one of them must come next.
static int fullPrefix(int k, const vector<char>& used, const vector<int>& end) {
    int cnt[512] = {};
    for (int i = 0; i < N; ++i)
        if (!used[i]) ++cnt[end[i]];
    for (int j = k, freeSlots = 0; j <= N; ++j)
        if ((freeSlots += 1 - cnt[j]) == 0) return j;
    return N;
}

// Follow the preferred successor when that keeps the rest feasible, else take the earliest deadline.
static void buildGuided(const vector<int>& prefNext, int first, vector<int>& out) {
    vector<int> indeg(N, 0), topo;
    for (int u = 0; u < N; ++u)
        for (int v : succ[u]) indeg[v]++;
    {
        vector<int> d = indeg, st;
        for (int i = 0; i < N; ++i)
            if (!d[i]) st.push_back(i);
        while (!st.empty()) {
            int u = st.back();
            st.pop_back();
            topo.push_back(u);
            for (int v : succ[u])
                if (--d[v] == 0) st.push_back(v);
        }
    }
    vector<int> L(lo.begin(), lo.end()), Rr(hi.begin(), hi.end());
    for (int u : topo)
        for (int v : succ[u]) L[v] = max(L[v], L[u] + 1);
    for (int t = (int)topo.size() - 1; t >= 0; --t) {
        int u = topo[t];
        for (int v : succ[u]) Rr[u] = min(Rr[u], Rr[v] - 1);
    }
    vector<int> d = indeg;
    vector<char> used(N, 0);
    out.assign(N + 2, N);
    int last = -1;
    for (int k = 1; k <= N; ++k) {
        int want = (last < 0) ? first : prefNext[last];
        int pick = -1;
        if (want >= 0 && want < N && !used[want] && !d[want] && L[want] <= k && Rr[want] >= k) {
            if (Rr[want] <= fullPrefix(k, used, Rr)) pick = want;
        }
        if (pick < 0) {
            for (int i = 0; i < N; ++i) {
                if (used[i] || d[i] || L[i] > k) continue;
                if (pick < 0 || Rr[i] < Rr[pick] ||
                    (Rr[i] == Rr[pick] && (__int128)O[i] * Pin[pick] < (__int128)O[pick] * Pin[i]))
                    pick = i;
            }
            if (pick < 0)
                for (int i = 0; i < N; ++i)
                    if (!used[i] && !d[i]) {
                        pick = i;
                        break;
                    }
        }
        used[pick] = 1;
        out[k] = pick;
        for (int v : succ[pick]) d[v]--;
        last = pick;
    }
}

static vector<bitset<512>> reaches;

// Smith order (ascending O / Pin), repaired to respect rules and windows.
static void buildSmith(vector<int>& out) {
    vector<int> topo, L, Rr;
    propagateBounds(topo, L, Rr);
    vector<int> d(N, 0);
    for (int u = 0; u < N; ++u)
        for (int v : succ[u]) d[v]++;
    vector<char> used(N, 0);
    out.assign(N + 2, N);
    vector<int> cand;
    for (int k = 1; k <= N; ++k) {
        cand.clear();
        for (int i = 0; i < N; ++i)
            if (!used[i] && !d[i] && L[i] <= k && Rr[i] >= k) cand.push_back(i);
        sort(cand.begin(), cand.end(),
             [&](int a, int b) { return (__int128)O[a] * Pin[b] < (__int128)O[b] * Pin[a]; });
        int pick = -1;
        int barrier = fullPrefix(k, used, Rr);
        for (int t = 0; t < (int)cand.size() && t < 4 && pick < 0; ++t)
            if (Rr[cand[t]] <= barrier) pick = cand[t];
        if (pick < 0) {
            for (int i = 0; i < N; ++i)
                if (!used[i] && !d[i] && L[i] <= k && (pick < 0 || Rr[i] < Rr[pick])) pick = i;
            if (pick < 0)
                for (int i = 0; i < N; ++i)
                    if (!used[i] && !d[i]) {
                        pick = i;
                        break;
                    }
        }
        used[pick] = 1;
        out[k] = pick;
        for (int v : succ[pick]) d[v]--;
    }
}

// ========================================================================================================
// Moves
// ========================================================================================================
// shift (a, b, c): exchange the adjacent blocks [a, b) and [b, c], which moves a block without reversing it.
// swap (a1, a2, c1, c2): exchange two separate blocks and keep what lies between them.
static inline bool shiftFeasible(int a, int b, int c) {
    const int la = b - a, lb = c - b + 1;
    if (la <= lb) {
        for (int k = a; k < b; ++k)
            if (k + lb > hi[perm[k]]) return false;
        for (int k = a; k < b; ++k)
            for (int s : succ[perm[k]]) {
                int q = pos[s];
                if (q >= b && q <= c) return false;
            }
        for (int k = b; k <= c; ++k)
            if (k - la < lo[perm[k]]) return false;
    } else {
        for (int k = b; k <= c; ++k)
            if (k - la < lo[perm[k]]) return false;
        for (int k = b; k <= c; ++k)
            for (int p : pred[perm[k]]) {
                int q = pos[p];
                if (q >= a && q < b) return false;
            }
        for (int k = a; k < b; ++k)
            if (k + lb > hi[perm[k]]) return false;
    }
    return true;
}

static inline void applyShift(int a, int b, int c) {
    rotate(perm.begin() + a, perm.begin() + b, perm.begin() + c + 1);
    for (int k = a; k <= c; ++k) {
        int x = perm[k];
        pos[x] = k;
        prefOut[k] = prefOut[k - 1] + O[x];
        prefPrice[k] = prefPrice[k - 1] + Pin[x];
    }
    if (!trackTight) edgeRefresh(a - 1, c);
}

static inline bool swapFeasible(int a1, int a2, int c1, int c2) {
    int la = a2 - a1 + 1, lc = c2 - c1 + 1, lb = c1 - a2 - 1;
    int shA = lb + lc, shC = la + lb, shM = lc - la;
    for (int k = a1; k <= a2; ++k)
        if (k + shA > hi[perm[k]]) return false;
    for (int k = c1; k <= c2; ++k)
        if (k - shC < lo[perm[k]]) return false;
    if (shM > 0) {
        for (int k = a2 + 1; k < c1; ++k)
            if (k + shM > hi[perm[k]]) return false;
    } else if (shM < 0) {
        for (int k = a2 + 1; k < c1; ++k)
            if (k + shM < lo[perm[k]]) return false;
    }
    for (int k = a1; k <= a2; ++k)
        for (int s : succ[perm[k]]) {
            int q = pos[s];
            if (q > a2 && q <= c2) return false;
        }
    for (int k = c1; k <= c2; ++k)
        for (int p : pred[perm[k]]) {
            int q = pos[p];
            if (q >= a1 && q < c1) return false;
        }
    return true;
}

static int tmpBuf[1024];

static inline void applySwap(int a1, int a2, int c1, int c2) {
    int t = 0;
    for (int k = c1; k <= c2; ++k) tmpBuf[t++] = perm[k];
    for (int k = a2 + 1; k < c1; ++k) tmpBuf[t++] = perm[k];
    for (int k = a1; k <= a2; ++k) tmpBuf[t++] = perm[k];
    for (int k = a1; k <= c2; ++k) {
        int x = tmpBuf[k - a1];
        perm[k] = x;
        pos[x] = k;
        prefOut[k] = prefOut[k - 1] + O[x];
        prefPrice[k] = prefPrice[k - 1] + Pin[x];
    }
    if (!trackTight) edgeRefresh(a1 - 1, c2);
}

// ========================================================================================================
// Guided local search
// ========================================================================================================
// Climbs workValue = realValue + bonuses - penalties. At a local optimum the least fitting links are penalised, which
// pushes the search out; links of good routes get a bonus, which pulls it back.
static double logTable[1 << 12];
static unsigned char blockLenTable[256];
static unsigned char candRankTable[256];
static vector<int> assignNext, assignPrev; // assignment path neighbours (candidate rank 0)

static double polishTime = 0.1;

static double localSearchShare = .9333333333333333;

struct Move {
    int a = 0, b = 0, c = 0, e = 0;
    ll dc = 0;
    double v = 0;
};

static vector<float> workValue, realValue;

static inline double invQG0(double g) {
    return 1.0 / max(totalQ + g, 1e-12);
}

static vector<float> penalty;
static vector<double> bestOutValue, bestInValue;
static vector<vector<int>> outCands, inCands;
static double penaltyUnit = 1e-5;

static inline float guidedAt(int u, int v) {
    return workValue[(size_t)u * W + v];
}

// liveEdge[x]: work value of the link that leaves x in the current route.
// protectedLink: links of the best route. votes: how many of the last best routes use a link.
static vector<float> liveEdge;
static vector<unsigned char> protectedLink;
static vector<unsigned char> votes;
static double linkAttraction = 0.6;
static double sparse, beamShare;

static inline void refreshLive() {
    liveEdge.assign(W, 0.f);
    for (int k = 1; k < N; ++k) liveEdge[perm[k]] = guidedAt(perm[k], perm[k + 1]);
}

// Token cost in the search: inflated, and steeper above the budget.
static inline double guidedCost(ll dc) {
    const double d = costWeight * (!isRegular() ? 1. : .65) * (double)dc * invB;
    if (curC <= B && curC + dc <= B) return d;
    const double e0 = max(0.0, (double)(curC - B) * invB), e1 = max(0.0, (double)(curC + dc - B) * invB);
    return d + (e1 - e0) * (3.0 + 100.0 * (e1 + e0));
}

static inline void tryShift(int a, int b, int c, ll dc, double d, Move& m) {
    if (shiftFeasible(a, b, c)) m = Move{a, b, c, 0, dc, d};
}

// Try to bring the agents at positions u and v together, in that order. Each option moves a short block beside the other
// agent or swaps two short blocks. m keeps the best move so far; ok1 .. ok3 say which options the windows allow.
static double costPerUnit;
static ll budgetRoom;
static int blockLens[4] = {1, 2, 3, 4}, maxSwapLen; // set by guidedLocalSearch

static inline void tryConnect(const int u, const int v, Move& m, const bool ok1 = true, const bool ok2 = true,
                              const bool ok3 = true) {
    if (u == v || u + 1 == v) return;
    const int* const P = perm.data();
    const ll* const po = prefOut.data();
    const ll* const pp = prefPrice.data();
    const float* const V = workValue.data();
    const float* const LE = liveEdge.data();
    const size_t w = W;
    const int n = N;
    const double ck = costPerUnit;
    const ll room = budgetRoom;
    auto cost = [&](ll dc) {
        return dc <= room ? ck * (double)dc : guidedCost(dc);
    };
    const int x = P[u], y = P[v];
    const double direct = V[(size_t)x * w + y];
    if (u < v) {
        const int gap = v - u, nl = gap <= 64 ? 4 : (gap <= 128 ? 2 : 1);
        const bool fitsAfterU = v <= n && lo[y] <= u + 1, takeV = ok1 && fitsAfterU,
                   takeU = ok2 && u >= 1 && hi[x] >= v - 1;
        const int xs = P[u + 1], yp = P[v - 1];
        const bool sw = ok3 && fitsAfterU && xs < n && hi[xs] >= v;
        if (!takeV && !takeU && !sw) return;
        const float* const Vy = V + (size_t)yp * w;
        const double base = direct - LE[x] - LE[yp];
        const ll oV = po[v - 1], pV = pp[v - 1], oU = po[u], pU = pp[u], dO = oV - oU, dP = pV - pU;
        if (takeV || takeU)
            for (int li = 0; li < nl; ++li) {
                const int len = blockLens[li];
                if (takeV && v + len - 1 <= n) {
                    const int c = v + len - 1, t = P[c], h = P[c + 1];
                    const ll dc = (po[c] - oV) * dP - dO * (pp[c] - pV);
                    const double d = base + V[(size_t)t * w + xs] + Vy[h] - LE[t] - cost(dc);
                    if (d > m.v + 1e-12) tryShift(u + 1, v, c, dc, d, m);
                }
                if (takeU && u - len + 1 >= 1) {
                    const int a = u - len + 1, p = P[a - 1], s = P[a];
                    const ll dc = dO * (pU - pp[a - 1]) - (oU - po[a - 1]) * dP;
                    const double d = base + V[(size_t)p * w + xs] + Vy[s] - LE[p] - cost(dc);
                    if (d > m.v + 1e-12) tryShift(a, u + 1, v - 1, dc, d, m);
                }
            }
        if (sw)
            for (int len = 1; len <= (nl == 4 ? maxSwapLen : 1); ++len) {
                const int a = u + 1, b = u + len, c = v, e = v + len - 1;
                if (e > n || c <= b + 1) break;
                const int yy = P[b], z = P[b + 1], vv = P[e], h = P[e + 1];
                const ll oa = po[b] - oU, ob = po[c - 1] - po[b], oc = po[e] - po[c - 1];
                const ll pa = pp[b] - pU, pb = pp[c - 1] - pp[b], pc = pp[e] - pp[c - 1];
                const ll dc = oc * (pa + pb) + ob * pa - oa * (pb + pc) - ob * pc;
                const double d = base + V[(size_t)vv * w + z] + Vy[xs] + V[(size_t)yy * w + h] - LE[yy] -
                                 LE[vv] - cost(dc);
                if (d > m.v + 1e-12 && swapFeasible(a, b, c, e)) m = Move{a, b, c, e, dc, d};
            }
    } else {
        const int gap = u - v, nl = gap <= 64 ? 4 : (gap <= 128 ? 2 : 1);
        const int p = P[v - 1], h = P[u + 1];
        const float* const Vp = V + (size_t)p * w;
        const double base = direct - LE[p] - LE[x];
        const ll oS = po[v - 1], pS = pp[v - 1], TO = po[u] - oS, TP = pp[u] - pS;
        if (ok1 || ok2)
            for (int li = 0; li < nl; ++li) {
                const int len = blockLens[li];
                if (v + len > u) break;
                if (ok1 && hi[y] >= u - len + 1) {
                    const int b = v + len, yy = P[b - 1], z = P[b];
                    const ll dc = TO * (pp[b - 1] - pS) - TP * (po[b - 1] - oS);
                    const double d = base + Vp[z] + V[(size_t)yy * w + h] - LE[yy] - cost(dc);
                    if (d > m.v + 1e-12) tryShift(v, b, u, dc, d, m);
                }
                if (ok2 && lo[x] <= v + len - 1) {
                    const int b = u - len + 1, yy = P[b - 1], z = P[b];
                    const ll dc = TO * (pp[b - 1] - pS) - TP * (po[b - 1] - oS);
                    const double d = base + Vp[z] + V[(size_t)yy * w + h] - LE[yy] - cost(dc);
                    if (d > m.v + 1e-12) tryShift(v, b, u, dc, d, m);
                }
            }
        if (ok3 && v >= 1 && h < n && lo[h] <= v && hi[y] >= u + 1)
            for (int len = 1; len <= (nl == 4 ? maxSwapLen : 1); ++len) {
                const int a = v, b = v + len - 1, c = u + 1, e = u + len;
                if (e > n || c <= b + 1) break;
                const int yy = P[b], z = P[b + 1], vv = P[e], hh = P[e + 1];
                const ll oa = po[b] - oS, ob = po[c - 1] - po[b], oc = po[e] - po[c - 1];
                const ll pa = pp[b] - pS, pb = pp[c - 1] - pp[b], pc = pp[e] - pp[c - 1];
                const ll dc = oc * (pa + pb) + ob * pa - oa * (pb + pc) - ob * pc;
                const double d = base + Vp[h] + V[(size_t)vv * w + z] + V[(size_t)yy * w + hh] - LE[yy] -
                                 LE[vv] - cost(dc);
                if (d > m.v + 1e-12 && swapFeasible(a, b, c, e)) m = Move{a, b, c, e, dc, d};
            }
    }
}

static vector<double> dualRow, dualCol;

// Candidate lists: for each agent the best links by value and by reduced cost (value minus the prices of the assignment
// problem). penaltyUnit is the size of one penalty, set from the spread of the link values.
static void setupGuidedSearch() {
    const size_t WW = (size_t)W * W;
    realValue.assign(WW, 0.f);
    workValue.assign(WW, 0.f);
    penalty.assign(WW, 0);
    bestOutValue.assign(N, -1e9);
    bestInValue.assign(N, -1e9);
    outCands.assign(N, {});
    inCands.assign(N, {});
    vector<int> topo, Lb, Rb;
    propagateBounds(topo, Lb, Rb);
    vector<vector<int>> outgoing(N), incoming(N);
    vector<double> all;
    for (int u = 0; u < N; ++u)
        for (int v = 0; v < N; ++v) {
            if (u == v) continue;
            const Link x = at(u, v);
            const float w = (float)(x.s * invQG - 0.002 * x.r);
            realValue[(size_t)u * W + v] = w;
            if (reaches[v][u] || Lb[u] + 1 > Rb[v] || Lb[v] > Rb[u] + 1) continue;
            outgoing[u].push_back(v);
            incoming[v].push_back(u);
            bestOutValue[u] = max(bestOutValue[u], (double)w);
            bestInValue[v] = max(bestInValue[v], (double)w);
            all.push_back(w);
        }
    vector<double> weights(WW, -1e4);
    for (int u = 0; u < N; ++u) {
        for (int v : outgoing[u]) weights[(size_t)u * W + v] = realValue[(size_t)u * W + v];
        if (Lb[u] == 1) weights[(size_t)N * W + u] = 0;
        if (Rb[u] == N) weights[(size_t)u * W + N] = 0;
    }
    maxAssignment(weights, W, &dualRow, &dualCol);
    workValue = realValue;
    for (int u = 0; u < N; ++u) {
        auto& o = outgoing[u];
        const int k = min<int>((isTeams() ? 14 : !isRegular() ? 16 : 12), (int)o.size());
        const int h = k / 2;
        partial_sort(o.begin(), o.begin() + k, o.end(), [&](int x, int y) {
            return realValue[(size_t)u * W + x] > realValue[(size_t)u * W + y];
        });
        outCands[u].assign(o.begin(), o.begin() + h);
        partial_sort(o.begin(), o.begin() + k, o.end(), [&](int x, int y) {
            return realValue[(size_t)u * W + x] + dualCol[x + 1] >
                   realValue[(size_t)u * W + y] + dualCol[y + 1];
        });
        for (int j = 0; j < (int)o.size() && (int)outCands[u].size() < k; ++j) {
            if (j >= k) break;
            if (find(outCands[u].begin(), outCands[u].end(), o[j]) == outCands[u].end())
                outCands[u].push_back(o[j]);
        }
    }
    for (int v = 0; v < N; ++v) {
        auto& in = incoming[v];
        const int k = min<int>((!isRegular() ? 8 : 6), (int)in.size());
        partial_sort(in.begin(), in.begin() + k, in.end(), [&](int x, int y) {
            return realValue[(size_t)x * W + v] + dualRow[x + 1] >
                   realValue[(size_t)y * W + v] + dualRow[y + 1];
        });
        for (int j = 0; j < k; ++j)
            if (find(outCands[in[j]].begin(), outCands[in[j]].end(), v) == outCands[in[j]].end())
                outCands[in[j]].push_back(v);
    }
    for (int u = 0; u < N; ++u)
        for (int v : outCands[u]) inCands[v].push_back(u);
    vector<double> regrets;
    for (int k = 1; k < N; ++k) {
        const int u = perm[k], v = perm[k + 1];
        regrets.push_back(max(0.0, min(bestOutValue[u], bestInValue[v]) - realValue[(size_t)u * W + v]));
    }
    if (all.empty() || regrets.empty()) {
        penaltyUnit = 1e-5;
        return;
    }
    sort(all.begin(), all.end());
    sort(regrets.begin(), regrets.end());
    penaltyUnit =
        max({1e-5, 0.2 * (all[9 * all.size() / 10] - all[all.size() / 10]), regrets[regrets.size() / 2]});
    penaltyUnit *= (isTeams() ? .74 : 1.);
}

// ========================================================================================================
// Recombination of archived routes
// ========================================================================================================
static int fifoQueue;
static int archiveCap = 4096;
static vector<uint16_t> archive;

static void archiveRoute(const vector<int>& route) {
    const size_t offset = archive.size();
    archive.resize(offset + N);
    copy_n(route.begin() + 1, N, archive.begin() + offset);
}

// Hash of one agent. A set of agents is the XOR of its keys.
static uint64_t prefixKey(int job) {
    uint64_t x = (job + 1ULL) * 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// Dynamic programme over all archived routes at once. If two routes have used the same agents after k steps, either prefix
// can precede either suffix, because tokens, positions and rules depend only on that set. For every route and every k
// this keeps the best prefix with the same set, and so finds the best route that can be spliced together.
static void joinPrefixes(vector<int>& best, double& bestScore, double cpuEnd, double wallEnd) {
    const int paths = (int)(archive.size() / N);
    if (paths < 2 || cpuSec() >= cpuEnd || wallSec() >= wallEnd) return;
    perm = best;
    rebuild();
    vector<float> valueOfArc((size_t)W * W, 0);
    for (int u = 0; u < N; ++u)
        for (int v = 0; v < N; ++v) {
            const Link x = at(u, v);
            valueOfArc[(size_t)u * W + v] = (float)(x.s * invQG - 0.002 * x.r);
        }
    vector<uint64_t> keys(N), hashes(paths, 0);
    for (int u = 0; u < N; ++u) keys[u] = prefixKey(u);
    int capacity = 1;
    while (capacity < 2 * paths) capacity *= 2;
    vector<int> head(capacity), slot(paths), link(paths), winner(paths), last(paths, N), nextLast(paths);
    vector<ll> tokens(paths, L0), cost(paths, 0), nextCost(paths);
    vector<double> value(paths, 0.0), nextValue(paths);
    vector<uint16_t> job((size_t)N * paths), parent((size_t)N * paths);
    for (int s = 0; s < paths; ++s)
        for (int k = 0; k < N; ++k) job[(size_t)k * paths + s] = archive[(size_t)s * N + k];

    int length = 0;
    for (; length < N; ++length) {
        if ((length & 7) == 0 && (cpuSec() >= cpuEnd || wallSec() >= wallEnd)) break;
        fill(head.begin(), head.end(), -1);
        for (int s = 0; s < paths; ++s) {
            int h = (int)(hashes[s] & (uint64_t)(capacity - 1));
            while (head[h] >= 0 && hashes[head[h]] != hashes[s]) h = (h + 1) & (capacity - 1);
            slot[s] = h;
            int e = head[h];
            while (e >= 0 && last[e] != last[s]) e = link[e];
            if (e < 0) {
                link[s] = head[h];
                head[h] = s;
                winner[s] = s;
            } else if (value[s] > value[winner[e]])
                winner[e] = s;
        }
        const size_t row = (size_t)length * paths;
        for (int s = 0; s < paths; ++s) {
            const int u = job[row + s];
            int prev = -1;
            double mx = -1e300;
            for (int e = head[slot[s]]; e >= 0; e = link[e]) {
                int p = winner[e];
                double v = value[p] + valueOfArc[(size_t)last[p] * W + u];
                if (v > mx) {
                    mx = v;
                    prev = p;
                }
            }
            ll dc = Pin[u] * tokens[s] + Pout[u] * O[u];
            nextValue[s] = mx - (double)dc * invB;
            nextCost[s] = cost[prev] + dc;
            parent[row + s] = (uint16_t)prev;
            tokens[s] += O[u];
            hashes[s] ^= keys[u];
            nextLast[s] = u;
        }
        last.swap(nextLast);
        cost.swap(nextCost);
        value.swap(nextValue);
    }
    if (length == 0) return;
    auto consider = [&](int s) {
        vector<int> child(N + 2, N);
        for (int k = N - 1; k >= length; --k) child[k + 1] = job[(size_t)k * paths + s];
        for (int k = length - 1; k >= 0; --k) {
            const size_t i = (size_t)k * paths + s;
            child[k + 1] = job[i];
            s = parent[i];
        }
        bitset<512> seen;
        for (int k = 1; k <= N; ++k) seen.set(child[k]);
        if ((int)seen.count() != N) return;
        double realScore;
        ll realCost;
        if (evalOrder(child, realScore, realCost) && realScore > bestScore) {
            bestScore = realScore;
            best.swap(child);
        }
    };
    if (length == N) {
        int bestPath = -1;
        for (int s = 0; s < paths; ++s)
            if (cost[s] <= B && (bestPath < 0 || value[s] > value[bestPath])) bestPath = s;
        if (bestPath >= 0) consider(bestPath);
    } else {
        consider(paths - 1);
        for (int s = 0; s < paths - 1; s += max(1, paths / 8)) consider(s);
    }
}

// Work list of agents: take one, try all promising links into and out of it, apply the best improving move and put the
// agents it touched back on the list. An empty list means a local optimum.
static void guidedLocalSearch(double deadline, double wallDeadline, vector<int>& best, double& bestScore) {
    setupGuidedSearch();
    costPerUnit = costWeight * (!isRegular() ? 1. : .65) * invB;
    blockLens[3] = !isRegular() ? 5 : 4;
    maxSwapLen = isTeams() ? 3 : !isRegular() ? 4 : 2;
    trackTight = true;
    tightRange(1, N);
    protectedLink.assign((size_t)W * W, 0);
    votes.assign((size_t)W * W, 0);
    vector<int> reference;
    vector<vector<int>> recordOut(N), recordIn(N);
    vector<vector<unsigned char>> fixedOut(N, vector<unsigned char>(N)), fixedIn(N, vector<unsigned char>(N));
    for (int x = 0; x < N; ++x) {
        for (int y : outCands[x]) fixedOut[x][y] = 1;
        for (int y : inCands[x]) fixedIn[x][y] = 1;
    }

    // Links of recent best routes that are missing from the candidate lists.
    auto savePartner = [&](const vector<int>& route) {
        for (int k = 1; k < N; ++k) {
            int x = route[k], y = route[k + 1];
            if (!fixedOut[x][y] && find(recordOut[x].begin(), recordOut[x].end(), y) == recordOut[x].end())
                recordOut[x].push_back(y);
            if (!fixedIn[y][x] && find(recordIn[y].begin(), recordIn[y].end(), x) == recordIn[y].end())
                recordIn[y].push_back(x);
        }
    };
    vector<vector<int>> history((isSparse() ? 2 : 6));
    int cursor = 0;
    double nextSave = 0;
    vector<vector<int>> seen((!isRegular() ? 8 : 18));
    vector<unsigned char> seenVotes((size_t)W * W);
    int seenCursor = 0;
    double nextSeen = cpuSec() + (isTeams() ? .03 : .05);

    // Bonus of a link: in the best route, in recent best routes, and in recently seen near-best optima. linkAttraction grows
    // as the current route falls behind the best one.
    auto bonus = [&](size_t id) {
        const double good = (isSparse() ? .74 : 1.) * (0.5 - 0.2 * sparse) * protectedLink[id] +
                            (isSparse() ? 2. : .6666666666666666) * (0.125 + 0.05 * sparse) * votes[id];
        return linkAttraction *
               (good + (isSparse() ? .09999999999999999 : .165) * (!isRegular() ? 1.5 : .6666666666666666) *
                           seenVotes[id] * (1.0 - min(1.0, good)));
    };
    auto touch = [&](const vector<int>& r) {
        for (int k = 1; k < N; ++k) {
            const size_t id = (size_t)r[k] * W + r[k + 1];
            workValue[id] = (float)(realValue[id] + penaltyUnit * (bonus(id) - penalty[id]));
        }
    };

    // Make the best route the new reference, and move the bonuses with it.
    auto setReference = [&]() {
        auto mark = [&](const vector<int>& r, int enable, int inc) {
            for (int k = 1; k < N; ++k) {
                const size_t id = (size_t)r[k] * W + r[k + 1];
                if (enable >= 0) protectedLink[id] = (unsigned char)enable;
                votes[id] = (unsigned char)(votes[id] + inc);
            }
        };
        vector<int> old = reference;
        if (!reference.empty()) mark(reference, 0, 0);
        reference = best;
        mark(reference, 1, 0);
        if (history[0].empty()) {
            for (auto& p : history) p = best;
            mark(best, -1, (isSparse() ? 2 : 6));
            nextSave = cpuSec() + (isTeams() ? .082 : !isRegular() ? .018 : .05);
        } else if (cpuSec() >= nextSave &&
                   history[(cursor + (isSparse() ? 2 : 6) - 1) % (isSparse() ? 2 : 6)] != best) {
            vector<int> gone = history[cursor];
            mark(gone, -1, -1);
            history[cursor] = best;
            mark(best, -1, 1);
            cursor = (cursor + 1) % (isSparse() ? 2 : 6);
            nextSave = cpuSec() + (isTeams() ? .082 : !isRegular() ? .018 : .05);
            touch(gone);
        }
        if (!old.empty()) touch(old);
        for (int x = 0; x < N; ++x) {
            recordOut[x].clear();
            recordIn[x].clear();
        }
        savePartner(reference);
        for (const auto& path : history) savePartner(path);
        touch(reference);
    };
    setReference();
    refreshLive();
    long long archiveStride = 1;
    archive.reserve((size_t)(archiveCap + 1) * N);
    vector<int> stack;
    size_t qh = 0;
    vector<char> queued(N, 0);
    auto push = [&](int a) {
        if (a < N && !queued[a]) {
            queued[a] = 1;
            stack.push_back(a);
        }
    };
    vector<int> order(N);
    iota(order.begin(), order.end(), 0);
    for (int i = N - 1; i > 0; --i) swap(order[i], order[rndi(i + 1)]);
    for (int a : order) push(a);
    const int OFFS[7] = {-(isSparse() ? 22 : 8), -3, -2, -1, 2, 3, (isSparse() ? 22 : 8)};

    // After 0.8 s without a new best, return to the best route. Penalties survive the return.
    double nextReturn = cpuSec() + 0.80, startTime = cpuSec(), spanTime = max(1e-9, deadline - startTime);
    int midJoins = 0;
    double nextDecay = cpuSec() + (isTeams() ? .067 : .04489);

    // Penalties fade, faster when gain and risk are not correlated.
    auto decayAll = [&](float f) {
        for (int x = 0; x < N; ++x)
            for (int y = 0; y < N; ++y) {
                const size_t id = (size_t)x * W + y;
                if (penalty[id] > 0.f) {
                    float q = penalty[id] * f;
                    if (q < 0.03f) q = 0.f;
                    penalty[id] = q;
                    workValue[id] = (float)(realValue[id] + penaltyUnit * (bonus(id) - q));
                }
            }
        refreshLive();
    };

    // Correlation of gain and risk over all links.
    double mx = 0, my = 0, xx = 0, yy = 0, xy = 0;
    for (int u = 0; u < N; ++u)
        for (int v = 0; v < N; ++v)
            if (u != v) {
                const Link q = at(u, v);
                mx += q.s;
                my += q.r;
                xx += q.s * q.s;
                yy += q.r * q.r;
                xy += q.s * q.r;
            }
    const double cells = (double)N * (N - 1), cov = xy - mx * my / cells,
                 den = sqrt(max(1e-12, (xx - mx * mx / cells) * (yy - my * my / cells)));
    const float fade =
        cov / den > 0.5 ? (isSparse() ? .9888951f : 0.983471f) : (isSparse() ? .9351949f : 0.904837f);
    long long pops = 0, optima = 0;
    double lastSlope = invQG;

    // Who gets penalised: the link with the largest loss against the assignment prices, less so if penalised before.
    vector<double> linkScore(N + 1, -1.0);
    auto scoreLink = [&](int x) {
        const int k = pos[x];
        if (k >= N) {
            linkScore[x] = -1.0;
            return;
        }
        const int y = perm[k + 1];
        const size_t id = (size_t)x * W + y;
        linkScore[x] = (max(0.0, -realValue[id] - dualRow[x + 1] - dualCol[y + 1]) +
                        (isTeams() ? .2 : .12) * penaltyUnit) /
                       (1.0 + penalty[id]);
    };
    auto scoreAll = [&]() {
        for (int x = 0; x < N; ++x) scoreLink(x);
    };
    scoreAll();
    vector<pair<double, int>> toPenalize;
    while (true) {
        if ((pops & 31) == 0) {
            const double cc = cpuSec();
            if (cc >= deadline - (isTeams() ? 2.4e-8 * archive.size() : 0.) || wallSec() >= wallDeadline)
                break;
            if (cc >= nextDecay) {
                nextDecay = cc + (isTeams() ? .067 : .04489);
                decayAll(fade);
                scoreAll();
                for (int x : order) push(x);
            }
            if ((pops & 1023) == 0) {
                const double loss = bestScore - log(max(totalQ + curG, 1e-12)) + curC * invB + 0.002 * curE;
                const double desired = clamp((isTeams()      ? .08978
                                              : !isRegular() ? .134
                                                             : .2) +
                                                 (isSparse() ? 135. : 90.) * loss,
                                             (isTeams()      ? .08978
                                              : !isRegular() ? .134
                                                             : .2),
                                             (isSparse() ? 2.66667 : 1.5));
                if (abs(desired - linkAttraction) > 0.08) {
                    linkAttraction = desired;
                    touch(reference);
                    for (auto& p : history) touch(p);
                    refreshLive();
                }
            }
            if (isTeams() && midJoins < 1 && cc >= startTime + .75 * spanTime) {
                ++midJoins;
                archiveRoute(best);
                joinPrefixes(best, bestScore, min(deadline, cc + .15), wallDeadline);
                nextReturn = -1;
            }
            if (cc >= nextReturn) {
                nextReturn = cpuSec() + 0.80;
                vector<int> route = best;
                perm.swap(route);
                rebuild();
                setReference();
                refreshLive();
                scoreAll();
                stack.clear();
                qh = 0;
                fill(queued.begin(), queued.end(), 0);
                for (int i = N - 1; i > 0; --i) swap(order[i], order[rndi(i + 1)]);
                for (int x : order) push(x);
            }
        }

        // A local optimum: remember it, archive it, then penalise its worst links.
        if (fifoQueue ? qh >= stack.size() : stack.empty()) {
            if (fifoQueue) {
                stack.clear();
                qh = 0;
            }
            ++optima;
            if (cpuSec() >= nextSeen && curC <= B) {
                const double gap =
                    bestScore - (log(max(totalQ + curG, 1e-12)) - (double)curC * invB - 0.002 * curE);
                if (gap > (isTeams() ? .003 : !isRegular() ? .00108 : .005) && gap < 1.0) {
                    nextSeen = cpuSec() + (isTeams() ? .03 : .05);
                    auto& old = seen[seenCursor];
                    if (!old.empty())
                        for (int k = 1; k < N; ++k) --seenVotes[(size_t)old[k] * W + old[k + 1]];
                    for (int k = 1; k < N; ++k) ++seenVotes[(size_t)perm[k] * W + perm[k + 1]];
                    if (!old.empty()) touch(old);
                    old = perm;
                    touch(old);
                    refreshLive();
                    seenCursor = (seenCursor + 1) % (!isRegular() ? 8 : 18);
                }
            }
            const double lossP =
                bestScore - (log(max(totalQ + curG, 1e-12)) - (double)curC * invB - 0.002 * curE);
            // Teams: archive every feasible optimum within .005 of the best (elite archive); otherwise every archiveStride-th optimum
            if (isTeams() ? curC <= B && lossP <= .005 : optima % archiveStride == 0) {
                archiveRoute(perm);
                if (archive.size() >= (size_t)archiveCap * N) {
                    for (size_t i = 1; i < archiveCap / 2; ++i)
                        copy_n(archive.begin() + 2 * i * N, N, archive.begin() + i * N);
                    archive.resize((size_t)(archiveCap / 2) * N);
                    archiveStride *= 2;
                }
            }
            const int choose = max(1, (int)(N /
                                            (isTeams()      ? 64.2262
                                             : !isRegular() ? 136.01333333333332
                                                            : 55.) *
                                            clamp((isTeams() ? .432143 : .7) + (isTeams()      ? 60.
                                                                                : !isRegular() ? 99.
                                                                                               : 36.) *
                                                                                   lossP,
                                                  (isTeams() ? .432143 : .7), (isTeams() ? 1.5054 : 1.5))));
            toPenalize.clear();
            for (int k = 1; k < N; ++k) {
                const double q = linkScore[perm[k]];
                if ((int)toPenalize.size() < choose || q >= toPenalize.back().first) {
                    if ((int)toPenalize.size() == choose) toPenalize.pop_back();
                    const pair<double, int> item(q, k);
                    toPenalize.insert(upper_bound(toPenalize.begin(), toPenalize.end(), item, greater<>()),
                                      item);
                }
            }
            for (int i = 0; i < (int)toPenalize.size(); ++i) {
                const int k = toPenalize[i].second, u = perm[k], v = perm[k + 1];
                const size_t id = (size_t)u * W + v;
                penalty[id] += 1.f;
                workValue[id] = (float)(realValue[id] + penaltyUnit * (bonus(id) - penalty[id]));
                liveEdge[u] = workValue[id];
                scoreLink(u);
                push(u);
                push(v);
            }
            if ((optima & 255) == 0 && abs(invQG0(curG) / lastSlope - 1.0) > (isTeams() ? .009 : .003)) {
                const double inv = 1.0 / max(totalQ + curG, 1e-12);
                lastSlope = inv;
                for (int u = 0; u < N; ++u)
                    for (int v = 0; v < N; ++v)
                        if (u != v) {
                            const size_t id = (size_t)u * W + v;
                            const Link x = at(u, v);
                            realValue[id] = (float)(x.s * inv - 0.002 * x.r);
                            workValue[id] = (float)(realValue[id] + penaltyUnit * (bonus(id) - penalty[id]));
                        }
                refreshLive();
                scoreAll();
            }
            continue;
        }
        ++pops;
        int a_;
        if (fifoQueue) {
            if (qh >= 4096 && 2 * qh >= stack.size()) {
                stack.erase(stack.begin(), stack.begin() + qh);
                qh = 0;
            }
            a_ = stack[qh++];
        } else {
            a_ = stack.back();
            stack.pop_back();
        }
        const int a = a_;
        queued[a] = 0;
        const int u = pos[a];

        // Positions to connect to are filtered by windows and rules before any move is priced.
        Move m;
        budgetRoom = curC <= B ? B - curC : LLONG_MIN;
        const bool loose = (rnd() & 1023) < (!isRegular() ? 7 : 10);
        m.v = loose ? -(isSparse() ? 1.49 : 1.) * penaltyUnit : 1e-12;
        const float outOld = liveEdge[a], inOld = liveEdge[perm[u - 1]];
        const float* rowA = &workValue[(size_t)a * W];
        const int hiN1 = nextBit(tightHi, u + 1), loN1 = nextBit(tightLo, u + 1), loP0 = prevBit(tightLo, u),
                  hiP5 = prevBit(tightHi, u - 5);
        const int hiP1 = prevBit(tightHi, u - 1), loP1 = prevBit(tightLo, u - 1),
                  loN5 = nextBit(tightLo, u + 5), hiN0 = nextBit(tightHi, u);
        // latest predecessor and earliest successor positions: of a, of a outside a block of 5, and of the next agent
        int predA = 0, succA = N + 1, succA2 = N + 1, predFar = 0, succFar = N + 1, predS = 0, succS = N + 1;
        for (int x : pred[a]) {
            const int q = pos[x];
            predA = max(predA, q);
            if (q <= u - 5) predFar = max(predFar, q);
        }
        for (int x : succ[a]) {
            const int q = pos[x];
            succA = min(succA, q);
            if (q >= u + (isTeams() ? 3 : !isRegular() ? 4 : 2)) succA2 = min(succA2, q);
            if (q >= u + 5) succFar = min(succFar, q);
        }
        if (u < N) {
            const int s1 = perm[u + 1];
            for (int x : pred[s1]) predS = max(predS, pos[x]);
            for (int x : succ[s1])
                if (pos[x] >= u + (isTeams() ? 4 : !isRegular() ? 5 : 3)) succS = min(succS, pos[x]);
        }
        const int outB = min(loN1, succA), outD = max(hiP5, predFar), inA = max(hiP1, predA),
                  inC = min(loN5, succFar);
        int outMax = max(hiN1, outB), outMin = min(loP0 - 4, outD + 1), inMin = min(inA, loP1),
            inMax = max(inC - 1, hiN0 + 4);
        if (u < N) {
            const int s1 = perm[u + 1];
            outMax = max(outMax, min(hi[s1], succS - 1));
            outMin = min(outMin, max(predS + 1, lo[s1]));
        }
        inMin = min(inMin, max(predA, lo[a] - 1));
        inMax = max(inMax, min(hi[a] - 1, succA2 - 2));
        // positions worth a move: links out of a (q) and links into a (~q), in the order they are tried
        int go[1100], ng = 0;
        const int *const ps = pos.data(), *const pe = perm.data();
        const float *const lv = liveEdge.data(), *const colA = workValue.data() + a;
        auto addOut = [&](int v) {
            const int q = ps[v];
            const float d = rowA[v];
            go[ng] = q;
            ng += (q <= outMax) & (q >= outMin) & ((d > outOld) | (d > lv[pe[q - 1]]));
        };
        auto addIn = [&](int w) {
            const int q = ps[w];
            const float d = colA[(size_t)w * W];
            go[ng] = ~q;
            ng += (q <= inMax) & (q >= inMin) & ((d > inOld) | (d > lv[w]));
        };
        for (int v : outCands[a]) addOut(v);
        for (int w : inCands[a]) addIn(w);
        for (int v : recordOut[a]) addOut(v);
        for (int w : recordIn[a]) addIn(w);
        for (int off : OFFS) {
            const int q = u + off;
            if (q >= 1 && q <= N) {
                addOut(pe[q]);
                addIn(pe[q]);
            }
        }
        for (int t = 0; t < ng; ++t) {
            const int q = go[t] < 0 ? ~go[t] : go[t];
            if (go[t] >= 0)
                tryConnect(u, q, m, q > u ? q <= hiN1 : q + 5 > loP0, q > u ? q <= outB : q > outD,
                           q > u ? succS > q : predS < q);
            else
                tryConnect(q, u, m, q < u ? q >= inA : q < inC, q < u ? q >= loP1 : q - 5 < hiN0,
                           q < u ? predA <= q : succA2 > q + 1);
        }
        if (u <= (isSparse() ? 80 : 40)) tryConnect(0, u, m);
        if (u > N - (isSparse() ? 80 : 40)) tryConnect(u, N + 1, m);
        if (m.a == 0) continue;
        int touched[8], nt = 0;
        double dG, dE;
        if (m.e == 0) {
            const int A = m.a, Bq = m.b, C = m.c;
            const int p = perm[A - 1], x = perm[A], y = perm[Bq - 1], z = perm[Bq], t = perm[C],
                      h = perm[C + 1];
            const Link n1 = at(p, z), n2 = at(t, x), n3 = at(y, h), o1 = at(p, x), o2 = at(y, z),
                       o3 = at(t, h);
            dG = (double)n1.s + n2.s + n3.s - o1.s - o2.s - o3.s;
            dE = (double)n1.r + n2.r + n3.r - o1.r - o2.r - o3.r;
            touched[nt++] = p;
            touched[nt++] = x;
            touched[nt++] = y;
            touched[nt++] = z;
            touched[nt++] = t;
            touched[nt++] = h;
            applyShift(A, Bq, C);
            tightRange(A, C);
        } else {
            const int A = m.a, Bq = m.b, C = m.c, E2 = m.e;
            const int p = perm[A - 1], x = perm[A], y = perm[Bq], z = perm[Bq + 1], t = perm[C - 1],
                      uu = perm[C], v = perm[E2], h = perm[E2 + 1];
            const Link n1 = at(p, uu), n2 = at(v, z), n3 = at(t, x), n4 = at(y, h);
            const Link o1 = at(p, x), o2 = at(y, z), o3 = at(t, uu), o4 = at(v, h);
            dG = (double)n1.s + n2.s + n3.s + n4.s - o1.s - o2.s - o3.s - o4.s;
            dE = (double)n1.r + n2.r + n3.r + n4.r - o1.r - o2.r - o3.r - o4.r;
            touched[nt++] = p;
            touched[nt++] = x;
            touched[nt++] = y;
            touched[nt++] = z;
            touched[nt++] = t;
            touched[nt++] = uu;
            touched[nt++] = v;
            touched[nt++] = h;
            applySwap(A, Bq, C, E2);
            tightRange(A, E2);
        }
        curG += dG;
        curE += dE;
        curC += m.dc;
        int bestTail = -1;
        float bestLink = -1e9f;
        for (int i = 0; i < nt; ++i) {
            const int x = touched[i];
            if (x < N) {
                liveEdge[x] = guidedAt(x, perm[pos[x] + 1]);
                scoreLink(x);
                if (!(i & 1) && pos[x] < N && liveEdge[x] > bestLink) {
                    bestLink = liveEdge[x];
                    bestTail = x;
                }
            }
        }
        const int bestHead = bestTail >= 0 ? perm[pos[bestTail] + 1] : -1;
        for (int i = 0; i < nt; ++i) {
            const int x = touched[i];
            if (!((x == bestTail && !(i & 1)) || (x == bestHead && (i & 1)))) push(x);
        }
        push(a);
        if (curC <= B) {
            const double ts = log(max(totalQ + curG, 1e-12)) - (double)curC * invB - 0.002 * curE;
            if (ts > bestScore) {
                bestScore = ts;
                best = perm;
                setReference();
                refreshLive();
                nextReturn = cpuSec() + 0.80;
            }
        }
    }
}

// ========================================================================================================
// Beam search guided by a relaxed model
// ========================================================================================================
// A state is the set of unvisited agents plus the last one. States with equal set and last agent are merged, as in the
// Held-Karp dynamic programme. What the unvisited agents are still worth comes from a relaxed model:
//
//   - Drop the rule that each agent is used exactly once and ask for it only on average.
//   - Routes then form a Markov chain over the slots with weight exp(value / T), where the value is the sum of link
//     values, slot costs and one price per agent.
//   - Forward and backward sums give the probability of every agent in every slot; the prices are fitted until every
//     agent is expected once.
//
// The model is refitted every refitEvery slots to the agents that the surviving states still need.
struct alignas(64) AgentSet {
    uint64_t u[8];

    AgentSet() {}
};

// A layer's bitsets keep sw words (2, 3, 4 or 8): sel[] in ascending order; pos[w] is a word's place or -1 when every state
// of the layer has the same word t[w].
struct SetLayout {
    int sw;
    int8_t sel[8], pos[8];
    uint64_t t[8];

    void full() {
        sw = 8;
        for (int w = 0; w < 8; ++w) sel[w] = pos[w] = (int8_t)w, t[w] = 0;
    }

    void make(const uint64_t* vary, const uint64_t* same) {
        int c = 0;
        for (int w = 0; w < 8; ++w) c += vary[w] != 0;
        if (c > 4) {
            full();
            return;
        }
        sw = max(c, 2);
        for (int w = 0, e = 0; w < 8; ++w) {
            t[w] = same[w];
            if (vary[w] || (c < sw && ++c)) {
                sel[e] = (int8_t)w;
                pos[w] = (int8_t)e;
                ++e;
            } else
                pos[w] = -1;
        }
    }

    void get(const uint64_t* p, uint64_t* o) const {
        if (sw == 8) {
            for (int w = 0; w < 8; ++w) o[w] = p[w];
            return;
        }
        for (int w = 0; w < 8; ++w) o[w] = t[w];
        for (int e = 0; e < sw; ++e) o[sel[e]] = p[e];
    }
};

// g: value of the prefix (links and slot costs), pen: charges for lost partners, h: hash of the set.
struct BeamState {
    float g, pen;
    uint32_t h;

    BeamState() {}
};

// A child before it is built. f: ranking key, step: parent index * 512 + label of the new agent.
struct Candidate {
    float f, g, pen;
    uint32_t step, h;
};

// A possible next agent. v: its part of the ranking key, g: its part of the prefix value.
struct Successor {
    float v, g;
    int y, restore;
};

struct PartnerShares {
    float mass, spare, rate[4], alone[4];
    int16_t rest;
    uint8_t w[4], b[4];
    int16_t p[4];
}; // share of an agent's links that is always there + its main partners (1/256)

struct PartnerRef {
    uint16_t a;
    int16_t p;
};

struct PrecRule {
    uint64_t m;
    int w;
};

// Each partner charge is a function of four membership bits, with prices fixed until the next model fit.
struct Charge {
    uint16_t job[4];
    float cost[16];
    float odd[8], priorLoss[8];
};

#pragma GCC push_options
#pragma GCC target("avx2")
#pragma GCC optimize("no-associative-math")

// 32 states a pass. A table of 16 values becomes int16 and is looked up by two byte shuffles
static void split16(float v, uint8_t (*t)[16], int m) {
    const int z = (int)lrintf(v);
    t[0][m] = (uint8_t)z;
    t[1][m] = (uint8_t)(z >> 8);
}

static inline __attribute__((always_inline)) void
lookup16(const uint8_t (*t)[16], __m256i ix, __m256i& a,
         __m256i& b) { // states 0-7, 16-23 in a; 8-15, 24-31 in b
    const __m256i lo = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)t[0])),
                                           ix),
                  hi = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)t[1])),
                                           ix);
    a = _mm256_unpacklo_epi8(lo, hi);
    b = _mm256_unpackhi_epi8(lo, hi);
}

// col[b] = byte b of 32 rows of sb bytes; a short block (c rows) is padded with its last row
static inline __attribute__((always_inline)) void transpose32(const uint8_t* p, int sb, int c, __m256i* col) {
    static uint8_t pad[2048];
    if (c < 32) {
        for (int i = 0; i < 32; ++i) memcpy(pad + i * sb, p + min(i, c - 1) * sb, sb);
        p = pad;
    }
    __m256i y[16];
    for (int h = 0; h < sb; h += 16, p += 16, col += 16) {
        const uint8_t* q = p;
        for (int i = 0; i < 16; ++i, q += sb)
            col[i] = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i*)q)),
                                             _mm_loadu_si128((const __m128i*)(q + 16 * sb)), 1);
        for (int r = 0; r < 2; ++r) {
            for (int i = 0; i < 8; ++i) {
                y[2 * i] = _mm256_unpacklo_epi8(col[i], col[i + 8]);
                y[2 * i + 1] = _mm256_unpackhi_epi8(col[i], col[i + 8]);
            }
            for (int i = 0; i < 8; ++i) {
                col[2 * i] = _mm256_unpacklo_epi8(y[i], y[i + 8]);
                col[2 * i + 1] = _mm256_unpackhi_epi8(y[i], y[i + 8]);
            }
        }
    }
}

static inline __attribute__((always_inline)) void
store32(const __m256i* w, float unit,
        float* out) { // w: states 0-3,16-19 | 4-7,20-23 | 8-11,24-27 | 12-15,28-31
    const __m256 u = _mm256_set1_ps(unit);
    for (int i = 0; i < 2; ++i) {
        _mm256_storeu_ps(
            out + 8 * i,
            _mm256_mul_ps(u, _mm256_cvtepi32_ps(_mm256_permute2x128_si256(w[2 * i], w[2 * i + 1], 0x20))));
        _mm256_storeu_ps(
            out + 8 * i + 16,
            _mm256_mul_ps(u, _mm256_cvtepi32_ps(_mm256_permute2x128_si256(w[2 * i], w[2 * i + 1], 0x31))));
    }
}

static inline __attribute__((always_inline)) void accumulate32(__m256i* w, __m256i a0, __m256i a1, __m256i b0,
                                                               __m256i b1) {
    const __m256i one = _mm256_set1_epi16(1);
    w[0] = _mm256_add_epi32(w[0], _mm256_madd_epi16(_mm256_unpacklo_epi16(a0, b0), one));
    w[1] = _mm256_add_epi32(w[1], _mm256_madd_epi16(_mm256_unpackhi_epi16(a0, b0), one));
    w[2] = _mm256_add_epi32(w[2], _mm256_madd_epi16(_mm256_unpacklo_epi16(a1, b1), one));
    w[3] = _mm256_add_epi32(w[3], _mm256_madd_epi16(_mm256_unpackhi_epi16(a1, b1), one));
}

// sum of o over the unvisited agents, over the bytes ab[] of the set in which the states differ
static uint8_t tab32[66][2][2][16];
static int ab32[66], na32;
static float un32;

static void buildSumTables(const int* ab, int na, const float* o) { // tables for one price vector
    auto& tab = tab32;
    static float nib[66][2][16];
    float big = 1e-9f;
    for (int b = 0; b < na; ++b) {
        float lim = 0;
        for (int h = 0; h < 2; ++h) {
            float hi = 0;
            for (int m = 0; m < 16; ++m) {
                float v = 0;
                for (int i = 0; i < 4; ++i)
                    if (m >> i & 1) v += o[8 * b + 4 * h + i];
                nib[b][h][m] = v;
                hi = max(hi, fabsf(v));
            }
            lim += hi;
        }
        big = max(big, lim);
    }
    for (int b = 0; b <= na; ++b)
        for (int h = 0; h < 2; ++h)
            for (int m = 0; m < 16; ++m) split16(b < na ? nib[b][h][m] * (32000.f / big) : 0.f, tab[b][h], m);
    na32 = na;
    un32 = big / 32000.f;
    for (int b = 0; b <= na; ++b) ab32[b] = na ? ab[min(b, na - 1)] : 0;
}

// sums of the states a .. e - 1 of ns, 32 at a time; returns the first state not done yet
__attribute__((noinline)) static int sumOverSets(const uint8_t* x, int sb, int a, int e, int ns, float* out) {
    const __m256i low = _mm256_set1_epi8(15);
    for (; a < e; a += 32) {
        const int s = a;
        const int c = min(32, ns - s);
        __m256i col[64], w[4] = {}, v[2][2];
        float r[32];
        transpose32(x + (size_t)s * sb, sb, c, col);
        for (int b = 0; b < na32; b += 2) {
            for (int e = 0; e < 2; ++e) {
                const __m256i z = col[ab32[b + e]];
                __m256i a0, a1, b0, b1;
                lookup16(tab32[b + e][0], _mm256_and_si256(z, low), a0, a1);
                lookup16(tab32[b + e][1], _mm256_and_si256(_mm256_srli_epi16(z, 4), low), b0, b1);
                v[e][0] = _mm256_add_epi16(a0, b0);
                v[e][1] = _mm256_add_epi16(a1, b1);
            }
            accumulate32(w, v[0][0], v[0][1], v[1][0], v[1][1]);
        }
        store32(w, un32, r);
        copy_n(r, c, out + s);
    }
    return min(a, ns);
}

// The 24 best successors by link value z + slot part t, best first. off: how far below the best the last one was
__attribute__((noinline)) static int bestSuccessors(const float* z, const float* t, const vector<int>& sg,
                                                    float& off, int* o) {
    static float v[520], r[520];
    static int id[520];
    const __m256 none = _mm256_set1_ps(-1e9f);
    __m256 m = none;
    int all = 0;
    for (size_t q = 0; q < sg.size(); q += 2)
        for (int j = sg[q]; j < sg[q + 1]; j += 8) {
            const __m256 a = _mm256_loadu_ps(z + j),
                         b = _mm256_blendv_ps(none, _mm256_add_ps(a, _mm256_loadu_ps(t + j)),
                                              _mm256_cmp_ps(a, _mm256_set1_ps(-5.f), _CMP_GT_OQ));
            _mm256_storeu_ps(v + j, b);
            m = _mm256_max_ps(m, b);
            all +=
                __builtin_popcount(_mm256_movemask_ps(_mm256_cmp_ps(b, _mm256_set1_ps(-1e8f), _CMP_GT_OQ)));
        }
    float w[8], top = -1e9f;
    _mm256_storeu_ps(w, m);
    for (float x : w) top = max(top, x);
    if (all > 24)
        all = 24;
    else
        off = 1e7f;
    int c;
    for (;; off *= 1.3f) {
        const __m256 lim = _mm256_set1_ps(max(-1e8f, top - off));
        c = 0;
        for (size_t q = 0; q < sg.size(); q += 2)
            for (int j = sg[q]; j < sg[q + 1]; j += 8)
                for (int b = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(v + j), lim, _CMP_GT_OQ)); b;
                     b &= b - 1) {
                    const int i = j + __builtin_ctz(b);
                    r[c] = v[i];
                    id[c++] = i;
                }
        if (c >= all) break;
    }
    for (int i = c; i & 7; ++i) r[i] = -2e9f;
    for (int i = 0; i < c; ++i) { // rank by counting
        const __m256 a = _mm256_set1_ps(r[i]);
        int k = 0;
        for (int b = 0; b < c; b += 8) {
            const __m256 y = _mm256_loadu_ps(r + b);
            const int g = _mm256_movemask_ps(_mm256_cmp_ps(y, a, _CMP_GT_OQ)),
                      e = _mm256_movemask_ps(_mm256_cmp_ps(y, a, _CMP_GE_OQ)),
                      l = i >= b + 8 ? 255
                          : i < b    ? 0
                                     : (1 << (i - b)) - 1;
            k += __builtin_popcount((e & l) | (g & ~l));
        }
        if (k < all) o[k] = id[i];
    }
    off = all == 24 ? 1.06f * (top - v[o[23]]) + 1e-9f : 1e-3f;
    return all;
}

// Rewrite the sets after a change of labels. The first nv labels are the old labels by[]: the ns sets become rows of S words (S <= L.sw), in place; same = bits every state holds
__attribute__((noinline)) static void relabel(uint64_t* u, const SetLayout& L, int S, int ns, const int* by,
                                              int nv, const uint8_t* same) {
    for (int s = 0; s < ns; s += 32) {
        const int c = min(32, ns - s);
        __m256i col[64], nw[32], out[32];
        transpose32((const uint8_t*)(u + (size_t)s * L.sw), 8 * L.sw, c, col);
        for (int b = 0; b < 32; ++b) nw[b] = _mm256_set1_epi8((char)same[b]);
        for (int j = 0; j < nv; ++j) {
            const int i = by[j];
            const __m256i b = _mm256_set1_epi8((char)(1 << (i & 7)));
            nw[j >> 3] = _mm256_or_si256(
                nw[j >> 3],
                _mm256_and_si256(
                    _mm256_cmpeq_epi8(_mm256_and_si256(col[L.pos[i >> 6] * 8 + (i >> 3 & 7)], b), b),
                    _mm256_set1_epi8((char)(1 << (j & 7)))));
        }
        transpose32((const uint8_t*)nw, 32, 32, out);
        for (int i = 0; i < c; ++i) memcpy(u + (size_t)(s + i) * S, out + i, 8 * S);
    }
}

// The expansion of a run of states with the same last agent, 16 at a time. Charges are int16 in units of AT/256.
struct LostCharge {
    int16_t c[8];
    uint16_t w[4], b[4];
}; // a lost partner's charge by the presence of three agents; byte offsets of the four agents' membership row and bit

struct OwnCharge {
    int16_t c[16];
    uint16_t w[4], b[4];
}; // an agent's own charge; c[8 + i] is the step from c[i] when the fourth partner is there

struct PackedRule {
    uint32_t m, w;
};

struct Expander {
    alignas(32) char W[1024];         // membership rows: 16 states' words of 16 bits, row = agent / 16
    alignas(32) int16_t bitv[16][16]; // 1 << b in every lane
    alignas(32) int16_t delta[512][16];
    alignas(32) int16_t qb[512 + 32];
    alignas(32) uint16_t ord[512 + 32];
    alignas(32) int16_t q0[512 + 32];
    uint8_t key[512 + 32];
    uint16_t cs[512 * 24 + 16], ct[512 * 24 + 16];
    int16_t cq[512 * 24 + 16];
    alignas(16) uint8_t pack[256][16]; // moves the 16-bit lanes of a mask to the front
    vector<OwnCharge> in, out;
    vector<LostCharge> li, lo;
    vector<PackedRule> rule;
    vector<int> ruleAt;
    vector<float> outMax;
    float unit = 1;

    Expander() {
        for (int b = 0; b < 16; ++b)
            for (int i = 0; i < 16; ++i) bitv[b][i] = (int16_t)(1u << b);
        for (int m = 0; m < 256; ++m) {
            int c = 0;
            for (int i = 0; i < 8; ++i)
                if (m >> i & 1) {
                    pack[m][2 * c] = (uint8_t)(2 * i);
                    pack[m][2 * c + 1] = (uint8_t)(2 * i + 1);
                    ++c;
                }
            for (; c < 8; ++c) pack[m][2 * c] = pack[m][2 * c + 1] = 128;
        }
    }

    void put(int a, uint16_t& w, uint16_t& b) {
        w = (uint16_t)((a >> 4) * 32);
        b = (uint16_t)((a & 15) * 32);
    }

    int16_t q(float x) const { return (int16_t)lrintf(max(-32000.f, min(32000.f, x / unit))); }

    void rules(const vector<int>& at, const vector<PrecRule>& r, int n) {
        ruleAt.assign(n + 1, 0);
        rule.clear();
        for (int y = 0; y < n; ++y) {
            ruleAt[y] = (int)rule.size();
            for (int j = at[y]; j < at[y + 1]; ++j)
                for (int p = 0; p < 4; ++p)
                    if (const uint32_t m = (uint32_t)(r[j].m >> 16 * p) & 65535u)
                        rule.push_back({m * 65537u, (uint32_t)(4 * r[j].w + p) * 32});
        }
        ruleAt[n] = (int)rule.size();
    }

    void prices(float AT, const vector<Charge>& in_, const vector<Charge>& out_, const vector<Charge>& li_,
                const vector<Charge>& lo_) {
        unit = AT / 256.f;
        auto own = [&](const vector<Charge>& v, vector<OwnCharge>& o) {
            o.resize(v.size());
            for (size_t j = 0; j < v.size(); ++j) {
                for (int i = 0; i < 8; ++i) {
                    o[j].c[i] = q(v[j].cost[i]);
                    o[j].c[8 + i] = (int16_t)(q(v[j].cost[8 + i]) - o[j].c[i]);
                }
                for (int p = 0; p < 4; ++p) put(v[j].job[p], o[j].w[p], o[j].b[p]);
            }
        };
        own(in_, in);
        own(out_, out);
        outMax.resize(out_.size());
        for (size_t j = 0; j < out_.size(); ++j) outMax[j] = *max_element(out_[j].cost, out_[j].cost + 16);
        li.resize(li_.size());
        lo.resize(lo_.size());
        for (size_t t = 0; t < li_.size(); ++t) {
            for (int i = 0; i < 8; ++i) li[t].c[i] = q(li_[t].odd[i]);
            for (int p = 0; p < 4; ++p) put(li_[t].job[p], li[t].w[p], li[t].b[p]);
        }
        for (size_t t = 0; t < lo_.size(); ++t) {
            for (int i = 0; i < 8; ++i) lo[t].c[i] = q(lo_[t].odd[i] - lo_[t].priorLoss[i]);
            for (int p = 0; p < 4; ++p) put(lo_[t].job[p], lo[t].w[p], lo[t].b[p]);
        }
    }

    void layer(const SetLayout& L) { // rows of the words that every state of the layer shares
        if (L.sw < 8)
            for (int w = 0; w < 8; ++w)
                if (L.pos[w] < 0)
                    for (int p = 0; p < 4; ++p)
                        _mm256_store_si256((__m256i*)(W + (4 * w + p) * 32),
                                           _mm256_set1_epi16((short)(L.t[w] >> 16 * p)));
    }

    __m256i has(uint16_t w, uint16_t b) const {
        const __m256i z = _mm256_load_si256((const __m256i*)((const char*)bitv + b));
        return _mm256_cmpeq_epi16(_mm256_and_si256(_mm256_load_si256((const __m256i*)(W + w)), z), z);
    }

    __m256i loss(const LostCharge& r) const {
        const __m256i a =
            _mm256_or_si256(_mm256_or_si256(_mm256_and_si256(has(r.w[1], r.b[1]), _mm256_set1_epi16(0x202)),
                                            _mm256_and_si256(has(r.w[2], r.b[2]), _mm256_set1_epi16(0x404))),
                            _mm256_or_si256(_mm256_and_si256(has(r.w[3], r.b[3]), _mm256_set1_epi16(0x808)),
                                            _mm256_set1_epi16(0x100)));
        return _mm256_and_si256(
            _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)r.c)), a),
            has(r.w[0], r.b[0]));
    }

    __m256i own(const OwnCharge& r, int restore) const {
        const __m256i a =
            _mm256_or_si256(_mm256_or_si256(_mm256_and_si256(has(r.w[0], r.b[0]), _mm256_set1_epi16(0x202)),
                                            _mm256_and_si256(has(r.w[1], r.b[1]), _mm256_set1_epi16(0x404))),
                            _mm256_or_si256(_mm256_and_si256(has(r.w[2], r.b[2]), _mm256_set1_epi16(0x808)),
                                            _mm256_set1_epi16((short)(0x100 + (restore & 7) * 0x202))));
        __m256i top = has(r.w[3], r.b[3]);
        if (restore & 8) top = _mm256_set1_epi16(-1);
        const __m256i base = _mm256_shuffle_epi8(
                          _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)r.c)), a),
                      step = _mm256_shuffle_epi8(
                          _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)(r.c + 8))), a);
        return _mm256_add_epi16(base, _mm256_and_si256(step, top));
    }

    // membership rows of 16 states: their words e .. e + K - 1 (64 bits each)
    template <int K>
    void load(const uint64_t* set, int sw, const uint16_t* o, int e, const int8_t* sel) {
        __m256i x[8], t[8], u[8];
        for (int h = 0; h < K; h += 2) {
            for (int i = 0; i < 8; ++i)
                x[i] = _mm256_inserti128_si256(
                    _mm256_castsi128_si256(
                        _mm_loadu_si128((const __m128i*)(set + (size_t)o[i] * sw + e + h))),
                    _mm_loadu_si128((const __m128i*)(set + (size_t)o[i + 8] * sw + e + h)), 1);
            for (int i = 0; i < 4; ++i) {
                t[i] = _mm256_unpacklo_epi16(x[2 * i], x[2 * i + 1]);
                t[i + 4] = _mm256_unpackhi_epi16(x[2 * i], x[2 * i + 1]);
            }
            for (int i = 0; i < 8; i += 4)
                for (int j = 0; j < 2; ++j) {
                    u[i + j] =
                        j ? _mm256_unpackhi_epi32(t[i], t[i + 1]) : _mm256_unpacklo_epi32(t[i], t[i + 1]);
                    u[i + j + 2] = j ? _mm256_unpackhi_epi32(t[i + 2], t[i + 3])
                                     : _mm256_unpacklo_epi32(t[i + 2], t[i + 3]);
                }
            char* const w0 = W + 128 * sel[e + h];
            _mm256_store_si256((__m256i*)w0, _mm256_unpacklo_epi64(u[0], u[2]));
            _mm256_store_si256((__m256i*)(w0 + 32), _mm256_unpackhi_epi64(u[0], u[2]));
            _mm256_store_si256((__m256i*)(w0 + 64), _mm256_unpacklo_epi64(u[1], u[3]));
            _mm256_store_si256((__m256i*)(w0 + 96), _mm256_unpackhi_epi64(u[1], u[3]));
            if (h + 1 == K) break;
            char* const w1 = W + 128 * sel[e + h + 1];
            _mm256_store_si256((__m256i*)w1, _mm256_unpacklo_epi64(u[4], u[6]));
            _mm256_store_si256((__m256i*)(w1 + 32), _mm256_unpackhi_epi64(u[4], u[6]));
            _mm256_store_si256((__m256i*)(w1 + 64), _mm256_unpacklo_epi64(u[5], u[7]));
            _mm256_store_si256((__m256i*)(w1 + 96), _mm256_unpackhi_epi64(u[5], u[7]));
        }
    }

    // children above thr of the states s0 .. s1 - 1 (at most 512, all with last agent x), appended at r; skip marks states to leave out
    __attribute__((noinline)) Candidate* run(const uint64_t* sets, const SetLayout& L, const BeamState* st,
                                             const float* base, int s0, int s1, int x, const char* skip,
                                             float thr, const Successor* cand, int count, const int* ri,
                                             const int* ro, const uint32_t* zob, Candidate* r) {
        if (!count) return r;
        const int ns = s1 - s0;
        const float v0 = cand[0].v, qs = 1.f / unit;
        const __m256i zero = _mm256_setzero_si256(), slack = _mm256_set1_epi16(514);
        alignas(32) int16_t dv[32];
        float cv[24], cg[24];
        uint32_t cy[24];
        uint32_t cz[24];
        for (int t = 0; t < 32; ++t)
            dv[t] = t < count ? (int16_t)max(-32000.f, (cand[t].v - v0) * qs) : -32768;
        for (int t = 0; t < count; ++t) {
            cv[t] = cand[t].v;
            cg[t] = cand[t].g;
            cy[t] = (uint32_t)cand[t].y;
            cz[t] = zob[cand[t].y];
        }
        // the states by value (128 buckets of AT/2), so that the lanes of a group need about the same number of successors
        {
            const __m256 a = _mm256_set1_ps(v0 - thr), b = _mm256_set1_ps(qs), lo = _mm256_set1_ps(-32000.f),
                         hi = _mm256_set1_ps(32000.f);
            const __m256i off = _mm256_set1_epi16((short)(514 + q(outMax[x]))), top = _mm256_set1_epi16(127);
            for (int i = 0; i < ns; i += 16) {
                const __m256 u = _mm256_min_ps(
                                 hi,
                                 _mm256_max_ps(
                                     lo, _mm256_mul_ps(_mm256_add_ps(_mm256_loadu_ps(base + s0 + i), a), b))),
                             v = _mm256_min_ps(
                                 hi, _mm256_max_ps(
                                         lo, _mm256_mul_ps(
                                                 _mm256_add_ps(_mm256_loadu_ps(base + s0 + i + 8), a), b)));
                const __m256i z = _mm256_permute4x64_epi64(
                    _mm256_packs_epi32(_mm256_cvtps_epi32(u), _mm256_cvtps_epi32(v)), 0xD8);
                _mm256_store_si256((__m256i*)(q0 + i), z);
                const __m256i k = _mm256_sub_epi16(
                    top, _mm256_min_epi16(
                             top, _mm256_max_epi16(zero, _mm256_srai_epi16(_mm256_adds_epi16(z, off), 7))));
                _mm_storeu_si128((__m128i*)(key + i),
                                 _mm_packus_epi16(_mm256_castsi256_si128(k), _mm256_extracti128_si256(k, 1)));
            }
        }
        int m = ns;
        if (skip)
            for (int i = 0; i < ns; ++i)
                if (skip[i]) {
                    key[i] = 127;
                    q0[i] = -32000;
                }
        uint16_t at[129] = {};
        for (int i = 0; i < ns; ++i) ++at[key[i] + 1];
        for (int k = 0; k < 128; ++k) at[k + 1] = (uint16_t)(at[k + 1] + at[k]);
        for (int i = 0; i < ns; ++i) {
            const int z = at[key[i]]++;
            ord[z] = (uint16_t)i;
            qb[z] = q0[i];
        }
        for (int z = m; z & 15; ++z) {
            ord[z] = ord[m - 1];
            qb[z] = -32000;
        }
        const uint64_t* const set = sets + (size_t)s0 * L.sw;
        int c = 0; // survivors: state, charge, successor
        for (int g = 0; g < m; g += 16) {
            if (L.sw == 2)
                load<2>(set, 2, ord + g, 0, L.sel);
            else if (L.sw == 3)
                load<3>(set, 3, ord + g, 0, L.sel);
            else
                load<4>(set, L.sw, ord + g, 0, L.sel);
            if (L.sw == 8) load<4>(set, 8, ord + g, 4, L.sel);
            const __m256i raw0 = own(out[x], 0);
            __m256i crit = zero;
            for (int t = ri[x]; t < ri[x + 1]; ++t) {
                const __m256i v = loss(li[t]);
                crit = _mm256_add_epi16(crit, v);
                _mm256_store_si256((__m256i*)((char*)delta + 16 * li[t].w[0] + li[t].b[0]), v);
            }
            const __m256i charge = _mm256_sub_epi16(raw0, crit),
                          b0 = _mm256_load_si256((const __m256i*)(qb + g));
            const __m256i bp = _mm256_adds_epi16(b0, charge), bpS = _mm256_adds_epi16(bp, slack),
                          first = _mm256_adds_epi16(_mm256_adds_epi16(b0, raw0), slack);
            // successors within reach of the best lane, then the lanes that may take each of them
            const __m256i rch0 =
                _mm256_xor_si256(bpS, _mm256_set1_epi16(32767)); // smallest as unsigned where bpS is largest
            const int reach = 32767 - (int)(uint16_t)_mm_extract_epi16(
                                          _mm_minpos_epu16(_mm_min_epu16(_mm256_castsi256_si128(rch0),
                                                                         _mm256_extracti128_si256(rch0, 1))),
                                          0);
            const __m256i lim = _mm256_set1_epi16((short)max(-32767, -reach));
            const int T = __builtin_popcount((unsigned)_mm256_movemask_epi8(
                _mm256_packs_epi16(_mm256_cmpgt_epi16(_mm256_load_si256((const __m256i*)dv), lim),
                                   _mm256_cmpgt_epi16(_mm256_load_si256((const __m256i*)(dv + 16)), lim))));
            unsigned some = 0;
            __m256i started = zero, may[24];
            for (int t = 0; t < T; ++t) {
                const __m256i v = _mm256_set1_epi16(dv[t]);
                const unsigned y = cy[t];
                __m256i forbid = zero;
                for (int j = ruleAt[y]; j < ruleAt[y + 1]; ++j)
                    forbid = _mm256_or_si256(
                        forbid, _mm256_and_si256(_mm256_load_si256((const __m256i*)(W + rule[j].w)),
                                                 _mm256_set1_epi32((int)rule[j].m)));
                const __m256i ok = _mm256_and_si256(
                    _mm256_and_si256(
                        _mm256_cmpgt_epi16(_mm256_adds_epi16(bpS, v), zero),
                        _mm256_or_si256(started, _mm256_cmpgt_epi16(_mm256_adds_epi16(first, v), zero))),
                    _mm256_and_si256(has((uint16_t)((y >> 4) * 32), (uint16_t)((y & 15) * 32)),
                                     _mm256_cmpeq_epi16(forbid, zero)));
                started = _mm256_or_si256(started, ok);
                may[t] = ok;
                some |= (unsigned)!_mm256_testz_si256(ok, ok) << t;
            }
            const __m256i who = _mm256_load_si256((const __m256i*)(ord + g));
            for (; some; some &= some - 1) {
                const int t = __builtin_ctz(some);
                const unsigned y = cy[t];
                const __m256i fv = _mm256_adds_epi16(bp, _mm256_set1_epi16(dv[t]));
                __m256i o = own(in[y], cand[t].restore);
                if (cand[t].restore) o = _mm256_add_epi16(o, _mm256_load_si256((const __m256i*)delta[y]));
                __m256i ok = _mm256_and_si256(may[t], _mm256_cmpgt_epi16(_mm256_adds_epi16(fv, o), zero));
                if (_mm256_testz_si256(ok, ok)) continue;
                for (int j = ro[y]; j < ro[y + 1]; ++j) o = _mm256_sub_epi16(o, loss(lo[j]));
                ok = _mm256_and_si256(ok, _mm256_cmpgt_epi16(_mm256_adds_epi16(fv, o), zero));
                const __m256i sum = _mm256_add_epi16(charge, o);
                const unsigned z = (unsigned)_mm_movemask_epi8(
                    _mm_packs_epi16(_mm256_castsi256_si128(ok), _mm256_extracti128_si256(ok, 1)));
                const __m128i tt = _mm_set1_epi16((short)t);
                const __m128i p0 = _mm_load_si128((const __m128i*)pack[z & 255]),
                              p1 = _mm_load_si128((const __m128i*)pack[z >> 8]);
                _mm_storeu_si128((__m128i*)(cs + c), _mm_shuffle_epi8(_mm256_castsi256_si128(who), p0));
                _mm_storeu_si128((__m128i*)(cq + c), _mm_shuffle_epi8(_mm256_castsi256_si128(sum), p0));
                _mm_storeu_si128((__m128i*)(ct + c), tt);
                c += __builtin_popcount(z & 255);
                _mm_storeu_si128((__m128i*)(cs + c), _mm_shuffle_epi8(_mm256_extracti128_si256(who, 1), p1));
                _mm_storeu_si128((__m128i*)(cq + c), _mm_shuffle_epi8(_mm256_extracti128_si256(sum, 1), p1));
                _mm_storeu_si128((__m128i*)(ct + c), tt);
                c += __builtin_popcount(z >> 8);
            }
        }
        const float un = unit;
        for (int j = 0; j < c; ++j) {
            const int s = s0 + cs[j], t = ct[j];
            const BeamState& p = st[s];
            const float e = un * (float)cq[j];
            r[j].f = base[s] + cv[t] + e;
            r[j].g = p.g + cg[t];
            r[j].pen = p.pen - e;
            r[j].step = (uint32_t)s << 9 | cy[t];
            r[j].h = p.h ^ cz[t];
        }
        return r + c;
    }
};

struct RefreshItem {
    uint8_t t[2][16];
    uint16_t p[4], j;
}; // an agent's charge table, the mask slots of its partners and its own

// Every state's partner charges from scratch, after a refit has changed the prices.
static void refreshCharges(const uint64_t* us, const SetLayout& L, BeamState* states, const uint16_t* last,
                           int count, const vector<int>& jIn, const vector<int>& jOut, const Charge* in,
                           const Charge* out, int n, float unit) {
    static __m256i
        M[1028]; // slot: which of 32 states hold the agent; slot + 514: the last agent counts as held
    vector<RefreshItem> job;
    vector<int> need(1, n);
    int slot[513] = {};
    auto at = [&](int a) {
        if (!slot[a] && a != n) slot[a] = (int)need.size(), need.push_back(a);
        return slot[a];
    };
    for (int side = 2; side--;)
        for (int j : side ? jOut : jIn) {
            const Charge& r = side ? out[j] : in[j];
            RefreshItem q;
            for (int m = 0; m < 16; ++m) split16(r.cost[m] / unit, q.t, m);
            for (int p = 0; p < 4; ++p) q.p[p] = (uint16_t)(at(r.job[p]) + (side ? 0 : 514));
            q.j = (uint16_t)at(j);
            job.push_back(q);
        }
    M[0] = M[514] = _mm256_setzero_si256();
    const __m256i b0 = _mm256_set1_epi8(1), b1 = _mm256_set1_epi8(2), b2 = _mm256_set1_epi8(4),
                  b3 = _mm256_set1_epi8(8), b7 = _mm256_set1_epi8((char)128);
    for (int s = 0; s < count; s += 32) {
        const int c = min(32, count - s);
        __m256i col[64], w[4] = {}, t0 = _mm256_setzero_si256(), t1 = t0, h0 = t0, h1 = t0;
        float sum[32];
        int left = 7, odd = 0;
        transpose32((const uint8_t*)(us + (size_t)s * L.sw), 8 * L.sw, c, col);
        for (size_t z = 1; z < need.size(); ++z) {
            const int a = need[z], f = L.pos[a >> 6];
            const __m256i b = _mm256_set1_epi8((char)(1 << (a & 7)));
            M[z] = M[z + 514] = _mm256_cmpeq_epi8(
                _mm256_and_si256(
                    f < 0 ? _mm256_set1_epi8((char)(L.t[a >> 6] >> (a & 56))) : col[f * 8 + (a >> 3 & 7)], b),
                b);
        }
        for (int i = 0; i < c; ++i)
            if (const int z = slot[last[s + i]]) ((uint8_t*)&M[z + 514])[i] = 255;
        auto flush = [&]() {
            if (odd ^= 1)
                h0 = t0, h1 = t1;
            else
                accumulate32(w, h0, h1, t0, t1);
            t0 = t1 = _mm256_setzero_si256();
            left = 7;
        };
        for (const RefreshItem& q : job) {
            const __m256i ix = _mm256_or_si256(
                _mm256_or_si256(
                    _mm256_or_si256(_mm256_and_si256(M[q.p[0]], b0), _mm256_and_si256(M[q.p[1]], b1)),
                    _mm256_or_si256(_mm256_and_si256(M[q.p[2]], b2), _mm256_and_si256(M[q.p[3]], b3))),
                _mm256_andnot_si256(M[q.j], b7));
            __m256i a, b;
            lookup16(q.t, ix, a, b);
            t0 = _mm256_add_epi16(t0, a);
            t1 = _mm256_add_epi16(t1, b);
            if (!--left) flush();
        }
        flush();
        if (odd) flush();
        store32(w, unit, sum);
        for (int i = 0; i < c; ++i) {
            const Charge& r = out[last[s + i]];
            int m = 0;
            for (int p = 0; p < 4; ++p) {
                const int a = r.job[p], f = L.pos[a >> 6];
                m |= int((f < 0 ? L.t[a >> 6] : us[(size_t)(s + i) * L.sw + f]) >> (a & 63) & 1) << p;
            }
            states[s + i].pen = r.cost[m] + sum[i];
        }
    }
}

// Keep the best candidate per (set, last agent), moved to the front. Returns their number. top, low: best and worst key
__attribute__((noinline)) static size_t mergeDuplicates(Candidate* cd, size_t ncd, vector<uint32_t>& ht,
                                                        float& top, float& low) {
    size_t cap = 1024, m = 0;
    while (cap < ncd * 5 / 4) cap *= 2;
    ht.assign(cap + 16, 0);
    uint32_t* const t = ht.data() + (-(uintptr_t)ht.data() / 4 &
                                     15); // groups of eight entries: index + 1 and twelve bits of the hash
    auto at = [&](const Candidate& c) {
        return (size_t)(c.h ^ ((c.step & 511) * 0x9e3779b9U)) & (cap - 8);
    };
    for (size_t q = 0; q < ncd; ++q) {
        if (q + 16 < ncd) __builtin_prefetch(t + at(cd[q + 16]));
        const Candidate c = cd[q];
        top = max(top, c.f);
        low = min(low, c.f);
        const uint32_t tag = (c.h >> 20 | 2048) << 20;
        for (size_t z = at(c);; z = (z + 8) & (cap - 1)) {
            const __m256i g = _mm256_loadu_si256((const __m256i*)(t + z));
            unsigned e = (unsigned)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(
                _mm256_and_si256(g, _mm256_set1_epi32(-1048576)), _mm256_set1_epi32((int)tag))));
            for (; e; e &= e - 1) {
                Candidate& d = cd[(t[z + __builtin_ctz(e)] & 1048575) - 1];
                if (d.h == c.h && !((d.step ^ c.step) & 511)) {
                    if (c.f > d.f) d = c;
                    break;
                }
            }
            if (e) break;
            const unsigned o = (unsigned)_mm256_movemask_ps(
                _mm256_castsi256_ps(_mm256_cmpeq_epi32(g, _mm256_setzero_si256())));
            if (o) {
                cd[m++] = c;
                t[z + __builtin_ctz(o)] = tag | (uint32_t)m;
                break;
            }
        }
    }
    return m;
}

// Build the new states from the kept candidates, grouped by last agent
template <int S>
__attribute__((target("avx2"), noinline)) static void
scatterStates(const Candidate* cd, size_t m, int* cntY, const uint64_t* pu, const SetLayout& cl,
              const SetLayout& nl, uint64_t* qu, BeamState* nx, uint32_t* bk, uint64_t* aN, uint64_t* lN) {
    constexpr int H = (S + 3) / 4;
    const int P = cl.sw;
    alignas(32) int ix[H][8] = {};
    alignas(32) uint64_t pm[H][4] = {}, pt[H][4] = {}, hm[H][4] = {}, lm[8][H][4] = {}, a[4 * H], l[4 * H];
    bool id = P == S;
    for (int e = 0; e < S;
         ++e) { // output word e: the parent's word f (from its upper half when f > 3) or the shared word t
        const int w = nl.sel[e], f = cl.pos[w], h = e / 4, j = e % 4;
        id &= f == e;
        ix[h][2 * j] = 2 * (f & 3);
        ix[h][2 * j + 1] = 2 * (f & 3) + 1;
        pm[h][j] = f < 0 ? 0 : ~0ULL;
        pt[h][j] = f < 0 ? cl.t[w] : 0;
        hm[h][j] = f > 3 ? ~0ULL : 0;
        lm[w][h][j] = ~0ULL;
    }
    __m256i vI[H], vM[H], vT[H], vB[H], vA[H], vL[H];
    for (int h = 0; h < H; ++h) {
        vI[h] = _mm256_load_si256((const __m256i*)ix[h]);
        vM[h] = _mm256_load_si256((const __m256i*)pm[h]);
        vT[h] = _mm256_load_si256((const __m256i*)pt[h]);
        vB[h] = _mm256_load_si256((const __m256i*)hm[h]);
        vA[h] = _mm256_setzero_si256();
        vL[h] = _mm256_set1_epi64x(-1);
    }
    for (size_t i = 0; i < m; ++i) {
        const Candidate& c = cd[i];
        const int y = c.step & 511, q = cntY[y]++;
        const uint64_t* const p = pu + (size_t)(c.step >> 9) * P;
        uint64_t* const d = qu + (size_t)q * S;
        const __m256i yb = _mm256_set1_epi64x((long long)(1ULL << (y & 63))),
                      p0 = _mm256_loadu_si256((const __m256i*)p),
                      p1 = P == 8 ? _mm256_loadu_si256((const __m256i*)(p + 4)) : p0;
        for (int h = 0; h < H; ++h) {
            __m256i v =
                id ? (h ? p1 : p0)
                   : _mm256_or_si256(
                         _mm256_and_si256(_mm256_blendv_epi8(_mm256_permutevar8x32_epi32(p0, vI[h]),
                                                             _mm256_permutevar8x32_epi32(p1, vI[h]), vB[h]),
                                          vM[h]),
                         vT[h]);
            v = _mm256_andnot_si256(_mm256_and_si256(_mm256_load_si256((const __m256i*)lm[y >> 6][h]), yb),
                                    v);
            if (S < 4) {
                _mm_storeu_si128((__m128i*)d, _mm256_castsi256_si128(v));
                if (S == 3) _mm_storel_epi64((__m128i*)(d + 2), _mm256_extracti128_si256(v, 1));
            } else
                _mm256_storeu_si256((__m256i*)(d + 4 * h), v);
            vA[h] = _mm256_or_si256(vA[h], v);
            vL[h] = _mm256_and_si256(vL[h], v);
        }
        BeamState& s = nx[q];
        s.g = c.g;
        s.pen = c.pen;
        s.h = c.h;
        bk[q] = c.step;
    }
    for (int h = 0; h < H; ++h) {
        _mm256_store_si256((__m256i*)(a + 4 * h), vA[h]);
        _mm256_store_si256((__m256i*)(l + 4 * h), vL[h]);
    }
    for (int e = 0; e < S; ++e) {
        aN[nl.sel[e]] = a[e];
        lN[nl.sel[e]] = l[e];
    }
}

#pragma GCC pop_options

// Settings of the beam and its model:
//   slotSpan, effSuccessors      how far a slot cost may lie above its minimum; wanted number of plausible successors
//   fitDamping, fitTolerance     step and stopping error of the price fit
//   gateStrength, gateBlend      weight of precedence in the slot probabilities; how much a refit renews it
//   tailPower                    shape of the value of an agent that is still unvisited
//   chargeWeight, minPartnerShare, maxPartners     charges for lost partners
//   andersonDepth, firstFitRounds, refitRounds, refitEvery, overfill
static double tailPower = .9, fitTolerance = .025, gateStrength = 1.5, gateBlend = 0.5, effSuccessors = 4.0,
              chargeWeight = 0.6, fitDamping = .45, minPartnerShare = .105, overfill = 1.05,
              slotSpan = 12.4097;
static int andersonDepth = 6, firstFitRounds = 40, refitRounds = 10, refitEvery = 22, maxPartners = 4;

// rows of the weight matrix, four at a time, over the active stretches (blocks of 8 columns)
typedef float V8 __attribute__((vector_size(32), aligned(4), may_alias));
#define KARGS const float *k0, const float *k1, const float *k2, const float *k3, const int *seg, int ns
#define AT8(p, j) (*(const V8*)((p) + (j)))
#define ADD4                                                \
    const float c0 = c[0], c1 = c[1], c2 = c[2], c3 = c[3]; \
    for (int s = 0; s < ns; s += 2)                         \
        for (int j = seg[s]; j < seg[s + 1]; j += 8)        \
            *(V8*)(o + j) += c0 * AT8(k0, j) + c1 * AT8(k1, j) + c2 * AT8(k2, j) + c3 * AT8(k3, j);
#define DOT4                                           \
    V8 a = {}, b = {}, c = {}, d = {};                 \
    for (int s = 0; s < ns; s += 2)                    \
        for (int j = seg[s]; j < seg[s + 1]; j += 8) { \
            const V8 v = AT8(h, j);                    \
            a += AT8(k0, j) * v;                       \
            b += AT8(k1, j) * v;                       \
            c += AT8(k2, j) * v;                       \
            d += AT8(k3, j) * v;                       \
        }                                              \
    r[0] = r[1] = r[2] = r[3] = 0;                     \
    for (int t = 0; t < 8; ++t) {                      \
        r[0] += a[t];                                  \
        r[1] += b[t];                                  \
        r[2] += c[t];                                  \
        r[3] += d[t];                                  \
    }
#define MUL1                        \
    for (int s = 0; s < ns; s += 2) \
        for (int j = seg[s]; j < seg[s + 1]; j += 8) *(V8*)(o + j) += c * AT8(k, j) * AT8(h, j);

__attribute__((target("avx2,fma"), noinline)) static void addRows4(float* o, const float* c, KARGS) {
    ADD4
}

__attribute__((target("avx2,fma"), noinline)) static void dotRows4(const float* h, float* r, KARGS) {
    DOT4
}

__attribute__((target("avx2,fma"), noinline)) static void mulRow(float* o, float c, const float* k,
                                                                 const float* h, const int* seg, int ns) {
    MUL1
}

// Eight rows a pass. Fast math lets the compiler reassociate ADD4, so addRows8 spells out the order g++ 14.2 gives
// addRows4, fma(c3,k3,fma(c0,k0,o)) + fma(c1,k1,c2*k2), for rows 0-3 and then rows 4-7: the values of two addRows4 calls
__attribute__((target("avx2,fma"), noinline)) static void
addRows8(float* o, const float* c, const float* const* k, const int* seg, int ns) {
    const __m256 c0 = _mm256_set1_ps(c[0]), c1 = _mm256_set1_ps(c[1]), c2 = _mm256_set1_ps(c[2]),
                 c3 = _mm256_set1_ps(c[3]), c4 = _mm256_set1_ps(c[4]), c5 = _mm256_set1_ps(c[5]),
                 c6 = _mm256_set1_ps(c[6]), c7 = _mm256_set1_ps(c[7]);
    const float *k0 = k[0], *k1 = k[1], *k2 = k[2], *k3 = k[3], *k4 = k[4], *k5 = k[5], *k6 = k[6],
                *k7 = k[7];
    for (int s = 0; s < ns; s += 2)
        for (int j = seg[s]; j < seg[s + 1]; j += 8) {
            const __m256 x = _mm256_add_ps(
                _mm256_fmadd_ps(c3, _mm256_loadu_ps(k3 + j),
                                _mm256_fmadd_ps(c0, _mm256_loadu_ps(k0 + j), _mm256_loadu_ps(o + j))),
                _mm256_fmadd_ps(c1, _mm256_loadu_ps(k1 + j), _mm256_mul_ps(c2, _mm256_loadu_ps(k2 + j))));
            _mm256_storeu_ps(o + j,
                             _mm256_add_ps(_mm256_fmadd_ps(c7, _mm256_loadu_ps(k7 + j),
                                                           _mm256_fmadd_ps(c4, _mm256_loadu_ps(k4 + j), x)),
                                           _mm256_fmadd_ps(c5, _mm256_loadu_ps(k5 + j),
                                                           _mm256_mul_ps(c6, _mm256_loadu_ps(k6 + j)))));
        }
}

// Eight rows a pass, each row as in DOT4
#define DOT8                                                                                        \
    const float *k0 = k[0], *k1 = k[1], *k2 = k[2], *k3 = k[3], *k4 = k[4], *k5 = k[5], *k6 = k[6], \
                *k7 = k[7];                                                                         \
    V8 a = {}, b = {}, c = {}, d = {}, e = {}, f = {}, g = {}, i = {};                              \
    for (int s = 0; s < ns; s += 2)                                                                 \
        for (int j = seg[s]; j < seg[s + 1]; j += 8) {                                              \
            const V8 v = AT8(h, j);                                                                 \
            a += AT8(k0, j) * v;                                                                    \
            b += AT8(k1, j) * v;                                                                    \
            c += AT8(k2, j) * v;                                                                    \
            d += AT8(k3, j) * v;                                                                    \
            e += AT8(k4, j) * v;                                                                    \
            f += AT8(k5, j) * v;                                                                    \
            g += AT8(k6, j) * v;                                                                    \
            i += AT8(k7, j) * v;                                                                    \
        }                                                                                           \
    for (int z = 0; z < 8; ++z) r[z] = 0;                                                           \
    for (int t = 0; t < 8; ++t) {                                                                   \
        r[0] += a[t];                                                                               \
        r[1] += b[t];                                                                               \
        r[2] += c[t];                                                                               \
        r[3] += d[t];                                                                               \
        r[4] += e[t];                                                                               \
        r[5] += f[t];                                                                               \
        r[6] += g[t];                                                                               \
        r[7] += i[t];                                                                               \
    }

__attribute__((target("avx2,fma"), noinline)) static void
dotRows8(const float* h, float* r, const float* const* k, const int* seg, int ns) {
    DOT8
}

// Result of the reverse pass: how much more often than the model expects an agent is still open after slot k.
// The forward pass adds it to its slot probabilities and to the value of unvisited agents.
static vector<float> suffixHint;
static bool reversedPass;
static int hintFrom;

// Turn the instance around. A reversed route has transposed links, mirrored windows and reversed rules, and the token cost
// (the sum of O_i Pin_j over i before j) keeps its form when O and Pin trade places.
static void reverseInstance() {
    for (int a = 0; a < N; ++a) {
        for (int b = 0; b < a; ++b) {
            swap(links[(size_t)a * W + b], links[(size_t)b * W + a]);
            bool tmpB = reaches[a][b];
            reaches[a][b] = reaches[b][a];
            reaches[b][a] = tmpB;
        }
        int oldL = lo[a];
        lo[a] = N + 1 - hi[a];
        hi[a] = N + 1 - oldL;
    }
    swap(Pin, O);
    swap(pred, succ);
}

// Appends the best complete routes to found. Returns false if the beam does not apply or dies.
static bool beamSearch(double cpuEnd, double wallEnd, vector<vector<int>>& found) {
    const int n = N, st = (n + 15) & ~15;
    chargeWeight = (!isRegular() ? 1. : 1.25) * (6 + 3 * sparse) / 10;
    if (n < 100 || n > 511) return false;
    auto* const add4 = addRows4;
    auto* const add8 = addRows8;
    auto* const dot4 = dotRows4;
    auto* const dot8 = dotRows8;
    auto* const mul1 = mulRow;
    vector<int> topo, L, R;
    propagateBounds(topo, L, R);
    vector<bitset<512>> anc(n);
    for (int a = 0; a < n; ++a)
        for (int b = 0; b < n; ++b)
            if (reaches[a][b]) anc[b][a] = 1;
    for (int t : topo) {
        L[t] = max(L[t], (int)anc[t].count() + 1);
        for (int v : succ[t]) L[v] = max(L[v], L[t] + 1);
    }
    for (int i = n - 1; i >= 0; --i) {
        const int t = topo[i];
        R[t] = min(R[t], n - (int)reaches[t].count());
        for (int v : succ[t]) R[t] = min(R[t], R[v] - 1);
    }
    // Slot costs. The token cost depends on pairs of agents; around the Smith order it is close to a sum of one term per
    // agent and slot: Pin * (tokens before the slot) + O * (prices after it), both read from a smoothed Smith order.
    vector<int> smithOrder(n), smithRank(n);
    iota(smithOrder.begin(), smithOrder.end(), 0);
    sort(smithOrder.begin(), smithOrder.end(), [](int a, int b) {
        const __int128 x = (__int128)O[a] * Pin[b], y = (__int128)O[b] * Pin[a];
        return x != y ? x < y : a < b;
    });
    vector<double> tokensBefore(n), priceAfter(n), os(n), ps(n);
    for (int k = 0; k < n; ++k) {
        smithRank[smithOrder[k]] = k;
        double c = 0;
        for (int x = max(0, k - (!isRegular() ? 24 : 36)); x <= min(n - 1, k + (!isRegular() ? 24 : 36));
             ++x) {
            const double g = (!isRegular() ? 25 : 37) - abs(x - k);
            os[k] += g * O[smithOrder[x]];
            ps[k] += g * Pin[smithOrder[x]];
            c += g;
        }
        os[k] /= c;
        ps[k] /= c;
    }
    for (int k = 1; k < n; ++k) {
        tokensBefore[k] = tokensBefore[k - 1] + 0.5 * (os[k - 1] + os[k]);
        priceAfter[n - 1 - k] = priceAfter[n - k] + 0.5 * (ps[n - k] + ps[n - 1 - k]);
    }
    vector<float> slot((size_t)n * n, -9.f); // value of agent a at slot k (0 at its best slot)
    vector<int> ideal(n);
    for (int a = 0; a < n; ++a) {
        double m = 1e300;
        for (int k = L[a] - 1; k < R[a]; ++k) {
            const double c = ((double)Pin[a] * tokensBefore[k] + (double)O[a] * priceAfter[k]) * invB;
            if (c < m) {
                m = c;
                ideal[a] = k;
            }
        }
        for (int k = L[a] - 1; k < R[a]; ++k)
            slot[(size_t)a * n + k] =
                (float)(m - ((double)Pin[a] * tokensBefore[k] + (double)O[a] * priceAfter[k]) * invB);
    }
    // Beam labels: agents by their best slot, so that the sets of one layer differ in few words.
    vector<int> agentOf(n), labelOf(n);
    iota(agentOf.begin(), agentOf.end(), 0);
    sort(agentOf.begin(), agentOf.end(), [&](int a, int b) {
        return ideal[a] != ideal[b] ? ideal[a] < ideal[b] : smithRank[a] < smithRank[b];
    });
    for (int i = 0; i < n; ++i) labelOf[agentOf[i]] = i;

    // can: the pairs that may ever be neighbours.
    vector<char> can((size_t)n * n, 0);
    for (int a = 0; a < n; ++a)
        for (int b = 0; b < n; ++b)
            can[(size_t)a * n + b] = a != b && !reaches[b][a] && L[a] + 1 <= R[b] && L[b] <= R[a] + 1 &&
                                     !(reaches[a][b] && (reaches[a] & anc[b]).any());

    // The model has its own labels: agents grouped by how many slots they may take, so that the active ones form few stretches

    // gainSlope: log(Q + G) is replaced by its tangent, 1 / (Q + G) per point of gain; G is estimated and refined.
    // T: temperature. damping: step of the price fit. resid: mean error of the expected visits.
    double gainSlope = 1.0 / max(1.0, totalQ + 85.0 * (n - 1)), T = 1.2e-4, damping = fitDamping, resid = 0;
    vector<int> modelAgent(n), modelIndex(n), slotFrom(n), slotTo(n);
    vector<vector<int>> seg(n), activeAt(n), entering(n), leaving(n);

    // w: link values, linkWeight: exp(w / T), slotWeight: exp(slot / T), fwd and bwd: forward and backward sums,
    // occupancy: probability of agent i in slot q, linkUse: expected use of link i -> j over the rest of the route.
    vector<float> w((size_t)n * st), linkWeight((size_t)n * st), slotWeight((size_t)n * st),
        fwd((size_t)n * st, 0.f), bwd((size_t)n * st, 0.f), occupancy((size_t)n * st, 0.f),
        linkUse((size_t)n * st);
    vector<float> price(n, 0.f), demand(n, 1.f), priceWeight(st, 0.f), h(st, 0.f), visits(st),
        beyond(st); // price, demand by agent
    vector<float> prices;
    auto setW = [&]() { // link values and weights
        float wm = -9;
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j) {
                const int a = modelAgent[i], b = modelAgent[j];
                float& v = w[(size_t)i * st + j];
                v = -9.f;
                if (can[(size_t)a * n + b]) {
                    const Link x = at(a, b);
                    v = (float)(x.s * gainSlope - 0.002 * x.r);
                    wm = max(wm, v);
                }
            }
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j) {
                const double x = (w[(size_t)i * st + j] - wm) / T;
                linkWeight[(size_t)i * st + j] =
                    x < -20 ? 0.f : (float)exp(x + (prices.empty() ? 0.f : prices[i * st + j]));
            }
    };
    // Everything that depends on the temperature: active slots of each agent, slot and link weights.
    auto setT = [&]() {
        const float cut = (float)(-slotSpan * T);
        vector<pair<int, int>> key(n);
        for (int a = 0; a < n; ++a) {
            slotFrom[a] = slotTo[a] = ideal[a];
            for (int k = L[a] - 1; k < R[a]; ++k)
                if (slot[(size_t)a * n + k] >= cut) {
                    slotFrom[a] = min(slotFrom[a], k);
                    slotTo[a] = max(slotTo[a], k);
                }
            int c = 0;
            for (double x = slotTo[a] - slotFrom[a] + 1; x > 24; x /= 1.7) ++c;
            key[a] = {c, slotFrom[a] + slotTo[a]};
        }
        iota(modelAgent.begin(), modelAgent.end(), 0);
        sort(modelAgent.begin(), modelAgent.end(),
             [&](int a, int b) { return key[a] != key[b] ? key[a] < key[b] : labelOf[a] < labelOf[b]; });
        for (int i = 0; i < n; ++i) modelIndex[modelAgent[i]] = i;
        for (int k = 0; k < n; ++k) {
            seg[k].clear();
            activeAt[k].clear();
            float* const e = &slotWeight[(size_t)k * st];
            fill(e, e + st, 0.f);
            for (int i = 0; i < n; ++i) {
                const int a = modelAgent[i];
                if (k < slotFrom[a] || k > slotTo[a]) continue;
                activeAt[k].push_back(i);
                float shift = 0;
                if (!reversedPass && hintFrom < n) {
                    int d = max(2, n / 30);
                    for (int width : {d, 2 * d, 3 * d}) {
                        if (k - width >= hintFrom) shift += suffixHint[(k - width) * n + a];
                        if (k + width >= hintFrom && k + width < n) shift -= suffixHint[(k + width) * n + a];
                    }
                }
                e[i] = (float)exp(slot[(size_t)a * n + k] / T + (!isRegular() ? .8f : .5f) * shift);
                if (seg[k].empty() || i >= seg[k].back() + 8) {
                    seg[k].push_back(i & ~7);
                    seg[k].push_back((i & ~7) + 8);
                } else if (i >= seg[k].back())
                    seg[k].back() += 8;
            }
        }
        for (int k = 0; k < n; ++k) entering[k].clear(), leaving[k].clear();
        for (int i = 0; i < n; ++i)
            entering[slotFrom[modelAgent[i]]].push_back(i), leaving[slotTo[modelAgent[i]]].push_back(i);
        setW();
    };
    vector<int> every(n), rows;
    // prefetch row p over slot q's stretches; and K's rows rw at the columns nw outside slot r's stretches
    auto prefetchStretches = [&](const float* p, int q) {
        const vector<int>& s = seg[q];
        for (size_t z = 0; z < s.size(); z += 2) {
            for (int j = s[z]; j < s[z + 1]; j += 16) __builtin_prefetch(p + j);
            __builtin_prefetch(p + s[z + 1] - 1);
        }
    };
    auto prefetchRows = [&](const vector<int>& nw, int r, const vector<int>& rw) {
        for (int j : nw) {
            bool in = false;
            for (size_t z = 0; z < seg[r].size(); z += 2) in |= j >= seg[r][z] && j < seg[r][z + 1];
            if (!in)
                for (int i : rw) __builtin_prefetch(&linkWeight[(size_t)i * st + j]);
        }
    };
    iota(every.begin(), every.end(), 0);
    // Price fit: forward and backward sums over the slots >= from, then a price step (Anderson acceleration).
    // The last round leaves fwd, bwd and occupancy consistent.
    vector<vector<double>> stepHistory,
        errorHistory; // Anderson acceleration: last steps and the changes of the error they caused
    vector<double> x0(n), f0(n), f1(n);
    auto late = [&]() {
        return cpuSec() >= min(cpuEnd + 0.2, CPU_LIMIT - 0.2) || wallSec() >= wallEnd + 0.5;
    };
    auto fit = [&](int from, int rounds, double tol) {
        stepHistory.clear();
        errorHistory.clear();
        double best = 1e9;
        bool fresh = false;
        const bool rest = from > 0; // slot `from` holds the distribution of the last agent
        for (int it = 0; it < rounds; ++it) {
            if (late()) return false;
            for (int i = 0; i < n; ++i)
                priceWeight[i] = demand[modelAgent[i]] > 1e-3f ? (float)exp(price[modelAgent[i]] / T) : 0.f;
            float* const hh = h.data();
            if (!rest)
                for (int i : activeAt[0]) fwd[i] = slotWeight[i] * priceWeight[i];
            for (int q = from + 1; q < n; ++q) {
                float* const o = &fwd[(size_t)q * st];
                const float *const a = &fwd[(size_t)(q - 1) * st], *const e = &slotWeight[(size_t)q * st];
                const int *const sg = seg[q].data(), ns = (int)seg[q].size();
                if (q + 1 < n) {
                    prefetchStretches(&fwd[(size_t)(q + 1) * st], q + 1);
                    prefetchStretches(&slotWeight[(size_t)(q + 1) * st], q + 1);
                    for (int i : entering[q]) prefetchStretches(&linkWeight[(size_t)i * st], q + 1);
                    prefetchRows(entering[q + 1], q, activeAt[q]);
                }
                for (int s = 0; s < ns; s += 2)
                    for (int j = sg[s]; j < sg[s + 1]; ++j) o[j] = 0.f;
                rows.clear();
                for (int i : rest&& q - 1 == from ? every : activeAt[q - 1])
                    if (a[i] > 1e-7f) rows.push_back(i);
                size_t t = 0;
                for (; t + 8 <= rows.size(); t += 8) {
                    const float* k[8];
                    float c[8];
                    for (int z = 0; z < 8; ++z) {
                        k[z] = &linkWeight[(size_t)rows[t + z] * st];
                        c[z] = a[rows[t + z]];
                    }
                    add8(o, c, k, sg, ns);
                }
                for (; t < rows.size(); t += 4) {
                    const float* k[4];
                    float c[4];
                    for (int z = 0; z < 4; ++z) {
                        const bool ok = t + z < rows.size();
                        k[z] = &linkWeight[(size_t)rows[ok ? t + z : t] * st];
                        c[z] = ok ? a[rows[t + z]] : 0.f;
                    }
                    add4(o, c, k[0], k[1], k[2], k[3], sg, ns);
                }
                float m = 0.f;
                for (int s = 0; s < ns; s += 2)
                    for (int j = sg[s]; j < sg[s + 1]; ++j) {
                        o[j] *= e[j] * priceWeight[j];
                        m = max(m, o[j]);
                    }
                m = m > 0 ? 1.f / m : 0.f;
                for (int s = 0; s < ns; s += 2)
                    for (int j = sg[s]; j < sg[s + 1]; ++j) {
                        o[j] *= m;
                        o[j] = o[j] < 1e-12f ? 0.f : o[j];
                    }
            }
            for (int i : activeAt[n - 1]) bwd[(size_t)(n - 1) * st + i] = 1.f;
            for (int q = n - 2; q >= from; --q) {
                const float *const e = &slotWeight[(size_t)(q + 1) * st], *const b1 =
                                                                              &bwd[(size_t)(q + 1) * st];
                const int *const sg = seg[q + 1].data(), ns = (int)seg[q + 1].size();
                for (int s = 0; s < ns; s += 2)
                    for (int j = sg[s]; j < sg[s + 1]; ++j) {
                        hh[j] = e[j] * priceWeight[j] * b1[j];
                        hh[j] = hh[j] < 1e-20f ? 0.f : hh[j];
                    }
                float* const b = &bwd[(size_t)q * st];
                if (q > from) {
                    prefetchStretches(&slotWeight[(size_t)q * st], q);
                    prefetchStretches(&bwd[(size_t)(q - 1) * st], q - 1);
                    for (int i : leaving[q - 1]) prefetchStretches(&linkWeight[(size_t)i * st], q);
                    prefetchRows(leaving[q], q + 1, activeAt[q - 1]);
                }
                const vector<int>& rw = rest && q == from ? every : activeAt[q];
                float m = 0.f;
                size_t t = 0;
                for (; t + 8 <= rw.size(); t += 8) {
                    const float* k[8];
                    float r[8];
                    for (int z = 0; z < 8; ++z) k[z] = &linkWeight[(size_t)rw[t + z] * st];
                    dot8(hh, r, k, sg, ns);
                    for (int z = 0; z < 8; ++z) {
                        b[rw[t + z]] = r[z];
                        m = max(m, r[z]);
                    }
                }
                for (; t < rw.size(); t += 4) {
                    const float* k[4];
                    float r[4];
                    for (int z = 0; z < 4; ++z)
                        k[z] = &linkWeight[(size_t)rw[min(t + z, rw.size() - 1)] * st];
                    dot4(hh, r, k[0], k[1], k[2], k[3], sg, ns);
                    for (int z = 0; z < 4 && t + z < rw.size(); ++z) {
                        b[rw[t + z]] = r[z];
                        m = max(m, r[z]);
                    }
                }
                m = m > 0 ? 1.f / m : 0.f;
                for (int i : rw) {
                    b[i] *= m;
                    b[i] = b[i] < 1e-15f ? 1e-15f : b[i];
                }
            }
            fill(visits.begin(), visits.end(), 0.f);
            for (int q = from + rest; q < n; ++q) {
                const float *const a = &fwd[(size_t)q * st], *const b = &bwd[(size_t)q * st];
                float* const m = &occupancy[(size_t)q * st];
                if (q + 4 < n) {
                    prefetchStretches(&fwd[(size_t)(q + 4) * st], q + 4);
                    prefetchStretches(&bwd[(size_t)(q + 4) * st], q + 4);
                    prefetchStretches(&occupancy[(size_t)(q + 4) * st], q + 4);
                }
                float s = 0.f;
                for (int i : activeAt[q]) {
                    m[i] = a[i] * b[i];
                    s += m[i];
                }
                s = s > 0 ? 1.f / s : 0.f;
                for (int i : activeAt[q]) {
                    m[i] *= s;
                    visits[i] += m[i];
                }
            }
            resid = 0;
            for (int i = 0; i < n; ++i)
                if (demand[modelAgent[i]] > 1e-3f) resid += fabs(visits[i] - demand[modelAgent[i]]) / n;
            if (it + 1 == rounds || (it && resid < tol)) break;
            if (resid > 1.1 * best) {
                damping = max(0.04, damping * 0.7);
                stepHistory.clear();
                errorHistory.clear();
            }
            best = min(best, resid);
            for (int i = 0; i < n; ++i) {
                const int a = modelAgent[i];
                f1[a] = demand[a] > 1e-3f
                            ? -min(3.0, max(-3.0, log(max((double)visits[i], 1e-6) / demand[a])))
                            : 0;
            }
            if (it && fresh) {
                if ((int)stepHistory.size() == andersonDepth) {
                    stepHistory.erase(stepHistory.begin());
                    errorHistory.erase(errorHistory.begin());
                }
                stepHistory.push_back(x0);
                errorHistory.push_back(f0); // x0 holds the step just made
                for (int a = 0; a < n; ++a) errorHistory.back()[a] = f1[a] - f0[a];
            }
            fresh = true;
            const int m = (int)stepHistory.size();
            double A[8][9] = {}, g[8] = {}, tr = 0;
            for (int u = 0; u < m; ++u) {
                for (int v = 0; v < m; ++v)
                    for (int a = 0; a < n; ++a)
                        A[u][v] += demand[a] * errorHistory[u][a] * errorHistory[v][a];
                for (int a = 0; a < n; ++a) A[u][m] += demand[a] * errorHistory[u][a] * f1[a];
                tr += A[u][u];
            }
            for (int u = 0; u < m; ++u) A[u][u] += 1e-3 * tr / m + 1e-12;
            for (int u = 0; u < m; ++u)
                for (int v = u + 1; v < m; ++v) {
                    const double r = A[v][u] / A[u][u];
                    for (int z = u; z <= m; ++z) A[v][z] -= r * A[u][z];
                }
            for (int u = m - 1; u >= 0; --u) {
                g[u] = A[u][m];
                for (int z = u + 1; z < m; ++z) g[u] -= A[u][z] * g[z];
                g[u] /= A[u][u];
            }
            for (int a = 0; a < n; ++a) {
                double x = damping * f1[a];
                for (int u = 0; u < m; ++u) x -= g[u] * (stepHistory[u][a] + damping * errorHistory[u][a]);
                x = demand[a] > 1e-3f ? min(1.5, max(-1.5, x)) : 0;
                x0[a] = x;
                f0[a] = f1[a];
                price[a] += (float)(x * T);
            }
        }
        return true;
    };
    // expected use of every link over the slots >= from
    vector<float> early(n * st);
    auto fadeEdge = [&](int age) {
        return .94f * max(0.f, 1.f - age / float(refitEvery));
    };
    auto links = [&](int from, bool timed = false) {
        if (timed) fill(early.begin(), early.end(), 0.f);
        fill(linkUse.begin(), linkUse.end(), 0.f);
        for (int q = from; q + 1 < n; ++q) {
            const float *const e = &slotWeight[(size_t)(q + 1) * st], *const b1 = &bwd[(size_t)(q + 1) * st],
                               *const a = &fwd[(size_t)q * st], *const b = &bwd[(size_t)q * st];
            const int *const sg = seg[q + 1].data(), ns = (int)seg[q + 1].size();
            float* const hh = h.data();
            for (int s = 0; s < ns; s += 2)
                for (int j = sg[s]; j < sg[s + 1]; ++j) {
                    hh[j] = e[j] * priceWeight[j] * b1[j];
                    hh[j] = hh[j] < 1e-20f ? 0.f : hh[j];
                }
            const vector<int>& rw = from > 0 && q == from ? every : activeAt[q];
            float tot = 0.f, scale = 0.f;
            for (int i : rw)
                if (a[i] > 1e-5f && b[i] > 1e-14f) {
                    if (scale == 0.f) {
                        const float* const k = &linkWeight[(size_t)i * st];
                        float r[4];
                        dot4(hh, r, k, k, k, k, sg, ns);
                        scale = r[0] / b[i];
                    }
                    tot += a[i] * b[i];
                }
            if (tot <= 0 || scale <= 0) continue;
            for (int i : rw)
                if (a[i] > 1e-5f) {
                    const float c = a[i] / (tot * scale);
                    mul1(&linkUse[(size_t)i * st], c, &linkWeight[(size_t)i * st], hh, sg, ns);
                    if (timed && q - from < refitEvery)
                        mul1(&early[size_t(i) * st], c * fadeEdge(q - from), &linkWeight[size_t(i) * st], hh,
                             sg, ns);
                }
        }
    };

    vector<float> gate(n * n), cdf(n * (n + 1)), agg(n * n), row(n);

    // Precedence in the model. For agent a in slot q: how likely are its predecessors done and its successors still open?
    // Slots where that is unlikely lose weight. The two passes run along the topological order and against it.
    auto gates = [&](int from, double blend) {
        int P = n + 1;
        fill(agg.begin(), agg.end(), 1);
        for (int rev = 0; rev < 2; ++rev) {
            fill(cdf.begin(), cdf.end(), 0);
            for (int t = 0; t < n; ++t) {
                int a = topo[rev ? n - 1 - t : t];
                if (demand[a] < 1e-3f) continue;
                int l = max(from, slotFrom[a]), h = slotTo[a];
                if (l > h) continue;
                float* c = &cdf[a * P];
                for (int q = l; q <= h; ++q) {
                    float m = 1, p = 1;
                    for (int b : (rev ? succ[a] : pred[a])) {
                        float* d = &cdf[b * P];
                        if (d[n] < .5f) continue;
                        float prob = rev ? 1 - d[q + 1] : 1 - min(1.f, demand[b] / demand[a]) * (1 - d[q]);
                        m = min(m, prob);
                        p *= prob;
                    }
                    float w = (!isRegular() ? powf(p, 1.f) * powf(m, 0.f) : sqrtf(p * m));
                    agg[a * n + q] *= w;
                    float mass = occupancy[q * st + modelIndex[a]] *
                                 exp(min(5., -(!isRegular() ? .09 : .36) * gate[a * n + q] / T));
                    c[q + 1] = c[q] + mass * sqrtf(max(.02f, w));
                }
                if (c[h + 1] > 1e-5f) {
                    float invSum = 1 / c[h + 1];
                    for (int q = l + 1; q <= h; ++q) c[q] = min(1.f, c[q] * invSum);
                    fill(c + h + 1, c + n + 1, 1);
                } else
                    c[n] = 0;
            }
        }
        for (int a = 0; a < n; ++a)
            if (demand[a] > 1e-3f && (!pred[a].empty() || !succ[a].empty())) {
                int l = max(from, slotFrom[a]), h = slotTo[a];
                float peak = -1e9f;
                for (int q = l; q <= h; ++q) {
                    row[q] = logf(max((!isRegular() ? .00192f : .012f), agg[a * n + q]));
                    peak = max(peak, row[q]);
                }
                for (int q = l; q <= h; ++q) {
                    float& g = gate[a * n + q];
                    float d = blend * (gateStrength * T * (row[q] - peak) - g);
                    g += d;
                    slotWeight[q * st + modelIndex[a]] *= expf(d / T);
                }
            }
    };
    // First fit. Choose the temperature that leaves about effSuccessors plausible successors per agent (from the entropy of
    // the link use), and settle the gain slope at the same time.
    {
        double loT = 0, hiT = 0, loI = 0, hiI = 0;
        for (int step = 0; step < (!isRegular() ? 29 : 14); ++step) {
            setT();
            if (!fit(0, step ? (!isRegular() ? 4 : 7) : (!isRegular() ? 8 : 12), 0)) return false;
            links(0);
            double H = 0, gain = 0;
            for (int i = 0; i < n; ++i) {
                double s = 0;
                for (int j = 0; j < n; ++j) s += linkUse[(size_t)i * st + j];
                for (int j = 0; j < n; ++j) {
                    const double x = linkUse[(size_t)i * st + j];
                    if (x > 1e-9) {
                        H -= x / s * log(x / s);
                        gain += x * at(modelAgent[i], modelAgent[j]).s;
                    }
                }
            }
            const double ef = exp(H / n),
                         want = 1.0 / max(1.0, totalQ + (!isRegular() ? .9309090909090909 : .99) * gain);
            const bool okT = fabs(log(ef / effSuccessors)) < 0.1,
                       okI = fabs(log(want / gainSlope)) < (!isRegular() ? .024 : .012);
            if (step && okT && okI) break;
            if (ef < 3 * effSuccessors) { // the gain means little far from the right temperature
                if (want < gainSlope)
                    hiI = gainSlope;
                else
                    loI = gainSlope;
                gainSlope = loI > 0 && hiI > 0 ? sqrt(loI * hiI) : sqrt(gainSlope * want);
            }
            if (!okT) {
                if (ef > effSuccessors)
                    hiT = T;
                else
                    loT = T;
                const double o = T;
                T *= min(3.0, max(0.1, pow((effSuccessors - 1) / max(0.05, ef - 1), 0.9)));
                if (loT > 0 && hiT > 0 && (T < loT || T > hiT)) T = sqrt(loT * hiT);
                if (fabs(log(T / o)) > 0.3) loI = hiI = 0;
            }
        }
        setT();
        if (!fit(0, firstFitRounds, fitTolerance)) return false;
        // The relaxed model may walk in circles. For every link: the chance that a walk of six steps from its end comes back
        // to its start or to an agent that had to come earlier. Such links are discounted.
        if (!isTeams()) {
            links(0);
            prices.resize(n * st);
            vector<float> next(n * st), bad(n * st), u;
            vector<vector<pair<int, float>>> adj(n);
            for (int rev = 0; rev < 2; rev++) {
                for (int i = 0; i < n; i++) {
                    auto& row = adj[i];
                    row.clear();
                    float m = 0;
                    for (int j = 0; j < n; j++) m += linkUse[rev ? j * st + i : i * st + j];
                    m = 1.f / max(.04f, m);
                    for (int j = 0; j < n; j++) {
                        int x = rev ? j : i, y = rev ? i : j;
                        float p = m * linkUse[x * st + y];
                        if (p > .003f) row.push_back({j, p});
                        bad[i * st + j] = i == j || reaches[modelAgent[x]][modelAgent[y]];
                    }
                }
                u = bad;
                for (int d = 0; d < 6; d++) {
                    for (int i = 0; i < n; i++) {
                        auto v = &next[i * st];
                        fill_n(v, st, 0.f);
                        for (auto [j, p] : adj[i]) {
                            auto h = &u[j * st];
                            for (int k = 0; k < st; k++) v[k] += p * h[k];
                        }
                        for (int k = 0; k < st; k++) v[k] = max(bad[i * st + k], .98f * v[k]);
                    }
                    next.swap(u);
                }
                for (int i = 0; i < n; i++)
                    for (int j = 0; j < n; j++) prices[rev ? i * st + j : j * st + i] += .5f * u[i * st + j];
            }
            for (int i = 0; i < n * st; i++) {
                prices[i] = max(-4.f, (2.3f) * logf(max(.03f, 1.f - prices[i])));
                if (linkWeight[i] > 0) linkWeight[i] *= expf(prices[i]);
            }
        }
        gates(0, 1);
        if (!fit(0, firstFitRounds, fitTolerance)) return false;
    }

    // Reverse pass: start the hint from what the model expects (what the states show is subtracted per layer).
    if (reversedPass) {
        suffixHint.assign(n * n, 0.f);
        hintFrom = n;
        vector<float> mass(n);
        for (int q = 0; q + 1 < n; ++q) {
            for (int i : activeAt[q]) mass[i] += occupancy[(size_t)q * st + i];
            for (int i = 0; i < n; ++i)
                suffixHint[(n - q - 1) * n + modelAgent[i]] =
                    1.f - min(1.f, mass[i] / max(1.e-6f, visits[i]));
        }
    }
    // per-label tables of the beam: rules, shares of the model's links into and out of the agent
    static Expander expander;
    vector<char> skipB;
    vector<int> runEnd, lastsN; // the last agents of the states and where their runs end
    vector<uint16_t> lastA;
    auto spell = [&]() {
        lastA.resize(runEnd.back());
        for (size_t r = 0, s = 0; r < lastsN.size(); ++r)
            for (; (int)s < runEnd[r]; ++s) lastA[s] = (uint16_t)lastsN[r];
    };
    vector<PrecRule> rules;
    vector<int> ruleAt(n + 1);
#define HAS(u, i) ((int)((u)[(i) >> 6] >> ((i) & 63) & 1))
    auto mkRules = [&]() {
        rules.clear();
        for (int i = 0; i < n; ++i) {
            uint64_t m[8] = {};
            for (int p : pred[agentOf[i]]) m[labelOf[p] >> 6] |= 1ULL << (labelOf[p] & 63);
            ruleAt[i] = (int)rules.size();
            for (int q = 0; q < 8; ++q)
                if (m[q]) rules.push_back({m[q], q});
        }
        ruleAt[n] = (int)rules.size();
        expander.rules(ruleAt, rules, n);
    };
    mkRules();

    // Lost partners. The model spreads the use of an agent's links over its partners. Once the main partners are visited, the
    // agent must do with the rest. Its charge depends on which of its (up to four) main partners are still open, so it is a
    // table of 16 values. in: links into the agent, out: links out of it.
    vector<PartnerShares> avIn(n), avOut(n);
    vector<PartnerRef> inRefs, outRefs;
    vector<Charge> inCharge(n), outCharge(n), lostIn, lostOut;
    vector<array<float, 16>> beforeOut;
    vector<int> inRefsAt(n + 1), outRefsAt(n + 1);
    vector<uint32_t> zobrist(n);
    for (auto& z : zobrist) z = (uint32_t)rnd();
    float costOf[1024];
    for (int c = 0; c < 1024; ++c) {
        const double x = min(1.0, max(c / 256.0, 0.02));
        costOf[c] = (float)(chargeWeight * T * ((sparse * log(1 - x + x * x)) - log(x)));
    }
    vector<vector<float>> unvisitedValue(refitEvery + 3, vector<float>(st, 0.f)); // by beam label
    vector<Successor> pool; // best successors of the agents the states end with, at the current slot
    vector<int> poolAt(n), poolEnd(n), restoreBits(n);
    vector<float> successorSpread(n, 1e-3f), sl(st);
    int base0 = 0; // first slot covered by unvisitedValue
    vector<BeamState> curStates, nextStates;
    vector<AgentSet> curSets, nextSets;
    SetLayout curLayout, nextLayout;
    curLayout.full();
    nextLayout.full();
    vector<Candidate> cands;
    vector<pair<float, int>> tmp;
    vector<float> tbl(st);
    vector<vector<pair<float, int>>> col(n);
    auto derive = [&](int k) { // The beam has filled the slots < k. Prepare slots k .. k + refitEvery - 1:
        // the value of every unvisited agent per slot (unvisitedValue) and the charges for lost partners.
        base0 = k;
        vector<float> tail(n, 0.f);
        vector<double> acc(n), inc(n), joint(n * n);
        vector<vector<int>> arcs(n);
        for (int a = 0; a < n; ++a)
            for (int b : succ[a])
                if (slotTo[a] >= slotFrom[b] && !(reaches[a] & anc[b]).any()) arcs[a].push_back(b);

        for (int q = n - 1; q >= k; --q) {
            const float* m = &occupancy[(size_t)q * st];
            for (int i : activeAt[q]) tail[i] += m[i];
            for (int i : activeAt[q]) {
                int a = modelAgent[i];
                inc[a] = m[i] * exp(min(6., -0.5 * gate[a * n + q] / T));
                for (int b : arcs[a]) joint[a * n + b] += inc[a] * acc[b];
            }
            for (int i : activeAt[q]) acc[modelAgent[i]] += inc[modelAgent[i]];

            if (q - k < refitEvery + 2)
                for (int i = 0; i < n; ++i) {
                    const double z = tail[i];
                    unvisitedValue[q - k][labelOf[modelAgent[i]]] =
                        (float)(T * max(-8.0, min(0.0, log(max(z, 1e-9)) + tailPower * log((1.125 - exp(-z)) /
                                                                                           (z + 0.125)))) -
                                price[modelAgent[i]] +
                                (!reversedPass && q >= hintFrom
                                     ? (!isRegular() ? .6 : 1.) * T * suffixHint[q * n + modelAgent[i]]
                                     : 0));
                }
            if (q - k < refitEvery + 2)
                for (int i = 0; i < n; ++i)
                    if (tail[i] > 1e-6f) {
                        int a = modelAgent[i];
                        double pr = 1;
                        for (int b : arcs[a])
                            if (acc[b] > 1e-6) pr = min(pr, joint[a * n + b] / (acc[a] * acc[b]));
                        double u = log(acc[a] / tail[i]) + 1 * log(max(.025, pr));
                        unvisitedValue[q - k][labelOf[a]] += float(0.8 * T * clamp(u, -4., 4.));
                    }
        }
        for (int d = n - k; d < refitEvery + 2; ++d)
            fill(unvisitedValue[d].begin(), unvisitedValue[d].end(), 0.f);
        if (k == 0) links(0, true);
        // Leave out the link use of the next few slots: it is gone by the time a child is scored.
        for (int i = 0; i < n * st; ++i) linkUse[i] = max(0.f, linkUse[i] - early[i]);
        vector<float> projected = visits;
        for (int q = k; q < min(n, k + refitEvery); ++q) {
            float f = fadeEdge(q - k);
            for (int i : activeAt[q]) projected[i] -= f * occupancy[q * st + i];
        }
        vector<float> there(n);
        for (int i = 0; i < n; ++i) there[labelOf[modelAgent[i]]] = 1.f / min(1.f, max(0.05f, projected[i]));
        auto shares = [&](PartnerShares& b) { // tmp: expected use of the link, label of the partner
            float s = 0;
            for (auto& x : tmp) s += x.first;
            b = PartnerShares{};
            b.mass = s;
            b.rest = 256;
            if (s <= 0) return;
            const int kl = min<int>(maxPartners, (int)tmp.size());
            auto full = [&](const pair<float, int>& x) {
                return x.first * there[x.second];
            }; // its use if the partner is there for sure
            partial_sort(
                tmp.begin(), tmp.begin() + kl, tmp.end(),
                [&](const pair<float, int>& x, const pair<float, int>& y) { return full(x) > full(y); });
            for (int t = 0; t < kl && full(tmp[t]) >= minPartnerShare * s; ++t) {
                b.w[t] = (uint8_t)(tmp[t].second >> 6);
                b.rate[t] = tmp[t].first;
                b.b[t] = (uint8_t)(tmp[t].second & 63);
                b.p[t] = (int16_t)max(1.f, min(220.f, full(tmp[t]) / s * 256));
                b.rest = (int16_t)max(0, b.rest - (int)(tmp[t].first / s * 256));
            }
        };
        for (auto& x : col) x.clear();
        for (int i = 0; i < n; ++i) {
            tmp.clear();
            const float* const l = &linkUse[(size_t)i * st];
            const int bi = labelOf[modelAgent[i]];
            for (int j = 0; j < n; ++j)
                if (l[j] > (!isRegular() ? .001f : .002f)) {
                    const int bj = labelOf[modelAgent[j]];
                    tmp.push_back({l[j], bj});
                    col[bj].push_back({l[j], bi});
                }
            shares(avOut[bi]);
        }
        for (int j = 0; j < n; ++j) {
            tmp.swap(col[j]);
            shares(avIn[j]);
        }
        auto reverseOf = [&](const vector<PartnerShares>& v, vector<PartnerRef>& e,
                             vector<int>& at) { // agentOf counts on agent i
            fill(at.begin(), at.end(), 0);
            for (auto& b : v)
                for (int t = 0; t < 4; ++t)
                    if (b.p[t]) ++at[b.w[t] * 64 + b.b[t] + 1];
            for (int i = 0; i < n; ++i) at[i + 1] += at[i];
            e.resize(at[n]);
            vector<int> p(at.begin(), at.end() - 1);
            for (int j = 0; j < n; ++j)
                for (int t = 0; t < 4; ++t)
                    if (v[j].p[t]) e[p[v[j].w[t] * 64 + v[j].b[t]]++] = {(uint16_t)j, v[j].p[t]};
        };
        reverseOf(avIn, inRefs, inRefsAt);
        reverseOf(avOut, outRefs, outRefsAt);
        vector<float> debit[2] = {vector<float>(n), vector<float>(n)};
        for (int side = 0; side < 2; ++side)
            for (int j = 0; j < n; ++j) {
                auto& b = (side ? avOut : avIn)[j];
                float r = max(.04f, b.mass);
                b.spare = 1;
                for (int t = 0; t < 4; ++t)
                    if (b.p[t]) {
                        int h = b.w[t] * 64 + b.b[t];
                        float d = max(.04f, (side ? avIn : avOut)[h].mass);
                        float w = min(b.rate[t], (!isRegular() ? .99f : .97f) * min(r, d));
                        b.spare -= w / r;
                        b.alone[t] = w / r;
                        debit[!side][h] += log1pf(-w / d);
                        b.rate[t] = (w / r) / (d - w);
                    }
            }

        auto charges = [&](const vector<PartnerShares>& av, const vector<int>& index,
                           const vector<PartnerRef>& edges, vector<Charge>& own, vector<Charge>& lost,
                           bool outgoing) {
            lost.resize(edges.size());
            if (outgoing) beforeOut.resize(edges.size());
            for (int j = 0; j < n; ++j) {
                const PartnerShares& b = av[j];
                for (int p = 0; p < 4; ++p) own[j].job[p] = b.p[p] ? b.w[p] * 64 + b.b[p] : n;

                for (int m = 0; m < 16; ++m) {
                    float z = b.spare;
                    int a = b.rest;
                    for (int p = 0; p < 4; ++p)
                        if (m >> p & 1) {
                            a += b.p[p];
                            z += b.rate[p];
                        }
                    float corr = -.5f * (logf(max(.02f, z)) + debit[outgoing][j]);
                    float product = 1.f;
                    for (int h = 0; h < 4; ++h)
                        product *= 1.f - b.alone[h] + ((m >> h & 1) ? b.rate[h] : 0.f);
                    corr += .8f * logf(max(.000001f, product) / max(.02f, z));

                    float scale = 1.f;
                    own[j].cost[m] =
                        costOf[min(1023, a)] * (1 - scale) +
                        scale * chargeWeight * T * clamp(corr, -2.f, (!isRegular() ? 3.f : 4.5f));
                }
            }
            for (int x = 0; x < n; ++x)
                for (int t = index[x]; t < index[x + 1]; ++t) {
                    const int j = edges[t].a;
                    const PartnerShares& b = av[j];
                    auto& row = lost[t];
                    row.job[0] = j;

                    int h = 0;
                    while (h < 4 && own[j].job[h] != x) ++h;
                    for (int i = 0; i < 4; ++i)
                        if (i != h) row.job[i + 1 - (i > h)] = own[j].job[i];
                    for (int m = 0; m < 16; ++m) {
                        int l = m >> 1, mask = (1 << h) - 1;
                        int z = (l & mask) | ((l & ~mask) << 1);
                        float before = m & 1 ? own[j].cost[z | (1 << h)] : 0.f;
                        float after = m & 1 ? own[j].cost[z] : 0.f;
                        if (outgoing) {
                            beforeOut[t][m] = before;
                            if (m & 1) row.priorLoss[m / 2] = before;
                            row.cost[m] = after;
                        } else
                            row.cost[m] = after - before;
                    }
                }
        };
        charges(avIn, inRefsAt, inRefs, inCharge, lostIn, false);
        charges(avOut, outRefsAt, outRefs, outCharge, lostOut, true);
        for (auto* v : {&lostIn, &lostOut})
            for (auto& r : *v)
                for (int i = 0; i < 8; ++i) r.odd[i] = r.cost[2 * i + 1];
        expander.prices((float)(chargeWeight * T), inCharge, outCharge, lostIn, lostOut);

    };

    auto priceBits = [](const uint64_t* u, const Charge& row) {
        int m = 0;
        for (int i = 0; i < 4; ++i) m |= HAS(u, row.job[i]) << i;
        return m;
    };
    auto priceAt = [&](const uint64_t* u, const Charge& row) {
        return row.cost[priceBits(u, row)];
    };
    auto priceLoss = [&](const uint64_t* u, int t) {
        const auto& row = lostOut[t];
        int m = priceBits(u, row);
        return row.cost[m] - beforeOut[t][m];
    };
    auto allowed = [&](const uint64_t* u, int y) {
        for (int t = ruleAt[y]; t < ruleAt[y + 1]; ++t)
            if (u[rules[t].w] & rules[t].m) return false;
        return true;
    };
    derive(0);

    // First layer: one state per agent that may start.
    for (int j : activeAt[0])
        if (pred[modelAgent[j]].empty()) {
            const int i = labelOf[modelAgent[j]];
            BeamState s;
            AgentSet b;
            fill(b.u, b.u + 8, 0ULL);
            s.pen = 0.f;
            for (int q = 0; q < n; ++q) b.u[q >> 6] |= 1ULL << (q & 63);
            b.u[i >> 6] &= ~(1ULL << (i & 63));
            s.g = slot[(size_t)agentOf[i] * n];
            s.h = zobrist[i];
            curStates.push_back(s);
            curSets.push_back(b);
            lastsN.push_back(i);
            runEnd.push_back((int)curStates.size());
        }
    if (curStates.empty()) return false;
    spell();
    vector<int> full(n);
    iota(full.begin(), full.end(), 0);
    refreshCharges(curSets.data()->u, curLayout, curStates.data(), lastA.data(), (int)curStates.size(), full,
                   full, inCharge.data(), outCharge.data(), n, (float)(chargeWeight * T) / 1024);

    vector<vector<uint32_t>> history(n);
    vector<vector<int>> agentOfHistory(1, agentOf);
    for (int x : lastsN) history[0].push_back((uint32_t)x);
    const double tBeam = cpuSec(), wBeam = wallSec();

    // The number of states per layer follows the clock. widest keeps the beam within the memory limit.
    int width = !isRegular() ? 8105 : 3700;
    const double widest =
        195e6 /
        (4 * n + 110); // the history takes 4 bytes per state and slot, the two layers up to 110 per state
    long long done = 0;
    bool hurry = false; // late() fired: finish the route at width 200 without refits
    double uniqueShare = 0.7;
    float spread = 1e9f; // distance from the best value to the cut-off at the previous slot
    vector<uint64_t> sampleSets;
    vector<float> sampleBase;
    vector<float> baseV, sampleValues;
    vector<uint32_t> hashTable;
    vector<BeamState> sampleStates;
    vector<int> sampleLast;
    vector<char> sampleSkip;
    vector<int> cntY(n + 1), jIn, jOut;
    const float chargeUnit = (float)(chargeWeight * T);
    uint64_t anyNext[8] = {}, allNext[8] = {};

    // One layer per slot.
    for (int k = 1; k < n; ++k) {
        if (!hurry && late()) {
            hurry = true;
            width = 200;
        }

        if (reversedPass) {
            int count = min((int)curStates.size(), 96);
            vector<int> misses(n);
            for (int i = 0; i < count; ++i) {
                AgentSet x;
                curLayout.get(curSets.data()->u +
                                  (size_t)((2 * i + 1) * curStates.size() / (2 * count)) * curLayout.sw,
                              x.u);
                for (int j = 0; j < n; ++j) misses[j] += HAS(x.u, j);
            }
            hintFrom = n - k;
            for (int j = 0; j < n; ++j) suffixHint[hintFrom * n + agentOf[j]] -= (float)misses[j] / count;
        }
        // Which agents differ between the states.
        uint64_t any[8] = {}, all[8];
        for (auto& z : all) z = ~0ULL;
        if (k == 1)
            for (auto& x : curSets)
                for (int q = 0; q < 8; ++q) {
                    any[q] |= x.u[q];
                    all[q] &= x.u[q];
                }
        else
            for (int q = 0; q < 8; ++q) {
                any[q] = anyNext[q];
                all[q] = allNext[q];
            }
        if (k % refitEvery == 0) agentOfHistory.push_back(agentOf);
        int nv = 0;
        for (int q = 0; q < 8; ++q) nv += __builtin_popcountll(any[q] & ~all[q]);
        if (!hurry && k % refitEvery == 0 && nv &&
            nv <=
                256) { // new labels: agents that differ first, then by expected visits before the next refit
            vector<float> soon(n);
            for (int q = k; q < min(n, k + refitEvery); ++q)
                for (int i : activeAt[q]) soon[modelAgent[i]] += occupancy[(size_t)q * st + i];
            vector<int> by(n), to(n), w0 = agentOf;
            vector<uint32_t> z0 = zobrist;
            iota(by.begin(), by.end(), 0);
            auto rank = [&](int i) {
                return HAS(any, i) && !HAS(all, i) ? 100.f : HAS(any, i) ? soon[agentOf[i]] : -1.f;
            };
            stable_sort(by.begin(), by.end(), [&](int a, int b) { return rank(a) > rank(b); });
            uint64_t a1[8] = {}, l1[8] = {};
            alignas(32) uint8_t same[32] = {};
            for (int j = 0; j < n; ++j) {
                const int i = by[j];
                to[i] = j;
                agentOf[j] = w0[i];
                labelOf[w0[i]] = j;
                zobrist[j] = z0[i];
                if (HAS(any, i)) a1[j >> 6] |= 1ULL << (j & 63);
                if (HAS(all, i)) {
                    l1[j >> 6] |= 1ULL << (j & 63);
                    if (j < 256) same[j >> 3] |= (uint8_t)(1 << (j & 7));
                }
            }
            const SetLayout was = curLayout;
            for (int q = 0; q < 8; ++q) {
                any[q] = a1[q];
                all[q] = l1[q];
                a1[q] &= ~l1[q];
            }
            curLayout.make(a1, all);
            relabel(curSets.data()->u, was, curLayout.sw, (int)curStates.size(), by.data(), nv, same);
            for (int& x : lastsN) x = to[x];
            mkRules();
            agentOfHistory.back() = agentOf;
        }
        if (!hurry && k % refitEvery == 0) { // refit: demand = share of the states that still need the agent
            auto whole = [&](size_t s) {
                AgentSet b;
                curLayout.get(curSets.data()->u + s * curLayout.sw, b.u);
                return b;
            };
            spell();
            fill(demand.begin(), demand.end(), 0.f);
            const int step = max<int>(1, (int)curStates.size() / 2000);
            int cnt = 0;
            float* const row = &fwd[(size_t)(k - 1) * st];
            fill(row, row + st, 0.f);
            for (size_t s = 0; s < curStates.size(); s += step) {
                ++cnt;
                row[modelIndex[agentOf[lastA[s]]]] += 1.f;
                const AgentSet b = whole(s);
                for (int q = 0; q < 8; ++q) {
                    uint64_t u = b.u[q];
                    while (u) {
                        demand[agentOf[q * 64 + __builtin_ctzll(u)]] += 1.f;
                        u &= u - 1;
                    }
                }
            }
            for (auto& x : demand) x /= cnt;
            gates(k, gateBlend);
            if (!fit(k - 1, refitRounds, fitTolerance)) {
                hurry = true;
                width = 200;
            }
            {
                double gain = 0; // of the best state so far + of the model's rest
                int s = 0;
                for (int x = 1; x < (int)curStates.size(); ++x)
                    if (curStates[x].g > curStates[s].g) s = x;
                int y = agentOf[lastA[s]];
                for (int q = k - 1; q > 0; --q) {
                    s = (int)(history[q][s] >> 9);
                    const int x = agentOfHistory[(q - 1) / refitEvery][history[q - 1][s] & 511];
                    gain += at(x, y).s;
                    y = x;
                }
                links(k - 1, true);
                for (int i = 0; i < n; ++i)
                    for (int j = 0; j < n; ++j)
                        if (linkUse[(size_t)i * st + j] > 1e-6f)
                            gain += linkUse[(size_t)i * st + j] * at(modelAgent[i], modelAgent[j]).s;
                const double ni = 1.0 / max(1.0, totalQ + gain);
                if (fabs(ni / gainSlope - 1) > (!isRegular() ? .006 : .003)) {
                    gainSlope *= pow(ni / gainSlope, (!isRegular() ? .28 : .15));
                    setW();
                }
            }
            derive(k);
            jIn.clear();
            jOut.clear();
            for (int j = 0; j < n; ++j)
                if (HAS(any, j)) {
                    bool a = !HAS(all, j), b = a;
                    for (int t = 0; t < 4; ++t) {
                        a |= avIn[j].p[t] && !(all[avIn[j].w[t]] >> avIn[j].b[t] & 1);
                        b |= avOut[j].p[t] && !(all[avOut[j].w[t]] >> avOut[j].b[t] & 1);
                    }
                    if (a) jIn.push_back(j);
                    if (b) jOut.push_back(j);
                }
            refreshCharges(curSets.data()->u, curLayout, curStates.data(), lastA.data(),
                           (int)curStates.size(), jIn, jOut, inCharge.data(), outCharge.data(), n,
                           chargeUnit / 1024);

            // Sparse inputs: check the prices against 128 sampled states. One Sinkhorn pass over the expected link use, restricted
            // to the agents a state still has, estimates what its lost links cost. A ridge regression explains the difference to
            // the charges by which agents are open, and corrects the value of those agents.
            if (sparse > 0 && k + 6 < n && curStates.size() >= 128) {
                struct Cell {
                    int i, j;
                    float p;
                };

                vector<Cell> e;
                vector<float> r(n + 1), c(n + 1), a(n + 1, 1), b(n + 1, 1), u(n + 1), v(n + 1), d(n + 1);
                auto matrix = [&](auto&& emit) {
                    for (int i = 0; i < n; ++i) {
                        int x = labelOf[modelAgent[i]];
                        for (int j = 0; j < n; ++j)
                            if (linkUse[i * st + j] > 1e-8f)
                                emit(x, labelOf[modelAgent[j]], linkUse[i * st + j]);
                        if (occupancy[(n - 1) * st + i] > 1e-8f) emit(x, n, occupancy[(n - 1) * st + i]);
                    }
                };
                matrix([&](int i, int j, float w) {
                    r[i] += w;
                    c[j] += w;
                });
                matrix([&](int i, int j, float w) {
                    if (w > .016f * min(r[i], c[j])) {
                        e.push_back({i, j, w / (max(.06f, r[i]) * max(.06f, c[j]))});
                        a[i] -= w / max(.06f, r[i]);
                        b[j] -= w / max(.06f, c[j]);
                    }
                });
                const int Z = 128;
                vector<AgentSet> zs;
                vector<float> y(Z);
                for (int t = 0; t < Z; ++t) {
                    const size_t h = (2 * t + 1) * curStates.size() / (2 * Z);
                    zs.push_back(whole(h));
                    const auto& zu = zs[t];
                    for (int j = 0; j < n; ++j) v[j] = HAS(zu.u, j);
                    v[n] = 1;
                    d = a;
                    for (auto l : e) d[l.i] += l.p * v[l.j];
                    for (int i = 0; i < n; ++i)
                        u[i] = HAS(zu.u, i) || i == lastA[h] ? 1.f / clamp(d[i], .08f, 12.f) : 0;
                    d = b;
                    for (auto l : e) d[l.j] += l.p * u[l.i];
                    for (int j = 0; j <= n; ++j)
                        if (v[j]) v[j] = 1.f / clamp(d[j], .08f, 12.f);
                    double loss = 0;
                    for (int i = 0; i <= n; ++i) {
                        if (u[i]) loss += logf(u[i]);
                        if (v[i]) loss += logf(v[i]);
                    }
                    y[t] = float(curStates[h].pen / T - loss);
                }
                // A ridge projection on indicators, centered at the sample means.
                float avgY = accumulate(y.begin(), y.end(), 0.f) / Z;
                for (auto& j : y) j -= avgY;
                vector<int> live;
                for (int j = 0; j < n; ++j)
                    if (HAS(any, j) && !HAS(all, j)) live.push_back(j);
                vector<float> X(live.size() * Z), beta(live.size());
                for (int j = 0; j < live.size(); ++j) {
                    auto x = &X[j * Z];
                    for (int t = 0; t < Z; ++t) x[t] = HAS(zs[t].u, live[j]);
                    float m = accumulate(x, x + Z, 0.f) / Z;
                    for (int t = 0; t < Z; ++t) x[t] -= m;
                }
                for (int it = 0; it < 4; ++it)
                    for (int j = 0; j < live.size(); ++j) {
                        auto x = &X[j * Z];
                        float num = 0, den = 0;
                        for (int t = 0; t < Z; ++t) {
                            num += x[t] * y[t];
                            den += x[t] * x[t];
                        }
                        float dx = (num - 6 * beta[j]) / (6 + den);
                        for (int t = 0; t < Z; ++t) y[t] -= dx * x[t];
                        beta[j] += dx;
                    }
                for (int j = 0; j < live.size(); ++j)
                    for (int q = 1; q <= refitEvery; ++q)
                        unvisitedValue[q][live[j]] += float(sparse * T * .22 * clamp(beta[j], -1.2f, 1.2f) *
                                                            (1. - .5 * q / refitEvery));
            }
        }
        if (k % 8 == 0) { // keep to the time budget: CPU per state so far against the time left
            const double c = cpuSec(), wl = wallSec(), used = c - tBeam,
                         left =
                             min(cpuEnd - c, (wallEnd - wl) * min(1.0, (used + 0.05) / (wl - wBeam + 0.05)));
            if (hurry || left <= 0)
                width = 200;
            else if (used > 0.03)
                width =
                    (int)min(widest, max(300.0, min(width * 1.6, left / (used / max(1LL, done)) / (n - k))));
            else
                width = (int)min(widest, width * 1.25);
        }
        const int ns = (int)curStates.size();
        const float* const o = unvisitedValue[min(k + 1 - base0, refitEvery + 1)].data();
        int ab[64], na = 0;
        for (int q = 0; q < 8; ++q) any[q] &= ~all[q];
        for (int b = 0; b * 8 < n; ++b)
            if (any[b >> 3] >> (b & 7) * 8 & 255) ab[na++] = b;

        // must: agents in their last slot. A state that still holds one has no other choice.
        uint64_t must[8] = {}, mustAny = 0;
        for (int i = 0; i < n; ++i)
            if (slotTo[agentOf[i]] <= k) must[i >> 6] |= 1ULL << (i & 63);
        for (int q = 0; q < 8; ++q) mustAny |= must[q] & (any[q] | all[q]);
        baseV.resize(ns);

        // The best successors of every last agent, by link, slot cost and backward sum.
        pool.clear();
        fill(tbl.begin(), tbl.end(), -1e9f);
        for (int j : activeAt[k])
            if (demand[modelAgent[j]] > 1e-3f) {
                sl[j] = slot[(size_t)modelAgent[j] * n + k];
                tbl[j] = (float)(T * log(bwd[(size_t)k * st + j])) + sl[j] - o[labelOf[modelAgent[j]]];
            }
        for (const int x : lastsN) {
            const float* const z = &w[(size_t)modelIndex[agentOf[x]] * st];
            int o24[24];
            const int keep = bestSuccessors(z, tbl.data(), seg[k], successorSpread[agentOf[x]], o24);
            poolAt[x] = (int)pool.size();
            for (int t = inRefsAt[x]; t < inRefsAt[x + 1]; ++t)
                for (int p = 0; p < 4; ++p)
                    if (inCharge[inRefs[t].a].job[p] == x) restoreBits[inRefs[t].a] = 1 << p;
            for (int j = 0; j < keep; ++j) {
                const int i = o24[j], y = labelOf[modelAgent[i]];
                pool.push_back({z[i] + tbl[i], z[i] + sl[i], y, restoreBits[y]});
            }
            for (int t = inRefsAt[x]; t < inRefsAt[x + 1]; ++t) restoreBits[inRefs[t].a] = 0;
            poolEnd[x] = (int)pool.size();
        }
        float bestValue = -1e9f;
        {
            int abS[64];
            alignas(32) float oC[64 * 8];
            for (int b = 0; b < na; ++b) {
                abS[b] = curLayout.pos[ab[b] >> 3] * 8 + (ab[b] & 7);
                copy_n(o + 8 * ab[b], 8, oC + 8 * b);
            }
            buildSumTables(abS, na, oC);
        }
        int sumTo = 0;
        { // base value of a sample of about 300 states
            const int step = max(1, ns / 300);
            int c = 0;
            sampleSets.resize(700 * curLayout.sw);
            sampleBase.resize(732);
            for (int s = step / 2; s < ns; s += step)
                copy_n(curSets.data()->u + (size_t)s * curLayout.sw, curLayout.sw,
                       sampleSets.data() + c++ * curLayout.sw);
            sumOverSets((const uint8_t*)sampleSets.data(), 8 * curLayout.sw, 0, c, c, sampleBase.data());
            sampleStates.clear();
            sampleLast.clear();
            size_t r = 0;
            for (int s = step / 2; s < ns; s += step) {
                while (runEnd[r] <= s) ++r;
                const int l = lastsN[r];
                const BeamState& x = curStates[s];
                const float v = sampleBase[sampleStates.size()] += x.g - x.pen;
                sampleStates.push_back(x);
                sampleLast.push_back(l);
                if (poolAt[l] < poolEnd[l]) bestValue = max(bestValue, v + pool[poolAt[l]].v);
            }
        }
        // Children of a state with an agent in its last slot: that agent comes next.
        size_t candCount = 0;
        if (cands.size() < 4096) cands.resize(4096);
        auto forced = [&](const uint64_t* p, const BeamState& x, const int l, const float v, const int s) {
            uint64_t u[8];
            curLayout.get(p, u);
            for (int q = 0; q < 8; ++q)
                for (uint64_t z = u[q] & must[q]; z; z &= z - 1) {
                    const int y = q * 64 + __builtin_ctzll(z), a = agentOf[y], i = modelIndex[a];
                    const float lw = w[(size_t)modelIndex[agentOf[l]] * st + i], sv = slot[(size_t)a * n + k];
                    if (lw < -5.f || sv < -5.f || !allowed(u, y)) continue;
                    uint64_t ux[8];
                    copy_n(u, 8, ux);
                    ux[l / 64] |= 1ULL << (l % 64);
                    float d = -priceAt(u, outCharge[l]) - priceAt(ux, inCharge[y]);
                    for (int t = inRefsAt[l]; t < inRefsAt[l + 1]; ++t)
                        if (inRefs[t].a != y) d += priceAt(u, lostIn[t]);
                    for (int t = outRefsAt[y]; t < outRefsAt[y + 1]; ++t) d += priceLoss(u, t);
                    if (candCount == cands.size()) cands.resize(2 * cands.size());
                    cands[candCount++] = Candidate{
                        v + lw + sv + float(T * log(max(1e-15f, bwd[k * st + i]))) - o[y] - d,
                        x.g + (lw + sv), x.pen + d, (uint32_t)s << 9 | (uint32_t)y, x.h ^ zobrist[y]};
                }
        };
        const int step = max(1, ns / 300);
        const char* skip = nullptr;
        vector<char>& sk = skipB; // e16: states with an agent at the end of its slots go one by one
        sampleSkip.clear();
        if (mustAny) {
            sk.assign(ns, 0);
            skip = sk.data();
            for (int w = 0; w < 8; ++w)
                if (must[w]) {
                    if (curLayout.pos[w] < 0) {
                        if (curLayout.t[w] & must[w]) fill(sk.begin(), sk.end(), 1);
                    } else
                        for (int s = 0; s < ns; ++s)
                            sk[s] |= (curSets.data()->u[(size_t)s * curLayout.sw + curLayout.pos[w]] &
                                      must[w]) != 0;
                }
            for (int s = step / 2; s < ns; s += step) sampleSkip.push_back(sk[s]);
        }
        expander.layer(curLayout);
        if ((int)baseV.size() < ns + 16) baseV.resize(ns + 16, -1e9f);
        float cutoff = bestValue - 2.f * spread;
        // children above cutoff of the states a .. b - 1 (one last agent, at most 512) of the beam or of its sample
        auto grow = [&](const uint64_t* us, const BeamState* S, const float* v, const char* sk, int a, int b,
                        int x) {
            const int pc = poolEnd[x] - poolAt[x];
            const size_t need = candCount + (size_t)(b - a) * pc;
            if (need > cands.size()) cands.resize(max(2 * cands.size(), need));
            candCount = expander.run(us, curLayout, S, v, a, b, x, sk ? sk + a : nullptr, cutoff,
                                     pool.data() + poolAt[x], pc, inRefsAt.data(), outRefsAt.data(),
                                     zobrist.data(), cands.data() + candCount) -
                        cands.data();
            if (sk)
                for (int z = a; z < b; ++z)
                    if (sk[z]) forced(us + (size_t)z * curLayout.sw, S[z], x, v[z], z);
        };
        { // the cut-off: expand the sample, then take the value that would fill the layer
            const int c = (int)sampleStates.size();
            for (int a = 0, b; a < c; a = b) {
                b = a + 1;
                while (b < c && b < a + 512 && sampleLast[b] == sampleLast[a]) ++b;
                grow(sampleSets.data(), sampleStates.data(), sampleBase.data(),
                     skip ? sampleSkip.data() : nullptr, a, b, sampleLast[a]);
            }
            sampleValues.clear();
            for (size_t q = 0; q < candCount; ++q) sampleValues.push_back(cands[q].f);
            candCount = 0;
            const size_t goal = (size_t)(width * overfill / uniqueShare / step);
            if (sampleValues.size() > goal) {
                nth_element(sampleValues.begin(), sampleValues.begin() + goal, sampleValues.end(),
                            greater<>());
                cutoff = sampleValues[goal];
            } else if (spread < 1e8f && sampleValues.size() < goal / 2)
                cutoff = bestValue - 8.f * spread;
        }

        // Expand all states; children below the cut-off are never built.
        size_t rn = 0; // runs of states with the same last agent, known from the scatter
        for (int s = 0, e; s < ns; s = e) {
            while (runEnd[rn] <= s) ++rn;
            const int x = lastsN[rn];
            e = min(runEnd[rn], s + 512);
            if (sumTo < e)
                sumTo =
                    sumOverSets((const uint8_t*)curSets.data(), 8 * curLayout.sw, sumTo, e, ns, baseV.data());
            float mx = -1e9f;
            for (int z = s; z < e; ++z) {
                baseV[z] += curStates[z].g - curStates[z].pen;
                mx = max(mx, baseV[z]);
            }
            if (poolEnd[x] > poolAt[x]) bestValue = max(bestValue, mx + pool[poolAt[x]].v);
            grow(curSets.data()->u, curStates.data(), baseV.data(), skip, s, e, x);
        }
        if (candCount == 0) {
            return false;
        }
        // Merge equal states, then keep the best `width` of them with a histogram.
        float top = -1e9f, low = 1e9f;
        size_t m = mergeDuplicates(cands.data(), candCount, hashTable, top, low);
        uniqueShare = (!isRegular() ? .6 : .8) * uniqueShare +
                      (!isRegular() ? .4 : .2) * min(1.0, max(0.3, (double)m / candCount));
        spread = max((float)(2 * T), bestValue - low);
        fill(cntY.begin(), cntY.end(), 0);
        { // a layer that is not too full keeps everything: b ends at 1024
            const float scl = 1023.f / max(1e-9f, top - low);
            int hist[1024] = {}, b = 0, a = 0;
            for (size_t q = 0; q < m; ++q) ++hist[(int)((top - cands[q].f) * scl)];
            while (b < 1024 && a + hist[b] <= width) a += hist[b++];
            size_t z = 0;
            const Candidate first = cands[0];
            for (size_t q = 0; q < m; ++q) {
                const Candidate c = cands[q];
                const int in = (int)((top - c.f) * scl) < b;
                cands[z] = c;
                z += in;
                cntY[(c.step & 511) + 1] += in;
            }
            if (z == 0) {
                z = 1;
                cands[0] = first;
                ++cntY[(first.step & 511) + 1];
            }
            m = z;
        }
        // new states, grouped by last agent
        for (int i = 0; i < n; ++i) cntY[i + 1] += cntY[i];
        lastsN.clear();
        for (int y = 0; y < n; ++y)
            if (cntY[y + 1] > cntY[y]) lastsN.push_back(y);
        { // words in which the new states may differ: those that differ now and those of the new last agents
            uint64_t vary[8];
            for (int w = 0; w < 8; ++w) vary[w] = any[w];
            for (const int y : lastsN) vary[y >> 6] |= 1ULL << (y & 63);
            nextLayout.make(vary, all);
        }
        nextStates.resize(m);
        nextSets.resize((m * nextLayout.sw + 7) / 8 + 1); // rows are read 32 bytes at a time
        history[k].resize(m);
        // Parents arrive in beam order. Scatter into each last job's interval in the same stable order.
        uint64_t nextAny[8], nextAll[8];
        for (int w = 0; w < 8; ++w) nextAny[w] = nextAll[w] = nextLayout.t[w];
        {
            const uint64_t* const pu = curSets.data()->u;
            uint64_t* const qu = nextSets.data()->u;
            (nextLayout.sw == 2   ? scatterStates<2>
             : nextLayout.sw == 3 ? scatterStates<3>
             : nextLayout.sw == 4 ? scatterStates<4>
                                  : scatterStates<8>)(cands.data(), m, cntY.data(), pu, curLayout, nextLayout,
                                                      qu, nextStates.data(), history[k].data(), nextAny,
                                                      nextAll);
        }
        for (int w = 0; w < 8; ++w) {
            anyNext[w] = nextAny[w];
            allNext[w] = nextAll[w];
        }
        runEnd.clear();
        for (const int y : lastsN) runEnd.push_back(cntY[y]);
        done += ns;
        curStates.swap(nextStates);
        curSets.swap(nextSets);
        swap(curLayout, nextLayout);
    }

    // Read the best final states back into routes. main() scores them exactly.
    vector<pair<float, int>> ends;
    for (int s = 0; s < (int)curStates.size(); ++s) ends.push_back({curStates[s].g, s});
    sort(ends.begin(), ends.end(), greater<>());
    for (int t = 0; t < (int)ends.size() && t < (!isRegular() ? 7 : 30); ++t) {
        vector<int> r(n + 2, N);
        int s = ends[t].second;
        for (int k = n - 1; k >= 0; --k) {
            const uint32_t b = history[k][s];
            if (k) {
                r[k + 1] = agentOfHistory[k / refitEvery][b & 511];
                s = (int)(b >> 9);
            } else
                r[1] = agentOfHistory[0][b];
        }
        found.push_back(r);
    }
    return true;
}

// ========================================================================================================
// Exact dynamic programme over small windows (Balas and Simonetti)
// ========================================================================================================
// Finds the best order in which any two agents at least k positions apart keep their order. A state is the first open
// position m, a mask of the next k - 1 positions already used, and the last agent.
static int WINDOW = 8;
static vector<double> dpValue;
static vector<int> dpParent;

static bool windowDP(int k, int from = 1, int to = -1) {
    if (to < 0) to = N;
    k = max(2, min(k, 11));
    if (to - from + 1 < 2) return false;
    const int NT = 1 << (k - 1), D = 2 * k;
    const size_t total = (size_t)(N + 2) * NT * D;
    if (dpValue.size() < total) {
        dpValue.resize(total);
        dpParent.resize(total);
    }
    auto idx = [&](int m, int T, int d) {
        return ((size_t)m * NT + T) * D + d;
    };
    fill(dpValue.begin() + idx(from, 0, 0), dpValue.begin() + idx(to + 1, NT - 1, D - 1) + 1, -1e300);
    vector<vector<int>> predIdx(N + 1);
    for (int b = from; b <= to; ++b)
        for (int p : pred[perm[b]]) predIdx[b].push_back(pos[p]);
    const double alpha = invQG;
    auto wv = [&](int a, int b) {
        const Link& x = at(a, b);
        return alpha * x.s - 0.002 * x.r;
    };
    vector<double> sumOT(NT);
    dpValue[idx(from, 0, k - 1)] = 0.0;
    dpParent[idx(from, 0, k - 1)] = -1;
    for (int m = from; m <= to; ++m) {
        if (m % 32 == 0 && (cpuSec() >= CPU_LIMIT || wallSec() >= WALL_LIMIT)) return false;
        sumOT[0] = 0;
        for (int T = 1; T < NT; ++T) {
            int t0 = __builtin_ctz(T), e = m + 1 + t0;
            sumOT[T] = sumOT[T & (T - 1)] + (e <= to ? (double)O[perm[e]] : 0.0);
        }
        const int maxT = (m + k - 1 <= to) ? NT : (1 << max(0, to - m));
        for (int T = 0; T < maxT; ++T) {
            const int pc = __builtin_popcount(T), p = m + pc;
            const double cst = ((double)prefOut[m - 1] + sumOT[T]) * invB;
            for (int d = 0; d < D; ++d) {
                const size_t si = idx(m, T, d);
                const double v = dpValue[si];
                if (v <= -1e299) continue;
                const int l = m + d - k;
                const int el = (l >= 1) ? perm[l] : N;
                for (int t = 0; t < k; ++t) {
                    const int b = m + t;
                    if (b > to) break;
                    if (t > 0 && (T >> (t - 1) & 1)) continue;
                    const int x = perm[b];
                    if (p < lo[x] || p > hi[x]) continue;
                    bool ok = true;
                    for (int q : predIdx[b]) {
                        if (q < m) continue;
                        if (q == m || !(T >> (q - m - 1) & 1)) {
                            ok = false;
                            break;
                        }
                    }
                    if (!ok) continue;
                    const double nv = v + wv(el, x) - (double)Pin[x] * cst;
                    size_t ni;
                    if (t == 0) {
                        int j = __builtin_ctz(~T);
                        int m2 = m + 1 + j, T2 = T >> (j + 1);
                        ni = idx(m2, T2, m - m2 + k);
                    } else {
                        ni = idx(m, T | (1 << (t - 1)), t + k);
                    }
                    if (nv > dpValue[ni]) {
                        dpValue[ni] = nv;
                        dpParent[ni] = (int)si;
                    }
                }
            }
        }
    }
    size_t bi = 0;
    double bv = -1e300;
    const int after = perm[to + 1];
    for (int d = 0; d < D; ++d) {
        size_t si = idx(to + 1, 0, d);
        if (dpValue[si] <= -1e299) continue;
        int l = to + 1 + d - k;
        double v = dpValue[si] + wv(l >= 1 ? perm[l] : N, after);
        if (v > bv) {
            bv = v;
            bi = si;
        }
    }
    if (bv <= -1e299) return false;
    vector<int> seq;
    for (long long s = (long long)bi; s >= 0 && dpParent[s] >= 0; s = dpParent[s]) {
        int d = (int)(s % D);
        int m = (int)(s / D / NT);
        seq.push_back(perm[m + d - k]);
    }
    const int len = to - from + 1;
    if ((int)seq.size() != len) return false;
    reverse(seq.begin(), seq.end());
    const double before = curScore;
    const ll beforeC = curC;
    vector<int> old(perm.begin() + from, perm.begin() + to + 1);
    if (equal(old.begin(), old.end(), seq.begin())) return false;
    for (int i = 0; i < len; ++i) perm[from + i] = seq[i];
    rebuild();
    if (curScore > before + 1e-12 && (curC <= B || curC < beforeC)) return true;
    for (int i = 0; i < len; ++i) perm[from + i] = old[i];
    rebuild();
    return false;
}

// ========================================================================================================
// Main
// ========================================================================================================
int main() {
#ifdef _WIN32
    QueryPerformanceFrequency(&T_FREQ);
    QueryPerformanceCounter(&T_START);
#else
    clock_gettime(CLOCK_MONOTONIC, &T_START);
#endif
    if (const char* e = getenv("TL")) CPU_LIMIT = atof(e);
    if (const char* e = getenv("WL")) WALL_LIMIT = atof(e);
    if (const char* e = getenv("SEED")) rs ^= strtoull(e, nullptr, 10) * 0x2545F4914F6CDD1DULL;
    readAll();
    N = (int)readInt();
    L0 = readInt();
    B = readInt();
    invB = 1.0 / (double)B;
    W = N + 1;
    vector<double> Qv(N);
    O.resize(N);
    Pin.resize(N);
    Pout.resize(N);
    totalQ = 0;
    for (int i = 0; i < N; ++i) {
        Qv[i] = readReal();
        O[i] = readInt();
        Pin[i] = readInt();
        Pout[i] = readInt();
        totalQ += Qv[i];
    }
    links.assign((size_t)W * W, PackedLink{0, 0});
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) links[(size_t)i * W + j].s = (uint16_t)llround(readReal() * 600.0);
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) links[(size_t)i * W + j].r = (uint16_t)llround(readReal() * 60000.0);
    {
        // Classify the gain matrix. A high standard deviation against the mean means few strong links.
        double sum = 0, squares = 0;
        for (auto e : links) {
            double x = e.s;
            sum += x;
            squares += x * x;
        }
        double count = max(1, N * (N - 1));
        double avg = sum / count;
        double sd = sqrt(max(0.0, squares / count - avg * avg));
        // Strong mutual links give a graph. In teams, two neighbours of a common agent are usually linked to each other
        // as well, so count the closed triples.
        vector<bitset<512>> peers(N);
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < i; ++j)
                if (min(links[i * W + j].s, links[j * W + i].s) > avg + sd) peers[i][j] = peers[j][i] = 1;
        int triples = 0, closed = 0;
        for (int i = 0; i < N; ++i) {
            int d = (int)peers[i].count();
            triples += d * (d - 1);
            for (int j = 0; j < i; ++j)
                if (peers[i][j]) closed += 2 * (int)(peers[i] & peers[j]).count();
        }
        // beamShare: 1 up to a third of closed triples, 0 from two thirds. N open triples are added as prior evidence.
        beamShare = clamp(2. - 3. * closed / (triples + N), 0., 1.);
        double concentration = clamp(3. * sd * sd / max(1e-10, avg * avg + sd * sd) - 1., 0., 1.);
        costWeight = 3. + 2. * beamShare * (1. - concentration);
        regime = beamShare < .5 ? TEAMS : int(concentration > .5); // int: SPARSE or REGULAR
        polishTime = polishGain = (isTeams() ? .035 : .05);
        if (isSparse()) {
            tailPower = .5556124693877778;
            gateStrength = 2.;
            gateBlend = .68;
            fitDamping = .3;
            minPartnerShare = .045;
            slotSpan = 14.;
            andersonDepth = 3;
            firstFitRounds = 47;
        }
        fifoQueue = (isSparse() ? 0 : 1);
        archiveCap = (isTeams() ? 8192 : 4096);
        sparse = concentration * beamShare;
        annealCostWeight = costWeight * .42250000000000004;
    }
    int M = (int)readInt();
    succ.assign(N, {});
    pred.assign(N, {});
    for (int e = 0; e < M; ++e) {
        int u = (int)readInt() - 1, v = (int)readInt() - 1;
        succ[u].push_back(v);
        pred[v].push_back(u);
    }
    lo.resize(N);
    hi.resize(N);
    for (int i = 0; i < N; ++i) {
        lo[i] = (int)readInt();
        hi[i] = (int)readInt();
    }

    if (N == 1) {
        puts("1");
        return 0;
    }

    for (int i = 0; i < (1 << 12); ++i) logTable[i] = log((i + 0.5) / 4096.0);
    for (int v = 0, t = 0; v < 256; ++v) {
        int r = v * 100 >> 8;
        blockLenTable[v] = (unsigned char)(r < 70 ? 1 : (r < 90 ? 2 : 3 + (t++) % 3));
    }
    {
        vector<int> topo, Lb, Rb;
        propagateBounds(topo, Lb, Rb);
        reaches.assign(N + 1, bitset<512>());
        for (int t = (int)topo.size() - 1; t >= 0; --t) {
            int u = topo[t];
            for (int v : succ[u]) {
                reaches[u] |= reaches[v];
                reaches[u][v] = 1;
            }
        }
    }

    perm.assign(N + 2, N);
    pos.assign(N + 1, 0);
    prefOut.assign(N + 2, 0);
    prefPrice.assign(N + 2, 0);
    vector<vector<int>> starts;
    // The beam does not watch the budget, so it gets less time (or none) when the budget is tight. The room above the
    // cheapest order is measured in average moves of one agent to an end of the route, (maxCost - minCost) / N each.
    vector<int> cheap(N + 2, N);
    iota(cheap.begin() + 1, cheap.begin() + N + 1, 0);
    sort(cheap.begin() + 1, cheap.begin() + N + 1,
         [](int a, int b) { return O[a] * Pin[b] < O[b] * Pin[a]; });
    ll minCost = 0, maxCost = 0, cl = L0, ch = L0;
    for (int k = 1; k <= N; ++k) {
        int a = cheap[k], b = cheap[N + 1 - k];
        minCost += Pin[a] * cl + Pout[a] * O[a];
        cl += O[a];
        maxCost += Pin[b] * ch + Pout[b] * O[b];
        ch += O[b];
    }
    if (maxCost > minCost) beamShare = min(beamShare, double((B - minCost) * N) / (maxCost - minCost) - 1.);
    {

        // No beam if the windows ignore the cost order and the budget is fairly tight.
        double a = 0, b = 0, c = 0, d = 0, e = 0, k = 0;
        for (int t = 0; t < N; ++t) {
            int i = cheap[t + 1];
            if (lo[i] > 1 || hi[i] < N) {
                double y = lo[i] + hi[i];
                a += t;
                b += y;
                c += t * t;
                d += y * y;
                e += t * y;
                k++;
            }
        }
        if (k > 2 && B - minCost < 3 * (maxCost - minCost) &&
            k * e - a * b < .5 * sqrt((k * c - a * a) * (k * d - b * b)))
            beamShare = -1;
    }

    // Beam: a short pass over the reversed instance on regular inputs, then the main pass.
    bool beamed = false;
    if (4 * beamShare > cpuSec()) {
        vector<vector<int>> found;
        double top = -1e300;

        hintFrom = N;
        const double reverseEnd = 3 * (beamShare - 0.5) * (1 - sparse);
        if (N >= 100 && cpuSec() < reverseEnd && wallSec() < 1.5 * reverseEnd) {
            reversedPass = true;
            reverseInstance();
            beamSearch(reverseEnd, 1.5 * reverseEnd, found);
            reverseInstance();
            reversedPass = false;
            for (auto& r : found) reverse(r.begin() + 1, r.end() - 1);
        }
        beamSearch((!isRegular() ? 4.60 : 4.52) * beamShare, WALL_LIMIT - 2.0, found);
        for (auto& r : found) {
            double s;
            ll c;
            if (evalOrder(r, s, c) && s > top) {
                top = s;
                starts.assign(1, r);
                beamed = true;
            }
        }
    }
    if (!beamed) {

        // No beam: three greedy starts.
        buildInitial(perm);
        perm[0] = perm[N + 1] = N;
        starts.push_back(perm);
        {
            vector<int> alt = cheap;
            double val;
            ll cost;
            if (!evalOrder(alt, val, cost)) buildSmith(alt);
            alt[0] = alt[N + 1] = N;
            starts.push_back(alt);
        }
        if (N >= 3 && cpuSec() + 0.8 < CPU_LIMIT) {
            vector<int> path = assignmentPath();
            assignNext.assign(N, -1);
            assignPrev.assign(N, -1);
            for (size_t t = 0; t + 1 < path.size(); ++t) {
                assignNext[path[t]] = path[t + 1];
                assignPrev[path[t + 1]] = path[t];
            }
            vector<int> prefNext(N, -1);
            for (size_t t = 0; t + 1 < path.size(); ++t) prefNext[path[t]] = path[t + 1];
            vector<int> alt;
            buildGuided(prefNext, path[0], alt);
            alt[0] = alt[N + 1] = N;
            starts.push_back(alt);
        }
    }
    {
        int bi = 0;
        double bs = -1e300;
        for (int i = 0; i < (int)starts.size(); ++i) {
            perm = starts[i];
            rebuild();
            if (curScore >= bs) {
                bs = curScore;
                bi = i;
            }
        }
        perm = starts[bi];
        rebuild();
    }

    // Candidate neighbours for annealing.
    const int KS = max(1, min(max(ANNEAL_CANDIDATES, GAIN_CANDIDATES), N - 1));
    int K = max(1, min(ANNEAL_CANDIDATES, N - 1));
    vector<int> candPred((size_t)N * KS), candSucc((size_t)N * KS);
    if (!beamed) {
        vector<int> topo, Lb, Rb;
        propagateBounds(topo, Lb, Rb);
        vector<bitset<512>> anc(N);
        if (CHECK_CANDIDATES)
            for (int a = 0; a < N; ++a)
                for (int b = 0; b < N; ++b)
                    if (reaches[a][b]) anc[b][a] = 1;
        auto canAdj = [&](int a, int b) {
            if (!CHECK_CANDIDATES) return true;
            if (reaches[b][a]) return false;
            if (Lb[a] + 1 > Rb[b] || Lb[b] > Rb[a] + 1) return false;
            if (reaches[a][b] && (reaches[a] & anc[b]).any()) return false;
            return true;
        };
        double inv = 1.0 / max(totalQ + max(curG, 60.0 * (N - 1)), 1e-9);
        vector<pair<double, int>> v;
        for (int x = 0; x < N; ++x) {
            v.clear();
            for (int y = 0; y < N; ++y)
                if (y != x)
                    v.push_back({-(at(y, x).s * inv - 0.002 * at(y, x).r) + (canAdj(y, x) ? 0.0 : 1e3), y});
            partial_sort(v.begin(), v.begin() + KS, v.end());
            for (int t = 0; t < KS; ++t) candPred[(size_t)x * KS + t] = v[t].second;
            v.clear();
            for (int y = 0; y < N; ++y)
                if (y != x)
                    v.push_back({-(at(x, y).s * inv - 0.002 * at(x, y).r) + (canAdj(x, y) ? 0.0 : 1e3), y});
            partial_sort(v.begin(), v.begin() + KS, v.end());
            for (int t = 0; t < KS; ++t) candSucc[(size_t)x * KS + t] = v[t].second;
        }
        if (!assignNext.empty()) {
            auto promote = [&](int* lst, int y) {
                int at0 = KS - 1;
                for (int t = 0; t < KS; ++t)
                    if (lst[t] == y) {
                        at0 = t;
                        break;
                    }
                for (int t = at0; t > 0; --t) lst[t] = lst[t - 1];
                lst[0] = y;
            };
            for (int x = 0; x < N; ++x) {
                if (assignNext[x] >= 0 && canAdj(x, assignNext[x]))
                    promote(&candSucc[(size_t)x * KS], assignNext[x]);
                if (assignPrev[x] >= 0 && canAdj(assignPrev[x], x))
                    promote(&candPred[(size_t)x * KS], assignPrev[x]);
            }
        }
    }

    vector<int> best = perm;
    double bestScore = -1e300;
    auto offer = [&](const vector<int>& r) {
        double v;
        ll c;
        if (evalOrder(r, v, c) && v > bestScore) {
            best = r;
            bestScore = v;
        }
    };
    for (const auto& r : starts) offer(r);
    if (!beamed && cpuSec() + 0.05 < CPU_LIMIT)
        for (int i = 1; i < N; ++i) {
            swap(cheap[i], cheap[i + 1]);
            offer(cheap);
            swap(cheap[i], cheap[i + 1]);
        }
    if (beamed) localSearchShare = 1.0;

    // Temperature scale: the mean change of 2,000 random moves.
    double sumAbs = 0;
    int cnt = 0;
    for (int t = 0; t < 2000; ++t) {
        int a = 1 + rndi(N - 1), c = a + 1 + rndi(N - a), b = a + 1;
        int x0 = perm[a - 1], A0 = perm[a], A1 = perm[b - 1], B0 = perm[b], B1 = perm[c], x1 = perm[c + 1];
        double dG = at(x0, B0).s + at(B1, A0).s + at(A1, x1).s - at(x0, A0).s - at(A1, B0).s - at(B1, x1).s;
        double dE = at(x0, B0).r + at(B1, A0).r + at(A1, x1).r - at(x0, A0).r - at(A1, B0).r - at(B1, x1).r;
        ll sOA = prefOut[b - 1] - prefOut[a - 1], sPA = prefPrice[b - 1] - prefPrice[a - 1];
        ll sOB = prefOut[c] - prefOut[b - 1], sPB = prefPrice[c] - prefPrice[b - 1];
        double d = fabs(log1p(dG * invQG) - (double)(sOB * sPA - sOA * sPB) * invB - 0.002 * dE);
        if (d > 0 && std::isfinite(d) && d < 1e6) {
            sumAbs += d;
            cnt++;
        }
    }
    double base = cnt ? sumAbs / cnt : 1e-4;
    const double T0 = base * TEMP_START, T1 = base * TEMP_END;
    {
        vector<double> cum(K);
        double tot = 0, run = 0;
        for (int r = 0; r < K; ++r) tot += 1.0 / (r + 1);
        for (int r = 0; r < K; ++r) {
            run += 1.0 / (r + 1) / tot;
            cum[r] = run;
        }
        for (int v = 0; v < 256; ++v) {
            const double u = (v + 0.5) / 256.0;
            int r = 0;
            while (r < K - 1 && u > cum[r]) ++r;
            candRankTable[v] = (unsigned char)r;
        }
    }

    // Annealing, for the first 1/15 of the time on inputs without a beam. Runs longer only if no route within budget
    // has been found yet. After a beam its share is zero.
    const double cStart = cpuSec();
    const double polishT = N >= 3 ? min(polishTime, 0.6 * (CPU_LIMIT - cStart)) : 0.0;
    const double saEnd = CPU_LIMIT - polishT;
    const double wallEnd = WALL_LIMIT - polishT * 1.5;
    double T = T0;
    ll iter = 0;
    int lamSamples = 0, lamOver = 0;
    int sinceRebuild = 0;
    const int shortCap = min(N - 1, 18);
    {
        const double rStart = cpuSec();
        const double rEnd = rStart + (1.0 - localSearchShare) * (saEnd - rStart);
        const double span = max(0.01, rEnd - rStart);
        const double rwStart = wallSec();
        const double rwEnd = rwStart + (1.0 - localSearchShare) * (wallEnd - rwStart);
        const double wspan = max(0.01, rwEnd - rwStart);
        bool met = curC <= B;
        const double T0r = T0;
        T = T0r;
        while (true) {
            if ((iter & 511) == 0) {
                const double c = cpuSec(), w = wallSec();
                if (w >= wallEnd) break;
                const double prog = max((c - rStart) / span, (w - rwStart) / wspan);
                if ((c >= rEnd || w >= rwEnd) && (met || c >= saEnd || w >= wallEnd)) break;
                T = T0r * pow(T1 / T0r, TEMP_SHAPE == 1.0 ? min(1.0, prog) : pow(min(1.0, prog), TEMP_SHAPE));
                if (adaptiveCost) {
                    ++lamSamples;
                    if (curC > B) ++lamOver;
                    if (lamSamples >= 32) {
                        const double fr = (double)lamOver / lamSamples;
                        if (fr > 0.2)
                            annealCostWeight *= costWeightStep;
                        else if (fr < 0.05)
                            annealCostWeight =
                                max(costWeight * .42250000000000004, annealCostWeight / costWeightStep);
                        lamSamples = lamOver = 0;
                        curScore = fullScore(curG, curE, curC);
                    }
                }
            }
            ++iter;
            const uint64_t R = rnd();
            const double thr = T * logTable[R >> 52];
            static const unsigned char MTC[20] = {0, 65, 1, 80, 2, 3,  95, 4,  5,  66,
                                                  6, 81, 7, 8,  9, 67, 10, 82, 11, 96};
            const int mt = MTC[iter % 20];
            int dist = 1;
            uint64_t R2 = 0;
            if (mt >= PCT_GUIDED) {
                R2 = rnd();
                const uint64_t dv = (R2 >> 8) & 0xFFFF;
                dist = (R2 & 3) == 3 ? 1 + (int)(dv * (uint64_t)(N - 1) >> 16)
                                     : 1 + (int)(dv * (uint64_t)shortCap >> 16);
            }
            if (mt < PCT_GUIDED + PCT_SHORT_SHIFT + PCT_LONG_SHIFT) {
                int a, b, c;
                if (mt < PCT_GUIDED) {
                    int Lb = blockLenTable[(R >> 16) & 0xFF];
                    if (Lb >= N) Lb = 1;
                    const int i = 1 + (int)((R & 0xFFFF) * (uint64_t)(N - Lb + 1) >> 16), e = i + Lb - 1;
                    const int kc = candRankTable[(R >> 26) & 0xFF];
                    const int dp = (int)((R >> 34) & 1), ds = 1 - dp;
                    const int* lst = dp ? &candPred[(size_t)perm[i] * KS] : &candSucc[(size_t)perm[e] * KS];
                    const int j = pos[lst[kc]];
                    const bool left = j < i, right = j > e + ds;
                    if (!(left | right)) continue;
                    a = left ? j + dp : i;
                    b = left ? i : e + 1;
                    c = left ? e : j - ds;
                    if (a >= b || b > c) continue;
                } else if (mt < PCT_GUIDED + PCT_SHORT_SHIFT) {
                    const int r = (int)(((R2 >> 24) & 0xFF) * 100 >> 8);
                    int Lb = r < 60 ? 1 : (r < 85 ? 2 : 3 + (int)(((R2 >> 32) & 0xFF) * 4 >> 8));
                    if (Lb >= N) Lb = 1;
                    const int pv = (int)(((R2 >> 40) & 0xFFFF) * (uint64_t)(N - Lb) >> 16);
                    if (R2 & 4) {
                        a = 1 + pv;
                        b = a + Lb;
                        c = min(N, b - 1 + dist);
                    } else {
                        b = 2 + pv;
                        c = b + Lb - 1;
                        a = max(1, b - dist);
                    }
                } else {
                    a = 1 + rndi(N - 1);
                    int room = N - a;
                    int len = 2 + rndi(min(room, 2 * dist + 1));
                    c = min(N, a + len - 1);
                    b = a + 1 + rndi(c - a);
                }
                const int x0 = perm[a - 1], A0 = perm[a], A1 = perm[b - 1], B0 = perm[b], B1 = perm[c],
                          x1 = perm[c + 1];
                const Link &n1 = at(x0, B0), &n2 = at(B1, A0), &n3 = at(A1, x1);
                const Link &o1 = linkCache[a - 1], &o2 = linkCache[b - 1], &o3 = linkCache[c];
                double dG = (double)n1.s + n2.s + n3.s - o1.s - o2.s - o3.s;
                double dE = (double)n1.r + n2.r + n3.r - o1.r - o2.r - o3.r;
                ll sOA = prefOut[b - 1] - prefOut[a - 1], sPA = prefPrice[b - 1] - prefPrice[a - 1];
                ll sOB = prefOut[c] - prefOut[b - 1], sPB = prefPrice[c] - prefPrice[b - 1];
                ll dC = sOB * sPA - sOA * sPB;
                double d = deltaScore(dG, dE, dC);
                if (d < thr) continue;
                if (!shiftFeasible(a, b, c)) continue;
                applyShift(a, b, c);
                curG += dG;
                curE += dE;
                curC += dC;
                curScore += d;
                invQG = 1.0 / max(totalQ + curG, 1e-12);
            } else {
                int la, lc, a1, a2, c1, c2;
                if (GUIDED_SWAP_PCT > 0 && rndi(100) < GUIDED_SWAP_PCT) {
                    const int L = (rndi(4) == 0) ? 2 : 1;
                    const int i = 2 + rndi(N - L);
                    const int y = candSucc[(size_t)perm[i - 1] * KS + rndi(K)];
                    const int j = pos[y];
                    if (j + L - 1 > N) continue;
                    const int s1 = min(i, j), s2 = max(i, j);
                    if (s2 - s1 < L + 1) continue;
                    la = lc = L;
                    a1 = s1;
                    a2 = s1 + L - 1;
                    c1 = s2;
                    c2 = s2 + L - 1;
                } else {
                    la = 1 + (rndi(4) == 0 ? 1 + rndi(2) : 0);
                    lc = 1 + (rndi(4) == 0 ? 1 + rndi(2) : 0);
                    const int span2 = la + lc + dist;
                    if (dist < 1 || span2 > N) continue;
                    a1 = 1 + rndi(N - span2 + 1);
                    a2 = a1 + la - 1;
                    c2 = a1 + span2 - 1;
                    c1 = c2 - lc + 1;
                }
                const int pa = perm[a1 - 1], A0 = perm[a1], A1 = perm[a2], m0 = perm[a2 + 1];
                const int m1 = perm[c1 - 1], C0 = perm[c1], C1 = perm[c2], nc = perm[c2 + 1];
                const Link &n1 = at(pa, C0), &n2 = at(C1, m0), &n3 = at(m1, A0), &n4 = at(A1, nc);
                const Link &o1 = linkCache[a1 - 1], &o2 = linkCache[a2], &o3 = linkCache[c1 - 1],
                           &o4 = linkCache[c2];
                double dG = (double)n1.s + n2.s + n3.s + n4.s - o1.s - o2.s - o3.s - o4.s;
                double dE = (double)n1.r + n2.r + n3.r + n4.r - o1.r - o2.r - o3.r - o4.r;
                ll OA = prefOut[a2] - prefOut[a1 - 1], PA = prefPrice[a2] - prefPrice[a1 - 1];
                ll OB = prefOut[c1 - 1] - prefOut[a2], PB = prefPrice[c1 - 1] - prefPrice[a2];
                ll OC = prefOut[c2] - prefOut[c1 - 1], PC = prefPrice[c2] - prefPrice[c1 - 1];
                ll dC = (OC * PB + OC * PA + OB * PA) - (OA * PB + OA * PC + OB * PC);
                double d = deltaScore(dG, dE, dC);
                if (d < thr) continue;
                if (!swapFeasible(a1, a2, c1, c2)) continue;
                applySwap(a1, a2, c1, c2);
                curG += dG;
                curE += dE;
                curC += dC;
                curScore += d;
                invQG = 1.0 / max(totalQ + curG, 1e-12);
            }
            if (curC <= B) {
                met = true;
                const double ts = adaptiveCost
                                      ? log(max(totalQ + curG, 1e-12)) - (double)curC * invB - 0.002 * curE
                                      : curScore;
                if (ts > bestScore) {
                    bestScore = ts;
                    best = perm;
                }
            }
            if (++sinceRebuild >= 100000) {
                sinceRebuild = 0;
                rebuild();
            }
        }
    }

    // From here on, the true score.
    if (adaptiveCost) {
        annealCostWeight = 1.0;
        adaptiveCost = 0;
        rebuild();
    }
    if (localSearchShare > 0 && N >= 4 && bestScore > -1e299 && cpuSec() < saEnd && wallSec() < wallEnd) {
        perm = best;
        rebuild();
        const double reserve =
            isTeams() ? 0. : min(2. * 0.015 * N / 500.0, 0.10 * max(0.0, saEnd - cpuSec()));
        guidedLocalSearch(isTeams() ? CPU_LIMIT - min(0.035, 0.4 * polishT) : saEnd - reserve,
                          wallEnd - 1.5 * reserve, best, bestScore);
        if (!archive.empty()) {
            archiveRoute(best);
            const double bandTime = min(0.035, 0.4 * polishT);
            joinPrefixes(best, bestScore, CPU_LIMIT - bandTime, WALL_LIMIT - 1.5 * bandTime);
        }
    }

    if (polishT > 0 && bestScore > -1e299) {
        perm = best;
        rebuild();

        // Window DP until nothing improves or time is up.
        while (cpuSec() < CPU_LIMIT && wallSec() < WALL_LIMIT) {
            bool imp = windowDP(WINDOW);
            if (!imp) break;
        }
        if (curC <= B && curScore > bestScore) {
            bestScore = curScore;
            best = perm;
        }
    }

    // Final check. Fall back to any valid route.
    double s;
    ll c;
    if (!evalOrder(best, s, c)) {
        if (evalOrder(perm, s, c))
            best = perm;
        else {
            // Recheck every initial route, including the ratio-ordered one.
            for (const auto& r : starts)
                if (evalOrder(r, s, c)) {
                    best = r;
                    break;
                }
        }
    }
    string outS;
    outS.reserve((size_t)N * 4);
    for (int k = 1; k <= N; ++k) {
        outS += to_string(best[k] + 1);
        outS += (k == N ? '\n' : ' ');
    }
    fputs(outS.c_str(), stdout);
    return 0;
}

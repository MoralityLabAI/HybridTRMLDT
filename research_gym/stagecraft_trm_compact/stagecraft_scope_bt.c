/*
 * stagecraft_scope_bt.c
 *
 * Exact, thread-safe C11 scope-ordered backtracking (Scope-BT) oracle for
 * Stagecraft spool-gate constraint satisfaction problems.
 *
 * Design properties:
 *   - Zero mutable global state (all search state lives on the stack).
 *   - Portable C11 shared library ABI (MSVC /O2 /LD, Clang/GCC -O2 -shared -fPIC).
 *   - Unary constraint folding into per-gate domain bitmasks before search.
 *   - Greedy scope-closing variable ordering placing domain-size-1 (locked/forced)
 *     gates first, then maximizing immediate constraint closure and degree.
 *   - Exact solution enumeration up to caller-specified `limit`.
 */

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#if defined(_WIN32) || defined(__CYGWIN__)
#  define SC_API __declspec(dllexport)
#elif defined(__GNUC__) || defined(__clang__)
#  define SC_API __attribute__((visibility("default")))
#else
#  define SC_API
#endif

#define SC_ABI_VERSION 1
#define SC_MAX_G 32
#define SC_MAX_K 8
#define SC_MAX_CONSTRAINTS 256
#define SC_MAX_ARITY 10

static inline int sc_popcount8(uint8_t x) {
    int c = 0;
    while (x) {
        x &= (uint8_t)(x - 1u);
        c++;
    }
    return c;
}

static inline int sc_popcount32(uint32_t x) {
    int c = 0;
    while (x) {
        x &= (x - 1u);
        c++;
    }
    return c;
}

typedef struct {
    int G;
    int K;
    int limit;
    int n_sols;
    uint64_t nodes;
    uint8_t order[SC_MAX_G];
    uint8_t dom_masks[SC_MAX_G];
    uint8_t assign[SC_MAX_G];
    int bucket_head[SC_MAX_G];
    int bucket_next[SC_MAX_CONSTRAINTS];
    int c_arity[SC_MAX_CONSTRAINTS];
    const uint8_t *c_scope[SC_MAX_CONSTRAINTS];
    const uint8_t *c_table[SC_MAX_CONSTRAINTS];
    uint8_t *out_solutions;
} SolveCtx;

static void sc_dfs(SolveCtx *ctx, int depth) {
    if (ctx->n_sols >= ctx->limit) {
        return;
    }
    if (depth == ctx->G) {
        uint8_t *dst = ctx->out_solutions + (size_t)ctx->n_sols * (size_t)ctx->G;
        memcpy(dst, ctx->assign, (size_t)ctx->G);
        ctx->n_sols++;
        return;
    }

    const int g = (int)ctx->order[depth];
    const uint8_t mask = ctx->dom_masks[g];
    const int K = ctx->K;
    const int head = ctx->bucket_head[depth];

    for (int v = 0; v < K; v++) {
        if (!((mask >> v) & 1u)) {
            continue;
        }
        ctx->assign[g] = (uint8_t)v;
        ctx->nodes++;

        int ok = 1;
        for (int ci = head; ci != -1; ci = ctx->bucket_next[ci]) {
            const int arity = ctx->c_arity[ci];
            const uint8_t *sc = ctx->c_scope[ci];
            int idx = 0;
            for (int p = 0; p < arity; p++) {
                idx = idx * K + (int)ctx->assign[sc[p]];
            }
            if (!ctx->c_table[ci][idx]) {
                ok = 0;
                break;
            }
        }

        if (ok) {
            sc_dfs(ctx, depth + 1);
            if (ctx->n_sols >= ctx->limit) {
                return;
            }
        }
    }
}

SC_API int stagecraft_scope_bt_abi_version(void) {
    return SC_ABI_VERSION;
}

SC_API int stagecraft_scope_bt_build_dense(
    const uint8_t *flat_tuples,
    int n_tuples,
    int arity,
    int K,
    uint8_t *out_dense,
    int dense_len
) {
    if (K < 1 || K > SC_MAX_K || arity < 0 || arity > SC_MAX_ARITY || n_tuples < 0 || out_dense == NULL) {
        return -1;
    }
    int expected = 1;
    for (int i = 0; i < arity; i++) {
        if (expected > 10000000 / K) {
            return -1;
        }
        expected *= K;
    }
    if (dense_len != expected) {
        return -1;
    }

    memset(out_dense, 0, (size_t)dense_len);
    if (arity == 0) {
        if (n_tuples > 0) {
            out_dense[0] = 1;
        }
        return 0;
    }
    if (n_tuples > 0 && flat_tuples == NULL) {
        return -1;
    }

    const uint8_t k_u8 = (uint8_t)K;
    for (int i = 0; i < n_tuples; i++) {
        const uint8_t *t = flat_tuples + (size_t)i * (size_t)arity;
        int idx = 0;
        int valid = 1;
        for (int p = 0; p < arity; p++) {
            uint8_t v = t[p];
            if (v >= k_u8) {
                valid = 0;
                break;
            }
            idx = idx * K + (int)v;
        }
        if (valid) {
            out_dense[idx] = 1;
        }
    }
    return 0;
}

SC_API int stagecraft_scope_bt_solve_dense(
    int G,
    int K,
    const uint8_t *dom_masks,
    int n_constraints,
    const uint8_t *arities,
    const int32_t *scope_offsets,
    const uint8_t *scopes_flat,
    const int32_t *table_offsets,
    const uint8_t *tables_flat,
    int limit,
    const int32_t *order_override,
    uint8_t *out_solutions,
    uint64_t *out_nodes
) {
    if (G < 0 || G > SC_MAX_G || K < 1 || K > SC_MAX_K || n_constraints < 0 || n_constraints > SC_MAX_CONSTRAINTS) {
        return -1;
    }
    if (limit <= 0) {
        if (out_nodes != NULL) {
            *out_nodes = 0;
        }
        return 0;
    }
    if (G > 0 && (dom_masks == NULL || out_solutions == NULL)) {
        return -1;
    }
    if (n_constraints > 0 && (arities == NULL || scope_offsets == NULL || table_offsets == NULL || tables_flat == NULL)) {
        return -1;
    }

    SolveCtx ctx;
    ctx.G = G;
    ctx.K = K;
    ctx.limit = limit;
    ctx.n_sols = 0;
    ctx.nodes = 0;
    ctx.out_solutions = out_solutions;

    const uint8_t full_mask = (uint8_t)((1u << K) - 1u);
    for (int g = 0; g < G; g++) {
        ctx.dom_masks[g] = (uint8_t)(dom_masks[g] & full_mask);
        if (ctx.dom_masks[g] == 0) {
            if (out_nodes != NULL) {
                *out_nodes = 1;
            }
            return 0;
        }
    }

    int n_active = 0;
    uint32_t active_mask[SC_MAX_CONSTRAINTS];

    for (int ci = 0; ci < n_constraints; ci++) {
        const int arity = (int)arities[ci];
        if (arity < 0 || arity > SC_MAX_ARITY) {
            return -1;
        }
        const int32_t toff = table_offsets[ci];
        if (toff < 0) {
            return -1;
        }
        const uint8_t *tbl = tables_flat + toff;

        if (arity == 0) {
            if (!tbl[0]) {
                if (out_nodes != NULL) {
                    *out_nodes = 1;
                }
                return 0;
            }
            continue;
        }

        if (scopes_flat == NULL || scope_offsets[ci] < 0) {
            return -1;
        }
        const uint8_t *sc = scopes_flat + scope_offsets[ci];
        for (int p = 0; p < arity; p++) {
            if ((int)sc[p] >= G) {
                return -1;
            }
        }

        if (arity == 1) {
            const int g = (int)sc[0];
            uint8_t allow = 0;
            for (int v = 0; v < K; v++) {
                if (tbl[v]) {
                    allow |= (uint8_t)(1u << v);
                }
            }
            ctx.dom_masks[g] &= allow;
            if (ctx.dom_masks[g] == 0) {
                if (out_nodes != NULL) {
                    *out_nodes = 1;
                }
                return 0;
            }
            continue;
        }

        uint32_t smask = 0;
        for (int p = 0; p < arity; p++) {
            smask |= (1u << sc[p]);
        }
        ctx.c_arity[n_active] = arity;
        ctx.c_scope[n_active] = sc;
        ctx.c_table[n_active] = tbl;
        active_mask[n_active] = smask;
        n_active++;
    }

    if (G == 0) {
        if (out_nodes != NULL) {
            *out_nodes = 1;
        }
        return 1;
    }

    /* Choose variable ordering */
    if (order_override != NULL) {
        uint32_t seen = 0;
        for (int i = 0; i < G; i++) {
            int g = (int)order_override[i];
            if (g < 0 || g >= G || ((seen >> g) & 1u)) {
                return -1;
            }
            seen |= (1u << g);
            ctx.order[i] = (uint8_t)g;
        }
    } else {
        uint32_t placed = 0;
        int dom_sizes[SC_MAX_G];
        for (int g = 0; g < G; g++) {
            dom_sizes[g] = sc_popcount8(ctx.dom_masks[g]);
        }

        for (int step = 0; step < G; step++) {
            int has_unit = 0;
            for (int g = 0; g < G; g++) {
                if (!((placed >> g) & 1u) && dom_sizes[g] == 1) {
                    has_unit = 1;
                    break;
                }
            }

            int best_g = -1;
            int best_closes = -1;
            int best_nearly = -1;
            int best_touches = -1;
            int best_neg_dom = -100;

            for (int g = 0; g < G; g++) {
                if ((placed >> g) & 1u) {
                    continue;
                }
                if (has_unit && dom_sizes[g] != 1) {
                    continue;
                }
                const uint32_t gbit = (1u << g);
                int closes = 0;
                int nearly = 0;
                int touches = 0;

                for (int ai = 0; ai < n_active; ai++) {
                    uint32_t rem = active_mask[ai] & ~placed;
                    if (rem == 0 || !(rem & gbit)) {
                        continue;
                    }
                    touches++;
                    if (rem == gbit) {
                        closes++;
                    } else if (sc_popcount32(rem) == 2) {
                        nearly++;
                    }
                }

                const int neg_dom = -dom_sizes[g];
                int better = 0;
                if (best_g == -1) {
                    better = 1;
                } else if (closes != best_closes) {
                    better = closes > best_closes;
                } else if (nearly != best_nearly) {
                    better = nearly > best_nearly;
                } else if (touches != best_touches) {
                    better = touches > best_touches;
                } else if (neg_dom != best_neg_dom) {
                    better = neg_dom > best_neg_dom;
                }
                if (better) {
                    best_g = g;
                    best_closes = closes;
                    best_nearly = nearly;
                    best_touches = touches;
                    best_neg_dom = neg_dom;
                }
            }

            ctx.order[step] = (uint8_t)best_g;
            placed |= (1u << best_g);
        }
    }

    /* Bucket active constraints by max assigned depth (preserving constraint order) */
    int pos_of_gate[SC_MAX_G];
    int bucket_tail[SC_MAX_G];
    for (int d = 0; d < G; d++) {
        pos_of_gate[ctx.order[d]] = d;
        ctx.bucket_head[d] = -1;
        bucket_tail[d] = -1;
    }

    for (int ai = 0; ai < n_active; ai++) {
        int max_d = 0;
        const int arity = ctx.c_arity[ai];
        const uint8_t *sc = ctx.c_scope[ai];
        for (int p = 0; p < arity; p++) {
            int d = pos_of_gate[sc[p]];
            if (d > max_d) {
                max_d = d;
            }
        }
        ctx.bucket_next[ai] = -1;
        if (ctx.bucket_head[max_d] == -1) {
            ctx.bucket_head[max_d] = ai;
        } else {
            ctx.bucket_next[bucket_tail[max_d]] = ai;
        }
        bucket_tail[max_d] = ai;
    }

    sc_dfs(&ctx, 0);

    if (out_nodes != NULL) {
        *out_nodes = ctx.nodes;
    }
    return ctx.n_sols;
}

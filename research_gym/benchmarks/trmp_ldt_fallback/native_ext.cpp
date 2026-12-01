// Extended native C++17 module for TRMP-LDT-FALLBACK-GYM-01:
// 1. General k-CNF incremental WalkSAT local search (supports arbitrary clause widths >= 1).
// 2. Standalone independent DRAT (RUP + RAT) UNSAT proof verifier with zero external solver dependencies.

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

struct KSearch {
    int n, m;
    std::vector<int> offsets;   // size m + 1
    std::vector<int> literals;  // size offsets[m]
    std::vector<int> count;     // satisfied literal count per clause
    std::vector<int> unsat;     // list of unsatisfied clause indices
    std::vector<int> where;     // position in unsat, or -1
    std::vector<std::vector<std::pair<int, int>>> occurrence; // var -> (clause_idx, literal)
    std::vector<int8_t> a, best_a;
    std::mt19937_64 rng;
    int best = 0, used = 0, last_best = 0, stall = 0;
    double noise = 0.35;

    KSearch(int n_, int m_, const int* off, const int* lits, uint64_t seed, double noise_)
        : n(n_),
          m(m_),
          offsets(off, off + m_ + 1),
          literals(lits, lits + off[m_]),
          count(m_, 0),
          where(m_, -1),
          occurrence(n_),
          a(n_, 0),
          best_a(n_, 0),
          rng(seed),
          noise(noise_) {
        for (int i = 0; i < n; ++i) {
            a[i] = static_cast<int8_t>(rng() & 1ULL);
        }
        for (int j = 0; j < m; ++j) {
            int s = offsets[j], e = offsets[j + 1];
            int sat_cnt = 0;
            for (int p = s; p < e; ++p) {
                int lit = literals[p];
                int v = std::abs(lit) - 1;
                occurrence[v].push_back({j, lit});
                if ((a[v] != 0) == (lit > 0)) {
                    ++sat_cnt;
                }
            }
            count[j] = sat_cnt;
            if (sat_cnt == 0) {
                add_unsat(j);
            }
        }
        best = static_cast<int>(unsat.size());
        best_a = a;
        last_best = best;
    }

    inline void add_unsat(int j) {
        where[j] = static_cast<int>(unsat.size());
        unsat.push_back(j);
    }

    inline void remove_unsat(int j) {
        int i = where[j];
        int last = unsat.back();
        unsat[i] = last;
        where[last] = i;
        unsat.pop_back();
        where[j] = -1;
    }

    inline int delta(int x) const {
        int d = 0;
        bool val = (a[x] != 0);
        for (const auto& oc : occurrence[x]) {
            int j = oc.first;
            bool lit_true = (val == (oc.second > 0));
            if (lit_true) {
                if (count[j] == 1) ++d;
            } else {
                if (count[j] == 0) --d;
            }
        }
        return d;
    }

    inline void flip(int x) {
        bool val = (a[x] != 0);
        for (const auto& oc : occurrence[x]) {
            int j = oc.first;
            bool lit_true = (val == (oc.second > 0));
            int old_c = count[j];
            int new_c = old_c + (lit_true ? -1 : 1);
            count[j] = new_c;
            if (old_c == 0 && new_c > 0) remove_unsat(j);
            else if (old_c > 0 && new_c == 0) add_unsat(j);
        }
        a[x] ^= 1;
    }

    void advance(int k) {
        last_best = best;
        std::vector<int> tied;
        tied.reserve(16);
        for (int z = 0; z < k && best > 0; ++z) {
            int cl = unsat[rng() % unsat.size()];
            int s = offsets[cl], e = offsets[cl + 1];
            int width = e - s;
            if (width <= 0) break;
            int x = 0;
            if (std::generate_canonical<double, 53>(rng) < noise) {
                x = std::abs(literals[s + static_cast<int>(rng() % width)]) - 1;
            } else {
                int dmin = 1000000000;
                tied.clear();
                for (int p = s; p < e; ++p) {
                    int v = std::abs(literals[p]) - 1;
                    int d = delta(v);
                    if (d < dmin) {
                        dmin = d;
                        tied.clear();
                        tied.push_back(v);
                    } else if (d == dmin) {
                        tied.push_back(v);
                    }
                }
                x = tied[rng() % tied.size()];
            }
            flip(x);
            ++used;
            if (static_cast<int>(unsat.size()) < best) {
                best = static_cast<int>(unsat.size());
                best_a = a;
            }
        }
        stall = (best < last_best) ? 0 : (stall + 1);
    }

    bool check() const {
        int b = 0;
        for (int j = 0; j < m; ++j) {
            int cur_sat = 0, best_sat = 0;
            for (int p = offsets[j]; p < offsets[j + 1]; ++p) {
                int lit = literals[p];
                int v = std::abs(lit) - 1;
                if ((a[v] != 0) == (lit > 0)) ++cur_sat;
                if ((best_a[v] != 0) == (lit > 0)) ++best_sat;
            }
            if (cur_sat != count[j]) return false;
            if ((cur_sat == 0) != (where[j] >= 0)) return false;
            if (where[j] >= 0 && unsat[where[j]] != j) return false;
            if (best_sat == 0) ++b;
        }
        return b == best;
    }
};

// ---------------- Independent DRAT (RUP + RAT) Proof Verifier ----------------

struct DRATChecker {
    int max_var = 0;
    struct Clause {
        std::vector<int> lits;
        uint64_t sig = 0;
        bool active = true;
    };
    std::vector<Clause> db;
    std::unordered_map<uint64_t, std::vector<int>> sig_map;
    std::vector<std::vector<int>> occ; // lit_idx -> clause ids
    std::vector<int8_t> val;           // 0 = unassigned, 1 = true, -1 = false (indexed by var 1..max_var)
    std::vector<int> trail;
    std::vector<std::vector<int>> watches;
    std::vector<int> unit_clauses;
    bool has_empty_clause = false;

    static inline uint64_t hash_lit(int lit) {
        uint64_t x = static_cast<uint64_t>(static_cast<int64_t>(lit) * 0x9e3779b97f4a7c15ULL);
        x ^= x >> 30;
        x *= 0xbf58476d1ce4e5b9ULL;
        x ^= x >> 27;
        x *= 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    }

    static inline uint64_t clause_sig(const std::vector<int>& lits) {
        uint64_t h = static_cast<uint64_t>(lits.size()) * 0x517cc1b727220a95ULL;
        for (int l : lits) h ^= hash_lit(l);
        return h;
    }

    static inline int lit_idx(int lit) {
        int v = std::abs(lit);
        return (v << 1) | (lit < 0 ? 1 : 0);
    }

    inline int lit_val(int lit) const {
        int v = std::abs(lit);
        if (v > max_var) return 0;
        int8_t s = val[v];
        if (s == 0) return 0;
        return ((lit > 0) ? s : -s);
    }

    void ensure_var(int v) {
        if (v > max_var) {
            max_var = v;
            val.resize(max_var + 1, 0);
            watches.resize((max_var + 1) * 2);
            occ.resize((max_var + 1) * 2);
        }
    }

    static bool normalize_clause(std::vector<int>& lits) {
        // Returns true if tautology (contains l and -l)
        std::sort(lits.begin(), lits.end(), [](int a, int b) {
            int aa = std::abs(a), bb = std::abs(b);
            return aa != bb ? aa < bb : a < b;
        });
        lits.erase(std::unique(lits.begin(), lits.end()), lits.end());
        for (size_t i = 1; i < lits.size(); ++i) {
            if (lits[i] == -lits[i - 1]) return true;
        }
        return false;
    }

    void add_clause_to_db(std::vector<int> lits) {
        if (normalize_clause(lits)) return; // tautology adds no constraint
        int cid = static_cast<int>(db.size());
        uint64_t sig = clause_sig(lits);
        for (int lit : lits) ensure_var(std::abs(lit));
        db.push_back({lits, sig, true});
        sig_map[sig].push_back(cid);
        for (int lit : lits) occ[lit_idx(lit)].push_back(cid);
        if (lits.empty()) {
            has_empty_clause = true;
        } else if (lits.size() == 1) {
            unit_clauses.push_back(cid);
        } else {
            watches[lit_idx(lits[0])].push_back(cid);
            watches[lit_idx(lits[1])].push_back(cid);
        }
    }

    bool delete_clause_from_db(std::vector<int> lits) {
        if (normalize_clause(lits)) return false;
        if (lits.empty()) return false;
        uint64_t sig = clause_sig(lits);
        auto it = sig_map.find(sig);
        if (it == sig_map.end()) return false;
        auto& bucket = it->second;
        for (size_t idx = bucket.size(); idx > 0; --idx) {
            int cid = bucket[idx - 1];
            if (!db[cid].active || db[cid].lits.size() != lits.size()) continue;
            std::vector<int> tmp = db[cid].lits;
            normalize_clause(tmp);
            if (tmp == lits) {
                db[cid].active = false;
                bucket[idx - 1] = bucket.back();
                bucket.pop_back();
                return true;
            }
        }
        return false;
    }

    inline bool assign_lit(int lit) {
        int cur = lit_val(lit);
        if (cur == -1) return false; // conflict
        if (cur == 1) return true;   // already set
        int v = std::abs(lit);
        val[v] = (lit > 0) ? 1 : -1;
        trail.push_back(v);
        return true;
    }

    void backtrack_to(size_t mark) {
        while (trail.size() > mark) {
            val[trail.back()] = 0;
            trail.pop_back();
        }
    }

    // Propagate from trail index qhead. Returns true if conflict derived!
    bool propagate(size_t qhead) {
        while (qhead < trail.size()) {
            int v = trail[qhead++];
            int false_lit = (val[v] == 1) ? -v : v;
            int widx = lit_idx(false_lit);
            auto& wlist = watches[widx];
            size_t j = 0;
            for (size_t i = 0; i < wlist.size(); ++i) {
                int cid = wlist[i];
                if (!db[cid].active) {
                    continue; // prune deleted clause from watch list
                }
                auto& cl = db[cid].lits;
                if (cl[0] == false_lit) std::swap(cl[0], cl[1]);
                // Now cl[1] == false_lit
                if (lit_val(cl[0]) == 1) {
                    wlist[j++] = cid;
                    continue;
                }
                bool found_new = false;
                for (size_t k = 2; k < cl.size(); ++k) {
                    if (lit_val(cl[k]) != -1) {
                        std::swap(cl[1], cl[k]);
                        watches[lit_idx(cl[1])].push_back(cid);
                        found_new = true;
                        break;
                    }
                }
                if (found_new) continue;
                // Keep watching cl[1]
                wlist[j++] = cid;
                if (lit_val(cl[0]) == -1) {
                    // Copy remaining watches before returning conflict
                    for (size_t r = i + 1; r < wlist.size(); ++r) wlist[j++] = wlist[r];
                    wlist.resize(j);
                    return true;
                }
                // Unit propagation on cl[0]
                if (!assign_lit(cl[0])) {
                    for (size_t r = i + 1; r < wlist.size(); ++r) wlist[j++] = wlist[r];
                    wlist.resize(j);
                    return true;
                }
            }
            wlist.resize(j);
        }
        return false;
    }

    // Enqueue all active unit clauses. Returns true on immediate conflict.
    bool seed_units() {
        if (has_empty_clause) return true;
        for (int cid : unit_clauses) {
            if (!db[cid].active) continue;
            if (!assign_lit(db[cid].lits[0])) return true;
        }
        return propagate(0);
    }

    bool check_rup(const std::vector<int>& clause) {
        size_t mark = trail.size();
        if (seed_units()) {
            backtrack_to(mark);
            return true;
        }
        size_t qhead = trail.size();
        for (int lit : clause) {
            ensure_var(std::abs(lit));
            if (!assign_lit(-lit)) {
                backtrack_to(mark);
                return true;
            }
        }
        bool conflict = propagate(qhead);
        backtrack_to(mark);
        return conflict;
    }

    // Check RAT on pivot = clause[0]
    bool check_rat(const std::vector<int>& clause) {
        if (clause.empty()) return false;
        int pivot = clause[0];
        ensure_var(std::abs(pivot));
        int neg_pivot = -pivot;

        size_t base_mark = trail.size();
        if (seed_units()) {
            backtrack_to(base_mark);
            return true;
        }
        size_t q0 = trail.size();
        for (int lit : clause) {
            ensure_var(std::abs(lit));
            if (!assign_lit(-lit)) {
                backtrack_to(base_mark);
                return true;
            }
        }
        if (propagate(q0)) {
            backtrack_to(base_mark);
            return true;
        }

        // For every active clause D containing -pivot, resolvent (C u D \ {pivot, -pivot}) must be RUP
        // Equivalently: assuming ~C (already on trail), assuming ~(D \ {-pivot}) must yield conflict.
        const auto& candidates = occ[lit_idx(neg_pivot)];
        for (int cid : candidates) {
            if (!db[cid].active) continue;
            size_t step_mark = trail.size();
            size_t q1 = trail.size();
            bool conflict = false;
            for (int lit : db[cid].lits) {
                if (lit == neg_pivot) continue;
                int v = lit_val(lit);
                if (v == 1) {
                    // Resolvent is tautology because ~lit is in C? No, lit is already true under ~C
                    // Wait: if lit is true under ~C, then ~lit is false, so assigning -lit causes immediate conflict!
                    conflict = true;
                    break;
                }
                if (!assign_lit(-lit)) {
                    conflict = true;
                    break;
                }
            }
            if (!conflict) {
                conflict = propagate(q1);
            }
            backtrack_to(step_mark);
            if (!conflict) {
                backtrack_to(base_mark);
                return false;
            }
        }
        backtrack_to(base_mark);
        return true;
    }
};

} // namespace

extern "C" {

void* ksearch_new(int n, int m, const int* offsets, const int* lits, uint64_t seed, double noise) {
    return new KSearch(n, m, offsets, lits, seed, noise);
}

void ksearch_free(void* p) {
    delete static_cast<KSearch*>(p);
}

void ksearch_advance(void* p, int k, int* stats) {
    auto* s = static_cast<KSearch*>(p);
    s->advance(k);
    stats[0] = s->used;
    stats[1] = s->best;
    stats[2] = static_cast<int>(s->unsat.size());
    stats[3] = s->last_best - s->best;
    stats[4] = s->stall;
}

int ksearch_check(void* p) {
    return static_cast<KSearch*>(p)->check() ? 1 : 0;
}

void ksearch_answer(void* p, int8_t* out) {
    auto* s = static_cast<KSearch*>(p);
    std::memcpy(out, s->best_a.data(), static_cast<size_t>(s->n));
}

// Verify an ASCII DRAT proof against original CNF (n, m, offsets, lits).
// stats_out[4] = {additions_checked, rup_ok, rat_ok, deletions_applied}
// Returns: 1 = VERIFIED_UNSAT_DRAT, 0 = INVALID_OR_INCOMPLETE, -1 = PARSE_ERROR
int drat_verify(int n, int m, const int* offsets, const int* lits, const char* proof_text, int* stats_out) {
    if (stats_out) {
        stats_out[0] = stats_out[1] = stats_out[2] = stats_out[3] = 0;
    }
    if (!proof_text || n < 1 || m < 0) return -1;

    DRATChecker chk;
    chk.ensure_var(n);
    for (int j = 0; j < m; ++j) {
        int s = offsets[j], e = offsets[j + 1];
        std::vector<int> cl;
        cl.reserve(static_cast<size_t>(e - s));
        for (int p = s; p < e; ++p) {
            int lit = lits[p];
            if (lit == 0) return -1;
            cl.push_back(lit);
        }
        chk.add_clause_to_db(std::move(cl));
    }

    int additions = 0, rup_ok = 0, rat_ok = 0, deletions = 0;
    bool derived_empty = false;

    std::istringstream iss(proof_text);
    std::string line;
    while (std::getline(iss, line)) {
        // Trim leading whitespace
        size_t pos = line.find_first_not_of(" \t\r\n");
        if (pos == std::string::npos) continue;
        if (line[pos] == 'c') continue; // comment line

        bool is_delete = false;
        if (line[pos] == 'd' && (pos + 1 == line.size() || std::isspace(static_cast<unsigned char>(line[pos + 1])))) {
            is_delete = true;
            pos += 1;
        }

        std::istringstream lss(line.substr(pos));
        std::vector<int> cl;
        int lit = 0;
        bool saw_zero = false;
        while (lss >> lit) {
            if (lit == 0) {
                saw_zero = true;
                break;
            }
            cl.push_back(lit);
        }
        if (!saw_zero) {
            if (stats_out) {
                stats_out[0] = additions;
                stats_out[1] = rup_ok;
                stats_out[2] = rat_ok;
                stats_out[3] = deletions;
            }
            return -1;
        }

        if (is_delete) {
            if (chk.delete_clause_from_db(std::move(cl))) {
                ++deletions;
            }
            continue;
        }

        // Preserve original first literal as RAT pivot before normalization!
        // Note: check_rup/check_rat operate on clause literals; duplicate literals are harmless in RUP/RAT,
        // tautology clause is trivially valid and skipped.
        bool is_taut = false;
        {
            std::vector<int> tmp = cl;
            is_taut = DRATChecker::normalize_clause(tmp);
        }
        if (is_taut) {
            ++additions;
            ++rup_ok;
            continue;
        }

        ++additions;
        if (chk.check_rup(cl)) {
            ++rup_ok;
        } else if (!cl.empty() && chk.check_rat(cl)) {
            ++rat_ok;
        } else {
            if (stats_out) {
                stats_out[0] = additions;
                stats_out[1] = rup_ok;
                stats_out[2] = rat_ok;
                stats_out[3] = deletions;
            }
            return 0; // INVALID proof step!
        }

        if (cl.empty()) {
            derived_empty = true;
            break;
        }
        chk.add_clause_to_db(std::move(cl));
    }

    if (stats_out) {
        stats_out[0] = additions;
        stats_out[1] = rup_ok;
        stats_out[2] = rat_ok;
        stats_out[3] = deletions;
    }
    return derived_empty ? 1 : 0;
}

} // extern "C"

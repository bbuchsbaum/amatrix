#include <R.h>
#include <Rinternals.h>
#include <Rversion.h>
#include <stdint.h>
#include "cpu_fast.h"

#if R_VERSION < R_Version(4, 5, 0)
# define R_ParentEnv(x) ENCLOS(x)
#endif

static const char *const base_calls[] = {"c", "sum", "min", "max", "abs", "sqrt"};
#define N_BASE_CALLS (sizeof(base_calls) / sizeof(*base_calls))

/* A closed expression can use a small fresh frame. Never reuse a caller,
 * cache a lookup result, or force a caller's binding while inspecting it.
 * Return NULL before evaluation if we need delayed bindings, a closure
 * that can escape, dynamic lookup, or a different policy. */
typedef struct {
    SEXP state, policy, precision, code, parent, local, route;
    SEXP set_policy, set_precision, preferred, inputs;
    const SEXP *symbols, *original;
    int count, used, base_count;
    SEXP base[N_BASE_CALLS + 1]; /* also list */
    uint64_t mask;
    int refs[64];
    PROTECT_INDEX answer;
} am_scope;

static SEXP s_policy, s_precision, s_auto, s_strict, s_fast, s_auto_fast, s_scopes, s_wrap, s_visible;
static SEXP s_cpu, s_cpu_fast, s_first_fast, s_backends, s_health, s_healthy;
static SEXP s_simple[7], s_named_inputs, s_probe;
static SEXP s_list, s_base[N_BASE_CALLS];
static SEXP s_loop, s_assign, s_sequence, s_paren, s_colon;

void am_short_scope_init(void) {
    const char *simple[] = {"%*%", "crossprod", "tcrossprod", "rowSums",
                            "colSums", "rowMeans", "colMeans"};
    for (int j = 0; j < 7; ++j) s_simple[j] = Rf_install(simple[j]);
    s_list = Rf_install("list");
    for (size_t j = 0; j < N_BASE_CALLS; ++j) s_base[j] = Rf_install(base_calls[j]);
    s_named_inputs = Rf_install("named_inputs");
    s_probe = Rf_install("probe");
    s_auto = Rf_install("auto");
    s_cpu = Rf_install("cpu");
    s_cpu_fast = Rf_install("cpu/fast");
    s_policy = Rf_install("default_policy");
    s_precision = Rf_install("default_precision");
    s_strict = PRINTNAME(Rf_install("strict"));
    s_fast = PRINTNAME(Rf_install("fast"));
    s_auto_fast = Rf_install("auto/fast");
    s_first_fast = Rf_install("first_fast");
    s_backends = Rf_install("backends");
    s_health = Rf_install("backend_health");
    s_healthy = PRINTNAME(Rf_install("healthy"));
    s_scopes = Rf_install("matrix_scopes");
    s_wrap = Rf_install("scope_bindings");
    s_visible = Rf_install("withVisible");
    s_loop = Rf_install("for");
    s_assign = Rf_install("<-");
    s_sequence = Rf_install("seq_len");
    s_paren = Rf_install("(");
    s_colon = Rf_install(":");
}

static SEXP scope_binding(SEXP env, SEXP name) {
    if (TYPEOF(env) != ENVSXP) return R_NilValue;
#if R_VERSION >= R_Version(4, 5, 0)
    return R_getVarEx(name, env, FALSE, R_NilValue);
#else
    return R_existsVarInFrame(env, name) ? Rf_eval(name, env) : R_NilValue;
#endif
}

/* The descriptor is well formed, and its driver is still the registered
 * one, healthy and not turned off by an option. */
static int first_usable(SEXP state, SEXP entry) {
    if (TYPEOF(entry) != VECSXP || XLENGTH(entry) != 5) return 0;
    SEXP key = VECTOR_ELT(entry, 1), flag = VECTOR_ELT(entry, 3);
    SEXP ready = VECTOR_ELT(entry, 4);
    if (TYPEOF(key) != SYMSXP || TYPEOF(flag) != SYMSXP ||
        (TYPEOF(ready) != CLOSXP && TYPEOF(ready) != ENVSXP)) return 0;
    SEXP registry = PROTECT(scope_binding(state, s_backends));
    int registered = scope_binding(registry, key) == VECTOR_ELT(entry, 0);
    UNPROTECT(1);
    if (!registered) return 0;
    SEXP table = PROTECT(scope_binding(state, s_health));
    SEXP health = scope_binding(table, key);
    UNPROTECT(1);
    if (TYPEOF(health) != VECSXP || !XLENGTH(health)) return 0;
    SEXP status = VECTOR_ELT(health, 0);
    return TYPEOF(status) == STRSXP && XLENGTH(status) == 1 &&
           STRING_ELT(status, 0) == s_healthy && Rf_GetOption1(flag) == R_NilValue;
}

/* Only a positive result from the live first-choice driver is conclusive.
 * A driver can supply a prepared .Call in its own R environment and
 * remove it on unload. Never copy a device handle or a native pointer.
 * The descriptor is rebuilt on registration in .amatrix_index_cold_support. */
SEXP am_first_fast(SEXP state) {
    SEXP entry = PROTECT(scope_binding(state, s_first_fast));
    if (!first_usable(state, entry)) {
        UNPROTECT(1);
        return R_NilValue;
    }
    SEXP ready = VECTOR_ELT(entry, 4);
    int prepared = TYPEOF(ready) == ENVSXP;
    SEXP call = PROTECT(prepared ? scope_binding(ready, s_probe) : Rf_lang1(ready));
    if (TYPEOF(call) != LANGSXP) {
        UNPROTECT(2);
        return R_NilValue;
    }
    SEXP ok = PROTECT(Rf_eval(call, prepared ? ready : R_BaseEnv));
    SEXP name = TYPEOF(ok) == LGLSXP && XLENGTH(ok) == 1 && LOGICAL(ok)[0] == TRUE &&
                scope_binding(state, s_first_fast) == entry ? VECTOR_ELT(entry, 2) : R_NilValue;
    UNPROTECT(3);
    return name;
}

/* Never read a caller's active or delayed binding while checking for
 * an ordinary base operation. Even a value mask warrants the full lookup. */
static int ordinary_base(SEXP env, SEXP name) {
    for (; env != R_BaseEnv && env != R_EmptyEnv; env = R_ParentEnv(env))
        if (Rf_isObject(env) || R_existsVarInFrame(env, name)) return 0;
    return env == R_BaseEnv;
}

static int collect_scope(am_scope *s, SEXP x, int depth) {
    if (depth > 16) return 0;
    int call = TYPEOF(x) == LANGSXP;
    SEXP key = call ? CAR(x) : x;
    if (TYPEOF(key) != SYMSXP)
        return !call && (TYPEOF(x) == INTSXP || TYPEOF(x) == REALSXP ||
                         TYPEOF(x) == LGLSXP || TYPEOF(x) == STRSXP || x == R_NilValue);
    if (key == R_DotsSymbol) return 0;
    if (key == R_BraceSymbol || key == s_paren || key == s_sequence ||
        key == s_colon || key == s_assign || key == s_loop) {
        if (!call) return 0;
        if ((key == s_assign || key == s_loop) &&
            (CDR(x) == R_NilValue || TYPEOF(CADR(x)) != SYMSXP)) return 0;
    } else {
        int i = 0;
        while (i < s->count && s->symbols[i] != key) ++i;
        if (i == s->count) {
            /* R evaluates nested summaries and dispatches their methods.
             * A local assignment to a combiner requires ordinary lookup. */
            size_t j = 0;
            if (key != s_list) {
                while (j < N_BASE_CALLS && s_base[j] != key) ++j;
                if (j == N_BASE_CALLS) return !call;
            }
            if (!call) return 0;
            /* Check each distinct name during the operator lookup below.
             * Leave the actual summaries and their arguments to R. */
            int k = 0;
            while (k < s->base_count && s->base[k] != key) ++k;
            if (k == s->base_count) s->base[s->base_count++] = key;
        } else {
            uint64_t bit = UINT64_C(1) << i;
            if (!(s->mask & bit)) {
                s->mask |= bit;
                s->refs[s->used++] = i;
            }
        }
    }
    if (call) {
        for (SEXP args = CDR(x); args != R_NilValue; args = CDR(args))
            if (!collect_scope(s, CAR(args), depth + 1)) return 0;
    }
    return 1;
}

static int short_bindings(am_scope *s) {
    uint64_t pending = s->mask;
    for (SEXP env = s->parent; env != R_EmptyEnv; env = R_ParentEnv(env)) {
        if (Rf_isObject(env)) return 0;
        for (int j = 0; pending && j < s->used; ++j) {
            int i = s->refs[j];
            uint64_t bit = UINT64_C(1) << i;
            if (!(pending & bit)) continue;
            SEXP key = s->symbols[i];
            if (!R_existsVarInFrame(env, key)) continue;
            if (R_BindingIsActive(key, env) || !R_BindingIsLocked(key, env) ||
                (env != R_BaseEnv && !R_IsPackageEnv(env) && !R_IsNamespaceEnv(env)) ||
                scope_binding(env, key) != s->original[i]) return 0;
            pending &= ~bit;
        }
        if (!pending && !s->base_count) return 1;
        if (env == R_BaseEnv) return !pending;
        for (int j = 0; j < s->base_count; ++j)
            if (R_existsVarInFrame(env, s->base[j])) return 0;
    }
    return 0;
}

/* Validate the entire expression before forcing any operand. A symbol
 * that is also a local operator is observable in the block's environment. */
static int simple_kind(am_scope *s, SEXP expr) {
    if (TYPEOF(expr) != LANGSXP || CDR(expr) == R_NilValue ||
        TAG(CDR(expr)) != R_NilValue || TYPEOF(CADR(expr)) != SYMSXP ||
        CADR(expr) == R_MissingArg) return -1;
    int kind = 0;
    while (kind < 7 && CAR(expr) != s_simple[kind]) ++kind;
    int pair = CDDR(expr) != R_NilValue;
    if (kind == 7 || (!pair && kind == 0) ||
        (pair && (kind >= 3 || CDR(CDDR(expr)) != R_NilValue ||
                  TAG(CDDR(expr)) != R_NilValue || TYPEOF(CADDR(expr)) != SYMSXP ||
                  CADDR(expr) == R_MissingArg))) return -1;
    for (int j = 0; j < s->used; ++j) {
        SEXP op = s->symbols[s->refs[j]];
        if (CADR(expr) == op || (pair && CADDR(expr) == op)) return -1;
    }
    return kind;
}

static void bind_scope(am_scope *s, SEXP env) {
    for (int j = 0; j < s->used; ++j) {
        int i = s->refs[j];
        Rf_defineVar(s->symbols[i], VECTOR_ELT(s->local, i), env);
    }
}

static SEXP visible_result(SEXP value) {
    PROTECT(value);
    SEXP ans = PROTECT(Rf_allocVector(VECSXP, 2));
    SET_VECTOR_ELT(ans, 0, value);
    SET_VECTOR_ELT(ans, 1, Rf_ScalarLogical(TRUE));
    UNPROTECT(2);
    return ans;
}

/* Default product and margin closures force simple operands in argument
 * order. Reuse the evaluated inputs when the full R planner is needed. */
static SEXP simple_call(am_scope *s, SEXP frame, SEXP expr, int kind, int visible) {
    int pair = CDDR(expr) != R_NilValue;
    SEXP x = PROTECT(Rf_eval(CADR(expr), frame));
    SEXP y = PROTECT(pair ? Rf_eval(CADDR(expr), frame) : R_NilValue);
    /* The native self-product convention uses NULL for an omitted RHS.
     * An explicit NULL has its own S4 signature. */
    SEXP value = pair && y == R_NilValue ? R_NilValue :
                 am_matrix_simple(s->state, x, y, kind, s->route);
    SEXP ans;
    if (value != R_NilValue && value != s->route) {
        ans = visible ? visible_result(value) : value;
    } else {
        SEXP env = PROTECT(R_NewEnv(frame, FALSE, 0));
        bind_scope(s, env);
        SEXP quote = scope_binding(R_BaseEnv, R_QuoteSymbol);
        SEXP a = PROTECT(Rf_lang2(quote, x));
        SEXP b = PROTECT(Rf_lang2(quote, y));
        SEXP op = CAR(expr);
        SEXP call = PROTECT(pair ? Rf_lang3(op, a, b) : Rf_lang2(op, a));
        SEXP code = PROTECT(visible ? Rf_lang2(scope_binding(R_BaseEnv, s_visible), call) : call);
        ans = Rf_eval(code, env);
        UNPROTECT(5);
    }
    UNPROTECT(2);
    return ans;
}

/* A short flat list can share one check of the local bindings. Use
 * ordinary R evaluation for larger lists or more complicated expressions.
 * No fallback is possible after forcing the first input. */
static SEXP simple_result(am_scope *s, SEXP frame, SEXP expr) {
    if (s->route == R_NilValue || TYPEOF(expr) != LANGSXP) return R_NilValue;
    if (CAR(expr) != s_list) {
        int kind = simple_kind(s, expr);
        return kind < 0 ? R_NilValue : simple_call(s, frame, expr, kind, 1);
    }
    int kinds[64], n = 0, named = 0;
    for (SEXP p = CDR(expr); p != R_NilValue; p = CDR(p)) {
        if (n == 64) return R_NilValue;
        SEXP item = CAR(p);
        if (TYPEOF(item) == SYMSXP && item != R_MissingArg) {
            if (frame == s->parent) {
                for (int j = 0; j < s->used; ++j)
                    if (item == s->symbols[s->refs[j]]) return R_NilValue;
            }
            kinds[n] = -1;
        } else {
            kinds[n] = simple_kind(s, item);
            if (kinds[n] < 0) return R_NilValue;
        }
        named |= TAG(p) != R_NilValue;
        ++n;
    }
    SEXP values = PROTECT(Rf_allocVector(VECSXP, n));
    SEXP names = PROTECT(named ? Rf_allocVector(STRSXP, n) : R_NilValue);
    int j = 0;
    for (SEXP p = CDR(expr); p != R_NilValue; p = CDR(p), ++j) {
        SEXP item = CAR(p);
        SEXP value = PROTECT(kinds[j] < 0 ? Rf_eval(item, frame) :
                             simple_call(s, frame, item, kinds[j], 0));
        SET_VECTOR_ELT(values, j, value);
        UNPROTECT(1);
        if (TAG(p) != R_NilValue) SET_STRING_ELT(names, j, PRINTNAME(TAG(p)));
    }
    if (named) Rf_setAttrib(values, R_NamesSymbol, names);
    SEXP result = visible_result(values);
    UNPROTECT(2);
    return result;
}

/* Earlier expressions in a block can create a new local binding. */
static int bindings_unchanged(am_scope *s, SEXP env) {
    for (int j = 0; j < s->used; ++j) {
        int i = s->refs[j];
        SEXP key = s->symbols[i];
        if (!R_existsVarInFrame(env, key) || R_BindingIsActive(key, env) ||
            scope_binding(env, key) != VECTOR_ELT(s->local, i)) return 0;
    }
    return 1;
}

static SEXP eval_short(void *data) {
    am_scope *s = data;
    SEXP expr = s->code, ans = R_NilValue;
    int braces = TYPEOF(expr) == LANGSXP && CAR(expr) == R_BraceSymbol && CDR(expr) != R_NilValue &&
                 ordinary_base(s->parent, R_BraceSymbol);
    if (!braces || CDDR(expr) == R_NilValue) {
        ans = simple_result(s, s->parent, braces ? CADR(expr) : expr);
        if (ans != R_NilValue) {
            REPROTECT(ans, s->answer);
            return ans;
        }
    }
    SEXP env = PROTECT(R_NewEnv(s->parent, FALSE, 0));
    bind_scope(s, env);
    if (s->inputs != R_NilValue) {
        /* No more fallthrough after forcing an active or delayed input.
         * The shared R helper preserves mget errors and conversion rules. */
        SEXP fn = PROTECT(scope_binding(s->state, s_named_inputs));
        if (TYPEOF(fn) != CLOSXP) Rf_error("invalid amatrix input handler");
        SEXP call = PROTECT(Rf_lang3(fn, s->inputs, s->parent));
        SEXP values = PROTECT(Rf_eval(call, R_BaseEnv));
        if (TYPEOF(values) != VECSXP || XLENGTH(values) != XLENGTH(s->inputs))
            Rf_error("invalid amatrix input list");
        for (R_xlen_t i = 0; i < XLENGTH(values); ++i)
            Rf_defineVar(Rf_installTrChar(STRING_ELT(s->inputs, i)), VECTOR_ELT(values, i), env);
        UNPROTECT(3);
    }
    if (braces) {
        SEXP tail = CDR(expr);
        for (; CDR(tail) != R_NilValue; tail = CDR(tail)) Rf_eval(CAR(tail), env);
        expr = CAR(tail);
        if (s->route != R_NilValue && TYPEOF(expr) == LANGSXP && CAR(expr) == s_list &&
            ordinary_base(env, s_list) && bindings_unchanged(s, env))
            ans = simple_result(s, env, expr);
        else if (TYPEOF(expr) == SYMSXP && expr != R_MissingArg &&
                 R_existsVarInFrame(env, expr) && !R_BindingIsActive(expr, env)) {
            ans = PROTECT(Rf_allocVector(VECSXP, 2));
            SET_VECTOR_ELT(ans, 0, scope_binding(env, expr));
            SET_VECTOR_ELT(ans, 1, Rf_ScalarLogical(TRUE));
            UNPROTECT(1);
        }
    }
    if (ans == R_NilValue) {
        SEXP call = PROTECT(Rf_lang2(scope_binding(R_BaseEnv, s_visible), expr));
        ans = Rf_eval(call, env);
        UNPROTECT(1);
    }
    REPROTECT(ans, s->answer);
    UNPROTECT(1);
    return ans;
}

static void restore_short(void *data) {
    am_scope *s = data;
    if (scope_binding(s->state, s_policy) != s->policy)
        Rf_defineVar(s_policy, s->policy, s->state);
    if (scope_binding(s->state, s_precision) != s->precision)
        Rf_defineVar(s_precision, s->precision, s->state);
}

static int scope_flag(SEXP x) {
    return TYPEOF(x) == LGLSXP && XLENGTH(x) == 1 && !Rf_isObject(x) && !ALTREP(x) &&
           LOGICAL(x)[0] != NA_LOGICAL;
}

static int plain_strings(SEXP x) {
    if (TYPEOF(x) != STRSXP || Rf_isObject(x)) return 0;
#if R_VERSION >= R_Version(4, 5, 0)
    return !ANY_ATTRIB(x);
#else
    return ATTRIB(x) == R_NilValue;
#endif
}

static int plain_setting(SEXP x) {
    return plain_strings(x) && XLENGTH(x) == 1;
}

static SEXP short_template(am_scope *s, int keep) {
    /* Wrapped functions resolve their own policy when called. Only the
     * ordinary Matrix template captures a preferred device on entry. */
    if (!keep) return scope_binding(s->state, s_wrap);
    /* R uses identical(), which includes names and other attributes. */
    SEXP precision = s->set_precision == R_NilValue ? s->precision : s->set_precision;
    SEXP policy = s->set_policy == R_NilValue ? s->policy : s->set_policy;
    if (!plain_setting(precision) || !plain_setting(policy)) return R_NilValue;
    SEXP key = STRING_ELT(policy, 0), name;
    int fast = STRING_ELT(precision, 0) != s_strict;
    if (fast && (STRING_ELT(precision, 0) != s_fast ||
                 (key != PRINTNAME(s_cpu) && key != PRINTNAME(s_auto)))) return R_NilValue;
    SEXP cache = PROTECT(scope_binding(s->state, s_scopes));
    if (TYPEOF(cache) != ENVSXP) {
        UNPROTECT(1);
        return R_NilValue;
    }
    if (fast) name = key == PRINTNAME(s_cpu) ? s_cpu_fast : s_auto_fast;
    else name = key == PRINTNAME(s_auto) ? s_auto : Rf_installTrChar(key);
    SEXP tmpl = scope_binding(cache, name);
    UNPROTECT(1);
    if (fast && name == s_auto_fast) {
        if (TYPEOF(tmpl) != VECSXP || XLENGTH(tmpl) < 5) return R_NilValue;
        s->preferred = VECTOR_ELT(tmpl, 3);
    }
    return tmpl;
}

static int prepare_scope(am_scope *s, SEXP tmpl) {
    if (TYPEOF(tmpl) != VECSXP || XLENGTH(tmpl) < 3) return 0;
    SEXP original = VECTOR_ELT(tmpl, 0), symbols = VECTOR_ELT(tmpl, 2);
    s->local = VECTOR_ELT(tmpl, 1);
    s->route = XLENGTH(tmpl) >= 5 ? VECTOR_ELT(tmpl, 4) : R_NilValue;
    if (TYPEOF(original) != VECSXP || TYPEOF(s->local) != VECSXP ||
        TYPEOF(symbols) != VECSXP || XLENGTH(symbols) > 64 ||
        XLENGTH(symbols) != XLENGTH(original) || XLENGTH(symbols) != XLENGTH(s->local))
        return 0;
    s->symbols = DATAPTR_RO(symbols);
    s->original = DATAPTR_RO(original);
    s->count = (int) XLENGTH(symbols);
    if (!collect_scope(s, s->code, 0)) return 0;
    return s->used ? short_bindings(s) : TYPEOF(s->code) != LANGSXP;
}

/* The R caller has installed on.exit and selected the template. Never
 * force a user operand or replay discovery on a failed syntax check. */
SEXP am_prepared_scope(SEXP state, SEXP tmpl, SEXP code, SEXP caller) {
    if (TYPEOF(state) != ENVSXP || TYPEOF(caller) != ENVSXP ||
        code == R_MissingArg) return R_NilValue;
    am_scope s = {.state = state, .parent = caller, .code = code, .inputs = R_NilValue};
    if (!prepare_scope(&s, tmpl)) return R_NilValue;
    PROTECT_WITH_INDEX(R_NilValue, &s.answer);
    SEXP ans = eval_short(&s);
    UNPROTECT(1);
    return ans;
}

/* Install settings only after the expression and the template have
 * been checked. The enclosing cleanup also runs on an error or interrupt. */
static SEXP run_short(void *data) {
    am_scope *s = data;
    if (s->set_policy != R_NilValue && s->set_policy != s->policy)
        Rf_defineVar(s_policy, s->set_policy, s->state);
    if (s->set_precision != R_NilValue && s->set_precision != s->precision)
        Rf_defineVar(s_precision, s->set_precision, s->state);
    if (s->preferred != R_NilValue &&
        !R_compute_identical(am_first_fast(s->state), s->preferred, 0)) return R_NilValue;
    return eval_short(s);
}

static SEXP short_scope(SEXP state, SEXP wrap, SEXP keep, SEXP code, SEXP caller,
                        SEXP policy, SEXP precision) {
    int named = plain_strings(wrap) && !ALTREP(wrap);
    if (TYPEOF(state) != ENVSXP || TYPEOF(caller) != ENVSXP || code == R_MissingArg ||
        !scope_flag(keep) || (!named && !scope_flag(wrap)) ||
        (named || LOGICAL(wrap)[0]) == LOGICAL(keep)[0]) return R_NilValue;
    am_scope s = {.state = state, .code = code, .parent = caller, .inputs = named ? wrap : R_NilValue,
                  .set_policy = policy, .set_precision = precision, .preferred = R_NilValue};
    s.precision = PROTECT(scope_binding(state, s_precision));
    s.policy = PROTECT(scope_binding(state, s_policy));
    SEXP tmpl = PROTECT(short_template(&s, LOGICAL(keep)[0]));
    int ready = prepare_scope(&s, tmpl);
    if (ready && named) {
        SEXP keys = PROTECT(Rf_getAttrib(s.local, R_NamesSymbol));
        ready = !LOGICAL(am_scope_masked(wrap, keys))[0];
        UNPROTECT(1);
    }
    if (!ready) {
        UNPROTECT(3);
        return R_NilValue;
    }
    PROTECT_WITH_INDEX(R_NilValue, &s.answer);
    SEXP ans = R_ExecWithCleanup(run_short, &s, restore_short, &s);
    UNPROTECT(4);
    return ans;
}

SEXP am_short_scope(SEXP state, SEXP wrap, SEXP keep, SEXP code, SEXP caller) {
    return short_scope(state, wrap, keep, code, caller, R_NilValue, R_NilValue);
}

SEXP am_literal_scope(SEXP state, SEXP wrap, SEXP keep, SEXP code, SEXP caller,
                      SEXP policy, SEXP precision) {
    /* Do not force computations out of order, accept attributed values
     * or duplicate the R validators for the less common device policies. */
    if (policy != R_NilValue &&
        (!plain_setting(policy) || (STRING_ELT(policy, 0) != PRINTNAME(s_cpu) &&
                                    STRING_ELT(policy, 0) != PRINTNAME(s_auto))))
        return R_NilValue;
    if (precision != R_NilValue &&
        (!plain_setting(precision) || (STRING_ELT(precision, 0) != s_strict &&
                                       STRING_ELT(precision, 0) != s_fast)))
        return R_NilValue;
    return short_scope(state, wrap, keep, code, caller, policy, precision);
}

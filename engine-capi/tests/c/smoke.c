/*
 * Smoke test of the C interface (design 0006, §6): compiled against
 * include/weir.h and linked with weir-capi in CI on Linux, macOS and Windows.
 *
 *     smoke <tests/golden directory>
 *
 * Loads golden programs, checks a stream reproduces the golden bits through
 * weir_stream_update_checked, weir_stream_update_into and weir_stream_warmup,
 * then triggers every status code and tick-error kind the C interface can
 * report and checks weir_last_error() and weir_stream_last_error() for each.
 * Snapshots: a stream snapshotted part way through the golden rows and
 * restored still gives the golden bits, a panel stream round-trips, and
 * every snapshot error kind is reported with its details. Output selection
 * (weir_panel_batch_long_outputs): random selections on random long panels
 * of a panel strategy with sleeves and of a cs program give the full run's
 * bits, column for column.
 * Calendar fields (IR 24): the golden v24_calendar_fields through a stream
 * restored from a snapshot part way through, and a tick past a zone refused.
 * Account rules (design 0037, IR 25): the golden v25_account_eod through a
 * stream restored from a snapshot mid-evaluation, its outputs named, and a
 * tick past its calendar table refused.
 * Event inputs (design 0023, IR 17): the golden v17_events through
 * weir_batch_events and through a stream with every event pushed (restored
 * part way through from a snapshot), each event-push error kind, and a panel
 * with a global input and a listing.
 * Splits in the broker (design 0020 phase 3, IR 18): the golden v18_splits
 * through a stream, restored from a snapshot half way.
 * Adjusted prices (design 0020, IR 18): the golden v18_adjusted through
 * weir_batch_events_actions and through a stream with each action pushed
 * before the first row that can see it (restored part way through), the
 * adjust kernel's state and the live checks' memory across a snapshot, the
 * capacity (WEIR_TICK_ACTIONS_FULL, changing nothing, until reserved) and an
 * action with an invalid field (WEIR_TICK_ACTION_VALUE), on a stream and on a
 * panel.
 * Exits 0 on success; prints the first failure and exits 1 otherwise.
 *
 * With WEIR_SMOKE_KEPT defined it leaves out what a 1.x release may change:
 * the private and the provisional functions, the wording of messages, and
 * the IR version this one is too old for. tests/api/smoke.c is a copy, which
 * CI compiles so and runs against later versions (design 0042, section 4;
 * scripts/c_api.py).
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "weir.h"

/* The type of every function, as engine-capi/src/lib.rs defines it: a
 * prototype in weir.h with a wrong argument or return type fails to compile
 * here (C would otherwise convert the arguments silently). engine-capi's
 * tests/header.rs checks weir.h against lib.rs the same way from Rust. */
#define ABI(f, T) _Static_assert(_Generic((f), T: 1, default: 0), #f " has the wrong type in weir.h")
#ifndef WEIR_SMOKE_KEPT
#define ABI_NOT_KEPT ABI
#else
#define ABI_NOT_KEPT(f, T) _Static_assert(1, "")
#endif
ABI(weir_version, const char * (*)(void));
ABI(weir_last_error, const char * (*)(void));
ABI(weir_program_from_ir, WeirProgram * (*)(const char *));
ABI(weir_program_load, WeirProgram * (*)(const char *));
ABI_NOT_KEPT(weir_compile, WeirProgram * (*)(const char *, char *, size_t));
ABI_NOT_KEPT(weir_compile_with_time_inputs, WeirProgram * (*)(const char *, const size_t *, size_t, char *, size_t));
ABI(weir_program_free, void (*)(WeirProgram *));
ABI(weir_program_inputs, size_t (*)(const WeirProgram *));
ABI(weir_program_outputs, size_t (*)(const WeirProgram *));
ABI(weir_program_input_name, size_t (*)(const WeirProgram *, size_t, char *, size_t));
ABI(weir_program_output_name, size_t (*)(const WeirProgram *, size_t, char *, size_t));
ABI(weir_program_input_is_time, int (*)(const WeirProgram *, size_t));
ABI(weir_program_fingerprint, uint64_t (*)(const WeirProgram *));
ABI(weir_program_ir_version, uint32_t (*)(const WeirProgram *));
ABI(weir_batch, int (*)(const WeirProgram *, const double *const *, size_t, size_t, double *, char *, size_t));
ABI(weir_batch_with_overflow, int (*)(const WeirProgram *, const double *const *, size_t, size_t, double *, char *, size_t, WeirOverflow *));
ABI(weir_stream_new, WeirStream * (*)(const WeirProgram *));
ABI(weir_stream_free, void (*)(WeirStream *));
ABI(weir_stream_update_checked, int (*)(WeirStream *, const double *, size_t, double *));
ABI_NOT_KEPT(weir_stream_update, double (*)(WeirStream *, const double *, size_t));
ABI(weir_stream_update_into, int (*)(WeirStream *, const double *, size_t, double *, size_t));
ABI(weir_stream_warmup, int (*)(WeirStream *, const double *const *, size_t, size_t));
ABI(weir_stream_feed, int (*)(WeirStream *, const double *const *, size_t, size_t, double *));
ABI(weir_stream_reserve_time_windows, int (*)(WeirStream *, size_t));
ABI(weir_stream_ticks, uint64_t (*)(const WeirStream *));
ABI(weir_stream_overflowed, uint64_t (*)(const WeirStream *));
ABI(weir_stream_last_error, int (*)(const WeirStream *, WeirTickError *, char *, size_t));
ABI(weir_panel_batch, int (*)(const WeirProgram *, const double *const *, size_t, const uint8_t *, size_t, size_t, double *, char *, size_t, WeirPanelOverflow *));
ABI(weir_panel_batch_long, int (*)(const WeirProgram *, const double *const *, size_t, const size_t *, const size_t *, size_t, size_t, size_t, double *, char *, size_t, WeirPanelOverflow *));
ABI(weir_panel_batch_long_outputs, int (*)(const WeirProgram *, const double *const *, size_t, const size_t *, const size_t *, size_t, size_t, size_t, const size_t *, size_t, double *, char *, size_t, WeirPanelOverflow *));
ABI(weir_panel_stream_new, WeirPanelStream * (*)(const WeirProgram *));
ABI(weir_panel_stream_free, void (*)(WeirPanelStream *));
ABI(weir_stream_update_panel, int (*)(WeirPanelStream *, const double *, size_t, const uint8_t *, size_t, double *, size_t));
ABI(weir_panel_stream_reserve_lanes, int (*)(WeirPanelStream *, size_t));
ABI(weir_panel_stream_reserve_time_windows, int (*)(WeirPanelStream *, size_t));
ABI(weir_panel_stream_lanes, size_t (*)(const WeirPanelStream *));
ABI(weir_panel_stream_overflowed, uint64_t (*)(const WeirPanelStream *));
ABI(weir_panel_stream_last_error, int (*)(const WeirPanelStream *, WeirTickError *, char *, size_t));
ABI(weir_stream_snapshot, int (*)(const WeirStream *, uint8_t *, size_t, size_t *));
ABI(weir_stream_restore, WeirStream * (*)(const WeirProgram *, const uint8_t *, size_t, WeirSnapshotError *));
ABI(weir_panel_stream_snapshot, int (*)(const WeirPanelStream *, uint8_t *, size_t, size_t *));
ABI(weir_panel_stream_restore, WeirPanelStream * (*)(const WeirProgram *, const uint8_t *, size_t, WeirSnapshotError *));
ABI(weir_program_event_inputs, size_t (*)(const WeirProgram *));
ABI(weir_program_event_input_name, size_t (*)(const WeirProgram *, size_t, char *, size_t));
ABI(weir_program_event_info, int (*)(const WeirProgram *, size_t, WeirEventInfo *));
ABI(weir_batch_events, int (*)(const WeirProgram *, const double *const *, size_t, size_t, const WeirEventTable *, size_t, double *, char *, size_t, WeirOverflow *));
ABI(weir_panel_batch_long_events, int (*)(const WeirProgram *, const double *const *, size_t, const size_t *, const size_t *, size_t, size_t, size_t, const WeirEventTable *, size_t, const size_t *, size_t, double *, char *, size_t, WeirPanelOverflow *));
ABI(weir_stream_push_event, int (*)(WeirStream *, size_t, double, const double *, size_t, double, uint64_t *, int *));
ABI_NOT_KEPT(weir_stream_push_event_raw, int (*)(WeirStream *, size_t, double, const double *, size_t, int, uint64_t *, int *));
ABI(weir_stream_reserve_events, int (*)(WeirStream *, size_t, size_t));
ABI(weir_stream_events_taken, size_t (*)(const WeirStream *, size_t, WeirTakenEvent *, size_t, double *, size_t));
ABI(weir_stream_event_end, double (*)(const WeirStream *));
ABI(weir_panel_stream_push_event, int (*)(WeirPanelStream *, size_t, int64_t, double, const double *, size_t, double, uint64_t *, int *));
ABI_NOT_KEPT(weir_panel_stream_push_event_raw, int (*)(WeirPanelStream *, size_t, int64_t, double, const double *, size_t, int, uint64_t *, int *));
ABI(weir_panel_stream_push_listing, int (*)(WeirPanelStream *, size_t, size_t, double, const double *, size_t, int, int, uint64_t *, int *));
ABI(weir_panel_stream_drop_listing, int (*)(WeirPanelStream *, size_t));
ABI(weir_panel_stream_listings, size_t (*)(const WeirPanelStream *));
ABI(weir_panel_stream_update_listings, int (*)(WeirPanelStream *, const double *, size_t, const uint8_t *, size_t, const size_t *, const size_t *, size_t, double *, size_t));
ABI(weir_panel_stream_reserve_events, int (*)(WeirPanelStream *, size_t, size_t));
ABI(weir_panel_stream_events_taken, size_t (*)(const WeirPanelStream *, size_t, int64_t, WeirTakenEvent *, size_t, double *, size_t));
ABI(weir_panel_stream_event_end, double (*)(const WeirPanelStream *));
ABI(weir_batch_events_actions, int (*)(const WeirProgram *, const double *const *, size_t, size_t, const WeirEventTable *, size_t, size_t, double *, char *, size_t, WeirOverflow *));
ABI(weir_panel_batch_long_events_actions, int (*)(const WeirProgram *, const double *const *, size_t, const size_t *, const size_t *, size_t, size_t, size_t, const WeirEventTable *, size_t, const size_t *, size_t, size_t, double *, char *, size_t, WeirPanelOverflow *));
ABI_NOT_KEPT(weir_panel_batch_long_absent_fills, int (*)(const WeirProgram *, const double *const *, size_t, const size_t *, const size_t *, size_t, size_t, size_t, const WeirEventTable *, size_t, const size_t *, size_t, size_t, double *, WeirAbsentFill *, size_t, size_t *, char *, size_t, WeirPanelOverflow *));
ABI_NOT_KEPT(weir_program_contracts, size_t (*)(const WeirProgram *));
ABI_NOT_KEPT(weir_program_contract_name, size_t (*)(const WeirProgram *, size_t, char *, size_t));
ABI_NOT_KEPT(weir_program_contract_dates, int (*)(const WeirProgram *, size_t, double *));
ABI_NOT_KEPT(weir_chain_run, int (*)(const WeirProgram *, const double *, const size_t *, const double *const *, size_t, const double *, const size_t *, const double *, size_t, double *, double *, double *, size_t *, size_t *, int *, WeirTickError *));
ABI_NOT_KEPT(weir_chain_backtest, int (*)(const WeirProgram *, const double *, const size_t *, const double *const *, size_t, const double *, const size_t *, const double *, size_t, double *, size_t *, WeirTickError *));
ABI_NOT_KEPT(weir_stream_update_chain, int (*)(WeirStream *, double, const size_t *, const double *, size_t, double *, size_t, int *));
ABI_NOT_KEPT(weir_stream_open_interest, int (*)(WeirStream *, size_t, double, double));
ABI_NOT_KEPT(weir_stream_retract_open_interest, int (*)(WeirStream *, size_t));
ABI_NOT_KEPT(weir_stream_reserve_chain, int (*)(WeirStream *, size_t, size_t));
ABI_NOT_KEPT(weir_stream_chain_state, int (*)(const WeirStream *, double *, double *, double *, double *));
ABI(weir_stream_reserve_actions, int (*)(WeirStream *, size_t));
ABI_NOT_KEPT(weir_stream_adjust_state, int (*)(const WeirStream *, double *, size_t));
ABI_NOT_KEPT(weir_stream_set_adjust_memo, int (*)(WeirStream *, double, double));
ABI(weir_panel_stream_reserve_actions, int (*)(WeirPanelStream *, size_t));
ABI_NOT_KEPT(weir_panel_stream_adjust_state, int (*)(const WeirPanelStream *, size_t, double *, size_t));
ABI_NOT_KEPT(weir_panel_stream_set_adjust_memo, int (*)(WeirPanelStream *, size_t, double, double));

static int failures = 0;

#define CHECK(cond, ...)                                                   \
    do {                                                                   \
        if (!(cond)) {                                                     \
            fprintf(stderr, "smoke.c:%d: check failed: %s\n  ", __LINE__, #cond); \
            fprintf(stderr, __VA_ARGS__);                                  \
            fprintf(stderr, "\n  weir_last_error(): %s\n", weir_last_error()); \
            failures++;                                                    \
        }                                                                  \
    } while (0)

/* A check left out of the kept copy. */
#ifndef WEIR_SMOKE_KEPT
#define CHECK_NOT_KEPT CHECK
#else
#define CHECK_NOT_KEPT(cond, ...) do { } while (0)
#endif

static const char *dir;

static char *path_of(const char *name) {
    static char buf[4096];
    snprintf(buf, sizeof buf, "%s/%s", dir, name);
    return buf;
}

static uint64_t bits(double x) {
    uint64_t b;
    memcpy(&b, &x, sizeof b);
    return b;
}

static double from_bits(uint64_t b) {
    double x;
    memcpy(&x, &b, sizeof x);
    return x;
}

/* the same bits, NaNs included: every output NaN is the same NaN (LUC-137) */
static int same(double a, double b) {
    return bits(a) == bits(b);
}

static int contains(const char *haystack, const char *needle) {
#ifdef WEIR_SMOKE_KEPT
    return needle != NULL && haystack[0] != '\0'; /* there is a message; its wording may change */
#else
    return strstr(haystack, needle) != NULL;
#endif
}

#define MAX_ROWS 4096
#define MAX_COLS 32

/* Rows of a .golden file: inputs, `->`, outputs, as hex bits. */
static double g_in[MAX_COLS][MAX_ROWS], g_out[MAX_COLS][MAX_ROWS];

static size_t read_golden(const char *name, size_t n_in, size_t n_out) {
    FILE *f = fopen(path_of(name), "r");
    char line[4096];
    size_t rows = 0;
    if (!f) {
        fprintf(stderr, "cannot open %s\n", path_of(name));
        exit(1);
    }
    while (fgets(line, sizeof line, f) && rows < MAX_ROWS) {
        char *p = line, *end;
        size_t i;
        if (line[0] == '#' || line[0] == '\n') {
            continue;
        }
        for (i = 0; i < n_in; i++) {
            g_in[i][rows] = from_bits(strtoull(p, &end, 16));
            p = end;
        }
        p = strstr(p, "->");
        if (!p) {
            break;
        }
        p += 2;
        for (i = 0; i < n_out; i++) {
            g_out[i][rows] = from_bits(strtoull(p, &end, 16));
            p = end;
        }
        rows++;
    }
    fclose(f);
    return rows;
}

static void check_tick_error(const WeirStream *s, uint32_t kind, const char *needle) {
    WeirTickError e;
    char msg[256];
    memset(&e, 0, sizeof e);
    CHECK(weir_stream_last_error(s, &e, msg, sizeof msg) == 1, "expected a rejected call (kind %u)", kind);
    CHECK(e.kind == kind, "kind %u, expected %u (%s)", e.kind, kind, msg);
    CHECK(contains(msg, needle), "message \"%s\" lacks \"%s\"", msg, needle);
    CHECK(contains(weir_last_error(), needle), "weir_last_error lacks \"%s\"", needle);
}

static void check_panel_error(const WeirPanelStream *s, uint32_t kind, int64_t lane, const char *needle) {
    WeirTickError e;
    char msg[256];
    memset(&e, 0, sizeof e);
    CHECK(weir_panel_stream_last_error(s, &e, msg, sizeof msg) == 1, "expected a rejected cross-section");
    CHECK(e.kind == kind && e.lane == lane, "kind %u lane %lld, expected %u lane %lld (%s)", e.kind,
          (long long)e.lane, kind, (long long)lane, msg);
    CHECK(contains(weir_last_error(), needle), "weir_last_error lacks \"%s\"", needle);
}

/* Load errors: every way a program can fail to load says why. */
static void load_errors(void) {
    CHECK(weir_program_load(path_of("no-such-file.weir-ir")) == NULL, "a missing file loaded");
    CHECK(contains(weir_last_error(), "cannot read"), "missing file");
    CHECK_NOT_KEPT(weir_program_load(path_of("v34_future.weir-ir")) == NULL, "IR 34 loaded");
    CHECK_NOT_KEPT(contains(weir_last_error(), "unsupported IR version 34"), "future version");
    CHECK(weir_program_load(path_of("v17_adjust_too_early.weir-ir")) == NULL, "adjusted prices in IR 17 loaded");
    CHECK(contains(weir_last_error(), "line"), "adjusted prices need IR 18");
    CHECK(weir_program_load(path_of("v7_derived.weir-ir")) == NULL, "a calendar field loaded");
    CHECK(contains(weir_last_error(), "calendar field"), "derived line");
    CHECK(weir_program_from_ir("weir-ir 7\ninputs 1\n") == NULL, "a truncated file loaded");
    CHECK(contains(weir_last_error(), "line"), "parse error with a line");
    CHECK(weir_program_from_ir(NULL) == NULL, "NULL text loaded");
    CHECK(contains(weir_last_error(), "null pointer"), "null text");
#ifndef WEIR_SMOKE_KEPT
    {
        char buf[64];
        CHECK(weir_compile("weir-ir 99\n", buf, sizeof buf) == NULL && contains(buf, "unsupported"),
              "weir_compile's message: %s", buf);
    }
#endif
}

/* Take a stream's snapshot in the two calls weir.h describes; NULL on failure. */
static uint8_t *take_snapshot(const WeirStream *s, size_t *len) {
    uint8_t *buf;
    CHECK(weir_stream_snapshot(s, NULL, 0, len) == WEIR_OK && *len > 0, "asking the size");
    buf = malloc(*len);
    if (!buf) {
        return NULL;
    }
    CHECK(weir_stream_snapshot(s, buf, *len, len) == WEIR_OK, "filling the buffer");
    return buf;
}

static void check_refused(WeirStream *restored, const WeirSnapshotError *e, uint32_t kind, const char *needle) {
    CHECK(restored == NULL, "a bad snapshot (kind %u) was restored", kind);
    CHECK(e->kind == kind, "snapshot error kind %u, expected %u", e->kind, kind);
    CHECK(contains(weir_last_error(), needle), "weir_last_error lacks \"%s\"", needle);
    weir_stream_free(restored);
}

/* Design 0021's capacity broker (IR 15) from C: nothing new in the ABI. The
 * golden program streams its 24 outputs bit for bit (the broker's 22, then
 * the volume and the open reference), and a snapshot taken half way, with
 * rests pending in the broker's state, restores and carries on. */
static void capacity(void) {
    WeirProgram *p = weir_program_load(path_of("v15_capacity.weir-ir"));
    WeirStream *s, *c;
    size_t n_in, n_out, rows, r, j, len;
    uint8_t *snap;
    double row[MAX_COLS], out[MAX_COLS];

    CHECK(p != NULL, "v15_capacity: %s", weir_last_error());
    if (!p) {
        return;
    }
    n_in = weir_program_inputs(p);
    n_out = weir_program_outputs(p);
    CHECK(n_in == 7 && n_out == 24, "v15_capacity: %zu inputs, %zu outputs", n_in, n_out);
    CHECK(weir_program_ir_version(p) == 15, "v15_capacity: IR %u", weir_program_ir_version(p));
    if (n_in != 7 || n_out != 24) {
        weir_program_free(p);
        return;
    }
    rows = read_golden("v15_capacity.golden", n_in, n_out);
    CHECK(rows >= 100, "v15_capacity: only %zu golden rows", rows);
    s = weir_stream_new(p);
    c = NULL;
    for (r = 0; r < rows; r++) {
        if (r == rows / 2) {
            snap = take_snapshot(s, &len);
            CHECK(snap != NULL, "v15_capacity: a snapshot");
            if (snap) {
                c = weir_stream_restore(p, snap, len, NULL);
                CHECK(c != NULL, "v15_capacity: restore: %s", weir_last_error());
                free(snap);
            }
            if (c) {
                weir_stream_free(s);
                s = c;
            }
        }
        for (j = 0; j < n_in; j++) {
            row[j] = g_in[j][r];
        }
        CHECK(weir_stream_update_into(s, row, n_in, out, n_out) == WEIR_OK, "v15_capacity: tick %zu", r);
        for (j = 0; j < n_out; j++) {
            CHECK(same(out[j], g_out[j][r]), "v15_capacity: output %zu at tick %zu: %016llx, golden %016llx", j, r,
                  (unsigned long long)bits(out[j]), (unsigned long long)bits(g_out[j][r]));
        }
    }
    weir_stream_free(s);
    weir_program_free(p);
}

/* Design 0020's broker across splits (IR 18, flag bit 1) from C: nothing new
 * in the ABI, `_split` is an input like any other. The golden program streams
 * its outputs bit for bit, with a snapshot taken half way (a fraction of a
 * cent in the average price, a split's pending factor of the open reference)
 * restored and carried on. */
static void splits(void) {
    WeirProgram *p = weir_program_load(path_of("v18_splits.weir-ir"));
    WeirStream *s, *c;
    size_t n_in, n_out, rows, r, j, len;
    uint8_t *snap;
    double row[MAX_COLS], out[MAX_COLS];

    CHECK(p != NULL, "v18_splits: %s", weir_last_error());
    if (!p) {
        return;
    }
    n_in = weir_program_inputs(p);
    n_out = weir_program_outputs(p);
    CHECK(n_in == 10 && n_out == 24, "v18_splits: %zu inputs, %zu outputs", n_in, n_out);
    CHECK(weir_program_ir_version(p) == 18, "v18_splits: IR %u", weir_program_ir_version(p));
    if (n_in != 10 || n_out != 24) {
        weir_program_free(p);
        return;
    }
    rows = read_golden("v18_splits.golden", n_in, n_out);
    CHECK(rows >= 200, "v18_splits: only %zu golden rows", rows);
    s = weir_stream_new(p);
    c = NULL;
    for (r = 0; r < rows; r++) {
        if (r == rows / 2) {
            /* the splits memo (opaque bytes a live process keeps) travels with the snapshot */
            CHECK_NOT_KEPT(weir_stream_set_split_memo(s, (const uint8_t *)"{\"n\":0}", 7) == 0, "v18_splits: set the memo");
            snap = take_snapshot(s, &len);
            CHECK(snap != NULL, "v18_splits: a snapshot");
            if (snap) {
                uint8_t memo[16];
                (void)memo; /* unused in the kept copy */
                c = weir_stream_restore(p, snap, len, NULL);
                CHECK(c != NULL, "v18_splits: restore: %s", weir_last_error());
                CHECK_NOT_KEPT(c == NULL || (weir_stream_split_memo(c, memo, sizeof memo) == 7 && memcmp(memo, "{\"n\":0}", 7) == 0),
                      "v18_splits: the restored memo");
                free(snap);
            }
            if (c) {
                weir_stream_free(s);
                s = c;
            }
        }
        for (j = 0; j < n_in; j++) {
            row[j] = g_in[j][r];
        }
        CHECK(weir_stream_update_into(s, row, n_in, out, n_out) == WEIR_OK, "v18_splits: tick %zu", r);
        for (j = 0; j < n_out; j++) {
            CHECK(same(out[j], g_out[j][r]), "v18_splits: output %zu at tick %zu: %016llx, golden %016llx", j, r,
                  (unsigned long long)bits(out[j]), (unsigned long long)bits(g_out[j][r]));
        }
    }
    weir_stream_free(s);
    weir_program_free(p);
}

/* Calendar fields (IR 24, LUC-119): the engine computes them from the zones
 * and the session calendar the file carries. They aren't inputs; a stream
 * restored from a snapshot half way gives the golden bits; outputs keep their
 * names; a tick past a zone's range is refused. */
static void calendar_fields(void) {
    WeirProgram *p = weir_program_load(path_of("v24_calendar_fields.weir-ir"));
    WeirStream *s, *c;
    size_t n_in, n_out, rows, r, j, len;
    uint8_t *snap;
    char name[64];
    double row[MAX_COLS], out[MAX_COLS];

    CHECK(p != NULL, "v24_calendar_fields: %s", weir_last_error());
    if (!p) {
        return;
    }
    n_in = weir_program_inputs(p);
    n_out = weir_program_outputs(p);
    CHECK(n_in == 5 && n_out == 15, "v24_calendar_fields: %zu inputs, %zu outputs", n_in, n_out);
    CHECK(weir_program_ir_version(p) == 24, "v24_calendar_fields: IR %u", weir_program_ir_version(p));
    CHECK(weir_program_output_name(p, 0, name, sizeof name) == 8 && strcmp(name, "position") == 0,
          "v24_calendar_fields: output 0 is %s", name);
    CHECK(weir_program_input_is_time(p, 0) == 1, "v24_calendar_fields: t is a timestamp");
    if (n_in != 5 || n_out != 15) {
        weir_program_free(p);
        return;
    }
    rows = read_golden("v24_calendar_fields.golden", n_in, n_out);
    CHECK(rows >= 300, "v24_calendar_fields: only %zu golden rows", rows);
    s = weir_stream_new(p);
    c = NULL;
    for (r = 0; r < rows; r++) {
        if (r == rows / 2) {
            snap = take_snapshot(s, &len);
            CHECK(snap != NULL, "v24_calendar_fields: a snapshot");
            if (snap) {
                c = weir_stream_restore(p, snap, len, NULL);
                CHECK(c != NULL, "v24_calendar_fields: restore: %s", weir_last_error());
                free(snap);
            }
            if (c) {
                weir_stream_free(s);
                s = c;
            }
        }
        for (j = 0; j < n_in; j++) {
            row[j] = g_in[j][r];
        }
        CHECK(weir_stream_update_into(s, row, n_in, out, n_out) == WEIR_OK, "v24_calendar_fields: tick %zu", r);
        for (j = 0; j < n_out; j++) {
            CHECK(same(out[j], g_out[j][r]), "v24_calendar_fields: output %zu at tick %zu: %016llx, golden %016llx",
                  j, r, (unsigned long long)bits(out[j]), (unsigned long long)bits(g_out[j][r]));
        }
    }
    row[0] = 4.2e15; /* 2103: past the zones' 1970 to 2099 */
    CHECK(weir_stream_update_into(s, row, n_in, out, n_out) == WEIR_REJECTED, "v24_calendar_fields: past the zone");
    check_tick_error(s, WEIR_TICK_CALENDAR_RANGE, "calendar field's zone");
    weir_stream_free(s);
    weir_program_free(p);
}

/* Account rules (design 0037, IR 25): the evaluation's outputs follow the
 * broker's; a stream restored from a snapshot mid-evaluation (a day open, the
 * table's cursor and the trailing peak in the state) gives the golden bits; a
 * tick past the calendar table the rules read is refused. */
static void account_rules(void) {
    WeirProgram *p = weir_program_load(path_of("v25_account_eod.weir-ir"));
    WeirStream *s, *c;
    size_t n_in, n_out, rows, r, j, len;
    uint8_t *snap;
    char name[64];
    double row[MAX_COLS], out[MAX_COLS];

    CHECK(p != NULL, "v25_account_eod: %s", weir_last_error());
    if (!p) {
        return;
    }
    n_in = weir_program_inputs(p);
    n_out = weir_program_outputs(p);
    CHECK(n_in == 9 && n_out == 31, "v25_account_eod: %zu inputs, %zu outputs", n_in, n_out);
    CHECK(weir_program_ir_version(p) == 25, "v25_account_eod: IR %u", weir_program_ir_version(p));
    CHECK(weir_program_output_name(p, 15, name, sizeof name) == 10 && strcmp(name, "eval_state") == 0,
          "v25_account_eod: output 15 is %s", name);
    CHECK(weir_program_input_is_time(p, 8) == 1, "v25_account_eod: _t is a timestamp");
    if (n_in != 9 || n_out != 31) {
        weir_program_free(p);
        return;
    }
    rows = read_golden("v25_account_eod.golden", n_in, n_out);
    CHECK(rows >= 300, "v25_account_eod: only %zu golden rows", rows);
    s = weir_stream_new(p);
    c = NULL;
    for (r = 0; r < rows; r++) {
        if (r == rows / 2) {
            snap = take_snapshot(s, &len);
            CHECK(snap != NULL, "v25_account_eod: a snapshot");
            if (snap) {
                c = weir_stream_restore(p, snap, len, NULL);
                CHECK(c != NULL, "v25_account_eod: restore: %s", weir_last_error());
                free(snap);
            }
            if (c) {
                weir_stream_free(s);
                s = c;
            }
        }
        for (j = 0; j < n_in; j++) {
            row[j] = g_in[j][r];
        }
        CHECK(weir_stream_update_into(s, row, n_in, out, n_out) == WEIR_OK, "v25_account_eod: tick %zu", r);
        for (j = 0; j < n_out; j++) {
            CHECK(same(out[j], g_out[j][r]), "v25_account_eod: output %zu at tick %zu: %016llx, golden %016llx",
                  j, r, (unsigned long long)bits(out[j]), (unsigned long long)bits(g_out[j][r]));
        }
    }
    row[8] = 1.77e15; /* 2026: past the calendar's 2024 and 2025 */
    CHECK(weir_stream_update_into(s, row, n_in, out, n_out) == WEIR_REJECTED, "v25_account_eod: past the calendar");
    check_tick_error(s, WEIR_TICK_CALENDAR_RANGE, "calendar");
    weir_stream_free(s);
    weir_program_free(p);
}

/* Snapshots: restoring part way through the golden rows still gives the
 * golden bits, and every WEIR_SNAPSHOT_* kind is reported. */
static void snapshots(void) {
    WeirProgram *p = weir_program_load(path_of("v7_mean_rev.weir-ir"));
    WeirProgram *other = weir_program_load(path_of("v7_scan.weir-ir"));
    WeirStream *s, *c;
    WeirPanelStream *ps, *pc;
    WeirSnapshotError e;
    size_t rows, r, len, len2, split;
    uint8_t *snap, *again, small[8];
    double row[2], out, pvals[4], pout[2], pout2[2];
    uint8_t present[2] = {1, 1};

    CHECK(p != NULL && other != NULL, "programs for the snapshots");
    if (!p || !other) {
        return;
    }
    rows = read_golden("v7_mean_rev.golden", 2, 1);
    split = rows / 2;
    s = weir_stream_new(p);
    CHECK(weir_stream_reserve_time_windows(s, 256) == WEIR_OK, "reserve");
    for (r = 0; r < split; r++) {
        row[0] = g_in[0][r];
        row[1] = g_in[1][r];
        CHECK(weir_stream_update_checked(s, row, 2, &out) == WEIR_OK, "tick %zu", r);
    }
    snap = take_snapshot(s, &len);
    CHECK(snap != NULL, "a snapshot");
    if (!snap) {
        return;
    }
    memset(&e, 0xAB, sizeof e);
    c = weir_stream_restore(p, snap, len, &e);
    CHECK(c != NULL && e.kind == WEIR_SNAPSHOT_NONE, "restore: %s", weir_last_error());
    weir_stream_free(s); /* the restored stream carries on alone */
    CHECK(weir_stream_ticks(c) == split, "%llu ticks after restoring", (unsigned long long)weir_stream_ticks(c));
    again = take_snapshot(c, &len2);
    CHECK(again && len2 == len && memcmp(again, snap, len) == 0, "the restored stream's snapshot is the same bytes");
    free(again);
    for (r = split; r < rows; r++) {
        row[0] = g_in[0][r];
        row[1] = g_in[1][r];
        CHECK(weir_stream_update_checked(c, row, 2, &out) == WEIR_OK, "tick %zu after restoring", r);
        CHECK(same(out, g_out[0][r]), "tick %zu after restoring: %016llx, golden %016llx", r,
              (unsigned long long)bits(out), (unsigned long long)bits(g_out[0][r]));
    }
    /* the restored stream checks timestamps from where the snapshot left off */
    row[1] = g_in[1][0];
    CHECK(weir_stream_update_checked(c, row, 2, &out) == WEIR_REJECTED, "an old timestamp after restoring");
    check_tick_error(c, WEIR_TICK_TIME_WENT_BACK, "went backwards");

    /* a buffer too small: rejected, with the size needed */
    len2 = 0;
    CHECK(weir_stream_snapshot(c, small, sizeof small, &len2) == WEIR_REJECTED, "an 8-byte buffer");
    CHECK(len2 > sizeof small, "the size needed: %zu", len2);
    CHECK(contains(weir_last_error(), "buffer holds 8 bytes"), "buffer too small message");
    CHECK(weir_stream_snapshot(c, NULL, 0, NULL) == WEIR_REJECTED, "NULL len");
    CHECK(weir_stream_snapshot(NULL, NULL, 0, &len2) == WEIR_REJECTED, "NULL stream");
    weir_stream_free(c);

    /* every refusal, with its details */
    check_refused(weir_stream_restore(other, snap, len, &e), &e, WEIR_SNAPSHOT_WRONG_PROGRAM, "another program");
    CHECK(e.expected == weir_program_fingerprint(other) && e.found == weir_program_fingerprint(p), "fingerprints");
    snap[len / 2] ^= 0x01;
    check_refused(weir_stream_restore(p, snap, len, &e), &e, WEIR_SNAPSHOT_CORRUPT, "checksum");
    CHECK(e.offset == len - 8, "the checksum's offset: %zu", e.offset);
    snap[len / 2] ^= 0x01;
    check_refused(weir_stream_restore(p, snap, len - 1, &e), &e, WEIR_SNAPSHOT_TRUNCATED, "truncated");
    CHECK(e.needed == len && e.got == len - 1, "needed %zu, got %zu", e.needed, e.got);
    check_refused(weir_stream_restore(p, (const uint8_t *)"weir-statf", 10, &e), &e, WEIR_SNAPSHOT_CORRUPT,
                  "not a Weir snapshot");
    CHECK(e.offset == 0, "offset %zu", e.offset);
    snap[10] = 2; /* the format version, little-endian */
    check_refused(weir_stream_restore(p, snap, len, &e), &e, WEIR_SNAPSHOT_UNSUPPORTED_VERSION, "version 2");
    CHECK(e.found == 2 && e.expected == 1, "versions %llu, %llu", (unsigned long long)e.found,
          (unsigned long long)e.expected);
    snap[10] = 1;
    check_refused(weir_stream_restore(NULL, snap, len, &e), &e, WEIR_SNAPSHOT_NONE, "null pointer");
    check_refused(weir_stream_restore(p, NULL, 5, NULL), &e, WEIR_SNAPSHOT_NONE, "null pointer");
    CHECK(weir_panel_stream_restore(p, snap, len, &e) == NULL && e.kind == WEIR_SNAPSHOT_WRONG_KIND && e.found == 0,
          "a stream's snapshot into a panel stream");
    CHECK(contains(weir_last_error(), "Stream::restore"), "wrong kind message");

    /* panels: two lanes, then a third listing after the restore */
    ps = weir_panel_stream_new(p);
    pvals[0] = 100.0; pvals[1] = 1e6; pvals[2] = 50.0; pvals[3] = 1e6;
    CHECK(weir_stream_update_panel(ps, pvals, 4, present, 2, pout, 2) == WEIR_OK, "two lanes");
    free(snap);
    CHECK(weir_panel_stream_snapshot(ps, NULL, 0, &len) == WEIR_OK, "panel size");
    snap = malloc(len);
    CHECK(snap && weir_panel_stream_snapshot(ps, snap, len, &len) == WEIR_OK, "panel snapshot");
    pc = weir_panel_stream_restore(p, snap, len, &e);
    CHECK(pc != NULL && weir_panel_stream_lanes(pc) == 2, "panel restore: %s", weir_last_error());
    pvals[0] = 101.0; pvals[1] = 2e6; pvals[2] = 49.0; pvals[3] = 2e6;
    CHECK(weir_stream_update_panel(ps, pvals, 4, present, 2, pout, 2) == WEIR_OK, "original");
    CHECK(weir_stream_update_panel(pc, pvals, 4, present, 2, pout2, 2) == WEIR_OK, "restored");
    CHECK(bits(pout[0]) == bits(pout2[0]) && bits(pout[1]) == bits(pout2[1]), "the restored panel differs");
    CHECK(weir_stream_restore(p, snap, len, &e) == NULL && e.kind == WEIR_SNAPSHOT_WRONG_KIND && e.found == 1,
          "a panel's snapshot into a stream");
    len2 = 0;
    CHECK(weir_panel_stream_snapshot(pc, NULL, 0, &split) == WEIR_OK, "panel size after a row");
    CHECK(weir_panel_stream_snapshot(pc, small, sizeof small, &len2) == WEIR_REJECTED && len2 == split,
          "panel buffer too small: %zu, size %zu", len2, split);
    CHECK(weir_panel_stream_restore(other, snap, len, &e) == NULL && e.kind == WEIR_SNAPSHOT_WRONG_PROGRAM,
          "a panel snapshot of another program");
    CHECK(weir_panel_stream_snapshot(NULL, NULL, 0, &len2) == WEIR_REJECTED, "NULL panel stream");
    free(snap);
    weir_panel_stream_free(ps);
    weir_panel_stream_free(pc);
    weir_program_free(p);
    weir_program_free(other);
}

/* ------------------------------------------------- output selection (design 0017, phase 5) */

#define SEL_LANES 6
#define SEL_ROWS 60
#define SEL_CELLS (SEL_LANES * SEL_ROWS)

static uint64_t rng_state;

static uint64_t rng_next(void) {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 7;
    rng_state ^= rng_state << 17;
    return rng_state;
}

static double rng_unit(void) {
    return (double)(rng_next() >> 11) / 9007199254740992.0;
}

/* A random long panel for `p`'s inputs, timestamp-major, lanes shuffled within each row: each lane lists
 * and delists at random rows and misses about a fifth of its bars. Inputs named like OHLC get consistent
 * random-walk bars; `_delist` is set on a lane's last row; `s` gets small category codes, `f` 0 / 1. Returns
 * the number of cells. */
static size_t random_long_panel(const WeirProgram *p, uint64_t seed, size_t *row, size_t *lane,
                                double cols[][SEL_CELLS]) {
    size_t n_in = weir_program_inputs(p), r, l, c, cells = 0, here[SEL_LANES], n_here, k, start[SEL_LANES],
           end[SEL_LANES], last_cell[SEL_LANES];
    double px[SEL_LANES];
    char name[32];
    rng_state = seed * 0x9e3779b97f4a7c15ULL | 1;
    for (l = 0; l < SEL_LANES; l++) {
        start[l] = (size_t)(rng_next() % (SEL_ROWS / 2));
        end[l] = start[l] + 1 + (size_t)(rng_next() % (SEL_ROWS - start[l]));
        px[l] = 20.0 + 80.0 * rng_unit();
        last_cell[l] = SIZE_MAX;
    }
    for (r = 0; r < SEL_ROWS; r++) {
        n_here = 0;
        for (l = 0; l < SEL_LANES; l++) {
            px[l] = fmax(1.0, px[l] + (rng_unit() - 0.5) * 3.0);
            if (r >= start[l] && r < end[l] && (r == start[l] || rng_next() % 5 != 0)) {
                here[n_here++] = l;
            }
        }
        for (k = n_here; k > 1; k--) { /* any lane order within a row */
            size_t j = (size_t)(rng_next() % k), t = here[k - 1];
            here[k - 1] = here[j];
            here[j] = t;
        }
        for (k = 0; k < n_here; k++) {
            double o = px[here[k]] + (rng_unit() - 0.5) * 2.0, cl = px[here[k]];
            row[cells] = r;
            lane[cells] = here[k];
            for (c = 0; c < n_in; c++) {
                weir_program_input_name(p, c, name, sizeof name);
                if (strcmp(name, "open") == 0) cols[c][cells] = o;
                else if (strcmp(name, "high") == 0) cols[c][cells] = fmax(o, cl) + rng_unit();
                else if (strcmp(name, "low") == 0) cols[c][cells] = fmin(o, cl) - rng_unit();
                else if (strcmp(name, "close") == 0) cols[c][cells] = cl;
                else if (strcmp(name, "s") == 0) cols[c][cells] = (double)(rng_next() % 3);
                else if (strcmp(name, "f") == 0 || strcmp(name, "_delist") == 0) cols[c][cells] = (double)(rng_next() % 2);
                else if (weir_program_input_is_time(p, c) == 1) cols[c][cells] = 1.7e15 + 6e7 * (double)r;
                else cols[c][cells] = (rng_unit() - 0.5) * 10.0;
                if (strcmp(name, "_delist") == 0) cols[c][cells] = 0.0;
            }
            last_cell[here[k]] = cells;
            cells++;
        }
    }
    for (c = 0; c < n_in; c++) { /* a lane that stops before the last row delists there */
        weir_program_input_name(p, c, name, sizeof name);
        if (strcmp(name, "_delist") == 0) {
            for (l = 0; l < SEL_LANES; l++) {
                if (last_cell[l] != SIZE_MAX && end[l] < SEL_ROWS) cols[c][last_cell[l]] = 1.0;
            }
        }
    }
    return cells;
}

static double sel_cols[MAX_COLS][SEL_CELLS], sel_full[24 * SEL_CELLS], sel_out[24 * SEL_CELLS];

/* Random selections of `name`'s outputs on random long panels: each stored column has the full run's bits. */
static void selections(const char *name) {
    WeirProgram *p = weir_program_load(path_of(name));
    size_t row[SEL_CELLS], lane[SEL_CELLS], select[24], n_sel, k, cells, m, i, c, n_out;
    const double *cols[MAX_COLS];
    WeirPanelOverflow full_ov, sel_ov;
    char err[256];
    uint64_t seed;
    CHECK(p != NULL, "%s: %s", name, weir_last_error());
    if (!p) {
        return;
    }
    n_out = weir_program_outputs(p);
    CHECK(n_out <= 24 && weir_program_inputs(p) <= MAX_COLS, "%s: %zu outputs", name, n_out);
    for (c = 0; c < MAX_COLS; c++) {
        cols[c] = sel_cols[c];
    }
    for (seed = 1; seed <= 40; seed++) {
        cells = random_long_panel(p, seed, row, lane, sel_cols);
        CHECK(weir_panel_batch_long(p, cols, weir_program_inputs(p), row, lane, cells, SEL_LANES, SEL_ROWS, sel_full,
                                    err, sizeof err, &full_ov) == WEIR_OK, "%s seed %llu: %s", name,
              (unsigned long long)seed, err);
        /* a random subset in random order, or one output, or every output in reverse */
        n_sel = seed % 3 == 0 ? n_out : 1 + (size_t)(rng_next() % n_out);
        for (k = 0; k < n_sel; k++) {
            select[k] = seed % 3 == 0 ? n_out - 1 - k : (size_t)(rng_next() % n_out);
        }
        for (k = 0; k < n_sel * cells; k++) {
            sel_out[k] = 12345.0; /* every stored value must be written */
        }
        CHECK(weir_panel_batch_long_outputs(p, cols, weir_program_inputs(p), row, lane, cells, SEL_LANES, SEL_ROWS,
                                            select, n_sel, sel_out, err, sizeof err, &sel_ov) == WEIR_OK,
              "%s seed %llu: %s", name, (unsigned long long)seed, err);
        CHECK(sel_ov.count == full_ov.count && (full_ov.count == 0 || (sel_ov.first_row == full_ov.first_row &&
                                                                      sel_ov.first_lane == full_ov.first_lane)),
              "%s seed %llu: overflows differ", name, (unsigned long long)seed);
        for (m = 0; m < n_sel; m++) {
            for (i = 0; i < cells; i++) {
                if (!same(sel_out[m * cells + i], sel_full[select[m] * cells + i])) {
                    CHECK(0, "%s seed %llu: output %zu of cell %zu: %016llx selected, %016llx in the full run", name,
                          (unsigned long long)seed, select[m], i, (unsigned long long)bits(sel_out[m * cells + i]),
                          (unsigned long long)bits(sel_full[select[m] * cells + i]));
                    m = n_sel;
                    break;
                }
            }
        }
    }
    /* an index that is not an output, and a NULL selection, are rejected */
    select[0] = 0;
    select[1] = n_out;
    CHECK(weir_panel_batch_long_outputs(p, cols, weir_program_inputs(p), row, lane, cells, SEL_LANES, SEL_ROWS, select,
                                        2, sel_out, err, sizeof err, NULL) == WEIR_REJECTED, "%s: output %zu", name,
          n_out);
    CHECK(contains(err, "was selected") && contains(weir_last_error(), "was selected"), "%s", err);
    CHECK(weir_panel_batch_long_outputs(p, cols, weir_program_inputs(p), row, lane, cells, SEL_LANES, SEL_ROWS, NULL, 1,
                                        sel_out, err, sizeof err, NULL) == WEIR_REJECTED, "NULL outputs");
    CHECK(contains(err, "null pointer"), "%s", err);
    /* nothing selected: everything runs, nothing is stored */
    CHECK(weir_panel_batch_long_outputs(p, cols, weir_program_inputs(p), row, lane, cells, SEL_LANES, SEL_ROWS, NULL, 0,
                                        NULL, err, sizeof err, NULL) == WEIR_OK, "%s: no outputs: %s", name, err);
    weir_program_free(p);
}

/* ------------------------------------------------------- event inputs (design 0023) */

#define MAX_EVENTS 256

/* The tables of a .events file: per input (at most 2), each event's known_at and values (fields, then period
 * and revision when declared), in the table's order. */
static double ev_known[2][MAX_EVENTS], ev_vals[2][MAX_EVENTS][8];
static size_t ev_n[2], ev_width[2];

/* Backtests in chunks (design 0032): any cut gives the bits of one whole backtest. */
static void batch_runs(void) {
    WeirProgram *p = weir_program_load(path_of("v7_mean_rev.weir-ir"));
    size_t rows, r, n;
    const double *cols[2];
    double *whole, *out;
    char err[128];
    WeirBatchRun *b;
    WeirPanelBatchRun *q;

    CHECK(p != NULL, "v7_mean_rev.weir-ir didn't load");
    if (!p) {
        return;
    }
    rows = read_golden("v7_mean_rev.golden", 2, 1);
    whole = malloc(rows * sizeof *whole);
    out = malloc(rows * sizeof *out);
    cols[0] = g_in[0];
    cols[1] = g_in[1];
    CHECK(weir_batch(p, cols, 2, rows, whole, err, sizeof err) == WEIR_OK, "weir_batch: %s", err);

    b = weir_batch_run_new(p);
    for (r = 0, n = 1; r < rows; r += n, n = n % 5 + 1) {
        size_t len = n < rows - r ? n : rows - r;
        cols[0] = g_in[0] + r;
        cols[1] = g_in[1] + r;
        CHECK(weir_batch_run_rows(b, cols, 2, len, out + r, err, sizeof err, NULL) == WEIR_OK, "row %zu: %s", r, err);
    }
    for (r = 0; r < rows; r++) {
        CHECK(same(out[r], whole[r]), "chunked row %zu", r);
    }
    cols[0] = g_in[0];
    cols[1] = g_in[1]; /* the first timestamp again: back in time */
    CHECK(weir_batch_run_rows(b, cols, 2, 1, out, err, sizeof err, NULL) == WEIR_REJECTED
          && contains(err, "backwards") && contains(weir_last_error(), "backwards"), "went back: %s", err);
    weir_batch_run_free(b);
    weir_batch_run_free(NULL);
    CHECK(weir_batch_run_new(NULL) == NULL && weir_panel_batch_run_new(NULL, 1) == NULL, "null programs");
    CHECK(weir_batch_run_rows(NULL, cols, 2, 1, out, err, sizeof err, NULL) == WEIR_REJECTED, "a null run");

    /* one instrument in lane 1 of a panel of two */
    q = weir_panel_batch_run_new(p, 1);
    CHECK(weir_panel_batch_run_add_lanes(q, 1) == WEIR_OK && weir_panel_batch_run_lanes(q) == 2, "two lanes");
    for (r = 0; r < rows; r += 2) {
        size_t len = rows - r < 2 ? rows - r : 2;
        const size_t row[2] = {0, 1}, lane[2] = {1, 1};
        cols[0] = g_in[0] + r;
        cols[1] = g_in[1] + r;
        CHECK(weir_panel_batch_run_rows(q, cols, 2, row, lane, len, len, out + r, err, sizeof err, NULL) == WEIR_OK,
              "panel row %zu: %s", r, err);
    }
    for (r = 0; r < rows; r++) {
        CHECK(same(out[r], whole[r]), "chunked panel row %zu", r);
    }
    CHECK(weir_panel_batch_run_add_lanes(q, (size_t)-1) == WEIR_REJECTED && weir_panel_batch_run_lanes(q) == 2,
          "more lanes than can be counted");
    weir_panel_batch_run_free(q);
    weir_panel_batch_run_free(NULL);
    CHECK(weir_panel_batch_run_add_lanes(NULL, 1) == WEIR_REJECTED && weir_panel_batch_run_lanes(NULL) == 0, "null");
    free(whole);
    free(out);
    weir_program_free(p);
}

static void read_events(const char *name) {
    FILE *f = fopen(path_of(name), "r");
    char line[4096];
    ev_n[0] = ev_n[1] = 0;
    if (!f) {
        fprintf(stderr, "cannot open %s\n", path_of(name));
        exit(1);
    }
    while (fgets(line, sizeof line, f)) {
        char *p, *end;
        size_t k, n = 0;
        if (line[0] == '#' || line[0] == '\n') {
            continue;
        }
        k = (size_t)strtoul(line, &end, 10);
        p = strchr(end, ':');
        if (!p || k > 1 || ev_n[k] >= MAX_EVENTS) {
            continue;
        }
        p++;
        ev_known[k][ev_n[k]] = from_bits(strtoull(p, &end, 16));
        p = end;
        while (n < 8) {
            uint64_t b = strtoull(p, &end, 16);
            if (end == p) {
                break;
            }
            ev_vals[k][ev_n[k]][n++] = from_bits(b);
            p = end;
        }
        ev_width[k] = n;
        ev_n[k]++;
    }
    fclose(f);
}

static void events(void) {
    WeirProgram *p = weir_program_load(path_of("v17_events.weir-ir"));
    WeirProgram *pp = weir_program_load(path_of("v17_events_panel.weir-ir"));
    WeirStream *s, *c;
    WeirPanelStream *ps;
    WeirEventInfo info;
    WeirEventTable tables[2];
    WeirTakenEvent taken[64];
    WeirOverflow ov;
    double cols_t[2][8][MAX_EVENTS], period[2][MAX_EVENTS], vals[64 * 8], row[2], out[32], *batch;
    const double *fields[2][8], *cols[2];
    char name[64], err[256];
    size_t rows, r, j, k, e, n_out, len, applied = 0;
    uint64_t seq;
    int late;
    uint8_t *snap;

    CHECK(p != NULL && pp != NULL, "the IR 17 goldens didn't load: %s", weir_last_error());
    if (!p || !pp) {
        return;
    }
    CHECK(weir_program_ir_version(p) == 17, "IR %u", weir_program_ir_version(p));
    CHECK(weir_program_event_inputs(p) == 2 && weir_program_event_inputs(NULL) == 0, "two event inputs");
    CHECK(weir_program_event_input_name(p, 0, name, sizeof name) == 3 && strcmp(name, "eps") == 0, "%s", name);
    CHECK(weir_program_event_input_name(p, 2, name, sizeof name) == 0, "no event input 2");
    CHECK(weir_program_event_info(p, 0, &info) == WEIR_OK && info.fields == 2 && info.values == 4 && info.period == 1
          && info.revision == 1 && info.global == 0 && info.bar == 3600e6 && info.delay == 300e6 && info.time_input == 0,
          "eps: %zu fields, %zu values", info.fields, info.values);
    CHECK(weir_program_event_info(p, 1, &info) == WEIR_OK && info.values == 2 && info.period == 0, "fund");
    CHECK(weir_program_event_info(p, 5, &info) == WEIR_REJECTED, "no event input 5");
    n_out = weir_program_outputs(p);
    rows = read_golden("v17_events.golden", 2, n_out);
    read_events("v17_events.events");
    cols[0] = g_in[0];
    cols[1] = g_in[1];
    batch = malloc(sizeof(double) * rows * n_out);

    /* a backtest takes the tables; weir_batch refuses the program */
    CHECK(weir_batch(p, cols, 2, rows, batch, err, sizeof err) == WEIR_REJECTED && contains(err, "event tables"),
          "weir_batch ran a program with event inputs: %s", err);
    for (k = 0; k < 2; k++) {
        size_t nf = k == 0 ? 2 : 2;
        for (e = 0; e < ev_n[k]; e++) {
            for (j = 0; j < nf; j++) {
                cols_t[k][j][e] = ev_vals[k][e][j];
            }
            period[k][e] = k == 0 ? ev_vals[k][e][2] : 0.0;
        }
        for (j = 0; j < nf; j++) {
            fields[k][j] = cols_t[k][j];
        }
        tables[k].known_at = ev_known[k];
        tables[k].len = ev_n[k];
        tables[k].fields = fields[k];
        tables[k].n_fields = nf;
        tables[k].period = k == 0 ? period[k] : NULL;
        tables[k].revision = NULL;
        tables[k].lane = NULL;
    }
    CHECK(weir_batch_events(p, cols, 2, rows, tables, 2, batch, err, sizeof err, &ov) == WEIR_OK, "%s", err);
    for (r = 0; r < rows; r++) {
        for (j = 0; j < n_out; j++) {
            CHECK(same(batch[j * rows + r], g_out[j][r]), "backtest output %zu at row %zu", j, r);
        }
    }
    CHECK(weir_batch_events(p, cols, 2, rows, tables, 1, batch, err, sizeof err, NULL) == WEIR_REJECTED,
          "one table for two inputs");

    /* live: every event pushed before the first row, applied as rows reach them; a snapshot half way */
    s = weir_stream_new(p);
    for (k = 0; k < 2; k++) {
        CHECK(weir_stream_reserve_events(s, k, ev_n[k]) == WEIR_OK, "reserve");
        for (e = 0; e < ev_n[k]; e++) {
            CHECK(weir_stream_push_event(s, k, ev_known[k][e], ev_vals[k][e], ev_width[k], NAN, &seq, &late) == WEIR_OK
                  && seq == e && late == 0, "push %zu of input %zu: %s", e, k, weir_last_error());
        }
    }
    for (r = 0; r < rows; r++) {
        row[0] = g_in[0][r];
        row[1] = g_in[1][r];
        if (r == rows / 2) {
            snap = take_snapshot(s, &len);
            c = weir_stream_restore(p, snap, len, NULL);
            CHECK(c != NULL, "the event stream didn't restore: %s", weir_last_error());
            weir_stream_free(s);
            s = c;
            free(snap);
        }
        CHECK(weir_stream_update_into(s, row, 2, out, n_out) == WEIR_OK, "row %zu: %s", r, weir_last_error());
        for (j = 0; j < n_out; j++) {
            CHECK(same(out[j], g_out[j][r]), "live output %zu at row %zu", j, r);
        }
        CHECK(weir_stream_event_end(s) == row[0] + 3600e6, "event end");
        for (k = 0; k < 2; k++) {
            size_t n = weir_stream_events_taken(s, k, taken, 64, vals, sizeof vals / sizeof vals[0]);
            CHECK(n <= 64, "taken");
            for (e = 0; e < n && e < 64; e++) {
                CHECK(taken[e].e <= row[0] + 3600e6 && taken[e].late_for_open == 0, "a taken event's time");
            }
            applied += n;
        }
    }
    CHECK(applied > 0 && applied <= ev_n[0] + ev_n[1], "%zu events applied", applied);

    /* each push error kind; nothing changes (the snapshot's bytes) */
    snap = take_snapshot(s, &len);
    CHECK(weir_stream_push_event(s, 9, 0.0, row, 1, NAN, NULL, NULL) == WEIR_REJECTED, "no input 9");
    check_tick_error(s, WEIR_TICK_EVENT_INPUT, "no event input 9");
    CHECK(weir_stream_push_event(s, 1, 2e15, row, 1, NAN, NULL, NULL) == WEIR_REJECTED, "one value for two");
    check_tick_error(s, WEIR_TICK_EVENT_VALUES, "takes 2 values");
    CHECK(weir_stream_push_event(s, 1, 0.5, row, 2, NAN, NULL, NULL) == WEIR_REJECTED, "half a microsecond");
    check_tick_error(s, WEIR_TICK_EVENT_TIME, "whole microseconds");
    CHECK(weir_stream_push_event(s, 1, 1.0, row, 2, NAN, NULL, NULL) == WEIR_REJECTED, "known_at went back");
    check_tick_error(s, WEIR_TICK_EVENT_TIME_WENT_BACK, "went back");
    {
        double nan_period[4] = {1.0, 1.0, NAN, 0.0};
        WeirTickError te;
        uint8_t *after;
        size_t after_len;
        CHECK(weir_stream_push_event(s, 0, 2e15, nan_period, 4, NAN, NULL, NULL) == WEIR_REJECTED, "a NaN period");
        check_tick_error(s, WEIR_TICK_EVENT_PERIOD, "needs its `period`");
        after = take_snapshot(s, &after_len);
        CHECK(after_len == len && memcmp(after, snap, len) == 0, "a rejected push changed the stream");
        free(after);
        free(snap);
        /* a full queue: kind 12 with the capacity, the bytes unchanged, no sequence number used */
        c = weir_stream_new(p);
        CHECK(weir_stream_reserve_events(c, 1, 1) == WEIR_OK, "reserve one");
        CHECK(weir_stream_push_event(c, 1, 1.0, row, 2, NAN, &seq, NULL) == WEIR_OK && seq == 0, "the first push");
        snap = take_snapshot(c, &len);
        CHECK(weir_stream_push_event(c, 1, 2.0, row, 2, NAN, NULL, NULL) == WEIR_REJECTED, "a full queue");
        check_tick_error(c, WEIR_TICK_EVENT_QUEUE_FULL, "queue is full");
        memset(&te, 0, sizeof te);
        CHECK(weir_stream_last_error(c, &te, NULL, 0) == 1 && te.expected == 1 && te.input == 1, "capacity %zu",
              te.expected);
        after = take_snapshot(c, &after_len);
        CHECK(after_len == len && memcmp(after, snap, len) == 0, "a rejected push to a full queue changed the stream");
        free(after);
        free(snap);
        CHECK(weir_stream_reserve_events(c, 1, 2) == WEIR_OK, "reserve two");
        CHECK(weir_stream_push_event(c, 1, 2.0, row, 2, NAN, &seq, NULL) == WEIR_OK && seq == 1,
              "the rejected push used a sequence number: %llu", (unsigned long long)seq);
        weir_stream_free(c);
    }
    weir_stream_free(s);
    free(batch);

    /* a panel: a global event, an instrument's events before it lists, rows that can't share a global state */
    ps = weir_panel_stream_new(pp);
    {
        double v2[2] = {1.0, 0.5}, v1[1] = {3.0}, cs[4], pout[2 * 7];
        size_t lanes0 = 0, ids0 = 0;
        uint8_t present[2] = {1, 1};
        CHECK(weir_panel_stream_push_event(ps, 1, -1, 1.7e15, v1, 1, NAN, &seq, &late) == WEIR_OK, "global push");
        CHECK(weir_panel_stream_push_event(ps, 0, 0, 1.7e15, v2, 2, NAN, NULL, NULL) == WEIR_REJECTED, "no lane 0 yet");
        CHECK(weir_panel_stream_push_listing(ps, 0, 0, 1.7e15, v2, 2, 0, 1, &seq, &late) == WEIR_OK, "a listing");
        CHECK(weir_panel_stream_listings(ps) == 1, "one listing");
        cs[0] = 1.7e15 + 3600e6; cs[1] = 0.0; cs[2] = cs[0] + 1.0; cs[3] = 0.0;
        CHECK(weir_panel_stream_update_listings(ps, cs, 4, present, 2, &lanes0, &ids0, 1, pout, 14) == WEIR_REJECTED,
              "two lanes ending at different times on a global input");
        check_panel_error(ps, WEIR_TICK_GLOBAL_EVENT_ROWS, -1, "end their rows at the same time");
        cs[2] = cs[0];
        CHECK(weir_panel_stream_update_listings(ps, cs, 4, present, 2, &lanes0, &ids0, 1, pout, 14) == WEIR_OK,
              "%s", weir_last_error());
        CHECK(weir_panel_stream_listings(ps) == 0 && weir_panel_stream_lanes(ps) == 2, "the listing is lane 0's");
        CHECK(weir_panel_stream_events_taken(ps, 0, 0, taken, 64, NULL, 0) == 1, "lane 0 took its event");
        CHECK(weir_panel_stream_events_taken(ps, 0, 1, taken, 64, NULL, 0) == 0, "lane 1 took none");
        CHECK(weir_panel_stream_events_taken(ps, 1, -1, taken, 64, NULL, 0) == 1, "the global event");
        CHECK(pout[3] == 3.0 && pout[7 + 3] == 3.0, "both lanes read the global event");
        CHECK(weir_panel_stream_reserve_events(ps, 0, 8) == WEIR_OK && weir_panel_stream_drop_listing(ps, 0) == WEIR_REJECTED,
              "no listing to drop");
        CHECK(weir_panel_stream_snapshot(ps, NULL, 0, &len) == WEIR_OK && len > 0, "panel snapshot");
        CHECK(weir_panel_stream_event_end(ps) == cs[0] + 3600e6, "panel event end");
    }
    weir_panel_stream_free(ps);
    weir_program_free(p);
    weir_program_free(pp);
}

/* Adjusted prices (design 0020, IR 18): the golden v18_adjusted, the kernel's state, its capacity and the checks
 * on an action's fields. */
static void adjusted(void) {
    WeirProgram *p = weir_program_load(path_of("v18_adjusted.weir-ir"));
    WeirStream *s, *c;
    WeirPanelStream *ps;
    WeirEventTable table;
    WeirTickError te;
    double fcols[4][MAX_EVENTS], st[8], row[5], out[16], *batch;
    const double *fields[4], *cols[5];
    char err[256];
    size_t rows, r, j, e, next = 0, n_out, len, after_len;
    uint8_t *snap, *after;

    (void)st; /* unused in the kept copy */
    CHECK(p != NULL, "the IR 18 golden didn't load: %s", weir_last_error());
    if (!p) {
        return;
    }
    CHECK(weir_program_ir_version(p) == 18, "IR %u", weir_program_ir_version(p));
    n_out = weir_program_outputs(p);
    rows = read_golden("v18_adjusted.golden", 5, n_out);
    read_events("v18_adjusted.events");
    for (j = 0; j < 5; j++) {
        cols[j] = g_in[j];
    }
    for (e = 0; e < ev_n[0]; e++) {
        for (j = 0; j < 4; j++) {
            fcols[j][e] = ev_vals[0][e][j];
        }
    }
    for (j = 0; j < 4; j++) {
        fields[j] = fcols[j];
    }
    memset(&table, 0, sizeof table);
    table.known_at = ev_known[0];
    table.len = ev_n[0];
    table.fields = fields;
    table.n_fields = 4;
    batch = malloc(sizeof(double) * rows * n_out);
    CHECK(weir_batch_events_actions(p, cols, 5, rows, &table, 1, 8, batch, err, sizeof err, NULL) == WEIR_OK,
          "%s", err);
    for (r = 0; r < rows; r++) {
        for (j = 0; j < n_out; j++) {
            CHECK(same(batch[j * rows + r], g_out[j][r]), "backtest output %zu at row %zu", j, r);
        }
    }
    CHECK(weir_batch_events_actions(p, cols, 5, rows, &table, 1, 1, batch, err, sizeof err, NULL) == WEIR_REJECTED
          && contains(err, "reserve_actions"), "a capacity of 1: %s", err);
    free(batch);

    /* live: each action pushed before the first row that can see it; a snapshot part way, with the memory */
    s = weir_stream_new(p);
    CHECK_NOT_KEPT(weir_stream_adjust_state(s, st, 8) == 1 && st[1] == 1.0 && isnan(st[0]), "a fresh kernel");
    for (r = 0; r < rows; r++) {
        for (j = 0; j < 5; j++) {
            row[j] = g_in[j][r];
        }
        while (next < ev_n[0] && ev_known[0][next] <= row[0]) {
            CHECK(weir_stream_push_event(s, 0, ev_known[0][next], ev_vals[0][next], 4, NAN, NULL, NULL) == WEIR_OK,
                  "push %zu: %s", next, weir_last_error());
            next++;
        }
        if (r == rows / 2) {
            CHECK_NOT_KEPT(weir_stream_set_adjust_memo(s, 12.5, 1.0) == 1, "set the memory");
            snap = take_snapshot(s, &len);
            c = weir_stream_restore(p, snap, len, NULL);
            CHECK(c != NULL, "the adjusted stream didn't restore: %s", weir_last_error());
            weir_stream_free(s);
            s = c;
            free(snap);
            CHECK_NOT_KEPT(weir_stream_adjust_state(s, st, 8) == 1 && st[5] == 12.5 && st[6] == 1.0, "the memory restored");
        }
        CHECK(weir_stream_update_into(s, row, 5, out, n_out) == WEIR_OK, "row %zu: %s", r, weir_last_error());
        for (j = 0; j < n_out; j++) {
            CHECK(same(out[j], g_out[j][r]), "live output %zu at row %zu", j, r);
        }
    }
    CHECK_NOT_KEPT(weir_stream_adjust_state(s, st, 8) == 1 && st[0] == g_in[0][0], "the first row's start");
    weir_stream_free(s);

    /* the capacity: nine actions not yet effective; refused, unchanged, then reserved */
    s = weir_stream_new(p);
    for (e = 0; e < 9; e++) {
        double v[4] = {2e15 + 1e12 * (double)(e + 1), 2.0, 0.0, 1.0};
        CHECK(weir_stream_push_event(s, 0, 1.9e15, v, 4, NAN, NULL, NULL) == WEIR_OK, "push %zu", e);
    }
    row[0] = 1.9e15;
    row[1] = row[2] = row[3] = 10.0;
    row[4] = 1000.0;
    snap = take_snapshot(s, &len);
    CHECK(weir_stream_update_into(s, row, 5, out, n_out) == WEIR_REJECTED, "nine pending actions");
    check_tick_error(s, WEIR_TICK_ACTIONS_FULL, "reserve_actions");
    memset(&te, 0, sizeof te);
    CHECK(weir_stream_last_error(s, &te, NULL, 0) == 1 && te.expected == 8 && te.input == 0 && te.row == -1,
          "capacity %zu", te.expected);
    after = take_snapshot(s, &after_len);
    CHECK(after_len == len && memcmp(after, snap, len) == 0, "a refused update changed the stream");
    free(after);
    free(snap);
    CHECK(weir_stream_reserve_actions(s, 0) == WEIR_REJECTED, "a capacity of 0");
    check_tick_error(s, WEIR_TICK_ACTION_CAPACITY, "at least 1");
    CHECK(weir_stream_reserve_actions(s, 9) == WEIR_OK, "reserve nine");
    CHECK(weir_stream_update_into(s, row, 5, out, n_out) == WEIR_OK, "%s", weir_last_error());
    CHECK_NOT_KEPT(weir_stream_adjust_state(s, st, 8) == 1 && st[7] == 9.0, "nine pending");
    {
        double bad[4] = {2.1e15, 0.0, 0.0, 1.0};
        CHECK(weir_stream_push_event(s, 0, 1.95e15, bad, 4, NAN, NULL, NULL) == WEIR_REJECTED, "a split of 0");
        check_tick_error(s, WEIR_TICK_ACTION_VALUE, "`split` must be finite and positive");
        memset(&te, 0, sizeof te);
        CHECK(weir_stream_last_error(s, &te, NULL, 0) == 1 && te.expected == 1 && te.got == 0.0, "field 1");
    }
    weir_stream_free(s);

    /* a panel: its lanes' kernels, reserved for lanes added later too */
    ps = weir_panel_stream_new(p);
    {
        double cs[10] = {1.9e15, 10.0, 10.0, 10.0, 1e3, 1.9e15, 10.0, 10.0, 10.0, 1e3}, pout[32];
        uint8_t present[2] = {1, 1};
        CHECK(weir_panel_stream_reserve_actions(ps, 16) == WEIR_OK, "panel reserve");
        for (e = 0; e < 12; e++) {
            double v[4] = {2e15 + 1e12 * (double)(e + 1), 2.0, 0.0, 1.0};
            CHECK(weir_panel_stream_push_listing(ps, 0, 0, 1.8e15, v, 4, 0, 1, NULL, NULL) == WEIR_OK, "listing %zu", e);
        }
        {
            size_t lane1 = 1, id0 = 0;
            CHECK(weir_panel_stream_update_listings(ps, cs, 10, present, 2, &lane1, &id0, 1, pout, 2 * n_out) == WEIR_OK,
                  "%s", weir_last_error());
        }
        CHECK_NOT_KEPT(weir_panel_stream_adjust_state(ps, 1, st, 8) == 1 && st[7] == 12.0, "lane 1: twelve pending");
        CHECK_NOT_KEPT(weir_panel_stream_adjust_state(ps, 0, st, 8) == 1 && st[7] == 0.0, "lane 0: none");
        CHECK_NOT_KEPT(weir_panel_stream_adjust_state(ps, 2, st, 8) == 0, "no lane 2");
        CHECK_NOT_KEPT(weir_panel_stream_set_adjust_memo(ps, 1, 10.0, 0.0) == 1, "lane 1's memory");
    }
    weir_panel_stream_free(ps);
    weir_program_free(p);
}

/* ------------------------------------------------ design 0038: a futures program on its chain */
#ifndef WEIR_SMOKE_KEPT
#define CH_BARS 512
#define CH_OUT 40
static double ch_t[CH_BARS], ch_v[5][CH_BARS], ch_stage[CH_BARS][13], ch_out[CH_BARS][CH_OUT];
static size_t ch_k[CH_BARS];

/* `v26_futures_legs.chain-golden`: the bars, then each row's stage columns and outputs. Returns the bars. */
static size_t read_chain_golden(size_t n_out, size_t *rows) {
    FILE *f = fopen(path_of("v26_futures_legs.chain-golden"), "r");
    char line[8192];
    size_t n = 0, r = 0, j;
    *rows = 0;
    if (!f) {
        fprintf(stderr, "cannot open the chain golden file\n");
        failures++;
        return 0;
    }
    while (fgets(line, sizeof line, f)) {
        char *p = line, *end;
        if (strncmp(line, "bar ", 4) == 0 && n < CH_BARS) {
            p += 4;
            ch_t[n] = from_bits(strtoull(p, &end, 16));
            p = end;
            ch_k[n] = (size_t)strtoull(p, &end, 10);
            p = end;
            for (j = 0; j < 5; j++) {
                ch_v[j][n] = from_bits(strtoull(p, &end, 16));
                p = end;
            }
            n++;
        } else if (strncmp(line, "row ", 4) == 0 && r < CH_BARS) {
            p += 4;
            for (j = 0; j < 13; j++) {
                ch_stage[r][j] = from_bits(strtoull(p, &end, 16));
                p = end;
            }
            p = strstr(p, "->");
            p = p ? p + 2 : end;
            for (j = 0; j < n_out && j < CH_OUT; j++) {
                ch_out[r][j] = from_bits(strtoull(p, &end, 16));
                p = end;
            }
            r++;
        }
    }
    fclose(f);
    *rows = r;
    return n;
}

static void futures_chain(void) {
    static double out[CH_OUT * CH_BARS], one[CH_OUT], cols[13 * CH_BARS], rolls[WEIR_ROLL_FIELDS * 8], counts[6];
    static double st_row[13], pend[WEIR_ROLL_FIELDS], last[WEIR_ROLL_FIELDS], st_counts[8];
    static double vals[5 * 8];
    size_t ks[8];
    char name[32];
    double dates[2];
    const double *ohlcv[5];
    size_t n, rows, golden_rows, n_rolls, n_out, i, j, a, b, row = 0;
    int pending, ran, mask;
    WeirTickError detail;
    WeirStream *s;
    WeirProgram *p = weir_program_load(path_of("v26_futures_legs.weir-ir"));
    CHECK(p != NULL, "v26_futures_legs.weir-ir didn't load: %s", weir_last_error());
    if (!p) {
        return;
    }
    CHECK(weir_program_ir_version(p) == 26, "IR %u", weir_program_ir_version(p));
    CHECK(weir_program_contracts(p) == 2, "%zu contracts", weir_program_contracts(p));
    CHECK(weir_program_contract_name(p, 1, name, sizeof name) == 5 && strcmp(name, "NQH27") == 0, "contract %s", name);
    CHECK(weir_program_contract_name(p, 2, name, sizeof name) == SIZE_MAX, "no contract 2");
    CHECK(weir_program_contract_dates(p, 0, dates) == 0 && dates[0] > 0.0 && isnan(dates[1]), "contract dates");
    n_out = weir_program_outputs(p);
    n = read_chain_golden(n_out, &golden_rows);
    CHECK(n > 0 && golden_rows > 0 && n_out <= CH_OUT, "%zu bars, %zu rows, %zu outputs", n, golden_rows, n_out);
    for (j = 0; j < 5; j++) {
        ohlcv[j] = ch_v[j];
    }
    /* the stage alone */
    CHECK(weir_chain_run(p, ch_t, ch_k, ohlcv, n, NULL, NULL, NULL, 0, cols, rolls, counts, &rows, &n_rolls, &pending,
                         &detail) == WEIR_OK, "chain run: %s", weir_last_error());
    CHECK(rows == golden_rows && n_rolls == 1 && pending == 0, "%zu rows, %zu rolls", rows, n_rolls);
    for (i = 0; i < rows; i++) {
        for (j = 0; j < 13; j++) {
            CHECK(same(cols[j * rows + i], ch_stage[i][j]), "stage column %zu at row %zu", j, i);
        }
    }
    CHECK(counts[2] == 1.0, "carried %g", counts[2]);
    /* the program on it */
    CHECK(weir_chain_backtest(p, ch_t, ch_k, ohlcv, n, NULL, NULL, NULL, 0, out, &rows, &detail) == WEIR_OK,
          "chain backtest: %s", weir_last_error());
    for (i = 0; i < rows; i++) {
        for (j = 0; j < n_out; j++) {
            CHECK(same(out[j * rows + i], ch_out[i][j]), "backtest output %zu at row %zu", j, i);
        }
    }
    /* a bar of a contract the table doesn't have */
    ch_k[0] = 7;
    CHECK(weir_chain_run(p, ch_t, ch_k, ohlcv, n, NULL, NULL, NULL, 0, cols, rolls, counts, &rows, &n_rolls, &pending,
                         &detail) == WEIR_REJECTED && detail.kind == WEIR_TICK_CHAIN && detail.got_count == 1
          && detail.expected == 7, "a bad contract: %s", weir_last_error());
    ch_k[0] = 0;
    /* live */
    s = weir_stream_new(p);
    weir_program_free(p);
    CHECK(weir_stream_reserve_chain(s, 8, 16) == WEIR_OK, "reserve the chain");
    for (a = 0; a < n; a = b) {
        size_t m = 0;
        for (b = a; b < n && ch_t[b] == ch_t[a] && m < 8; b++, m++) {
            ks[m] = ch_k[b];
            for (j = 0; j < 5; j++) {
                vals[5 * m + j] = ch_v[j][b];
            }
        }
        CHECK(weir_stream_update_chain(s, ch_t[a], ks, vals, m, one, n_out, &ran) == WEIR_OK, "row at bar %zu", a);
        if (ran) {
            for (j = 0; j < n_out; j++) {
                CHECK(same(one[j], ch_out[row][j]), "live output %zu at row %zu", j, row);
            }
            row++;
        }
    }
    CHECK(row == golden_rows, "%zu live rows", row);
    mask = weir_stream_chain_state(s, st_row, pend, last, st_counts);
    CHECK(mask == 2 && same(st_row[0], ch_stage[golden_rows - 1][0]) && last[1] == 1.0 && st_counts[3] == 1.0
          && st_counts[4] == ch_t[n - 1] && st_counts[6] == 0.0, "chain state %d", mask);
    ks[0] = 0;
    CHECK(weir_stream_update_chain(s, ch_t[n - 1], ks, vals, 1, one, n_out, &ran) == WEIR_REJECTED,
          "a row that doesn't come after the last");
    check_tick_error(s, WEIR_TICK_CHAIN, "doesn't come after the last one");
    CHECK(weir_stream_open_interest(s, 9, 1.0, 1.0) == WEIR_REJECTED, "open interest of no contract");
    CHECK(weir_stream_open_interest(s, 0, 1.0, 1.0) == WEIR_OK && weir_stream_retract_open_interest(s, 2) == WEIR_REJECTED
          && weir_stream_retract_open_interest(s, 1) == WEIR_OK && weir_stream_retract_open_interest(s, 1) == WEIR_REJECTED,
          "open interest taken back");
    CHECK(weir_stream_reserve_chain(s, 4, (size_t)1 << 21) == WEIR_REJECTED
          && weir_stream_reserve_chain(s, 65, 64) == WEIR_REJECTED, "a reserve too large");
    weir_stream_free(s);
}
#endif

int main(int argc, char **argv) {
    WeirProgram *p;
    WeirStream *s, *w;
    WeirPanelStream *ps;
    char name[64];
    size_t rows, r, n_in, n_out;
    double out, outs[2], row[3], col_x[4], col_t[4];
    const double *cols[2];
    uint8_t present[2];
    double pvals[4], pout[2];

    if (argc != 2) {
        fprintf(stderr, "usage: smoke <tests/golden directory>\n");
        return 2;
    }
    dir = argv[1];
    CHECK(strcmp(weir_last_error(), "") == 0, "no failure yet, but: %s", weir_last_error());

    {
        int major, minor, patch, end = 0;
        const char *v = weir_version();
        CHECK(v != NULL && sscanf(v, "%d.%d.%d%n", &major, &minor, &patch, &end) == 3 && v[end] == '\0',
              "the version: %s", v ? v : "NULL");
    }
    load_errors();
    batch_runs();
#ifndef WEIR_SMOKE_KEPT
    futures_chain();
#endif

    /* ------------------------------------------------ a program and its bits */
    p = weir_program_load(path_of("v7_mean_rev.weir-ir"));
    CHECK(p != NULL, "v7_mean_rev.weir-ir didn't load");
    if (!p) {
        return 1;
    }
    n_in = weir_program_inputs(p);
    n_out = weir_program_outputs(p);
    CHECK(n_in == 2 && n_out == 1, "%zu inputs, %zu outputs", n_in, n_out);
    CHECK(weir_program_ir_version(p) == 7, "IR %u", weir_program_ir_version(p));
    CHECK(weir_program_fingerprint(p) != 0, "no fingerprint");
    CHECK(weir_program_input_name(p, 0, name, sizeof name) == 5 && strcmp(name, "close") == 0, "input 0: %s", name);
    CHECK(weir_program_input_name(p, 1, name, 2) == 1 && strcmp(name, "t") == 0, "input 1: %s", name);
    CHECK(weir_program_input_name(p, 0, name, 3) == 5 && strcmp(name, "cl") == 0, "cut short: %s", name);
    CHECK(weir_program_input_name(p, 0, NULL, 0) == 5, "length only");
    CHECK(weir_program_input_name(p, 2, name, sizeof name) == SIZE_MAX, "no input 2");
    CHECK(weir_program_output_name(p, 0, name, sizeof name) == 5 && strcmp(name, "value") == 0, "output 0: %s", name);
    CHECK(weir_program_input_is_time(p, 1) == 1 && weir_program_input_is_time(p, 0) == 0, "time flags");
    CHECK(weir_program_input_is_time(p, 9) == -1 && weir_program_input_is_time(NULL, 0) == -1, "bad input");

    rows = read_golden("v7_mean_rev.golden", n_in, n_out);
    CHECK(rows >= 20, "only %zu golden rows", rows);

    s = weir_stream_new(p);
    w = weir_stream_new(p);
    weir_program_free(p); /* streams keep what they need */
    CHECK(weir_stream_reserve_time_windows(s, 1024) == WEIR_OK, "reserve");
    for (r = 0; r < rows; r++) {
        row[0] = g_in[0][r];
        row[1] = g_in[1][r];
        if (r % 2 == 0) {
            CHECK(weir_stream_update_checked(s, row, 2, &out) == WEIR_OK, "tick %zu", r);
        } else {
            CHECK(weir_stream_update_into(s, row, 2, &out, 1) == WEIR_OK, "tick %zu", r);
        }
        CHECK(same(out, g_out[0][r]), "tick %zu: %016llx, golden %016llx", r, (unsigned long long)bits(out),
              (unsigned long long)bits(g_out[0][r]));
    }
    CHECK(weir_stream_ticks(s) == rows, "%llu ticks", (unsigned long long)weir_stream_ticks(s));
    CHECK(weir_stream_last_error(s, NULL, NULL, 0) == 0, "no error after accepted ticks");

    /* warm-up gives the same state: the next tick agrees */
    cols[0] = g_in[0];
    cols[1] = g_in[1];
    CHECK(weir_stream_warmup(w, cols, 2, rows) == WEIR_OK, "warmup");
    row[0] = 101.0;
    row[1] = g_in[1][rows - 1] + 1e6;
    CHECK(weir_stream_update_checked(s, row, 2, &outs[0]) == WEIR_OK, "tick after the golden rows");
#ifndef WEIR_SMOKE_KEPT
    outs[1] = weir_stream_update(w, row, 2);
#else
    CHECK(weir_stream_update_checked(w, row, 2, &outs[1]) == WEIR_OK, "tick after warm-up");
#endif
    CHECK(weir_stream_last_error(w, NULL, NULL, 0) == 0, "tick after warm-up");
    CHECK(bits(outs[0]) == bits(outs[1]), "warm-up differs: %.17g vs %.17g", outs[0], outs[1]);

    /* ------------------------------------- every tick error, nothing changed */
    CHECK(weir_stream_update_checked(s, row, 1, &out) == WEIR_REJECTED, "one input of two");
    check_tick_error(s, WEIR_TICK_INPUT_COUNT, "expected 2 inputs, got 1");
#ifndef WEIR_SMOKE_KEPT
    CHECK(isnan(weir_stream_update(s, row, 3)), "three inputs: NaN");
#else
    CHECK(weir_stream_update_checked(s, row, 3, &out) == WEIR_REJECTED, "three inputs");
#endif
    check_tick_error(s, WEIR_TICK_INPUT_COUNT, "got 3");
    CHECK(weir_stream_update_into(s, row, 2, outs, 2) == WEIR_REJECTED, "two outputs of one");
    check_tick_error(s, WEIR_TICK_OUTPUT_COUNT, "must hold 1");
    row[1] -= 5e6;
    CHECK(weir_stream_update_checked(s, row, 2, &out) == WEIR_REJECTED, "time went back");
    check_tick_error(s, WEIR_TICK_TIME_WENT_BACK, "went backwards");
    row[1] = NAN;
    CHECK(weir_stream_update_checked(s, row, 2, &out) == WEIR_REJECTED, "NaN time");
    check_tick_error(s, WEIR_TICK_TIME_IS_NAN, "is NaN");
    col_x[0] = col_x[1] = 1.0;
    col_t[0] = col_t[1] = 0.0;
    cols[0] = col_x;
    cols[1] = col_t;
    CHECK(weir_stream_warmup(s, cols, 2, 2) == WEIR_REJECTED, "history older than the last tick");
    check_tick_error(s, WEIR_TICK_TIME_WENT_BACK, "before the previous tick");
    CHECK(weir_stream_warmup(s, cols, 1, 2) == WEIR_REJECTED, "one column of two");
    check_tick_error(s, WEIR_TICK_INPUT_COUNT, "expected 2 inputs, got 1");
    CHECK(weir_stream_update_checked(s, NULL, 2, &out) == WEIR_REJECTED, "NULL values");
    CHECK(contains(weir_last_error(), "null pointer"), "null pointer message");
    CHECK(weir_stream_update_checked(NULL, row, 2, &out) == WEIR_REJECTED, "NULL stream");
    /* the rejected calls changed nothing: s and w still agree */
    row[0] = 99.5;
    row[1] = g_in[1][rows - 1] + 2e6;
    CHECK(weir_stream_update_checked(s, row, 2, &outs[0]) == WEIR_OK, "tick after rejections");
    CHECK(weir_stream_update_checked(w, row, 2, &outs[1]) == WEIR_OK, "tick on the twin");
    CHECK(bits(outs[0]) == bits(outs[1]), "a rejected call changed the state: %.17g vs %.17g", outs[0], outs[1]);
    CHECK(weir_stream_last_error(s, NULL, NULL, 0) == 0, "accepted tick clears the stream's error");
    weir_stream_free(s);
    weir_stream_free(w);

    /* ------------------- a higher timeframe's checks (IR 12, design 0018) */
    p = weir_program_load(path_of("v12_xnys.weir-ir"));
    CHECK(p != NULL, "v12_xnys: %s", weir_last_error());
    s = weir_stream_new(p);
    weir_program_free(p);
    {
        double tf_row[2] = {1733150000000000.0, 100.0}, tf_out[12];
        CHECK(weir_stream_update_into(s, tf_row, 2, tf_out, 12) == WEIR_OK, "a tick inside the calendar");
        tf_row[0] += 60e6; /* one minute later: the bar is 30 minutes */
        CHECK(weir_stream_update_into(s, tf_row, 2, tf_out, 12) == WEIR_REJECTED, "closer than the bar");
        check_tick_error(s, WEIR_TICK_TOO_CLOSE, "closer than a timeframe's bar");
        tf_row[0] = 4e15; /* 2096: past the table */
        CHECK(weir_stream_update_into(s, tf_row, 2, tf_out, 12) == WEIR_REJECTED, "past the calendar");
        check_tick_error(s, WEIR_TICK_CALENDAR_RANGE, "outside the calendar table");
    }
    weir_stream_free(s);

    /* ---------------------------- backtests (the C calls take one length for
     * every column, so WEIR_TICK_COLUMN_LENGTH and _PRESENCE_LENGTH can't arise) */
    p = weir_program_load(path_of("v7_mean_rev.weir-ir"));
    {
        double bout[4];
        char err[256];
        col_x[0] = col_x[1] = col_x[2] = col_x[3] = 1.0;
        cols[0] = col_x;
        cols[1] = col_t;
        col_t[0] = 0.0;
        col_t[1] = 1.0;
        col_t[2] = 2.0;
        col_t[3] = 3.0;
        CHECK(weir_batch(p, cols, 2, 4, bout, err, sizeof err) == WEIR_OK, "batch: %s", err);
        col_t[2] = 0.5;
        CHECK(weir_batch(p, cols, 2, 4, bout, err, sizeof err) == WEIR_REJECTED, "batch with time going back");
        CHECK(contains(err, "goes backwards at row 2") && contains(weir_last_error(), "row 2"), "%s", err);
    }

    /* ------------------------------------------------------------- panels */
    ps = weir_panel_stream_new(p);
    CHECK(weir_panel_stream_reserve_lanes(ps, 2) == WEIR_OK, "reserve lanes");
    CHECK(weir_panel_stream_reserve_time_windows(ps, 64) == WEIR_OK, "reserve windows");
    pvals[0] = 100.0; pvals[1] = 1e6; pvals[2] = 50.0; pvals[3] = 1e6;
    present[0] = present[1] = 1;
    CHECK(weir_stream_update_panel(ps, pvals, 4, present, 2, pout, 2) == WEIR_OK, "two lanes list");
    CHECK(weir_panel_stream_lanes(ps) == 2, "%zu lanes", weir_panel_stream_lanes(ps));
    CHECK(weir_stream_update_panel(ps, pvals, 2, present, 1, pout, 1) == WEIR_REJECTED, "one lane of two");
    check_panel_error(ps, WEIR_TICK_LANE_COUNT, -1, "2 lanes");
    pvals[3] = 0.0;
    CHECK(weir_stream_update_panel(ps, pvals, 4, present, 2, pout, 2) == WEIR_REJECTED, "lane 1 went back");
    check_panel_error(ps, WEIR_TICK_LANE_TIME_WENT_BACK, 1, "lane 1 went backwards");
    pvals[3] = NAN;
    CHECK(weir_stream_update_panel(ps, pvals, 4, present, 2, pout, 2) == WEIR_REJECTED, "lane 1 NaN time");
    check_panel_error(ps, WEIR_TICK_LANE_TIME_IS_NAN, 1, "of lane 1 is NaN");
    present[1] = 0; /* an absent lane's values aren't checked */
    pvals[1] = 2e6;
    CHECK(weir_stream_update_panel(ps, pvals, 4, present, 2, pout, 2) == WEIR_OK, "lane 1 absent");
    CHECK(isnan(pout[1]), "an absent lane's output is NaN");
    weir_panel_stream_free(ps);
    {
        double grid_x[4] = {1.0, 2.0, 3.0, 4.0}, grid_t[4] = {0.0, 1.0, 0.0, 1.0}, gout[4];
        uint8_t mask[4] = {1, 1, 1, 1};
        /* the same panel as present cells, timestamp-major, lanes in any order within a row */
        double long_x[4] = {3.0, 1.0, 2.0, 4.0}, long_t[4] = {0.0, 0.0, 1.0, 1.0}, lout[4];
        size_t lrow[4] = {0, 0, 1, 1}, llane[4] = {1, 0, 0, 1}, k;
        WeirPanelOverflow ov;
        char err[256];
        cols[0] = grid_x;
        cols[1] = grid_t;
        CHECK(weir_panel_batch(p, cols, 2, mask, 2, 2, gout, err, sizeof err, NULL) == WEIR_OK, "%s", err);
        cols[0] = long_x;
        cols[1] = long_t;
        CHECK(weir_panel_batch_long(p, cols, 2, lrow, llane, 4, 2, 2, lout, err, sizeof err, &ov) == WEIR_OK, "%s", err);
        CHECK(ov.count == 0, "no overflow");
        for (k = 0; k < 4; k++) {
            CHECK(same(lout[k], gout[llane[k] * 2 + lrow[k]]), "long cell %zu differs from the grid", k);
        }
        lrow[2] = 0; lrow[1] = 1; /* rows 0, 1, 0, 1: not timestamp-major */
        CHECK(weir_panel_batch_long(p, cols, 2, lrow, llane, 4, 2, 2, lout, err, sizeof err, NULL) == WEIR_REJECTED,
              "cells out of order");
        CHECK(contains(err, "timestamp-major") && contains(weir_last_error(), "timestamp-major"), "%s", err);
        CHECK(weir_panel_batch_long(p, cols, 2, NULL, llane, 4, 2, 2, lout, err, sizeof err, NULL) == WEIR_REJECTED,
              "NULL rows");
    }

    weir_program_free(p);
    selections("v8_panel_strategy.weir-ir");
    selections("v7_panel_cs.weir-ir");
    snapshots();
    capacity();
    splits();
    calendar_fields();
    account_rules();
    events();
    adjusted();
    /* NULL handles are tolerated */
    weir_program_free(NULL);
    weir_stream_free(NULL);
    weir_panel_stream_free(NULL);
    CHECK(weir_stream_new(NULL) == NULL && weir_program_inputs(NULL) == 0, "NULL handles");

    if (failures) {
        fprintf(stderr, "%d checks failed\n", failures);
        return 1;
    }
    printf("smoke: all checks passed\n");
    return 0;
}

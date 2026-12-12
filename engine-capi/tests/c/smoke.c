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
 * Exits 0 on success; prints the first failure and exits 1 otherwise.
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
ABI(weir_last_error, const char * (*)(void));
ABI(weir_program_from_ir, WeirProgram * (*)(const char *));
ABI(weir_program_load, WeirProgram * (*)(const char *));
ABI(weir_compile, WeirProgram * (*)(const char *, char *, size_t));
ABI(weir_compile_with_time_inputs, WeirProgram * (*)(const char *, const size_t *, size_t, char *, size_t));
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
ABI(weir_stream_update, double (*)(WeirStream *, const double *, size_t));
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

/* the same value, NaN matching any NaN */
static int same(double a, double b) {
    return (isnan(a) && isnan(b)) || bits(a) == bits(b);
}

static int contains(const char *haystack, const char *needle) {
    return strstr(haystack, needle) != NULL;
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
    char buf[64];
    CHECK(weir_program_load(path_of("no-such-file.weir-ir")) == NULL, "a missing file loaded");
    CHECK(contains(weir_last_error(), "cannot read"), "missing file");
    CHECK(weir_program_load(path_of("v20_future.weir-ir")) == NULL, "IR 20 loaded");
    CHECK(contains(weir_last_error(), "unsupported IR version 20"), "future version");
    CHECK(weir_program_load(path_of("v17_reserved.weir-ir")) == NULL, "IR 17 loaded");
    CHECK(contains(weir_last_error(), "unsupported IR version 17") && contains(weir_last_error(), "reserved"),
          "reserved version");
    CHECK(weir_program_load(path_of("v7_derived.weir-ir")) == NULL, "a calendar field loaded");
    CHECK(contains(weir_last_error(), "calendar field"), "derived line");
    CHECK(weir_program_from_ir("weir-ir 7\ninputs 1\n") == NULL, "a truncated file loaded");
    CHECK(contains(weir_last_error(), "line"), "parse error with a line");
    CHECK(weir_program_from_ir(NULL) == NULL, "NULL text loaded");
    CHECK(contains(weir_last_error(), "null pointer"), "null text");
    CHECK(weir_compile("weir-ir 99\n", buf, sizeof buf) == NULL && contains(buf, "unsupported"),
          "weir_compile's message: %s", buf);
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

    load_errors();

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
    outs[1] = weir_stream_update(w, row, 2);
    CHECK(weir_stream_last_error(w, NULL, NULL, 0) == 0, "tick after warm-up");
    CHECK(bits(outs[0]) == bits(outs[1]), "warm-up differs: %.17g vs %.17g", outs[0], outs[1]);

    /* ------------------------------------- every tick error, nothing changed */
    CHECK(weir_stream_update_checked(s, row, 1, &out) == WEIR_REJECTED, "one input of two");
    check_tick_error(s, WEIR_TICK_INPUT_COUNT, "expected 2 inputs, got 1");
    CHECK(isnan(weir_stream_update(s, row, 3)), "three inputs: NaN");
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

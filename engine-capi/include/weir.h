/*
 * weir.h: the C interface of Weir's engine (weir-capi), for running compiled
 * Weir signals from C, C++ or anything with a C FFI. Hand-written to mirror
 * engine-capi/src/lib.rs one to one (design 0006, D10); CI compiles
 * engine-capi/tests/c/smoke.c against it on Linux, macOS and Windows.
 *
 * Signals are compiled and checked in Python and saved with
 * signal.save("name.weir-ir"); this interface loads and runs them. See
 * docs/rust.md for the semantics, which are those of the Rust crate
 * weir-signals: same bits as Python's backtest() and live().
 *
 * Conventions
 * - Handles (WeirProgram, WeirStream, WeirPanelStream) are opaque. Every
 *   handle a function returns is owned by the caller and freed with the
 *   matching *_free function, exactly once. A stream keeps its own reference
 *   to the program's data, so the program may be freed before its streams.
 * - Values are double; timestamps are integer microseconds since the Unix
 *   epoch held in a double; a fixed-point price input takes whole tick counts.
 * - Pointer arguments may be null only where a size argument says there is
 *   nothing to read (a count of 0), or where stated. Null handles are
 *   tolerated everywhere: the call fails (or returns 0) instead of crashing.
 * - Status codes are the WEIR_* values below. A rejected call changes nothing.
 * - Every failure records a message for weir_last_error(), per thread.
 * - Handles are not thread-safe: use a stream from one thread at a time. A
 *   program may be shared between threads for reading and making streams.
 * - The tick functions (weir_stream_update*, weir_stream_update_panel) don't
 *   allocate once the stream has warmed up and its time windows are reserved,
 *   rejected calls included (design 0006, D6).
 */
#ifndef WEIR_H
#define WEIR_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ------------------------------------------------------------ status codes */

/* Success. */
#define WEIR_OK 0
/* The call was rejected and changed nothing: a TickError (see
 * weir_stream_last_error), a bad shape, or a null pointer. */
#define WEIR_REJECTED 1
/* The engine panicked. The engine promises never to; this is the last line
 * of defence at the boundary. The handle should not be used further. */
#define WEIR_PANIC 2

/* WeirTickError.kind: why a stream call was rejected (Rust's TickError). */
#define WEIR_TICK_INPUT_COUNT 1          /* wrong number of input values or columns */
#define WEIR_TICK_OUTPUT_COUNT 2         /* the output buffer has the wrong length */
#define WEIR_TICK_COLUMN_LENGTH 3        /* columns of different lengths (Rust only: C passes one length) */
#define WEIR_TICK_TIME_WENT_BACK 4       /* a timestamp is older than the previous one */
#define WEIR_TICK_TIME_IS_NAN 5          /* a timestamp is NaN */
#define WEIR_TICK_PRESENCE_LENGTH 6      /* a presence mask of the wrong length (Rust only, as 3) */
#define WEIR_TICK_LANE_COUNT 7           /* a panel call gave fewer lanes than the stream has */
#define WEIR_TICK_LANE_TIME_WENT_BACK 8  /* a lane's timestamp is older than its previous one */
#define WEIR_TICK_LANE_TIME_IS_NAN 9     /* a present lane's timestamp is NaN */
#define WEIR_TICK_CALENDAR_RANGE 10      /* a timestamp outside a timeframe's calendar table (design 0018) */
#define WEIR_TICK_TOO_CLOSE 11           /* a timestamp closer to the previous one than a timeframe's bar */
#define WEIR_TICK_OTHER 0xFFFFFFFFu      /* a kind added after this header */

/* WeirSnapshotError.kind: why a snapshot was refused (Rust's SnapshotError). */
#define WEIR_SNAPSHOT_NONE 0                 /* no snapshot error: success, or a NULL pointer or a panic */
#define WEIR_SNAPSHOT_WRONG_PROGRAM 1        /* the snapshot is of another program (fingerprints differ) */
#define WEIR_SNAPSHOT_UNSUPPORTED_VERSION 2  /* a snapshot format version this library doesn't read */
#define WEIR_SNAPSHOT_CORRUPT 3              /* not a snapshot, changed or damaged (checksum), or impossible state */
#define WEIR_SNAPSHOT_TRUNCATED 4            /* the bytes end before the snapshot does */
#define WEIR_SNAPSHOT_WRONG_KIND 5           /* a panel stream's snapshot given to weir_stream_restore, or the reverse */
#define WEIR_SNAPSHOT_BUFFER_TOO_SMALL 6     /* the buffer given to *_snapshot is shorter than the snapshot */
#define WEIR_SNAPSHOT_OTHER 0xFFFFFFFFu      /* a kind added after this header */

/* ------------------------------------------------------------------ types */

typedef struct WeirProgram WeirProgram;          /* an immutable, validated program */
typedef struct WeirStream WeirStream;            /* live state of one instrument */
typedef struct WeirPanelStream WeirPanelStream;  /* live state of many instruments */

/* Fixed-point results that fell outside +-2^53 ticks in a backtest. */
typedef struct WeirOverflow {
    uint64_t count;
    size_t first_row;   /* zero-based; meaningful when count is nonzero */
} WeirOverflow;

/* The same for a panel backtest: the earliest row, and the lowest lane on it. */
typedef struct WeirPanelOverflow {
    uint64_t count;
    size_t first_row;   /* meaningful when count is nonzero */
    size_t first_lane;
} WeirPanelOverflow;

/* The details of a rejected stream call. */
typedef struct WeirTickError {
    uint32_t kind;      /* a WEIR_TICK_* value */
    size_t input;       /* the input concerned (kinds 3, 4, 5, 8, 9, 10, 11) */
    int64_t row;        /* the row of history, or -1 for a single tick (kinds 4, 5, 8, 9, 10, 11) */
    size_t expected;    /* the expected count (kinds 1, 2, 3, 6; kind 7: the stream's lanes) */
    size_t got_count;   /* the count given (kinds 1, 2, 3, 6, 7) */
    double last;        /* the previous timestamp (kinds 4, 8, 11) */
    double got;         /* the rejected timestamp (kinds 4, 8, 10, 11) */
    int64_t lane;       /* the lane (kinds 8, 9; 10 and 11 in a panel), or -1 */
} WeirTickError;

/* The details of a refused snapshot (weir_stream_restore, weir_panel_stream_restore). */
typedef struct WeirSnapshotError {
    uint32_t kind;      /* a WEIR_SNAPSHOT_* value */
    uint64_t expected;  /* WRONG_PROGRAM: the program's fingerprint; UNSUPPORTED_VERSION: the newest version read */
    uint64_t found;     /* WRONG_PROGRAM: the snapshot's fingerprint; UNSUPPORTED_VERSION: its version;
                           WRONG_KIND: 1 if the snapshot is of a panel stream, 0 if of a stream */
    size_t offset;      /* CORRUPT: the byte offset of the problem */
    size_t needed;      /* TRUNCATED, BUFFER_TOO_SMALL: the snapshot's length */
    size_t got;         /* TRUNCATED, BUFFER_TOO_SMALL: the bytes given */
} WeirSnapshotError;

/* ----------------------------------------------------------------- errors */

/* The last failure on the calling thread, as text: "" if there was none.
 * Never null. The text belongs to the library and stays valid until the next
 * call to weir_last_error on the same thread; copy it to keep it. */
const char *weir_last_error(void);

/* ---------------------------------------------------------------- programs */

/* Load a program from IR text: the contents of a file saved by Python's
 * signal.save() (IR 7 to 23), or signal.ir.to_text() (IR 1 to 6). A
 * strategy's broker has 15 outputs per bar, or 18 when it can exit twice in
 * one bar (IR 10, design 0016: a reversal at the open, then a market-on-close
 * at the close; the second exit is outputs 15 to 17, exit2_price,
 * exit2_reason and exit2_pnl), or 22 with capacity=, which caps fills by
 * volume (IR 15, design 0021: the 18, then entry_req, exit_qty, exit2_qty and
 * impact; exit reason 6 is `rest`, an exit's carried rest; the volume is an
 * input like any other). With margin= or financing (IR 16, design 0022)
 * the broker appends liq_price, maintenance, margin_capped, margin_clamped
 * and forgiven (margin), then funding, borrow, carry and borrow_refused
 * (financing), after the 15, 18 or 22 (a reversing broker with margin has two
 * exit slots); exit reason 7 is `liquidation`, and the margin, borrow and
 * funding series and the clock are inputs like any other. With stop or
 * stop-limit entries, expire= or cancel= (IR 19, design 0036) it appends
 * entry_stop, entry_bars_left and stop_limit_refused after the blocks above;
 * the stop level and cancel are inputs like any other. With slippage_pct= or
 * half_spread_pct= (IR 21, design 0039) it appends entry_adverse and
 * exit_adverse, and exit2_adverse when it has two exit slots, after the
 * blocks above: each fill's adverse move per unit as charged, NaN when the
 * slot is empty; with capacity= too, entry_impact, exit_impact and
 * exit2_impact, each fill's impact per unit before a tick grid's round-up.
 * With costs as series or timetables (IR 23, design 0039 phase 2) it has
 * those columns too, then the value each cost given over time gives the
 * bar's fills (cost_slippage, cost_half_spread, cost_slippage_pct,
 * cost_half_spread_pct, only the ones given so), then cost_held,
 * cost_unseen and cost_stale; each cost series and the clock its
 * timetables are read at are inputs like any other.
 * Count a program's outputs with
 * weir_program_outputs; nothing else differs. `ir` is a
 * NUL-terminated UTF-8 string. Returns a new program, which the caller frees
 * with weir_program_free, or NULL: then weir_last_error() says why (a parse
 * error with its line, an unsupported IR version, a calendar field). */
WeirProgram *weir_program_from_ir(const char *ir);

/* Read and load an IR file. `path` is a NUL-terminated UTF-8 path. Returns a
 * new program (free with weir_program_free) or NULL with weir_last_error()
 * set, also when the file can't be read. */
WeirProgram *weir_program_load(const char *path);

/* Load IR text, writing the message for a failure into `err` (at most
 * `err_len` bytes including the NUL; `err` may be NULL when err_len is 0).
 * Returns a new program or NULL. The older form of weir_program_from_ir,
 * kept for Python's ctypes binding. */
WeirProgram *weir_compile(const char *ir, char *err, size_t err_len);

/* weir_compile, also marking the `n_time` inputs listed in `time` as
 * timestamps (for IR 1 to 6, which doesn't declare them). An index out of
 * range fails. `time` may be NULL when n_time is 0. */
WeirProgram *weir_compile_with_time_inputs(const char *ir, const size_t *time, size_t n_time,
                                           char *err, size_t err_len);

/* Free a program. NULL is a no-op. Streams made from it stay valid. */
void weir_program_free(WeirProgram *p);

/* How many inputs a tick takes, and how many outputs it gives (0 for NULL). */
size_t weir_program_inputs(const WeirProgram *p);
size_t weir_program_outputs(const WeirProgram *p);

/* The name of input / output `i`, copied into `buf` like snprintf: at most
 * len - 1 bytes, then a NUL (nothing is written when len is 0, and buf may
 * then be NULL). Returns the name's full length in bytes, so a result >= len
 * means it was cut short; SIZE_MAX if `p` is NULL or there is no such input.
 * IR 1 to 6 programs name their inputs x0, x1, ... and outputs y0, y1, ... */
size_t weir_program_input_name(const WeirProgram *p, size_t i, char *buf, size_t len);
size_t weir_program_output_name(const WeirProgram *p, size_t i, char *buf, size_t len);

/* 1 if input `i` is a timestamp (checked never to go backwards), 0 if not,
 * -1 if `p` is NULL or there is no input `i`. */
int weir_program_input_is_time(const WeirProgram *p, size_t i);

/* The program's 64-bit fingerprint, and its IR version (0 for NULL). */
uint64_t weir_program_fingerprint(const WeirProgram *p);
uint32_t weir_program_ir_version(const WeirProgram *p);

/* ---------------------------------------------------------------- backtest */

/* Run over whole columns. `cols` points to `n_cols` column pointers of `len`
 * values each; `out` holds outputs * len values, output j at
 * out[j * len .. (j + 1) * len]. Returns WEIR_OK, or WEIR_REJECTED with a
 * message in `err` (err_len bytes, may be NULL when err_len is 0), or
 * WEIR_PANIC. Gives the same bits as feeding the rows to a fresh stream. */
int weir_batch(const WeirProgram *p, const double *const *cols, size_t n_cols, size_t len,
               double *out, char *err, size_t err_len);

/* weir_batch, also writing the fixed-point overflows to `overflow` (may be
 * NULL; written only on success). */
int weir_batch_with_overflow(const WeirProgram *p, const double *const *cols, size_t n_cols, size_t len,
                             double *out, char *err, size_t err_len, WeirOverflow *overflow);

/* ----------------------------------------------------------------- streams */

/* A new live stream (no ticks yet), freed with weir_stream_free; NULL if `p`
 * is NULL. */
WeirStream *weir_stream_new(const WeirProgram *p);

/* Free a stream. NULL is a no-op. */
void weir_stream_free(WeirStream *s);

/* One tick of `n` input values; writes the first output to *out. Returns
 * WEIR_OK, WEIR_REJECTED (nothing changed: see weir_stream_last_error), or
 * WEIR_PANIC. This is the status-code form of weir_stream_update. */
int weir_stream_update_checked(WeirStream *s, const double *values, size_t n, double *out);

/* One tick, returning the first output, or NaN if the tick was rejected
 * (then weir_stream_last_error returns 1). Kept for Python's ctypes binding;
 * prefer weir_stream_update_checked, where misuse can't look like data. */
double weir_stream_update(WeirStream *s, const double *values, size_t n);

/* One tick, writing all `n_out` outputs to `out` (n_out must equal the
 * program's output count). Returns WEIR_OK, WEIR_REJECTED or WEIR_PANIC. */
int weir_stream_update_into(WeirStream *s, const double *values, size_t n, double *out, size_t n_out);

/* Feed `len` ticks of history (`n_cols` columns of `len` values), e.g. at
 * start-up. Everything is checked first, so WEIR_REJECTED changes nothing.
 * May allocate. */
int weir_stream_warmup(WeirStream *s, const double *const *cols, size_t n_cols, size_t len);

/* weir_stream_warmup, also writing every output: `out` holds outputs * len
 * values, laid out as in weir_batch. */
int weir_stream_feed(WeirStream *s, const double *const *cols, size_t n_cols, size_t len, double *out);

/* Reserve room for `n` points in every time window, so updates don't
 * allocate until a window holds more. Returns WEIR_OK, or WEIR_REJECTED for
 * a NULL handle. Allocates; call it at start-up. */
int weir_stream_reserve_time_windows(WeirStream *s, size_t n);

/* Ticks accepted so far, and fixed-point overflows so far (0 for NULL). */
uint64_t weir_stream_ticks(const WeirStream *s);
uint64_t weir_stream_overflowed(const WeirStream *s);

/* If the stream's last call was rejected by the engine, returns 1 and fills
 * `detail` (may be NULL) and `msg` (msg_len bytes including the NUL; may be
 * NULL) with the reason; otherwise returns 0. */
int weir_stream_last_error(const WeirStream *s, WeirTickError *detail, char *msg, size_t msg_len);

/* ------------------------------------------------------------------ panels */

/* Backtest a panel of `lanes` instruments over `rows` timestamps.
 * Lane-major: input c of lane l at row r is cols[c][l * rows + r];
 * presence[l * rows + r] is nonzero where lane l has row r; output j of lane
 * l at row r goes to out[(j * lanes + l) * rows + r], NaN where absent.
 * Returns WEIR_OK, WEIR_REJECTED with a message in `err`, or WEIR_PANIC.
 * `overflow` may be NULL. */
int weir_panel_batch(const WeirProgram *p, const double *const *cols, size_t n_cols, const uint8_t *presence,
                     size_t lanes, size_t rows, double *out, char *err, size_t err_len,
                     WeirPanelOverflow *overflow);

/* The same backtest from the present cells only, with memory proportional to
 * the cells, not lanes * rows (for sparse panels). Cell i is at grid row
 * row[i] of lane lane[i], timestamp-major: row never decreases, and within a
 * row each lane appears at most once, in any order. Input c of cell i is
 * cols[c][i]; output j of cell i goes to out[j * cells + i], the bits
 * weir_panel_batch writes to that cell. `overflow` (may be NULL) names a grid
 * row and lane, as for weir_panel_batch. Returns WEIR_OK, WEIR_REJECTED with
 * a message in `err`, or WEIR_PANIC. */
int weir_panel_batch_long(const WeirProgram *p, const double *const *cols, size_t n_cols, const size_t *row,
                          const size_t *lane, size_t cells, size_t lanes, size_t rows, double *out, char *err,
                          size_t err_len, WeirPanelOverflow *overflow);

/* weir_panel_batch_long, storing only some outputs (for parameter sweeps,
 * design 0017 phase 5). `outputs` holds `n_outputs` output indices, in the
 * order they are written: output outputs[m] of cell i goes to
 * out[m * cells + i], so `out` holds n_outputs * cells values. The other
 * outputs are computed but not stored: every stored value has the bits
 * weir_panel_batch_long writes, and `overflow` is the same. An index may
 * repeat; one that is not an output (>= weir_program_outputs) is rejected.
 * `outputs` may be NULL when n_outputs is 0 (everything runs, nothing is
 * stored, and `out` may then be NULL too); `overflow` may be NULL.
 * Returns WEIR_OK, WEIR_REJECTED with a message in `err`, or WEIR_PANIC. */
int weir_panel_batch_long_outputs(const WeirProgram *p, const double *const *cols, size_t n_cols, const size_t *row,
                                  const size_t *lane, size_t cells, size_t lanes, size_t rows, const size_t *outputs,
                                  size_t n_outputs, double *out, char *err, size_t err_len,
                                  WeirPanelOverflow *overflow);

/* A new live panel (no lanes yet), freed with weir_panel_stream_free; NULL if
 * `p` is NULL. */
WeirPanelStream *weir_panel_stream_new(const WeirProgram *p);

/* Free a panel stream. NULL is a no-op. */
void weir_panel_stream_free(WeirPanelStream *s);

/* One cross-section over `lanes` lanes: `values` holds lanes * inputs values
 * (input c of lane l at values[l * inputs + c]), `presence` `lanes` bytes
 * (nonzero where present), `out` gets lanes * outputs values (output j of
 * lane l at out[l * outputs + j], NaN where absent). More lanes than the
 * stream has adds lanes with fresh state (this allocates); fewer is
 * rejected. Returns WEIR_OK, WEIR_REJECTED (see
 * weir_panel_stream_last_error) or WEIR_PANIC. */
int weir_stream_update_panel(WeirPanelStream *s, const double *values, size_t n_values, const uint8_t *presence,
                             size_t lanes, double *out, size_t n_out);

/* Reserve room for `lanes` lanes, and for `n` points in every time window of
 * every lane (lanes added later included). WEIR_OK, or WEIR_REJECTED for a
 * NULL handle. Allocate; call them at start-up. */
int weir_panel_stream_reserve_lanes(WeirPanelStream *s, size_t lanes);
int weir_panel_stream_reserve_time_windows(WeirPanelStream *s, size_t n);

/* Lanes so far, and fixed-point overflows so far (0 for NULL). */
size_t weir_panel_stream_lanes(const WeirPanelStream *s);
uint64_t weir_panel_stream_overflowed(const WeirPanelStream *s);

/* As weir_stream_last_error, for a panel stream. */
int weir_panel_stream_last_error(const WeirPanelStream *s, WeirTickError *detail, char *msg, size_t msg_len);

/* --------------------------------------------------------------- snapshots
 *
 * A snapshot is a stream's exact state as bytes (design 0006, D7): every
 * kernel's state, the last timestamps, the counts and the program's
 * fingerprint, under a checksum. A stream restored from it continues bit for
 * bit as the stream that took it would have, so a live process can restart
 * without replaying its history. The format is in docs/rust.md; it is the
 * same from Rust, C and Python (`live.save_state`, `weir.load_state`), on
 * every platform. */

/* Snapshot a stream, in two calls. First with `buf` NULL: writes the
 * snapshot's size to *len and returns WEIR_OK. Then with a buffer of `cap`
 * bytes: fills it, writes the snapshot's length to *len and returns WEIR_OK;
 * a buffer shorter than the snapshot is WEIR_REJECTED, with the size needed
 * in *len (the size changes as time windows and rolling minima and maxima
 * hold more or fewer points: allow some room, or ask again). `len` must not be NULL. Doesn't allocate. */
int weir_stream_snapshot(const WeirStream *s, uint8_t *buf, size_t cap, size_t *len);

/* A new stream with the state in `bytes` (`len` bytes), a snapshot of a
 * stream of the same program `p`. Returns the stream (free with
 * weir_stream_free), or NULL: then `err` (may be NULL) says why and
 * weir_last_error() gives the message. A snapshot of another program, one
 * with any byte changed, or one cut short is refused; nothing panics on any
 * bytes. Allocates, and doesn't keep reservations: call
 * weir_stream_reserve_time_windows again after restoring. */
WeirStream *weir_stream_restore(const WeirProgram *p, const uint8_t *bytes, size_t len, WeirSnapshotError *err);

/* As weir_stream_snapshot and weir_stream_restore, for a panel stream: every
 * lane so far (each instrument that has listed), with its state. */
int weir_panel_stream_snapshot(const WeirPanelStream *s, uint8_t *buf, size_t cap, size_t *len);
WeirPanelStream *weir_panel_stream_restore(const WeirProgram *p, const uint8_t *bytes, size_t len,
                                           WeirSnapshotError *err);

#ifdef __cplusplus
}
#endif

#endif /* WEIR_H */

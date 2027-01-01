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
 * - The functions of the "futures chains" section are provisional: they may
 *   change in a 1.x feature release (design 0042, D5).
 * - The last section, "private", is for Weir's own Python package: its
 *   functions may change or go in any release. Don't call them.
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
#define WEIR_TICK_CALENDAR_RANGE 10      /* a timestamp outside a timeframe's calendar table (design 0018), a cost
                                            timetable's range (0039), a calendar field's zone or sessions (IR 24),
                                            or the calendar table of a broker's account rules (0037, IR 25) */
#define WEIR_TICK_TOO_CLOSE 11           /* a timestamp closer to the previous one than a timeframe's bar */
/* Design 0023's event inputs. WeirTickError's fields for each kind follow it. */
#define WEIR_TICK_EVENT_QUEUE_FULL 12    /* an event input's queue is full: input; expected = its capacity */
#define WEIR_TICK_EVENT_TIME_WENT_BACK 13 /* known_at before the last one pushed: input, last, got */
#define WEIR_TICK_EVENT_VALUES 14        /* the wrong number of event values or field columns: input, expected,
                                            got_count */
#define WEIR_TICK_EVENT_TIME 15          /* known_at NaN, not whole microseconds or beyond 2^53: input, row
                                            (a table's, or -1), got = known_at */
#define WEIR_TICK_EVENT_INPUT 16         /* no such event input (input; expected = the program's), or the wrong
                                            lane for it (input, lane or -1; expected = the panel's lanes) */
#define WEIR_TICK_EVENT_REVISION 17      /* a revision going down within a period: input, row, last, got */
#define WEIR_TICK_EVENT_ROW 18           /* a row its event input can't join: input = its timestamp input, lane,
                                            row, last, got; expected = the event input; got_count = why: 1 closer
                                            than its bar, 2 outside its session calendar's range, 3 outside every
                                            session, 4 in the same session as the previous row */
#define WEIR_TICK_GLOBAL_EVENT_ROWS 19   /* a cross-section a global event input can't step on: expected = the
                                            event input; got_count = why: 1 its lanes' rows end at different
                                            times, 2 they start at different times (it reads at_open), 3 the rows
                                            don't end after the previous cross-section's */
#define WEIR_TICK_LISTING 20             /* no such listing (expected = it, got_count = the listings), or a
                                            listing given to a lane that isn't new or twice (expected = it, lane) */
#define WEIR_TICK_EVENT_TABLES 21        /* a backtest with the wrong number of event tables: expected, got_count */
#define WEIR_TICK_EVENT_PERIOD 22        /* an event's period is NaN, for an input that declares one: input, row (a
                                            table's, or -1 for a push) */
/* Design 0020's adjusted prices. */
#define WEIR_TICK_ACTIONS_FULL 23        /* a row would leave more actions announced but not yet effective than the
                                            adjust kernel holds: input = the actions input, lane or -1, row (a
                                            backtest's, or -1); expected = the capacity (weir_*_reserve_actions) */
#define WEIR_TICK_ACTION_VALUE 24        /* an action with an invalid field: input, row (a table's, or -1 for a
                                            push); expected = the field (0 effective, 1 split, 2 cash, 3 roll),
                                            got = the value */
#define WEIR_TICK_ACTION_CAPACITY 25     /* reserve_actions (or a backtest) given 0 actions: got_count = 0 */
/* Design 0038's futures chains. */
#define WEIR_TICK_CHAIN 26               /* the chain stage refused a row: row = the chain bar (a backtest's, or -1
                                            live), got = the row's start (µs), got_count = why (1 not a contract,
                                            2 at or after its last trade, 3 off the tick grid, 4 closer than the
                                            bar, 5 two daily bars in a session, 6 between sessions, 7 not after the
                                            last row, 8 too many bars, 9 a contract twice, 10 known after its fill,
                                            11 no contract to hold, 12 no backstop cutoff, 13 no roll date, 14 no
                                            session, 15 a gap in the chain, 16 open interest full, 17 no chain,
                                            18 more taken back than pushed, SIZE_MAX a refusal added after this
                                            header), expected = the contract (or the most
                                            bars, the capacity, the values pushed), last = the
                                            last trade, the price, the previous row or the instant concerned */
#define WEIR_TICK_CHAIN_INPUT 27         /* an input a futures chain doesn't give: input */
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
typedef struct WeirBatchRun WeirBatchRun;        /* a backtest given its rows in chunks */
typedef struct WeirPanelBatchRun WeirPanelBatchRun;  /* the same on many instruments */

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
    size_t input;       /* the input concerned (kinds 3, 4, 5, 8, 9, 10, 11); the event input (12 to 17, 22); the
                           timestamp input (18); the actions input (23, 24) */
    int64_t row;        /* the row of history, or -1 for a single tick (kinds 4, 5, 8, 9, 10, 11); the table's row,
                           or -1 for a push (15, 17, 22, 24); the row of history, or -1 (18); a backtest's
                           row, or -1 live (23) */
    size_t expected;    /* the expected count (kinds 1, 2, 3, 6; kind 7: the stream's lanes); the queue's capacity
                           (12); the values it takes (14); the program's event inputs, or the panel's lanes (16);
                           the event input (18, 19); the listing (20); the event inputs (21); the adjust
                           kernel's capacity (23); the field, 0 effective, 1 split, 2 cash, 3 roll (24) */
    size_t got_count;   /* the count given (kinds 1, 2, 3, 6, 7, 14, 21, 25); why (18, 19); the listings (20) */
    double last;        /* the previous timestamp (kinds 4, 8, 11, 18); the last known_at pushed (13); the highest
                           revision so far (17) */
    double got;         /* the rejected timestamp (kinds 4, 8, 10, 11, 18); the rejected known_at (13, 15); the
                           rejected revision (17); the rejected field's value (24) */
    int64_t lane;       /* the lane (kinds 8, 9; 10, 11, 18 and 23 in a panel; 16 and 20), or -1 */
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

/* Design 0023: one event input of a program (weir_program_event_info). */
typedef struct WeirEventInfo {
    size_t fields;      /* its fields */
    size_t values;      /* the values weir_stream_push_event takes: the fields, then the period and the revision
                           if declared */
    int global;         /* 1: one table for every instrument of a panel; 0: one per instrument */
    int period;         /* 1 if its events carry the end of the period they describe */
    int revision;       /* 1 if they carry a revision number */
    double bar;         /* the rows' length in microseconds, or NaN for bar="session" (rows end at their
                           session's close) */
    double delay;       /* added to every known_at, in microseconds */
    size_t time_input;  /* the timestamp input whose rows its events join */
} WeirEventInfo;

/* One event input's table for weir_batch_events and weir_panel_batch_long_events: `len` events, in any order of
 * time (sorted by known_at + delay; the table's order breaks ties). `fields` points to `n_fields` columns.
 * `period` (when declared), `revision` (NULL skips its check: outputs don't depend on it) and `lane` (a
 * per-instrument input on a panel only, else NULL) are NULL or `len` values. */
typedef struct WeirEventTable {
    const double *known_at;
    size_t len;
    const double *const *fields;
    size_t n_fields;
    const double *period;
    const double *revision;
    const size_t *lane;
} WeirEventTable;

/* An event the last update took, in the order applied (weir_stream_events_taken). */
typedef struct WeirTakenEvent {
    double e;           /* the effective time it was applied at: known_at + delay, or the row's end if late */
    uint64_t seq;       /* its sequence number */
    double known_at;    /* the known_at pushed */
    int late_for_open;  /* 1 if this row made it late for at_open: pushed after the row's open (by the clock
                           given to the push), though known before it */
} WeirTakenEvent;

/* ---------------------------------------------------------------- version */

/* The version of the library loaded, "MAJOR.MINOR.PATCH" (that of the weir-signals release it was built from),
 * NUL-terminated. Never null; the text is static, so don't free it. */
const char *weir_version(void);

/* ----------------------------------------------------------------- errors */

/* The last failure on the calling thread, as text: "" if there was none.
 * Never null. The text belongs to the library and stays valid until the next
 * call to weir_last_error on the same thread; copy it to keep it. */
const char *weir_last_error(void);

/* ---------------------------------------------------------------- programs */

/* Load a program from IR text: the contents of a file saved by Python's
 * signal.save() (IR 7 to 33; IR 17 for event inputs, design 0023), or
 * signal.ir.to_text() (IR 1 to 6). A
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
 * With exits_on_fill_bar=True, stop=trail(...) or a Breakeven that moves the
 * stop (IR 22, design 0036 phase 2) it appends best_price and stop_floor after
 * every other block but cost series (a reversing broker with fill-bar brackets
 * has two exit slots); the activation level and the offset are inputs like
 * any other.
 * With costs as series or timetables (IR 23, design 0039 phase 2) it has
 * those columns too, then the value each cost given over time gives the
 * bar's fills (cost_slippage, cost_half_spread, cost_slippage_pct,
 * cost_half_spread_pct, only the ones given so), then cost_held,
 * cost_unseen and cost_stale; each cost series and the clock its
 * timetables are read at are inputs like any other.
 * With account_rules= (IR 25, design 0037 phase 2) it appends, after every
 * other block, eval_state (0 not started, 1 active, 2 paused, 3 failed, 4
 * passed), eval_day, day_pnl, daily_floor, dd_threshold, rule_level,
 * rule_refused, rule_cut, rule_ambiguous, flat_gap, eval_event, eval_low,
 * rule_fill, entry_blocked, flat_at and trades_left; exit reason 8 is
 * `account` (a rule's forced flatten) and 9 `flat_time` (the flat-by
 * flatten); a reversing broker with account rules has two exit slots; the
 * bar's time is an input like any other, and a row outside the calendar
 * table the rules read is refused (WEIR_TICK_CALENDAR_RANGE).
 * A futures program (IR 26, design 0038 phase 3) runs on its chain with
 * weir_chain_backtest or, live, weir_stream_update_chain; a strategy's broker
 * then appends roll_old_price, roll_new_price, roll_cost and zero_size, and
 * exit reason 11 is `expiry`.
 * With a size series, size_at="decision" or lot= (IR 29, design 0036 phase 3)
 * it appends, after every other block, entry_size (the quantity decided for
 * the entry waiting now: the one to send), size_invalid, size_zero and
 * cash_short; the size and a lot input are inputs like any other.
 * Rules that read their own trade (IR 30, design 0036 phase 4) add no input
 * and no output.
 * Several entries in one position, exits in parts and target legs (IR 31,
 * design 0036 phase 5) append, after every other block, exit_qty and
 * exit2_qty (the units each exit slot closed), for every leg after the first
 * another exit slot (exit3_price, exit3_reason, exit3_pnl, exit3_qty, and
 * exit3_adverse with a percent cost or a cost series), entries, entry_after
 * (how many of the bar's exits came before its entry), exit_size and
 * leg_merged, with legs each one's units and the second and third one's
 * level and the leg that filled each slot, and with a futures chain roll_qty. Such a broker has the second exit
 * slot always.
 * Count a program's outputs with
 * weir_program_outputs; nothing else differs. `ir` is a
 * NUL-terminated UTF-8 string. Returns a new program, which the caller frees
 * with weir_program_free, or NULL: then weir_last_error() says why (a parse
 * error with its line, an unsupported IR version, a calendar field's
 * `derived` line in a file older than IR 24). */
WeirProgram *weir_program_from_ir(const char *ir);

/* Read and load an IR file. `path` is a NUL-terminated UTF-8 path. Returns a
 * new program (free with weir_program_free) or NULL with weir_last_error()
 * set, also when the file can't be read. */
WeirProgram *weir_program_load(const char *path);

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
 * WEIR_PANIC. */
int weir_stream_update_checked(WeirStream *s, const double *values, size_t n, double *out);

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

/* ----------------------------------------------------- event inputs (design 0023)
 *
 * A program saved with event inputs (IR 17) reads tables of events, each with the time it became known
 * (known_at, microseconds). An event becomes visible on the first row whose end reaches known_at + delay: the
 * row's start plus the input's bar, or the close of the session containing it for bar="session". A live process
 * pushes events between updates; an update takes the visible ones. */

/* The number of event inputs, and event input `k`'s name (as weir_program_input_name) and declaration (0, or
 * WEIR_REJECTED for no such input). */
size_t weir_program_event_inputs(const WeirProgram *p);
size_t weir_program_event_input_name(const WeirProgram *p, size_t k, char *buf, size_t len);
int weir_program_event_info(const WeirProgram *p, size_t k, WeirEventInfo *info);

/* weir_batch_with_overflow for a program with event inputs: `tables` points to one table per event input, in
 * order. Returns WEIR_OK, or WEIR_REJECTED with a message in `err`. weir_batch rejects such a program. */
int weir_batch_events(const WeirProgram *p, const double *const *cols, size_t n_cols, size_t len,
                      const WeirEventTable *tables, size_t n_tables, double *out, char *err, size_t err_len,
                      WeirOverflow *overflow);
/* weir_batch_events with room for `actions` pending actions in a program with adjusted prices (design 0020;
 * weir_batch_events allows 8, as a fresh stream does). */
int weir_batch_events_actions(const WeirProgram *p, const double *const *cols, size_t n_cols, size_t len,
                              const WeirEventTable *tables, size_t n_tables, size_t actions, double *out, char *err,
                              size_t err_len, WeirOverflow *overflow);

/* weir_panel_batch_long (or, with `outputs` non-NULL, weir_panel_batch_long_outputs) for a program with event
 * inputs: a per-instrument input's table gives each event's lane; a global input's applies to every lane. */
int weir_panel_batch_long_events(const WeirProgram *p, const double *const *cols, size_t n_cols, const size_t *row,
                                 const size_t *lane, size_t cells, size_t lanes, size_t rows,
                                 const WeirEventTable *tables, size_t n_tables, const size_t *outputs,
                                 size_t n_outputs, double *out, char *err, size_t err_len,
                                 WeirPanelOverflow *overflow);
/* weir_panel_batch_long_events with room for `actions` pending actions per lane (design 0020). */
int weir_panel_batch_long_events_actions(const WeirProgram *p, const double *const *cols, size_t n_cols,
                                         const size_t *row, const size_t *lane, size_t cells, size_t lanes,
                                         size_t rows, const WeirEventTable *tables, size_t n_tables,
                                         const size_t *outputs, size_t n_outputs, size_t actions, double *out,
                                         char *err, size_t err_len, WeirPanelOverflow *overflow);

/* Push an event of event input `input`: `values` holds its fields, then its period and revision if declared
 * (WeirEventInfo.values of them); `clock` is the live clock when it arrived, in microseconds (NaN for none: an
 * event pushed after a row's open, though known before it, is then late for at_open). Writes its sequence number
 * to *seq and 1 to *late if it is late (pushed after a row whose end it had reached: applied at the next row's
 * end); either may be NULL. Rejected (nothing changed; weir_stream_last_error says why): no such input, the wrong
 * number of values, an invalid known_at or one before the last pushed, a revision going down, a full queue.
 * Doesn't allocate while the queue has room. */
int weir_stream_push_event(WeirStream *s, size_t input, double known_at, const double *values, size_t n,
                           double clock, uint64_t *seq, int *late);

/* Room for `n` queued events of input `input` (64 until then). Allocates. */
int weir_stream_reserve_events(WeirStream *s, size_t input, size_t n);

/* Adjusted prices (design 0020): a program that adjusts reads the event input `actions` (fields effective,
 * split, cash, roll), pushed with weir_stream_push_event. Its adjust kernel holds up to 8 actions announced but
 * not yet effective per lane; weir_stream_reserve_actions reserves `n` (allocates; call at start-up), and an
 * update that would leave more is WEIR_TICK_ACTIONS_FULL, changing nothing. */
int weir_stream_reserve_actions(WeirStream *s, size_t n);

/* The events of input `input` the last update took, in the order applied: copies up to `cap` into `evs` and
 * their values into `values` (up to `values_cap`), fields + 4 each: its fields, period, revision, the time the
 * vendor gave and the clock, NaN where there is none. Returns how many there are; call with cap 0 to count. */
size_t weir_stream_events_taken(const WeirStream *s, size_t input, WeirTakenEvent *evs, size_t cap, double *values,
                                size_t values_cap);

/* The latest row end of the last update (NaN before one): update(t) must be called once the row has ended. */
double weir_stream_event_end(const WeirStream *s);

/* The same on a panel stream. `lane` is a per-instrument input's lane, or -1 for a global input. An instrument
 * with no lane yet pushes to a listing (listing == weir_panel_stream_listings starts a new one; with raw nonzero
 * `values` holds fields + 4 values, as weir_panel_stream_events_taken gives them, and check_revisions 0 skips the
 * revision check); weir_panel_stream_update_listings gives new lane
 * listing_lanes[i] the events of listing listing_ids[i], all visible on its first row, and removes those listings
 * (the others move down). A cross-section is also rejected when a present lane's row can't join an event input,
 * when a global input can't step on it (WEIR_TICK_GLOBAL_EVENT_ROWS), or for a listing given to a lane it doesn't
 * add. */
int weir_panel_stream_push_event(WeirPanelStream *s, size_t input, int64_t lane, double known_at,
                                 const double *values, size_t n, double clock, uint64_t *seq, int *late);
int weir_panel_stream_push_listing(WeirPanelStream *s, size_t listing, size_t input, double known_at,
                                   const double *values, size_t n, int raw, int check_revisions, uint64_t *seq,
                                   int *late);
int weir_panel_stream_drop_listing(WeirPanelStream *s, size_t listing);
size_t weir_panel_stream_listings(const WeirPanelStream *s);
int weir_panel_stream_update_listings(WeirPanelStream *s, const double *values, size_t n_values,
                                      const uint8_t *presence, size_t lanes, const size_t *listing_lanes,
                                      const size_t *listing_ids, size_t n_listings, double *out, size_t n_out);
int weir_panel_stream_reserve_events(WeirPanelStream *s, size_t input, size_t n);
int weir_panel_stream_reserve_actions(WeirPanelStream *s, size_t n);
size_t weir_panel_stream_events_taken(const WeirPanelStream *s, size_t input, int64_t lane, WeirTakenEvent *evs,
                                      size_t cap, double *values, size_t values_cap);
double weir_panel_stream_event_end(const WeirPanelStream *s);

/* ------------------------------------------------- backtests in chunks (design 0032)
 *
 * A backtest that takes its rows in several calls, for a history too large for memory. Each call starts from the
 * state the one before left, so however the rows are cut, the outputs have the bits of one whole backtest. A
 * rejected chunk changes nothing. A run keeps no pointer to the program's data. */

/* A backtest with no rows yet, freed with weir_batch_run_free; NULL if `p` is NULL. */
WeirBatchRun *weir_batch_run_new(const WeirProgram *p);
/* Free a batch run. NULL is a no-op. */
void weir_batch_run_free(WeirBatchRun *r);
/* Run the next `len` rows: the arguments and the result of weir_batch_with_overflow, for these rows only (the rows
 * of an error or of `overflow` count from 0 at each call). Timestamps must not go back, from one call to the next
 * either. A program with event inputs is rejected. */
int weir_batch_run_rows(WeirBatchRun *r, const double *const *cols, size_t n_cols, size_t len, double *out,
                        char *err, size_t err_len, WeirOverflow *overflow);

/* The same for a panel of `lanes` instruments, freed with weir_panel_batch_run_free; NULL if `p` is NULL. */
WeirPanelBatchRun *weir_panel_batch_run_new(const WeirProgram *p, size_t lanes);
/* Free a panel batch run. NULL is a no-op. */
void weir_panel_batch_run_free(WeirPanelBatchRun *r);
/* Add `lanes` lanes after the ones it has, each with fresh state. Returns WEIR_OK, or WEIR_REJECTED for NULL
   or more lanes than a size_t counts. */
int weir_panel_batch_run_add_lanes(WeirPanelBatchRun *r, size_t lanes);
/* The number of lanes (0 for NULL). */
size_t weir_panel_batch_run_lanes(const WeirPanelBatchRun *r);
/* Run the next `rows` grid rows: the arguments and the result of weir_panel_batch_long, for these rows only (`row`
 * counts from 0 at each call, as do the rows of an error or of `overflow`). A chunk never splits a timestamp (all
 * the cells of a grid row go in one call), and a lane is the same instrument in every call: number the lanes before
 * the first one, in the whole backtest's order. */
int weir_panel_batch_run_rows(WeirPanelBatchRun *r, const double *const *cols, size_t n_cols, const size_t *row,
                              const size_t *lane, size_t cells, size_t rows, double *out, char *err,
                              size_t err_len, WeirPanelOverflow *overflow);

/* ------------------------------------------------- futures chains (design 0038)
 *
 * PROVISIONAL: the 10 functions from here to the private section may change in a
 * 1.x feature release, with a changelog entry. Saved futures programs and their
 * snapshots keep working, with the same outputs (design 0042, D5). */

/* Futures chains (design 0038 phase 3, IR 26). A futures program's contract table: its count (0 without a
 * chain), contract k's name (as weir_program_input_name) and its last trade and first notice (NaN for none), µs. */
size_t weir_program_contracts(const WeirProgram *p);
size_t weir_program_contract_name(const WeirProgram *p, size_t k, char *buf, size_t len);
int weir_program_contract_dates(const WeirProgram *p, size_t k, double *out);

/* A roll in weir_chain_run's and weir_stream_chain_state's arrays: from, to (contract indices), factor (NaN: no
 * factor), decided row, decided (bar start, µs), known_at, forced (0/1), reason (0 the rule, 1 the backstop, 2 the
 * backstop with no factor), carried (bars), filled row, filled (bar start, NaN while pending). */
#define WEIR_ROLL_FIELDS 11

/* The chain stage over `n` contract bars in long format, sorted by t (`ohlcv`: five columns, open, high, low,
 * close, volume), and `n_oi` open-interest values: writes the stage's 13 columns (weir_signals::STAGE_COLUMNS: t,
 * open, high, low, close, volume, chain_volume, _roll, _roll_old_open, _contract, _margin_close, _expire,
 * _roll_known), column after column over `*rows` rows, into `columns` (room for 13 * n); the filled rolls, then the
 * pending one if `*pending`, into `rolls` (room for WEIR_ROLL_FIELDS * (contracts + 1)); and `counts` (rolls forced,
 * bars deferred, bars carried, and the first row of each, NaN for none). WEIR_OK, WEIR_REJECTED (`detail` may be
 * NULL; weir_last_error says why) or WEIR_PANIC. */
int weir_chain_run(const WeirProgram *p, const double *t, const size_t *contract, const double *const *ohlcv,
                   size_t n, const double *oi_known_at, const size_t *oi_contract, const double *oi_value,
                   size_t n_oi, double *columns, double *rolls, double *counts, size_t *rows, size_t *n_rolls,
                   int *pending, WeirTickError *detail);
/* The chain stage, then the program on its rows: `out` (room for outputs * n) gets output j at row i at
 * out[j * rows + i]. */
int weir_chain_backtest(const WeirProgram *p, const double *t, const size_t *contract, const double *const *ohlcv,
                        size_t n, const double *oi_known_at, const size_t *oi_contract, const double *oi_value,
                        size_t n_oi, double *out, size_t *rows, WeirTickError *detail);
/* Live: one row of `n` contract bars (`contracts[i]` and its open, high, low, close, volume at bars[5 * i]); every
 * output to `out` and *ran 1 if the row reached the program. Nothing changes on WEIR_REJECTED; allocates nothing. */
int weir_stream_update_chain(WeirStream *s, double t, const size_t *contracts, const double *bars, size_t n,
                             double *out, size_t n_out, int *ran);
/* An open-interest value of contract `contract`, known at `known_at` µs. */
int weir_stream_open_interest(WeirStream *s, size_t contract, double known_at, double value);
/* Take back the last `n` open-interest values pushed since the last row accepted (a row's own values, pushed
 * before weir_stream_update_chain, when it refuses the row). */
int weir_stream_retract_open_interest(WeirStream *s, size_t n);
/* Room for `bars` contract bars per row (4 until then; at most 64, or the number of contracts in the
 * program's table if that is more) and `open_interest` waiting values (64 until then, at most 2^20); above either,
 * WEIR_REJECTED. */
int weir_stream_reserve_chain(WeirStream *s, size_t bars, size_t open_interest);
/* After the last row: the stage's 13 columns of the last row that reached the program, the pending roll, the last
 * roll filled, and 8 counts: forced, deferred, carried, the contract held, the last row accepted (µs), a strategy's
 * position after the last row that reached the program, the open-interest values waiting and the room for them.
 * Returns a mask: 1 pending, 2 a roll filled, 4 on the last row; -1 without a chain. */
int weir_stream_chain_state(const WeirStream *s, double *row, double *pending_roll, double *last_roll,
                            double *counts);

/* ---------------------------------------------------------------- private
 *
 * PRIVATE: everything from here to the end of this header is for Weir's own
 * Python package, and is not part of the C interface. These functions may
 * change or be removed in any release, without notice. Don't call them. */

/* Load IR text, writing the message for a failure into `err` (at most
 * `err_len` bytes including the NUL; `err` may be NULL when err_len is 0).
 * Returns a new program or NULL. Use weir_program_from_ir instead. */
WeirProgram *weir_compile(const char *ir, char *err, size_t err_len);

/* weir_compile, also marking the `n_time` inputs listed in `time` as
 * timestamps (for IR 1 to 6, which doesn't declare them). An index out of
 * range fails. `time` may be NULL when n_time is 0. */
WeirProgram *weir_compile_with_time_inputs(const char *ir, const size_t *time, size_t n_time,
                                           char *err, size_t err_len);

/* One tick, returning the first output, or NaN if the tick was rejected
 * (then weir_stream_last_error returns 1). Use weir_stream_update_checked
 * instead, where misuse can't look like data. */
double weir_stream_update(WeirStream *s, const double *values, size_t n);

/* A push with every value an event keeps: `values` holds fields + 4 (its fields, period, revision, the time the
 * vendor gave and the clock, NaN where there is none); check_revisions 0 skips the revision check. On a panel
 * stream, `lane` is as in weir_panel_stream_push_event. */
int weir_stream_push_event_raw(WeirStream *s, size_t input, double known_at, const double *values, size_t n,
                               int check_revisions, uint64_t *seq, int *late);
int weir_panel_stream_push_event_raw(WeirPanelStream *s, size_t input, int64_t lane, double known_at,
                                     const double *values, size_t n, int check_revisions, uint64_t *seq, int *late);

/* The adjust kernel (design 0020) after the last update: *_adjust_state writes [first row's start, product of the
 * splits, product of the rolls, the row's cash, the row's step, the live checks' last close, their exposure,
 * pending actions, sum of the difference rolls' gaps] (up to `len` values) and returns 1 if the program adjusts, else 0; *_set_adjust_memo writes the
 * live checks' memory, which snapshots keep. */
int weir_stream_adjust_state(const WeirStream *s, double *out, size_t len);
int weir_stream_set_adjust_memo(WeirStream *s, double prev, double exposed);
int weir_panel_stream_adjust_state(const WeirPanelStream *s, size_t lane, double *out, size_t len);
int weir_panel_stream_set_adjust_memo(WeirPanelStream *s, size_t lane, double prev, double exposed);

/* The splits memo (design 0020 phase 3, IR 18): a stream of a program whose broker or portfolio splits keeps it in
 * its snapshots, opaque bytes a bar's `_split` is derived from live. *_split_memo copies up to `cap` bytes into
 * `out` and returns its length (cap 0 to size it); *_set_split_memo replaces it (allocates; 0, or -1 for a null
 * handle). */
size_t weir_stream_split_memo(const WeirStream *s, uint8_t *out, size_t cap);
int weir_stream_set_split_memo(WeirStream *s, const uint8_t *memo, size_t len);
size_t weir_panel_stream_split_memo(const WeirPanelStream *s, uint8_t *out, size_t cap);
int weir_panel_stream_set_split_memo(WeirPanelStream *s, const uint8_t *memo, size_t len);

/* A fill of a portfolio with absent="last_close" in lane `lane`, which has no cell on grid row `row`. `reason` is
 * the fill_reason code. */
typedef struct WeirAbsentFill {
    size_t row;
    size_t lane;
    double qty;
    double price;
    double cost;
    double reason;
} WeirAbsentFill;

/* weir_panel_batch_long_events_actions (n_tables 0 for a program without event inputs), also writing those fills,
 * which no output holds: up to `fills_cap` of them to `fills`, by grid row, then lane, and how many there were to
 * *n_fills (above `fills_cap`: the rest didn't fit). */
int weir_panel_batch_long_absent_fills(const WeirProgram *p, const double *const *cols, size_t n_cols,
                                       const size_t *row, const size_t *lane, size_t cells, size_t lanes,
                                       size_t rows, const WeirEventTable *tables, size_t n_tables,
                                       const size_t *outputs, size_t n_outputs, size_t actions, double *out,
                                       WeirAbsentFill *fills, size_t fills_cap, size_t *n_fills, char *err,
                                       size_t err_len, WeirPanelOverflow *overflow);

/* The same fills of the last chunk of a panel batch run: up to `cap` of them to `fills`. Returns how many there
 * were. */
size_t weir_panel_batch_run_absent_fills(const WeirPanelBatchRun *r, WeirAbsentFill *fills, size_t cap);

#ifdef __cplusplus
}
#endif

#endif /* WEIR_H */

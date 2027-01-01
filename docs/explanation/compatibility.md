# Upgrading Weir: what keeps working

**From version 1.0, Weir promises that a strategy that works keeps working on every later 1.x release, with the same results.** The few exceptions are listed below. **1.0 isn't out yet.** Today's release is 0.9.0, a trial of 1.0. The promise doesn't cover it yet, except that 1.x will load live state saved by 0.9 (point 2 below).

## Today, before 1.0

- **Any new release may change how things are written, or what a strategy computes.** The [changelog](../../CHANGELOG.md) lists what breaks and who is affected. Read it before you upgrade. If you come from 0.8.1, start with "Upgrading from 0.8.1", under 0.9.0.
- **To stay on one version,** name it when you install: `pip install "weir-signals==0.9.0"`.
- **Saved strategies** (files written by `save()`): Weir still reads every version of the file it has ever written. That is how things stand today, not yet a promise.
- **Saved live state** (files written by `save_state()`): it usually loads after an upgrade, but not always. For example, 0.9.0 refuses older state of every portfolio, and 0.7.0 and later refuse state saved by 0.6.0 if the strategy reads the hour, the weekday or another calendar field. When state is refused, Weir says so, and you start again from past bars with `warmup()`.
- **0.9 is a trial of 1.0.** It lasts at least eight weeks from the release of 0.9.0, and until the shadow run, a daily check of one strategy against its backtest, has ended (4 March 2027 at the earliest). A change that breaks something, or a bug that gives a wrong result, starts the eight weeks again.

## From 1.0

These hold for every 1.x release. "The same" means the same to the last digit.

1. **Saved strategies.** A strategy saved by any 1.x release loads in every later 1.x release and gives the same results. So does every older file that 1.0 can read. Today that is all of them.
2. **Saved live state.** State saved by 0.9 or any 1.x release loads in every later 1.x release, with the same saved strategy or the same Python source, and carries on exactly where it stopped.
3. **Your code.** Python, Rust and C code that uses only the public parts of Weir keeps working. Things are added, not removed or renamed.
4. **Version numbers.** 1.2.3 to 1.2.4 is a bug-fix release: it only fixes bugs. 1.2 to 1.3 is a feature release: it adds things. Only 2.0 may remove something public.

## What can still change in 1.x

- **A calculation turns out to be wrong.** The fix comes in a feature release, and the changelog says who is affected.
  - A saved strategy keeps its old results.
  - A strategy run from its Python source gets the corrected results after you upgrade. Live state saved before the fix is then refused, with the reason, so a live run never changes its numbers silently.
- **Some faults are fixed for everyone, in a bug-fix release:** a crash or a hang, live results that differ from the backtest, or the Rust engine differing from the Python one. For these, a saved strategy's results can change too.
- **Something gets a new name.** The old name keeps working until 2.0, with a warning that gives the new one.
- **New warnings** can appear in a feature release, never in a bug-fix release. If you run Python with `-W error`, a new warning stops your program.
- **New errors.** Python source that worked is refused only if Weir finds that it was looking into the future. Saved strategies are never checked again.
- **Futures are provisional.** The commands for futures may change in a feature release, and the changelog will say so. That means `weir.futures`, `futures=`, the options that only work with them, such as `roll_costs=`, and the chain functions in Rust and C. Saved futures strategies, their results and their live state are covered in full.
- **Paper trading is provisional too.** `weir run`, `weir replay`, `weir halt` and `weir.run` may change in a feature release, and the changelog will say so. So may the files a run writes.
- **So is comparing real fills with the model's.** `weir.reconcile` and `weir.reconcile_adapters` may change in a feature release, and the changelog will say so. Order ids may change in a new version, so reconcile a record with the version that sent its orders.
- **`weir lint` is provisional too.** `weir lint` and `weir.lint` may change in a feature release, and the changelog will say so.
- **Old versions of other software.** Weir needs Python 3.11 or newer, numpy 1.24 or newer and pandas 2.0 or newer. A feature release may stop supporting an old version once its own makers have, and the feature release before it will say so. The Rust crate needs Rust 1.66 or newer. A feature release may raise that, to a version at least a year old.

## Limits

- **On another computer, the last digit may differ** if a strategy uses `log`, `exp` or a power, or something built on them, such as `log_return`. Those come from the operating system's maths library. Everything else is the same on every computer.
- **An older Weir can't read a newer file.** It refuses the file and tells you to upgrade.
- **Market calendars come from another package.** A strategy that uses an exchange's calendar, such as `calendar="XHKG"` for Hong Kong, takes its holidays and hours from `exchange_calendars`. If you upgrade that package and the calendar has changed, the same Python source is a different strategy to Weir: its results can change, and its old live state is refused. A saved strategy carries its calendar with it, so it isn't affected.
- **Clock changes come from the time-zone database.** If a country changes its clock rules and you update that database, the same Python source with daily bars or a calendar in that time zone, or with `session_open()` or `session_close()` at a time that a clock change can affect, can become a different strategy to Weir, and its old live state is refused; a saved strategy isn't affected. `hour()`, `session_open()` at any other time and the other calendar fields simply follow the new rules from then on: results can change, but the old live state still works.

## What is public

- **Python:** the names in `weir.__all__`, which are the ones the reference lists, and `weir.__version__`; the names that design 0042 lists from `weir.research`, `weir.ta`, `weir.margin`, `weir.actions`, `weir.account_rules`, `weir.calendars`, `weir.futures` (provisional) and `weir.run` (provisional), and those of `weir.lint` (provisional); the attributes of what they return, except those the reference lists as private; the columns of result tables and the names in `stats()`; and the commands `weir explain`, `weir check`, `weir lint` (provisional), `weir run` (provisional) and `weir replay` (provisional). Result tables may gain columns, so pick columns by name, not by position.
- **Rust:** what the crate's page on [docs.rs](https://docs.rs/weir-signals) shows.
- **C:** everything in [`weir.h`](../../engine-capi/include/weir.h) except its last section, marked private. A compiled C program works with a newer 1.x library without being compiled again, unless it uses the futures functions.
- **Not public:** everything else, including the wording of warnings and errors, how objects print, and pickled objects.

The full lists of names, and the reasons for each rule, are in [design 0042](../design/0042-stability.md).

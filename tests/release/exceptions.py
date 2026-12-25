"""Programs of a release that the owner lets a later version compile to another fingerprint (design 0042, D9: saved
programs keep their old results, and recompiled source gets the fix).

``{(release, program): (issue, reason)}``. An exception covers the source alone: the saved file and its live state must
still give the saved bits. It is checked too: an entry fails when the source still compiles to the saved fingerprint."""

_SIZING = ("LUC-176", "absent=\"hold\": the others are sized on the whole account when a held instrument has no row "
           "(IR 27)")
_FUNDING = ("LUC-178", "what is left of a stop or target part-filled at the open pays that bar's funding (IR 27)")
_VWAP = ("LUC-191", "a bar with no price no longer leaves its volume in `vwap` (design 0042, after D9)")
_CLOSE = ("LUC-11", "`session_close(t, at, tz, bar=)`, from that issue, reads the local time at the bar's end, across a clock "
          "change too (design 0042, after D9)")

EXCEPTIONS = {
    **{("0.8.1", name): _SIZING for name in (
        "top_two", "long_short_lots", "filled_at_the_close", "adjusted_momentum", "bust_portfolio", "bust_at_the_close",
        "weights_from_events")},
    **{("0.8.1", name): _FUNDING for name in ("funding_and_capped_stops", "capped_across_splits")},
    ("0.8.1", "running_values"): _VWAP,
    ("0.8.1", "calendar_fields"): _CLOSE,
}

# Single saved values that the owner lets every later version give differently, saved files included. The release's files
# keep the old values; the checks, here and in `engine/tests/release_fixtures.rs`, put the new ones in their place and
# hold everything else to the saved bits. ``{(release, program, output): (reason, {row: value})}``. An entry fails when
# the program gives the saved value again.
CORRECTED = {
    ("0.8.1", "account_rules_end", "rule_level"): (
        "the account stop after a day's last bar is the next day's (design 0042, after D9; the owner, 25 December 2026)",
        {12: 397.5, 36: 401.25, 60: 445.25}),
}

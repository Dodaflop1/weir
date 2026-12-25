"""Programs of a release that the owner lets a later version compile to another fingerprint (design 0042, D9: saved
programs keep their old results, and recompiled source gets the fix).

``{(release, program): (issue, reason)}``. An exception covers the source alone: the saved file and its live state must
still give the saved bits. It is checked too: an entry fails when the source still compiles to the saved fingerprint."""

_SIZING = ("LUC-176", "absent=\"hold\": the others are sized on the whole account when a held instrument has no row "
           "(IR 27)")
_FUNDING = ("LUC-178", "what is left of a stop or target part-filled at the open pays that bar's funding (IR 27)")
_VWAP = ("LUC-99", "a bar with no price no longer leaves its volume in `vwap` (design 0042, the fifth exception)")

EXCEPTIONS = {
    **{("0.8.1", name): _SIZING for name in (
        "top_two", "long_short_lots", "filled_at_the_close", "adjusted_momentum", "bust_portfolio", "bust_at_the_close",
        "weights_from_events")},
    **{("0.8.1", name): _FUNDING for name in ("funding_and_capped_stops", "capped_across_splits")},
    ("0.8.1", "running_values"): _VWAP,
}

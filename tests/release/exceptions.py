"""Programs of a release that the owner lets a later version compile to another fingerprint (design 0042, D9: saved
programs keep their old results, and recompiled source gets the fix).

``{(release, program): (issue, reason)}``. An exception covers the source alone: the saved file and its live state must
still give the saved bits. It is checked too: an entry fails when the source still compiles to the saved fingerprint."""

EXCEPTIONS = {}

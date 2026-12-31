"""A connector's keys (design 0034, D12): where they are looked up, and how they are kept out of every file and log.

**Private** (design 0042, D2): this path, and what is here, may change in any release.
Use ``from weir.run import ...``.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import stat
import threading
import tomllib
import urllib.parse

from .errors import Refused

HIDDEN = "***"
_values: set = set()  # every secret of this process, and its other spellings
_lock = threading.Lock()


class Secret:
    """A key or a token. It prints as ``***`` and can't be pickled or copied; ``reveal()`` gives its value, to sign a
    request with. Weir takes the value out of whatever it logs, prints or writes."""
    __slots__ = ("__value",)

    def __init__(self, value: str):
        if not isinstance(value, str) or not value:
            raise ValueError("a secret is text, and not empty")
        self.__value = value
        _hide(value)

    def reveal(self) -> str:
        return self.__value

    def __repr__(self) -> str:
        return HIDDEN

    __str__ = __repr__

    def __format__(self, spec) -> str:
        return HIDDEN

    def __reduce_ex__(self, protocol):
        raise TypeError("a Secret can't be pickled or copied")


def spellings(value: str) -> set:
    """The ways a secret is likely to be written: as it is, escaped, in a URL, in hexadecimal and in base64, also as
    part of a longer text, such as ``user:key`` in a header."""
    raw = value.encode("utf-8")
    out = {value, repr(value)[1:-1], json.dumps(value)[1:-1], urllib.parse.quote(value, safe=""),
           urllib.parse.quote_plus(value), raw.hex(), raw.hex().upper()}
    for before in range(3):  # what stands before it shifts its base64
        whole = 3 * ((before + len(raw)) // 3)
        text = base64.b64encode((b"\0" * before + raw)[:whole]).decode()[0 if not before else 4:]
        out |= {text, text.replace("+", "-").replace("/", "_")}
    # a few letters may be part of any word
    return {x for x in out if len(x) >= 8 or x in (value, repr(value)[1:-1])} | _quoted(value)


def _quoted(value: str) -> set:
    """As ``repr`` writes it inside a longer text, whose own quotes decide which ones it escapes; and once more, as in
    the message of a ``KeyError``."""
    out = {value}
    for _ in range(2):
        for quote in ("'", "\\'"):
            out |= {quote.join(repr('"' + part)[2:-1] for part in x.split("'")) for x in out}
    return out


def _hide(value: str) -> None:
    with _lock:
        _values.update(spellings(value))
        if not getattr(logging.getLogRecordFactory(), "hides_secrets", False):
            logging.setLogRecordFactory(_hiding(logging.getLogRecordFactory()))


def redact(text) -> str:
    """``text`` with every secret of this process as ``***``."""
    text = str(text)
    with _lock:
        values = sorted(_values, key=len, reverse=True)  # one that holds another goes first
    for v in values:
        text = text.replace(v, HIDDEN)
    return text


def _hiding(make):
    """Log records without secrets, from any logger of the process: an HTTP library's debug output prints headers."""
    plain = logging.Formatter()

    def record(*args, **kwargs):
        r = make(*args, **kwargs)
        try:
            text = r.getMessage()
        except Exception:  # noqa: BLE001 - a bad format string is the logging module's to report
            text = f"{r.msg} {r.args}"
        hidden = redact(text)
        if hidden != text:
            r.msg, r.args = hidden, ()
        if r.exc_info and r.exc_info[0] is not None:
            r.exc_text = redact(plain.formatException(r.exc_info))
            r.exc_info = None
        if r.stack_info:
            r.stack_info = redact(r.stack_info)
        return r
    record.hides_secrets = True
    return record


# --- the lookup -----------------------------------------------------------------------
def default_path() -> str:
    return os.path.join(os.path.expanduser("~"), ".config", "weir", "secrets.toml")


def variable(connector: str, name: str) -> str:
    """The environment variable a secret may be in."""
    return "WEIR_" + "_".join("".join(c if c.isalnum() else "_" for c in x).upper() for x in (connector, name))


def find(connector: str, names, path=None, run_dir=None) -> dict:
    """``{name: Secret}`` for the secrets a connector names: each from ``WEIR_<CONNECTOR>_<NAME>`` in the environment,
    else from the table ``[connector]`` of the secrets file (``path``, or ``~/.config/weir/secrets.toml``). Raises
    ``Refused`` naming the ones that are in neither, or for a file that others could read."""
    out, table = {}, None
    for name in names:
        value = os.environ.get(variable(connector, name))
        if not value:
            if table is None:
                table = _read(path, connector, run_dir)
            value = table.get(name)
        if value is not None and (not isinstance(value, str) or not value):
            raise Refused(f"the secret `{name}` of [{connector}] must be text in quotes, and not empty")
        if value is not None:
            out[name] = Secret(value)
    missing = [n for n in names if n not in out]
    if missing:
        where = path or default_path()
        raise Refused(f"`{connector}` needs {', '.join(f'`{n}`' for n in missing)}: set "
                      f"{', '.join(variable(connector, n) for n in missing)} in the environment, or put "
                      f"{'them' if len(missing) > 1 else 'it'} under [{connector}] in {where}")
    return out


def _read(path, connector, run_dir) -> dict:
    given = path is not None
    path = os.path.abspath(os.fspath(path) if given else default_path())
    if not os.path.exists(path):
        if given:
            raise Refused(f"there is no secrets file at {path}")
        return {}
    for place in {path, os.path.realpath(path)}:  # a link may lead into one
        tree = _work_tree(os.path.dirname(place))
        if tree is not None:
            raise Refused(f"the secrets file {path} is inside the git work tree {tree}, one `git add` from being "
                          "published: move it out")
        if run_dir is not None and _inside(place, os.path.realpath(run_dir)):
            raise Refused(f"the secrets file {path} is inside the run's directory: move it out")
    with open(path, "rb") as f:
        mode = stat.S_IMODE(os.fstat(f.fileno()).st_mode)
        if os.name != "nt" and mode & 0o077:
            raise Refused(f"the secrets file {path} can be read by others (mode {mode:04o}): `chmod 600` it")
        try:
            tables = tomllib.load(f)
        except (tomllib.TOMLDecodeError, UnicodeDecodeError):  # the error may quote the line
            raise Refused(f"the secrets file {path} isn't valid TOML") from None
    table = tables.get(connector, {})
    if not isinstance(table, dict):
        raise Refused(f"the secrets file {path}: write `[{connector}]` on a line of its own, and its secrets under it")
    return table


def _work_tree(folder: str) -> str | None:
    while True:
        if os.path.exists(os.path.join(folder, ".git")):
            return folder
        parent = os.path.dirname(folder)
        if parent == folder:
            return None
        folder = parent


def _inside(path: str, folder: str) -> bool:
    try:
        return os.path.commonpath([path, folder]) == folder
    except ValueError:  # another drive
        return False

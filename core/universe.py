"""Trading universe selection.

`TRADING_UNIVERSE=sp100` (the default) loads current S&P 100 constituents and
replaces the three-name list. `TRADING_UNIVERSE=symbols` keeps `SYMBOLS`,
which still defaults to AAPL, MSFT, GOOGL. The scanner, the 29-name list,
and BASELINE_SYMBOLS are not a universe.
"""
from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Callable, List, Optional, Sequence

logger = logging.getLogger(__name__)

UNIVERSE_SP100 = "sp100"
UNIVERSE_SYMBOLS = "symbols"
THREE_NAME_DEFAULT: tuple = ("AAPL", "MSFT", "GOOGL")

# The S&P 100 is 100 companies and 101 tickers while Alphabet has two share
# classes. A parse outside this band is not a constituent table.
_MIN_CONSTITUENTS = 90
_MAX_CONSTITUENTS = 110
_TICKER = re.compile(r"^[A-Z]{1,5}(?:\.[A-Z])?$")
_AS_OF = re.compile(r"\{\{as of\|(\d{4})\|(\d{1,2})\|(\d{1,2})")
_WIKI_API = "https://en.wikipedia.org/w/api.php"
_WIKI_PARAMS = {
    "action": "parse",
    "page": "S&P 100",
    "prop": "wikitext",
    "format": "json",
    "redirects": "1",
}
_USER_AGENT = "trading-system-sp100/1.0 (paper constituent loader)"

SNAPSHOT_PATH = Path(__file__).resolve().parent.parent / "data" / "sp100_constituents.txt"


def normalize_trading_universe(raw: Optional[str]) -> str:
    """Map `TRADING_UNIVERSE` to `sp100` or `symbols`. Empty means `sp100`."""
    if raw is None or not raw.strip():
        return UNIVERSE_SP100
    value = raw.strip().lower()
    if value in {"sp100", "s&p100", "s&p-100", "sp-100"}:
        return UNIVERSE_SP100
    if value in {"symbols", "default"}:
        return UNIVERSE_SYMBOLS
    raise ValueError(
        "TRADING_UNIVERSE must be 'sp100' or 'symbols', got %r" % (raw.strip(),)
    )


def parse_symbol_list(raw: str) -> List[str]:
    return [part.strip().upper() for part in raw.split(",") if part.strip()]


def resolve_trading_universe(
    constituent_loader: Optional[Callable[[], Sequence[str]]] = None,
) -> tuple:
    """Return `(universe, symbols)` from the environment.

    `sp100` ignores `SYMBOLS` and loads constituents. `symbols` uses `SYMBOLS`,
    or AAPL, MSFT, GOOGL when that variable is unset.
    """
    universe = normalize_trading_universe(os.getenv("TRADING_UNIVERSE"))
    if universe == UNIVERSE_SP100:
        loader = constituent_loader or load_sp100_constituents
        symbols = [str(symbol).strip().upper() for symbol in loader() if str(symbol).strip()]
        if not symbols:
            raise ValueError("S&P 100 constituent list is empty")
        return universe, symbols
    raw = os.getenv("SYMBOLS")
    if raw is None or not raw.strip():
        return universe, list(THREE_NAME_DEFAULT)
    return universe, parse_symbol_list(raw)


def parse_sp100_wikitext(wikitext: str) -> List[str]:
    """Tickers from the Wikipedia constituents table, in table order.

    Share classes stay dotted (`BRK.B`). Name and sector cells are not tickers.
    """
    marker = 'id="constituents"'
    marker_at = wikitext.find(marker)
    if marker_at < 0:
        raise ValueError("Wikipedia S&P 100 page has no constituents table")
    table_at = wikitext.rfind("{|", 0, marker_at)
    if table_at < 0:
        raise ValueError("Wikipedia S&P 100 constituents table is malformed")
    table_end = wikitext.find("\n|}", table_at)
    if table_end < 0:
        raise ValueError("Wikipedia S&P 100 constituents table is not closed")
    table = wikitext[table_at:table_end]
    symbols: List[str] = []
    seen = set()
    for line in table.splitlines():
        stripped = line.strip()
        if not stripped.startswith("|") or stripped.startswith("|-") or stripped.startswith("|}"):
            continue
        cell = re.sub(r"<!--.*?-->", "", stripped[1:], flags=re.DOTALL).strip()
        if not cell or cell.startswith("[["):
            continue
        token = cell.split()[0]
        if not _TICKER.match(token) or token in seen:
            continue
        seen.add(token)
        symbols.append(token)
    if not (_MIN_CONSTITUENTS <= len(symbols) <= _MAX_CONSTITUENTS):
        raise ValueError(
            "Refusing S&P 100 parse with %s tickers (expected %s-%s)"
            % (len(symbols), _MIN_CONSTITUENTS, _MAX_CONSTITUENTS)
        )
    return symbols


def constituents_as_of(wikitext: str) -> Optional[str]:
    """ISO date from the `{{as of|...}}` note nearest the constituents table."""
    marker_at = wikitext.find('id="constituents"')
    window = wikitext[max(0, marker_at - 400):marker_at] if marker_at >= 0 else wikitext
    match = None
    for match in _AS_OF.finditer(window):
        pass
    if match is None:
        return None
    year, month, day = (int(part) for part in match.groups())
    return "%04d-%02d-%02d" % (year, month, day)


def load_sp100_snapshot(path: Optional[Path] = None) -> List[str]:
    """Maintained constituent file used when Wikipedia cannot be fetched."""
    snapshot = path or SNAPSHOT_PATH
    symbols: List[str] = []
    seen = set()
    text = snapshot.read_text(encoding="utf-8")
    for line in text.splitlines():
        stripped = line.split("#", 1)[0].strip().upper()
        if not stripped or not _TICKER.match(stripped) or stripped in seen:
            continue
        seen.add(stripped)
        symbols.append(stripped)
    if not (_MIN_CONSTITUENTS <= len(symbols) <= _MAX_CONSTITUENTS):
        raise ValueError(
            "S&P 100 snapshot %s has %s tickers" % (snapshot, len(symbols))
        )
    return symbols


def load_sp100_constituents(path: Optional[Path] = None) -> List[str]:
    """Current S&P 100 tickers. Wikipedia first, then the maintained snapshot."""
    snapshot = path or SNAPSHOT_PATH
    try:
        import requests

        response = requests.get(
            _WIKI_API,
            params=_WIKI_PARAMS,
            headers={"User-Agent": _USER_AGENT},
            timeout=10,
        )
        response.raise_for_status()
        payload = response.json()
        wikitext = payload["parse"]["wikitext"]["*"]
        symbols = parse_sp100_wikitext(wikitext)
    except Exception as exc:
        symbols = load_sp100_snapshot(snapshot)
        logger.warning(
            "S&P 100 Wikipedia fetch failed (%s); using maintained snapshot %s (%s symbols)",
            exc,
            snapshot,
            len(symbols),
        )
        return symbols
    as_of = constituents_as_of(wikitext)
    logger.info(
        "Loaded %s S&P 100 constituents from Wikipedia%s",
        len(symbols),
        (" as of %s" % as_of) if as_of else "",
    )
    return symbols

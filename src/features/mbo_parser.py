"""
MBO Parser — Clean room implementation.
Parses Databento MBO data into unified event streams.

Handles three raw formats:
  1. Per-day .mbo.{CONTRACT}.dbn.zst  (Sep 2025, Feb 2026)
  2. Per-day .mbo.csv.zst             (Jan 2026, PRICE_SCALE=1e9)
  3. Multiday .dbn.zst                (Feb 1-6 2026)

Output: Structured numpy arrays with columns:
  ts_event (int64 ns), action (uint8), side (uint8), price (float64),
  size (int32), order_id (uint64), instrument_id (uint32), flags (uint8)

Action encoding: ADD=0, CANCEL=1, MODIFY=2, TRADE=3, FILL=4, RESET=5
Side encoding: BID=0, ASK=1, NONE=2
"""
import io
import logging
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

logger = logging.getLogger("nq_ts_rl.mbo_parser")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
PRICE_SCALE = 1_000_000_000  # Databento fixed-point for CSV format

# Unified action codes
ACT_ADD = 0
ACT_CANCEL = 1
ACT_MODIFY = 2
ACT_TRADE = 3
ACT_FILL = 4
ACT_RESET = 5

# Unified side codes
SIDE_BID = 0
SIDE_ASK = 1
SIDE_NONE = 2

# Map Databento action characters to our codes
_ACTION_MAP_CSV = {"A": ACT_ADD, "C": ACT_CANCEL, "M": ACT_MODIFY,
                   "T": ACT_TRADE, "F": ACT_FILL, "R": ACT_RESET}
_SIDE_MAP_CSV = {"B": SIDE_BID, "A": SIDE_ASK, "N": SIDE_NONE}

# RTH boundaries in UTC nanoseconds relative to midnight
# EST: RTH 09:30-16:00 ET = 14:30-21:00 UTC
# EDT: RTH 09:30-16:00 ET = 13:30-20:00 UTC
# For Feb 2026: EST (no DST). For Sep 2025: EDT (DST active).
NS_PER_HOUR = 3_600_000_000_000
NS_PER_MIN = 60_000_000_000

RTH_UTC_EST = (14 * NS_PER_HOUR + 30 * NS_PER_MIN,
               21 * NS_PER_HOUR)  # EST: 14:30-21:00 UTC
RTH_UTC_EDT = (13 * NS_PER_HOUR + 30 * NS_PER_MIN,
               20 * NS_PER_HOUR)  # EDT: 13:30-20:00 UTC

# NQ front-month contracts by period
FRONT_MONTH = {
    "2025-09": "NQZ5",   # Sep 2025 → Dec 2025 expiry
    "2025-10": "NQZ5",
    "2025-11": "NQZ5",
    "2025-12": "NQH6",   # Dec 2025 → Mar 2026 expiry (after Dec rollover)
    "2026-01": "NQH6",
    "2026-02": "NQH6",
}


# ---------------------------------------------------------------------------
# Event dtype for unified output
# ---------------------------------------------------------------------------
EVENT_DTYPE = np.dtype([
    ("ts_event", np.int64),      # nanoseconds since epoch
    ("action", np.uint8),
    ("side", np.uint8),
    ("price", np.float64),       # in real price (not fixed-point)
    ("size", np.int32),
    ("order_id", np.uint64),
    ("instrument_id", np.uint32),
    ("flags", np.uint8),         # bit 0 = is_trade, bit 1 = aggressor_side known
])


def detect_format(path: Path) -> str:
    """Detect file format from extension."""
    name = path.name.lower()
    if name.endswith(".mbo.csv.zst") or name.endswith(".csv.zst"):
        return "csv"
    elif name.endswith(".dbn.zst"):
        return "dbn"
    else:
        raise ValueError(f"Unknown format: {path}")


def is_dst_active(date_str: str) -> bool:
    """Check if EDT (daylight saving) is active for a given date.

    DST in US: second Sunday of March to first Sunday of November.
    Approximate: Mar 8 - Nov 1 for 2025.
    """
    month = int(date_str[4:6])
    if 3 < month < 11:
        return True
    if month == 3:
        day = int(date_str[6:8])
        return day >= 9  # Approximate
    if month == 11:
        day = int(date_str[6:8])
        return day < 2
    return False


def get_rth_bounds_ns(date_str: str) -> Tuple[int, int]:
    """Get RTH start/end as ns offsets from midnight UTC."""
    if is_dst_active(date_str):
        return RTH_UTC_EDT
    return RTH_UTC_EST


# ---------------------------------------------------------------------------
# CSV Parser (.mbo.csv.zst — Jan 2026)
# ---------------------------------------------------------------------------
def parse_csv(path: Path, front_month_id: Optional[int] = None) -> np.ndarray:
    """Parse a .mbo.csv.zst file into unified event array.

    Args:
        path: Path to .mbo.csv.zst file
        front_month_id: If set, filter to this instrument_id only.
                        If None, keep all events (needed for book reconstruction).
    Returns:
        Structured numpy array with EVENT_DTYPE
    """
    import pandas as pd
    import zstandard as zstd

    logger.info(f"Parsing CSV: {path.name}")
    dctx = zstd.ZstdDecompressor()
    with open(path, "rb") as f:
        data = dctx.stream_reader(f).read()

    df = pd.read_csv(io.BytesIO(data))
    n = len(df)
    logger.info(f"  {n:,} raw events")

    # Build output array
    events = np.zeros(n, dtype=EVENT_DTYPE)
    events["ts_event"] = df["ts_event"].values.astype(np.int64)

    # Map actions
    act_vals = df["action"].values
    for char, code in _ACTION_MAP_CSV.items():
        events["action"][act_vals == char] = code

    # Map sides
    side_vals = df["side"].values
    for char, code in _SIDE_MAP_CSV.items():
        events["side"][side_vals == char] = code

    # Prices: CSV uses PRICE_SCALE fixed-point
    raw_prices = df["price"].values.astype(np.float64)
    events["price"] = raw_prices / PRICE_SCALE

    events["size"] = df["size"].values.astype(np.int32)

    if "order_id" in df.columns:
        events["order_id"] = df["order_id"].values.astype(np.uint64)
    if "instrument_id" in df.columns:
        events["instrument_id"] = df["instrument_id"].values.astype(np.uint32)

    # Set trade flag
    events["flags"] = 0
    is_trade = (events["action"] == ACT_TRADE) | (events["action"] == ACT_FILL)
    events["flags"][is_trade] = 1  # bit 0 = is_trade

    logger.info(f"  Parsed: {n:,} events, "
                f"trades={is_trade.sum():,}, "
                f"price range=[{events['price'][events['price']>0].min():.2f}, "
                f"{events['price'][events['price']>0].max():.2f}]")

    return events


# ---------------------------------------------------------------------------
# DBN Parser (.dbn.zst — Sep 2025, Feb 2026)
# ---------------------------------------------------------------------------
def parse_dbn_chunked(path: Path) -> np.ndarray:
    """Parse a .dbn.zst file into unified event array using chunked reading.

    Much more memory-efficient than parse_dbn for large files:
    uses to_ndarray with chunks instead of to_df which creates a full DataFrame.

    Args:
        path: Path to .dbn.zst file
    Returns:
        Structured numpy array with EVENT_DTYPE, all events sorted by ts_event.
    """
    import databento as db

    logger.info(f"Parsing DBN (chunked): {path.name}")
    store = db.DBNStore.from_file(path)

    # Use to_ndarray with chunked iteration (1M records at a time)
    chunk_iter = store.to_ndarray(count=1_000_000)
    all_chunks = []
    total_records = 0

    for chunk in chunk_iter:
        n_chunk = len(chunk)
        total_records += n_chunk

        events = np.zeros(n_chunk, dtype=EVENT_DTYPE)

        # Timestamp
        if "ts_event" in chunk.dtype.names:
            ts_raw = chunk["ts_event"]
            if ts_raw.dtype.kind == 'M':  # datetime64
                events["ts_event"] = ts_raw.astype("datetime64[ns]").astype(np.int64)
            else:
                events["ts_event"] = ts_raw.astype(np.int64)

        # Action — to_ndarray returns S1 bytes (b'T', b'A', etc.)
        if "action" in chunk.dtype.names:
            act_vals = chunk["action"]
            if act_vals.dtype.kind == 'S':
                # Byte strings from to_ndarray
                events["action"][act_vals == b'T'] = ACT_TRADE
                events["action"][act_vals == b'A'] = ACT_ADD
                events["action"][act_vals == b'C'] = ACT_CANCEL
                events["action"][act_vals == b'M'] = ACT_MODIFY
                events["action"][act_vals == b'R'] = ACT_RESET
                events["action"][act_vals == b'F'] = ACT_FILL
            elif act_vals.dtype == object or act_vals.dtype.kind == 'U':
                for char, code in _ACTION_MAP_CSV.items():
                    events["action"][act_vals == char] = code
            else:
                # Numeric: databento uses ASCII codes
                events["action"][act_vals == 84] = ACT_TRADE
                events["action"][act_vals == 65] = ACT_ADD
                events["action"][act_vals == 67] = ACT_CANCEL
                events["action"][act_vals == 77] = ACT_MODIFY
                events["action"][act_vals == 82] = ACT_RESET
                events["action"][act_vals == 70] = ACT_FILL

        # Side — to_ndarray returns S1 bytes (b'A', b'B', b'N')
        if "side" in chunk.dtype.names:
            side_vals = chunk["side"]
            if side_vals.dtype.kind == 'S':
                events["side"][side_vals == b'A'] = SIDE_ASK
                events["side"][side_vals == b'B'] = SIDE_BID
                events["side"][side_vals == b'N'] = SIDE_NONE
            elif side_vals.dtype == object or side_vals.dtype.kind == 'U':
                for char, code in _SIDE_MAP_CSV.items():
                    events["side"][side_vals == char] = code
            else:
                events["side"][side_vals == 65] = SIDE_ASK
                events["side"][side_vals == 66] = SIDE_BID
                events["side"][side_vals == 78] = SIDE_NONE

        # Price — to_ndarray returns raw int64 fixed-point (PRICE_SCALE=1e9)
        if "price" in chunk.dtype.names:
            raw_prices = chunk["price"].astype(np.float64)
            # Always apply PRICE_SCALE for ndarray (DBN native format)
            events["price"] = raw_prices / PRICE_SCALE

        if "size" in chunk.dtype.names:
            events["size"] = chunk["size"].astype(np.int32)
        if "order_id" in chunk.dtype.names:
            events["order_id"] = chunk["order_id"].astype(np.uint64)
        if "instrument_id" in chunk.dtype.names:
            events["instrument_id"] = chunk["instrument_id"].astype(np.uint32)

        # Trade flag
        is_trade = (events["action"] == ACT_TRADE) | (events["action"] == ACT_FILL)
        events["flags"][is_trade] = 1

        all_chunks.append(events)

        if total_records % 5_000_000 == 0:
            logger.info(f"  Parsed {total_records:,} records so far...")

    if not all_chunks:
        logger.info(f"  No records found")
        return np.zeros(0, dtype=EVENT_DTYPE)

    result = np.concatenate(all_chunks)
    result.sort(order="ts_event")

    trade_mask = (result["action"] == ACT_TRADE) | (result["action"] == ACT_FILL)
    trade_prices = result["price"][trade_mask & (result["price"] > 0)]
    if len(trade_prices) > 0:
        logger.info(f"  Parsed: {len(result):,} events, trades={trade_mask.sum():,}, "
                    f"price=[{trade_prices.min():.2f}, {trade_prices.max():.2f}]")
    else:
        logger.info(f"  Parsed: {len(result):,} events, trades={trade_mask.sum():,}")

    return result


def parse_dbn(path: Path, date_str: Optional[str] = None) -> np.ndarray:
    """Parse a .dbn.zst file into unified event array.

    Uses the databento library for decoding.

    Args:
        path: Path to .dbn.zst file
        date_str: If multiday file, filter to this date only (YYYYMMDD).
    Returns:
        Structured numpy array with EVENT_DTYPE
    """
    import databento as db

    logger.info(f"Parsing DBN: {path.name}")
    store = db.DBNStore.from_file(path)
    df = store.to_df()
    n = len(df)
    logger.info(f"  {n:,} raw records")

    if n == 0:
        return np.zeros(0, dtype=EVENT_DTYPE)

    # Filter by date if multiday
    if date_str is not None:
        # ts_event is the index or a column — always convert to int64 ns
        if "ts_event" in df.columns:
            ts_col = df["ts_event"]
            # Handle datetime dtype: convert to int64 nanoseconds
            if hasattr(ts_col.dtype, 'tz') or np.issubdtype(ts_col.dtype, np.datetime64):
                ts_col = ts_col.astype(np.int64)
        else:
            ts_col = df.index.astype(np.int64)

        # Convert date to ns range
        from datetime import datetime, timezone
        dt = datetime.strptime(date_str, "%Y%m%d").replace(tzinfo=timezone.utc)
        day_start_ns = int(dt.timestamp() * 1e9)
        day_end_ns = day_start_ns + 24 * NS_PER_HOUR
        mask = (ts_col >= day_start_ns) & (ts_col < day_end_ns)
        df = df[mask]
        n = len(df)
        logger.info(f"  After date filter ({date_str}): {n:,} records")

    if n == 0:
        return np.zeros(0, dtype=EVENT_DTYPE)

    events = np.zeros(n, dtype=EVENT_DTYPE)

    # Timestamp
    if "ts_event" in df.columns:
        events["ts_event"] = df["ts_event"].values.astype(np.int64)
    else:
        events["ts_event"] = df.index.astype(np.int64)

    # Action mapping for DBN (numeric codes)
    # Databento MBO action: Trade='T', Add='A', Cancel='C', Modify='M', Reset='R', Fill='F'
    if "action" in df.columns:
        act_vals = df["action"].values
        if act_vals.dtype == object or act_vals.dtype.kind == 'U':
            for char, code in _ACTION_MAP_CSV.items():
                events["action"][act_vals == char] = code
        else:
            # Numeric: databento uses specific integer codes
            # T=84, A=65, C=67, M=77, R=82, F=70 (ASCII codes)
            events["action"][act_vals == 84] = ACT_TRADE
            events["action"][act_vals == 65] = ACT_ADD
            events["action"][act_vals == 67] = ACT_CANCEL
            events["action"][act_vals == 77] = ACT_MODIFY
            events["action"][act_vals == 82] = ACT_RESET
            events["action"][act_vals == 70] = ACT_FILL

    # Side
    if "side" in df.columns:
        side_vals = df["side"].values
        if side_vals.dtype == object or side_vals.dtype.kind == 'U':
            for char, code in _SIDE_MAP_CSV.items():
                events["side"][side_vals == char] = code
        else:
            # A=65 (Ask), B=66 (Bid), N=78 (None)
            events["side"][side_vals == 65] = SIDE_ASK
            events["side"][side_vals == 66] = SIDE_BID
            events["side"][side_vals == 78] = SIDE_NONE

    # Price — DBN uses fixed-point (int64, PRICE_SCALE)
    if "price" in df.columns:
        raw_prices = df["price"].values.astype(np.float64)
        # Detect scale: if median > 1e6, it's fixed-point
        valid = raw_prices[(raw_prices > 0) & (raw_prices < 1e18)]
        if len(valid) > 0 and np.median(valid) > 1e6:
            events["price"] = raw_prices / PRICE_SCALE
        else:
            events["price"] = raw_prices

    if "size" in df.columns:
        events["size"] = df["size"].values.astype(np.int32)
    if "order_id" in df.columns:
        events["order_id"] = df["order_id"].values.astype(np.uint64)
    if "instrument_id" in df.columns:
        events["instrument_id"] = df["instrument_id"].values.astype(np.uint32)

    # Trade flag
    is_trade = (events["action"] == ACT_TRADE) | (events["action"] == ACT_FILL)
    events["flags"][is_trade] = 1

    trade_prices = events["price"][is_trade & (events["price"] > 0)]
    if len(trade_prices) > 0:
        logger.info(f"  Parsed: {n:,} events, trades={is_trade.sum():,}, "
                    f"price=[{trade_prices.min():.2f}, {trade_prices.max():.2f}]")
    else:
        logger.info(f"  Parsed: {n:,} events, trades={is_trade.sum():,}")

    return events


# ---------------------------------------------------------------------------
# Unified loader
# ---------------------------------------------------------------------------
def load_day(
    date_str: str,
    data_dirs: Dict[str, Path],
    front_month: Optional[str] = None,
) -> Optional[np.ndarray]:
    """Load MBO events for a single trading day.

    Searches all configured data directories for the date.

    Args:
        date_str: Date in YYYYMMDD format.
        data_dirs: Dict mapping period names to directory paths.
        front_month: Contract symbol to filter by (e.g. "NQH6").
                     If None, auto-detect from date.
    Returns:
        Structured array with EVENT_DTYPE, sorted by ts_event.
        None if no data found.
    """
    # Auto-detect front month
    if front_month is None:
        ym = f"{date_str[:4]}-{date_str[4:6]}"
        front_month = FRONT_MONTH.get(ym)
        if front_month is None:
            logger.warning(f"No front month mapping for {ym}")

    events = None

    for period_name, dir_path in data_dirs.items():
        if not dir_path.exists():
            continue

        # Use rglob to search subdirectories (download_all_mbo puts files in job_id subdirs)

        # Try per-contract DBN files (Feb 2026 format: glbx-mdp3-DATE.mbo.CONTRACT.dbn.zst)
        if front_month:
            pattern = f"*{date_str}*.mbo.{front_month}.dbn.zst"
            matches = list(dir_path.rglob(pattern))
            if matches:
                events = parse_dbn(matches[0])
                logger.info(f"  Loaded from {period_name} (per-contract DBN)")
                break

        # Try generic DBN files (Sep 2025 format: glbx-mdp3-DATE.mbo.dbn.zst)
        pattern = f"*{date_str}*.mbo.dbn.zst"
        matches = [m for m in dir_path.rglob(pattern)
                   if "-" not in m.name.split(".mbo.")[-1].replace(".dbn.zst", "")]
        if matches:
            events = parse_dbn(matches[0])
            logger.info(f"  Loaded from {period_name} (generic DBN)")
            break

        # Try CSV files (Jan 2026 format: glbx-mdp3-DATE.mbo.csv.zst)
        pattern = f"*{date_str}*.csv.zst"
        matches = list(dir_path.rglob(pattern))
        if matches:
            events = parse_csv(matches[0])
            logger.info(f"  Loaded from {period_name} (CSV)")
            break

        # Try multiday/multimonth DBN files
        for f in dir_path.rglob("*.dbn.zst"):
            if "mbo" not in f.name.lower():
                continue
            # Check if date is in filename range (e.g. NQ_MBO_20250901_20250930.mbo.dbn.zst)
            parts = f.stem.split("_")
            if len(parts) >= 4:
                try:
                    start_d, end_d = parts[2], parts[3].split(".")[0]
                    if start_d <= date_str <= end_d:
                        events = parse_dbn(f, date_str=date_str)
                        logger.info(f"  Loaded from {period_name} (multiday DBN)")
                        break
                except (IndexError, ValueError):
                    pass
            # Also handle month-level files (e.g. NQ_MBO_2025-09.mbo.dbn.zst)
            import re
            m = re.search(r'(\d{4})-(\d{2})', f.name)
            if m:
                file_year, file_month = m.group(1), m.group(2)
                date_ym = f"{date_str[:4]}-{date_str[4:6]}"
                if date_ym == f"{file_year}-{file_month}":
                    events = parse_dbn(f, date_str=date_str)
                    logger.info(f"  Loaded from {period_name} (month DBN: {f.name})")
                    break

    if events is None:
        logger.warning(f"No data found for {date_str}")
        return None

    if len(events) == 0:
        logger.warning(f"Empty data for {date_str}")
        return None

    # Sort by timestamp
    events = events[np.argsort(events["ts_event"])]

    logger.info(f"  Final: {len(events):,} events for {date_str}")
    return events


def filter_rth(events: np.ndarray, date_str: str) -> np.ndarray:
    """Filter events to RTH only (09:30-16:00 ET)."""
    from datetime import datetime, timezone

    dt = datetime.strptime(date_str, "%Y%m%d").replace(tzinfo=timezone.utc)
    midnight_ns = int(dt.timestamp() * 1e9)

    rth_start_off, rth_end_off = get_rth_bounds_ns(date_str)
    rth_start_ns = midnight_ns + rth_start_off
    rth_end_ns = midnight_ns + rth_end_off

    mask = (events["ts_event"] >= rth_start_ns) & (events["ts_event"] < rth_end_ns)
    rth_events = events[mask]

    logger.info(f"  RTH filter: {len(events):,} -> {len(rth_events):,} events "
                f"({len(rth_events)/max(len(events),1)*100:.1f}%)")
    return rth_events


def get_instrument_id_for_contract(
    events: np.ndarray,
    symbology_path: Optional[Path] = None,
    contract: Optional[str] = None,
) -> Optional[int]:
    """Find the instrument_id corresponding to a contract symbol.

    Uses trade volume heuristic: the front month has the most trades.
    """
    trade_mask = (events["flags"] & 1) == 1
    trade_events = events[trade_mask]

    if len(trade_events) == 0:
        return None

    # Find most-traded instrument_id
    inst_ids, counts = np.unique(trade_events["instrument_id"], return_counts=True)
    most_traded = inst_ids[np.argmax(counts)]

    logger.info(f"  Most traded instrument_id: {most_traded} "
                f"({counts.max():,}/{len(trade_events):,} trades)")
    return int(most_traded)

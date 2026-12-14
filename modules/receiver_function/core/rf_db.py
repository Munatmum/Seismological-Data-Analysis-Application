"""
Project catalogue: the single source of truth for the receiver-function module.

Everything the module knows lives on disk in a project directory:

    <project_root>/
        project.yaml                          global configuration snapshot
        catalog.sqlite                        this database
        waveforms/<net.sta>/<event_id>.mseed  three-component records
        rf/<net.sta>/<event_id>_<method>_a<gauss>.pkl
        exports/

Streamlit ``session_state`` holds view state only -- which panel is open, which row is
selected. Nothing that took computation to produce is kept in memory alone, so the app
survives a restart, a browser reload, or a server move with no data loss.

Design notes
------------
* One writer, many readers. SQLite is opened in WAL mode with foreign keys enforced and
  a busy timeout, which is what makes concurrent Streamlit reruns safe.
* Schema version lives in ``PRAGMA user_version``; :func:`connect` migrates forward and
  refuses to open a project written by a newer version of the module.
* Every derived row carries a ``provenance_id``. The provenance row stores the exact
  parameter dictionary, the module version and a hash of the inputs, which is what makes
  :func:`modules.receiver_function.core.provenance.reproduce` able to regenerate a result.
* Times are stored as ISO-8601 UTC strings; floats are stored as REAL; parameter blobs
  as JSON TEXT. No pickles in the database -- array payloads live in files beside it.

This module contains no Streamlit import and no UI logic.
"""
from __future__ import annotations

import json
import os
import sqlite3
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple

__all__ = [
    "SCHEMA_VERSION",
    "ProjectPaths",
    "RFProject",
    "connect",
    "utc_now",
    "TraceRecord",
    "RFRecord",
    "QCFlag",
    "Decision",
]

SCHEMA_VERSION: int = 1

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def utc_now() -> str:
    """Current UTC time as an ISO-8601 string with a trailing Z."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _json(value: Any) -> str:
    """Serialise a parameter mapping deterministically (sorted keys)."""
    return json.dumps(value, sort_keys=True, default=str, separators=(",", ":"))


def _unjson(text: Optional[str]) -> Dict[str, Any]:
    if not text:
        return {}
    try:
        parsed = json.loads(text)
    except (TypeError, ValueError):
        return {}
    return parsed if isinstance(parsed, dict) else {"value": parsed}


# ---------------------------------------------------------------------------
# Project layout
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProjectPaths:
    """Canonical locations inside a project directory."""

    root: Path

    @property
    def config(self) -> Path:
        return self.root / "project.yaml"

    @property
    def catalog(self) -> Path:
        return self.root / "catalog.sqlite"

    @property
    def waveforms(self) -> Path:
        return self.root / "waveforms"

    @property
    def rf(self) -> Path:
        return self.root / "rf"

    @property
    def exports(self) -> Path:
        return self.root / "exports"

    @property
    def cache(self) -> Path:
        return self.root / "cache"

    def waveform_file(self, net_sta: str, event_id: str) -> Path:
        return self.waveforms / net_sta / f"{event_id}.mseed"

    def rf_file(self, net_sta: str, event_id: str, method: str, gauss_a: float) -> Path:
        return self.rf / net_sta / f"{event_id}_{method}_a{gauss_a:g}.pkl"

    def ensure(self) -> "ProjectPaths":
        for d in (self.root, self.waveforms, self.rf, self.exports, self.cache):
            d.mkdir(parents=True, exist_ok=True)
        return self


# ---------------------------------------------------------------------------
# Row containers
# ---------------------------------------------------------------------------


@dataclass
class TraceRecord:
    """One three-component record for one station/event pair."""

    network: str
    station: str
    event_id: str
    path: str
    sampling_rate: float
    npts: int = 0
    starttime: Optional[str] = None
    baz: Optional[float] = None            # back-azimuth, degrees
    rayp: Optional[float] = None           # ray parameter, s/km
    distance_deg: Optional[float] = None
    magnitude: Optional[float] = None
    origin_time: Optional[str] = None
    components: str = ""                   # e.g. "ZNE" or "ZRT"
    source: str = "import"                 # "import" | "fdsn" | "synthetic"
    status: str = "raw"                    # "raw" | "preprocessed" | "rejected"
    id: Optional[int] = None

    @property
    def net_sta(self) -> str:
        return f"{self.network}.{self.station}"


@dataclass
class RFRecord:
    """One receiver function produced from one trace by one method."""

    trace_id: int
    method: str                            # "waterlevel" | "iterative" | "multitaper"
    gauss_a: float
    path: str
    dt: float
    npts: int
    t0: float = 0.0                        # time of the first sample relative to P
    component: str = "R"                   # "R" | "T" | "Q" | "L"
    water_level: Optional[float] = None
    max_iter: Optional[int] = None
    filter_low: Optional[float] = None
    filter_high: Optional[float] = None
    baz: Optional[float] = None
    rayp: Optional[float] = None
    magnitude: Optional[float] = None
    snr: Optional[float] = None
    rms_ratio: Optional[float] = None      # residual RMS / original RMS
    variance_reduction: Optional[float] = None
    xcorr_with_stack: Optional[float] = None
    accepted: int = 1
    provenance_id: Optional[int] = None
    id: Optional[int] = None


@dataclass
class QCFlag:
    """A single pre-computation quality check with a machine-readable reason code."""

    scope: str                             # "trace" | "rf"
    target_id: int
    code: str                              # e.g. "SNR_LOW", "COMPONENTS_MISSING"
    passed: bool
    value: Optional[float] = None
    detail: str = ""
    id: Optional[int] = None


@dataclass
class Decision:
    """An accept/reject decision, logged with who made it and when."""

    rf_id: int
    accepted: bool
    reason: str = ""
    actor: str = "user"                    # "user" | "auto:<rule>" | "import"
    created_at: str = field(default_factory=utc_now)
    id: Optional[int] = None


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

_SCHEMA: Tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS provenance (
        id          INTEGER PRIMARY KEY AUTOINCREMENT,
        module      TEXT NOT NULL,
        function    TEXT NOT NULL,
        version     TEXT NOT NULL,
        params_json TEXT NOT NULL,
        input_hash  TEXT,
        created_at  TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS stations (
        id         INTEGER PRIMARY KEY AUTOINCREMENT,
        network    TEXT NOT NULL,
        station    TEXT NOT NULL,
        latitude   REAL,
        longitude  REAL,
        elevation  REAL,
        created_at TEXT NOT NULL,
        UNIQUE (network, station)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS events (
        id          INTEGER PRIMARY KEY AUTOINCREMENT,
        event_id    TEXT NOT NULL UNIQUE,
        origin_time TEXT,
        latitude    REAL,
        longitude   REAL,
        depth_km    REAL,
        magnitude   REAL,
        mag_type    TEXT,
        catalog     TEXT,
        created_at  TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS traces (
        id            INTEGER PRIMARY KEY AUTOINCREMENT,
        station_id    INTEGER NOT NULL REFERENCES stations(id) ON DELETE CASCADE,
        event_id      INTEGER NOT NULL REFERENCES events(id)   ON DELETE CASCADE,
        path          TEXT NOT NULL,
        sampling_rate REAL NOT NULL,
        npts          INTEGER,
        starttime     TEXT,
        baz           REAL,
        rayp          REAL,
        distance_deg  REAL,
        components    TEXT,
        source        TEXT,
        status        TEXT NOT NULL DEFAULT 'raw',
        ingested_at   TEXT NOT NULL,
        UNIQUE (station_id, event_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS rfs (
        id                 INTEGER PRIMARY KEY AUTOINCREMENT,
        trace_id           INTEGER NOT NULL REFERENCES traces(id) ON DELETE CASCADE,
        method             TEXT NOT NULL,
        gauss_a            REAL NOT NULL,
        component          TEXT NOT NULL DEFAULT 'R',
        path               TEXT NOT NULL,
        dt                 REAL NOT NULL,
        npts               INTEGER NOT NULL,
        t0                 REAL NOT NULL DEFAULT 0.0,
        water_level        REAL,
        max_iter           INTEGER,
        filter_low         REAL,
        filter_high        REAL,
        baz                REAL,
        rayp               REAL,
        magnitude          REAL,
        snr                REAL,
        rms_ratio          REAL,
        variance_reduction REAL,
        xcorr_with_stack   REAL,
        accepted           INTEGER NOT NULL DEFAULT 1,
        provenance_id      INTEGER REFERENCES provenance(id),
        created_at         TEXT NOT NULL,
        UNIQUE (trace_id, method, gauss_a, component)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS qc_flags (
        id         INTEGER PRIMARY KEY AUTOINCREMENT,
        scope      TEXT NOT NULL,
        target_id  INTEGER NOT NULL,
        code       TEXT NOT NULL,
        passed     INTEGER NOT NULL,
        value      REAL,
        detail     TEXT,
        created_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS decisions (
        id         INTEGER PRIMARY KEY AUTOINCREMENT,
        rf_id      INTEGER NOT NULL REFERENCES rfs(id) ON DELETE CASCADE,
        accepted   INTEGER NOT NULL,
        reason     TEXT,
        actor      TEXT NOT NULL,
        created_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS results (
        id            INTEGER PRIMARY KEY AUTOINCREMENT,
        kind          TEXT NOT NULL,
        station_id    INTEGER REFERENCES stations(id) ON DELETE CASCADE,
        label         TEXT,
        payload_json  TEXT NOT NULL,
        params_json   TEXT NOT NULL,
        artifact_path TEXT,
        provenance_id INTEGER REFERENCES provenance(id),
        created_at    TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS ix_traces_station ON traces(station_id)",
    "CREATE INDEX IF NOT EXISTS ix_traces_event   ON traces(event_id)",
    "CREATE INDEX IF NOT EXISTS ix_rfs_trace      ON rfs(trace_id)",
    "CREATE INDEX IF NOT EXISTS ix_rfs_method     ON rfs(method, gauss_a)",
    "CREATE INDEX IF NOT EXISTS ix_qc_target      ON qc_flags(scope, target_id)",
    "CREATE INDEX IF NOT EXISTS ix_decisions_rf   ON decisions(rf_id)",
    "CREATE INDEX IF NOT EXISTS ix_results_kind   ON results(kind, station_id)",
)


@contextmanager
def connect(db_path: os.PathLike | str, *, timeout: float = 30.0) -> Iterator[sqlite3.Connection]:
    """
    Open the catalogue, applying pragmas and migrations, and commit on clean exit.

    Raises:
        RuntimeError: if the file was written by a newer schema version.
    """
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=timeout, isolation_level="DEFERRED")
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute(f"PRAGMA busy_timeout={int(timeout * 1000)}")
        _migrate(conn)
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _migrate(conn: sqlite3.Connection) -> None:
    current = int(conn.execute("PRAGMA user_version").fetchone()[0])
    if current > SCHEMA_VERSION:
        raise RuntimeError(
            f"Project catalogue is schema v{current}; this build understands v{SCHEMA_VERSION}. "
            "Upgrade the application rather than opening it read/write."
        )
    if current == SCHEMA_VERSION:
        return
    for statement in _SCHEMA:
        conn.execute(statement)
    conn.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
    conn.commit()


# ---------------------------------------------------------------------------
# Project facade
# ---------------------------------------------------------------------------


class RFProject:
    """
    Read/write facade over one project directory.

    All public methods are short-lived: they open a connection, do their work and
    close it. That keeps the object safe to construct per Streamlit rerun and safe to
    share between the UI and batch code.
    """

    _init_lock = threading.Lock()

    def __init__(self, root: os.PathLike | str) -> None:
        self.paths = ProjectPaths(Path(root)).ensure()
        self._shared: Optional[sqlite3.Connection] = None
        with self._init_lock:
            with connect(self.paths.catalog):
                pass

    @contextmanager
    def _db(self) -> Iterator[sqlite3.Connection]:
        """The open batch connection, or a short-lived connection of its own."""
        if self._shared is not None:
            yield self._shared
            return
        with connect(self.paths.catalog) as conn:
            yield conn

    @contextmanager
    def batch(self) -> Iterator["RFProject"]:
        """
        Keep one connection open for a sequence of writes.

        Every method of this object then uses that connection instead of opening and
        committing its own, which removes the per-call cost of opening the catalogue.
        Work is committed by :meth:`checkpoint` and when the block ends; an error rolls
        back only what was written since the last checkpoint.
        """
        if self._shared is not None:
            yield self
            return
        with connect(self.paths.catalog) as conn:
            self._shared = conn
            try:
                yield self
            finally:
                self._shared = None

    def checkpoint(self) -> None:
        """Commit the writes made so far inside :meth:`batch`."""
        if self._shared is not None:
            self._shared.commit()

    # -- introspection ----------------------------------------------------

    @property
    def root(self) -> Path:
        return self.paths.root

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"RFProject({str(self.paths.root)!r})"

    def counts(self) -> Dict[str, int]:
        """Row counts per table, for the project header."""
        tables = ("stations", "events", "traces", "rfs", "results", "decisions", "qc_flags")
        with self._db() as conn:
            return {t: int(conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]) for t in tables}

    # -- provenance -------------------------------------------------------

    def record_provenance(
        self,
        module: str,
        function: str,
        version: str,
        params: Mapping[str, Any],
        input_hash: Optional[str] = None,
    ) -> int:
        """Store a parameter set and return its id, to be attached to a derived row."""
        with self._db() as conn:
            cur = conn.execute(
                "INSERT INTO provenance (module, function, version, params_json, input_hash, created_at)"
                " VALUES (?,?,?,?,?,?)",
                (module, function, version, _json(dict(params)), input_hash, utc_now()),
            )
            return int(cur.lastrowid)

    def get_provenance(self, provenance_id: int) -> Optional[Dict[str, Any]]:
        with self._db() as conn:
            row = conn.execute("SELECT * FROM provenance WHERE id=?", (provenance_id,)).fetchone()
        if row is None:
            return None
        out = dict(row)
        out["params"] = _unjson(out.pop("params_json"))
        return out

    # -- stations and events ---------------------------------------------

    def upsert_station(
        self,
        network: str,
        station: str,
        latitude: Optional[float] = None,
        longitude: Optional[float] = None,
        elevation: Optional[float] = None,
    ) -> int:
        with self._db() as conn:
            conn.execute(
                "INSERT INTO stations (network, station, latitude, longitude, elevation, created_at)"
                " VALUES (?,?,?,?,?,?)"
                " ON CONFLICT(network, station) DO UPDATE SET"
                "   latitude=COALESCE(excluded.latitude, stations.latitude),"
                "   longitude=COALESCE(excluded.longitude, stations.longitude),"
                "   elevation=COALESCE(excluded.elevation, stations.elevation)",
                (network, station, latitude, longitude, elevation, utc_now()),
            )
            row = conn.execute(
                "SELECT id FROM stations WHERE network=? AND station=?", (network, station)
            ).fetchone()
            return int(row["id"])

    def upsert_event(
        self,
        event_id: str,
        origin_time: Optional[str] = None,
        latitude: Optional[float] = None,
        longitude: Optional[float] = None,
        depth_km: Optional[float] = None,
        magnitude: Optional[float] = None,
        mag_type: Optional[str] = None,
        catalog: Optional[str] = None,
    ) -> int:
        with self._db() as conn:
            conn.execute(
                "INSERT INTO events (event_id, origin_time, latitude, longitude, depth_km,"
                " magnitude, mag_type, catalog, created_at) VALUES (?,?,?,?,?,?,?,?,?)"
                " ON CONFLICT(event_id) DO UPDATE SET"
                "   origin_time=COALESCE(excluded.origin_time, events.origin_time),"
                "   latitude=COALESCE(excluded.latitude, events.latitude),"
                "   longitude=COALESCE(excluded.longitude, events.longitude),"
                "   depth_km=COALESCE(excluded.depth_km, events.depth_km),"
                "   magnitude=COALESCE(excluded.magnitude, events.magnitude),"
                "   mag_type=COALESCE(excluded.mag_type, events.mag_type),"
                "   catalog=COALESCE(excluded.catalog, events.catalog)",
                (event_id, origin_time, latitude, longitude, depth_km, magnitude,
                 mag_type, catalog, utc_now()),
            )
            row = conn.execute("SELECT id FROM events WHERE event_id=?", (event_id,)).fetchone()
            return int(row["id"])

    def list_stations(self) -> List[Dict[str, Any]]:
        with self._db() as conn:
            rows = conn.execute(
                "SELECT s.*,"
                " (SELECT COUNT(*) FROM traces t WHERE t.station_id=s.id) AS n_traces,"
                " (SELECT COUNT(*) FROM rfs r JOIN traces t ON r.trace_id=t.id"
                "   WHERE t.station_id=s.id) AS n_rfs"
                " FROM stations s ORDER BY s.network, s.station"
            ).fetchall()
        return [dict(r) for r in rows]

    # -- traces -----------------------------------------------------------

    def add_trace(self, rec: TraceRecord) -> int:
        """
        Insert or update one trace row, creating its station and event rows as needed.

        Returns the trace id. Re-ingesting the same station/event pair updates the
        existing row rather than duplicating it, which is what makes ingest resumable.
        """
        station_id = self.upsert_station(rec.network, rec.station)
        event_pk = self.upsert_event(
            rec.event_id, origin_time=rec.origin_time, magnitude=rec.magnitude
        )
        with self._db() as conn:
            conn.execute(
                "INSERT INTO traces (station_id, event_id, path, sampling_rate, npts, starttime,"
                " baz, rayp, distance_deg, components, source, status, ingested_at)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)"
                " ON CONFLICT(station_id, event_id) DO UPDATE SET"
                "   path=excluded.path, sampling_rate=excluded.sampling_rate,"
                "   npts=excluded.npts, starttime=excluded.starttime,"
                "   baz=COALESCE(excluded.baz, traces.baz),"
                "   rayp=COALESCE(excluded.rayp, traces.rayp),"
                "   distance_deg=COALESCE(excluded.distance_deg, traces.distance_deg),"
                "   components=excluded.components, source=excluded.source,"
                "   status=excluded.status, ingested_at=excluded.ingested_at",
                (station_id, event_pk, rec.path, rec.sampling_rate, rec.npts, rec.starttime,
                 rec.baz, rec.rayp, rec.distance_deg, rec.components, rec.source,
                 rec.status, utc_now()),
            )
            row = conn.execute(
                "SELECT id FROM traces WHERE station_id=? AND event_id=?", (station_id, event_pk)
            ).fetchone()
            return int(row["id"])

    def list_traces(
        self,
        network: Optional[str] = None,
        station: Optional[str] = None,
        status: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        sql = (
            "SELECT t.*, s.network, s.station, e.event_id AS event_code, e.origin_time,"
            " e.magnitude, e.depth_km"
            " FROM traces t JOIN stations s ON t.station_id=s.id"
            " JOIN events e ON t.event_id=e.id WHERE 1=1"
        )
        args: List[Any] = []
        if network:
            sql += " AND s.network=?"
            args.append(network)
        if station:
            sql += " AND s.station=?"
            args.append(station)
        if status:
            sql += " AND t.status=?"
            args.append(status)
        sql += " ORDER BY s.network, s.station, e.origin_time"
        with self._db() as conn:
            return [dict(r) for r in conn.execute(sql, args).fetchall()]

    def set_trace_status(self, trace_id: int, status: str) -> None:
        with self._db() as conn:
            conn.execute("UPDATE traces SET status=? WHERE id=?", (status, trace_id))

    def update_trace_geometry(
        self, trace_id: int, baz: Optional[float] = None,
        rayp: Optional[float] = None, distance_deg: Optional[float] = None,
    ) -> None:
        with self._db() as conn:
            conn.execute(
                "UPDATE traces SET baz=COALESCE(?, baz), rayp=COALESCE(?, rayp),"
                " distance_deg=COALESCE(?, distance_deg) WHERE id=?",
                (baz, rayp, distance_deg, trace_id),
            )

    # -- receiver functions ----------------------------------------------

    def add_rf(self, rec: RFRecord) -> int:
        with self._db() as conn:
            conn.execute(
                "INSERT INTO rfs (trace_id, method, gauss_a, component, path, dt, npts, t0,"
                " water_level, max_iter, filter_low, filter_high, baz, rayp, magnitude, snr,"
                " rms_ratio, variance_reduction, xcorr_with_stack, accepted, provenance_id,"
                " created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)"
                " ON CONFLICT(trace_id, method, gauss_a, component) DO UPDATE SET"
                "   path=excluded.path, dt=excluded.dt, npts=excluded.npts, t0=excluded.t0,"
                "   water_level=excluded.water_level, max_iter=excluded.max_iter,"
                "   filter_low=excluded.filter_low, filter_high=excluded.filter_high,"
                "   baz=excluded.baz, rayp=excluded.rayp, magnitude=excluded.magnitude,"
                "   snr=excluded.snr, rms_ratio=excluded.rms_ratio,"
                "   variance_reduction=excluded.variance_reduction,"
                "   provenance_id=excluded.provenance_id",
                (rec.trace_id, rec.method, rec.gauss_a, rec.component, rec.path, rec.dt,
                 rec.npts, rec.t0, rec.water_level, rec.max_iter, rec.filter_low,
                 rec.filter_high, rec.baz, rec.rayp, rec.magnitude, rec.snr, rec.rms_ratio,
                 rec.variance_reduction, rec.xcorr_with_stack, int(rec.accepted),
                 rec.provenance_id, utc_now()),
            )
            row = conn.execute(
                "SELECT id FROM rfs WHERE trace_id=? AND method=? AND gauss_a=? AND component=?",
                (rec.trace_id, rec.method, rec.gauss_a, rec.component),
            ).fetchone()
            return int(row["id"])

    def list_rfs(
        self,
        network: Optional[str] = None,
        station: Optional[str] = None,
        method: Optional[str] = None,
        gauss_a: Optional[float] = None,
        component: Optional[str] = None,
        accepted_only: bool = False,
    ) -> List[Dict[str, Any]]:
        """Receiver functions joined to their station/event context, ready for a table."""
        sql = (
            "SELECT r.*, s.network, s.station, e.event_id AS event_code, e.origin_time,"
            " e.depth_km, e.latitude AS ev_lat, e.longitude AS ev_lon, t.path AS trace_path,"
            " t.distance_deg AS distance_deg"
            " FROM rfs r JOIN traces t ON r.trace_id=t.id"
            " JOIN stations s ON t.station_id=s.id JOIN events e ON t.event_id=e.id WHERE 1=1"
        )
        args: List[Any] = []
        for column, value in (("s.network", network), ("s.station", station),
                              ("r.method", method), ("r.component", component)):
            if value is not None:
                sql += f" AND {column}=?"
                args.append(value)
        if gauss_a is not None:
            sql += " AND ABS(r.gauss_a - ?) < 1e-9"
            args.append(float(gauss_a))
        if accepted_only:
            sql += " AND r.accepted=1"
        sql += " ORDER BY s.network, s.station, r.baz"
        with self._db() as conn:
            return [dict(r) for r in conn.execute(sql, args).fetchall()]

    def set_rf_metric(self, rf_id: int, **metrics: float) -> None:
        """Update computed quality metrics on an RF row (e.g. xcorr_with_stack)."""
        allowed = {"snr", "rms_ratio", "variance_reduction", "xcorr_with_stack"}
        fields = {k: v for k, v in metrics.items() if k in allowed}
        if not fields:
            return
        assignments = ", ".join(f"{k}=?" for k in fields)
        with self._db() as conn:
            conn.execute(f"UPDATE rfs SET {assignments} WHERE id=?",
                         [*fields.values(), rf_id])

    # -- decisions --------------------------------------------------------

    def record_decision(self, decision: Decision) -> int:
        """
        Log an accept/reject decision AND apply it to the RF row.

        The log is append-only: the ``decisions`` table is the audit trail, the
        ``rfs.accepted`` column is the current state. Manual decisions therefore remain
        visible even after an automatic rule has overwritten the state, and vice versa.
        """
        with self._db() as conn:
            cur = conn.execute(
                "INSERT INTO decisions (rf_id, accepted, reason, actor, created_at)"
                " VALUES (?,?,?,?,?)",
                (decision.rf_id, int(decision.accepted), decision.reason,
                 decision.actor, decision.created_at),
            )
            conn.execute("UPDATE rfs SET accepted=? WHERE id=?",
                         (int(decision.accepted), decision.rf_id))
            return int(cur.lastrowid)

    def record_decisions(self, decisions: Sequence[Decision]) -> int:
        """Bulk version of :meth:`record_decision`, one transaction."""
        if not decisions:
            return 0
        with self._db() as conn:
            conn.executemany(
                "INSERT INTO decisions (rf_id, accepted, reason, actor, created_at)"
                " VALUES (?,?,?,?,?)",
                [(d.rf_id, int(d.accepted), d.reason, d.actor, d.created_at) for d in decisions],
            )
            conn.executemany("UPDATE rfs SET accepted=? WHERE id=?",
                             [(int(d.accepted), d.rf_id) for d in decisions])
        return len(decisions)

    def decision_history(self, rf_id: int) -> List[Dict[str, Any]]:
        with self._db() as conn:
            rows = conn.execute(
                "SELECT * FROM decisions WHERE rf_id=? ORDER BY created_at, id", (rf_id,)
            ).fetchall()
        return [dict(r) for r in rows]

    def manual_decision_ids(self) -> set:
        """
        RF ids carrying at least one decision made by a person.

        Automatic rules consult this so that a manual override always wins.
        """
        with self._db() as conn:
            rows = conn.execute(
                "SELECT DISTINCT rf_id FROM decisions WHERE actor NOT LIKE 'auto:%'"
            ).fetchall()
        return {int(r["rf_id"]) for r in rows}

    # -- QC flags ---------------------------------------------------------

    def add_qc_flags(self, flags: Iterable[QCFlag]) -> int:
        rows = [(f.scope, f.target_id, f.code, int(f.passed), f.value, f.detail, utc_now())
                for f in flags]
        if not rows:
            return 0
        with self._db() as conn:
            conn.executemany(
                "INSERT INTO qc_flags (scope, target_id, code, passed, value, detail, created_at)"
                " VALUES (?,?,?,?,?,?,?)", rows,
            )
        return len(rows)

    def list_qc_flags(self, scope: str, target_id: Optional[int] = None,
                      failed_only: bool = False) -> List[Dict[str, Any]]:
        sql = "SELECT * FROM qc_flags WHERE scope=?"
        args: List[Any] = [scope]
        if target_id is not None:
            sql += " AND target_id=?"
            args.append(target_id)
        if failed_only:
            sql += " AND passed=0"
        sql += " ORDER BY target_id, code"
        with self._db() as conn:
            return [dict(r) for r in conn.execute(sql, args).fetchall()]

    # -- results ----------------------------------------------------------

    def store_result(
        self,
        kind: str,
        payload: Mapping[str, Any],
        params: Mapping[str, Any],
        station_id: Optional[int] = None,
        label: Optional[str] = None,
        artifact_path: Optional[str] = None,
        provenance_id: Optional[int] = None,
    ) -> int:
        """
        Persist a derived result (``hk``, ``stack``, ``ccp``, ``inversion``, ...).

        ``payload`` holds the numbers a reader needs; ``params`` holds everything needed
        to recompute them. Large arrays belong in ``artifact_path``, not in the JSON.
        """
        with self._db() as conn:
            cur = conn.execute(
                "INSERT INTO results (kind, station_id, label, payload_json, params_json,"
                " artifact_path, provenance_id, created_at) VALUES (?,?,?,?,?,?,?,?)",
                (kind, station_id, label, _json(dict(payload)), _json(dict(params)),
                 artifact_path, provenance_id, utc_now()),
            )
            return int(cur.lastrowid)

    def list_results(self, kind: Optional[str] = None,
                     station_id: Optional[int] = None) -> List[Dict[str, Any]]:
        sql = ("SELECT r.*, s.network, s.station FROM results r"
               " LEFT JOIN stations s ON r.station_id=s.id WHERE 1=1")
        args: List[Any] = []
        if kind:
            sql += " AND r.kind=?"
            args.append(kind)
        if station_id is not None:
            sql += " AND r.station_id=?"
            args.append(station_id)
        sql += " ORDER BY r.created_at DESC, r.id DESC"
        with self._db() as conn:
            rows = conn.execute(sql, args).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["payload"] = _unjson(d.pop("payload_json"))
            d["params"] = _unjson(d.pop("params_json"))
            out.append(d)
        return out

    def get_result(self, result_id: int) -> Optional[Dict[str, Any]]:
        with self._db() as conn:
            row = conn.execute("SELECT * FROM results WHERE id=?", (result_id,)).fetchone()
        if row is None:
            return None
        d = dict(row)
        d["payload"] = _unjson(d.pop("payload_json"))
        d["params"] = _unjson(d.pop("params_json"))
        return d

    # -- config -----------------------------------------------------------

    def write_config(self, config: Mapping[str, Any]) -> Path:
        """Snapshot the effective configuration next to the catalogue."""
        import yaml  # local import: keeps the DB layer usable without PyYAML

        payload = dict(config)
        payload.setdefault("_written_at", utc_now())
        payload.setdefault("_schema_version", SCHEMA_VERSION)
        with open(self.paths.config, "w", encoding="utf-8") as fh:
            yaml.safe_dump(payload, fh, sort_keys=False, allow_unicode=True)
        return self.paths.config

    def read_config(self) -> Dict[str, Any]:
        import yaml

        if not self.paths.config.exists():
            return {}
        with open(self.paths.config, "r", encoding="utf-8") as fh:
            loaded = yaml.safe_load(fh)
        return loaded if isinstance(loaded, dict) else {}

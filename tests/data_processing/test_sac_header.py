"""
Unit tests for SAC header inspection, enrichment, and geodetic distance resolution.
Runs with standard library unittest.
"""

import math
import unittest
import numpy as np
from obspy import Stream, Trace, UTCDateTime
from obspy.core.util.attribdict import AttribDict

from modules.data_processing.sac_header import (
    is_valid_coord,
    compute_sac_geodetics,
    inspect_sac_headers,
    enrich_sac_headers,
    update_single_trace_headers,
)
from modules.source_params.waveform_io import extract_distance


def _make_dummy_trace(network="NA", station="STA01", channel="HHZ", sac_headers=None):
    """Create a synthetic trace with optional SAC header dictionary."""
    data = np.random.randn(500).astype(np.float32)
    header = {
        "network": network,
        "station": station,
        "channel": channel,
        "starttime": UTCDateTime("2026-01-01T00:00:00"),
        "sampling_rate": 100.0,
    }
    tr = Trace(data=data, header=header)
    if sac_headers is not None:
        tr.stats.sac = AttribDict(sac_headers)
    return tr


class TestSacHeaderGeodetics(unittest.TestCase):
    def test_is_valid_coord(self):
        self.assertTrue(is_valid_coord(34.05, -118.25))
        self.assertFalse(is_valid_coord(0.0, 0.0))  # Reject null default coords
        self.assertFalse(is_valid_coord(-12345.0, 10.0))  # Reject SAC undefined sentinels
        self.assertFalse(is_valid_coord(None, 10.0))
        self.assertFalse(is_valid_coord(float("nan"), 10.0))
        self.assertFalse(is_valid_coord(95.0, 0.0))  # Out of range lat
        self.assertFalse(is_valid_coord(0.0, 200.0))  # Out of range lon

    def test_compute_sac_geodetics_preserves_existing_dist(self):
        tr = _make_dummy_trace(
            sac_headers={
                "dist": 42.5,
                "stla": 34.0,
                "stlo": -118.0,
                "evla": 34.5,
                "evlo": -117.5,
            }
        )
        tr_out = compute_sac_geodetics(tr, force_recompute=False)
        self.assertEqual(tr_out.stats.sac.dist, 42.5)

    def test_compute_sac_geodetics_computes_missing_dist(self):
        tr = _make_dummy_trace(
            sac_headers={
                "dist": -12345.0,
                "stla": 34.0,
                "stlo": -118.0,
                "evla": 34.5,
                "evlo": -117.5,
            }
        )
        tr_out = compute_sac_geodetics(tr, force_recompute=False)
        # Expected distance between (34.0, -118.0) and (34.5, -117.5) is ~72.6 km
        self.assertGreater(tr_out.stats.sac.dist, 70.0)
        self.assertLess(tr_out.stats.sac.dist, 75.0)
        self.assertGreater(tr_out.stats.sac.gcarc, 0.6)
        self.assertIsNotNone(tr_out.stats.sac.az)
        self.assertIsNotNone(tr_out.stats.sac.baz)

    def test_compute_sac_geodetics_force_recompute(self):
        tr = _make_dummy_trace(
            sac_headers={
                "dist": 999.0,
                "stla": 34.0,
                "stlo": -118.0,
                "evla": 34.5,
                "evlo": -117.5,
            }
        )
        tr_out = compute_sac_geodetics(tr, force_recompute=True)
        self.assertNotEqual(tr_out.stats.sac.dist, 999.0)
        self.assertTrue(70.0 < tr_out.stats.sac.dist < 75.0)


class TestSacHeaderInspection(unittest.TestCase):
    def test_inspect_sac_headers(self):
        tr1 = _make_dummy_trace(
            station="STA1",
            sac_headers={
                "stla": 34.0,
                "stlo": -118.0,
                "evla": 34.5,
                "evlo": -117.5,
                "evdp": 10.0,
                "dist": 72.6,
                "a": 12.5,
                "t0": 20.1,
            },
        )
        tr2 = _make_dummy_trace(
            station="STA2",
            sac_headers={
                "stla": 34.0,
                "stlo": -118.0,
            },
        )
        tr3 = _make_dummy_trace(station="STA3")

        st = Stream([tr1, tr2, tr3])
        df = inspect_sac_headers(st)

        self.assertEqual(len(df), 3)
        self.assertIn("Status", df.columns)
        self.assertIn("DIST (km)", df.columns)
        self.assertIn("EVLA", df.columns)
        self.assertIn("STLA", df.columns)

        self.assertIn("Complete", df.iloc[0]["Status"])
        self.assertIn("Missing", df.iloc[1]["Status"])
        self.assertTrue("No SAC Header" in df.iloc[2]["Status"] or "Missing All" in df.iloc[2]["Status"])


class TestSacHeaderEnrichment(unittest.TestCase):
    def test_enrich_sac_headers(self):
        tr1 = _make_dummy_trace(
            station="STA1",
            sac_headers={
                "stla": 34.0,
                "stlo": -118.0,
            },
        )
        st = Stream([tr1])
        event_info = {
            "latitude": 34.5,
            "longitude": -117.5,
            "depth_km": 12.0,
            "magnitude": 3.8,
            "origin_time": "2026-01-01T00:00:05",
        }
        enriched_st, summary = enrich_sac_headers(st, event_info=event_info)

        self.assertEqual(summary["total_traces"], 1)
        self.assertEqual(summary["hypocenter_enriched"], 1)
        self.assertEqual(summary["dist_computed"], 1)

        res_tr = enriched_st[0]
        self.assertEqual(res_tr.stats.sac.evla, 34.5)
        self.assertEqual(res_tr.stats.sac.evlo, -117.5)
        self.assertEqual(res_tr.stats.sac.evdp, 12.0)
        self.assertEqual(res_tr.stats.sac.mag, 3.8)
        self.assertTrue(70.0 < res_tr.stats.sac.dist < 75.0)


class TestSourceParamsExtractDistance(unittest.TestCase):
    def test_extract_distance_uses_existing_dist(self):
        tr = _make_dummy_trace(
            sac_headers={
                "dist": 30.0,
                "evdp": 10.0,
            }
        )
        r = extract_distance(tr)
        expected_r = math.sqrt(30.0**2 + 10.0**2)
        self.assertTrue(math.isclose(r, expected_r, rel_tol=1e-3))

    def test_extract_distance_computes_from_coords_when_dist_missing(self):
        tr = _make_dummy_trace(
            sac_headers={
                "dist": -12345.0,
                "evla": 34.5,
                "evlo": -117.5,
                "stla": 34.0,
                "stlo": -118.0,
                "evdp": 5.0,
            }
        )
        log_messages = []
        r = extract_distance(tr, log_callback=lambda msg: log_messages.append(msg))

        self.assertTrue(72.0 < r < 75.0)
        self.assertGreater(tr.stats.sac.dist, 70.0)
        self.assertTrue(any("Calculated epicentral distance" in msg for msg in log_messages))

    def test_extract_distance_fallback_when_all_missing(self):
        tr = _make_dummy_trace()
        log_messages = []
        r = extract_distance(tr, log_callback=lambda msg: log_messages.append(msg))
        expected = 10.0  # FALLBACK_DIST_KM
        self.assertEqual(r, expected)
        self.assertTrue(any("neither distance header" in msg or "falling back to" in msg for msg in log_messages))


class TestSacHeaderListFormat(unittest.TestCase):
    def test_format_sac_lh_and_all_headers_df(self):
        from modules.data_processing.sac_header import format_sac_lh, get_all_sac_headers_df

        tr = _make_dummy_trace(
            station="PRNI",
            channel="SHE",
            network="IS",
            sac_headers={
                "kstnm": "PRNI",
                "kcmpnm": "SHE",
                "knetwk": "IS",
                "khole": "",
                "b": 0.0,
                "e": 724.5,
                "delta": 0.025,
                "npts": 28981,
                "depmin": -2.567206e+06,
                "depmax": 1.811471e+06,
                "depmen": 6.872088e+00,
                "a": 150.8,
                "ka": "P",
                "t0": 167.6,
                "kt0": "S",
                "stla": 28.18852,
                "stlo": 35.26749,
                "stel": 100.0,
                "evla": 27.4443,
                "evlo": 34.6465,
                "evdp": 15.74,
                "mag": 2.51,
                "dist": 118.09,
                "gcarc": 1.065,
                "az": 21.6,
                "baz": 201.8,
            }
        )
        st = Stream([tr])

        # 1. Test format_sac_lh output
        lh_text = format_sac_lh(tr, file_index=1, file_name="IS.PRNI.--.SHE.2015.178.153158.sac")
        self.assertIn("FILE: IS.PRNI.--.SHE.2015.178.153158.sac - 1", lh_text)
        self.assertIn("NPTS = 28981", lh_text)
        self.assertIn("IFTYPE = TIME SERIES FILE", lh_text)
        self.assertIn("AMARKER = 150.8          (P)", lh_text)
        self.assertIn("T0MARKER = 167.6          (S)", lh_text)
        self.assertIn("KSTNM = PRNI", lh_text)
        self.assertIn("KCMPNM = SHE", lh_text)
        self.assertIn("KNETWK = IS", lh_text)
        self.assertIn("STLA = 28.18852", lh_text)
        self.assertIn("STLO = 35.26749", lh_text)
        self.assertIn("EVLA = 27.44430", lh_text)
        self.assertIn("DIST = 118.09", lh_text)

        # 2. Test get_all_sac_headers_df table
        df = get_all_sac_headers_df(st)
        self.assertEqual(len(df), 1)
        row = df.iloc[0]
        self.assertEqual(row["Station"], "PRNI")
        self.assertEqual(row["Channel"], "SHE")
        self.assertEqual(row["Net"], "IS")
        self.assertEqual(row["NPTS"], 28981)
        self.assertEqual(row["AMARKER (P)"], 150.8)
        self.assertEqual(row["T0MARKER (S)"], 167.6)
        self.assertEqual(row["STLA"], 28.1885)
        self.assertEqual(row["DIST (km)"], 118.09)


if __name__ == "__main__":
    unittest.main()

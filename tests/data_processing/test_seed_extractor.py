"""
Unit tests for extracting station metadata, RESP files, and SAC Poles & Zeros
directly from Full SEED / Dataless SEED containers without requiring external StationXML.
"""

import io
import os
import tempfile
import unittest
import obspy
from obspy import Stream

from modules.data_processing.loader import extract_inventory_from_seed, load_waveform
from modules.data_processing.extractor import (
    inspect_archive,
    extract_resp_from_seed,
    extract_resp_from_inventory,
    extract_sac_pzs_from_inventory,
    extract_seed_bundle,
    extract_responses_and_pazs,
)


class TestSeedMetadataAndResponseExtraction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Locate sample full SEED file from ObsPy test data
        obspy_dir = os.path.dirname(obspy.__file__)
        cls.sample_seed_path = os.path.join(
            obspy_dir, "io", "xseed", "tests", "data", "arclink_full.seed"
        )
        if not os.path.exists(cls.sample_seed_path):
            raise unittest.SkipTest(f"Sample SEED file not found at {cls.sample_seed_path}")

        with open(cls.sample_seed_path, "rb") as f:
            cls.sample_seed_bytes = f.read()

    def test_extract_inventory_from_seed_path(self):
        inv = extract_inventory_from_seed(self.sample_seed_path)
        self.assertIsNotNone(inv)
        self.assertGreater(len(inv), 0)
        self.assertIn("GR", [net.code for net in inv])
        sta_codes = [sta.code for net in inv for sta in net]
        self.assertIn("FUR", sta_codes)

        # Check response stages
        cha = inv[0][0][0]
        self.assertIsNotNone(cha.response)
        paz = cha.response.get_paz()
        self.assertIsNotNone(paz)
        self.assertEqual(len(paz.zeros), 2)
        self.assertEqual(len(paz.poles), 5)

    def test_extract_inventory_from_seed_bytesio(self):
        buf = io.BytesIO(self.sample_seed_bytes)
        inv = extract_inventory_from_seed(buf)
        self.assertIsNotNone(inv)
        self.assertGreater(len(inv), 0)
        sta_codes = [sta.code for net in inv for sta in net]
        self.assertIn("FUR", sta_codes)

    def test_extract_inventory_from_raw_bytes(self):
        inv = extract_inventory_from_seed(self.sample_seed_bytes)
        self.assertIsNotNone(inv)
        self.assertGreater(len(inv), 0)

    def test_inspect_archive_detects_embedded_inventory(self):
        insp = inspect_archive(self.sample_seed_path)
        self.assertTrue(insp["has_embedded_inventory"])
        self.assertIsNotNone(insp["embedded_inventory"])
        self.assertIn("FUR", insp["embedded_stations"])
        self.assertTrue(insp["has_responses"])

    def test_extract_resp_from_seed(self):
        with tempfile.TemporaryDirectory() as td:
            resp_files = extract_resp_from_seed(self.sample_seed_path, output_dir=td)
            self.assertGreater(len(resp_files), 0)
            target = resp_files[0]
            self.assertTrue(os.path.basename(target).startswith("RESP."))
            with open(target, "r") as f:
                content = f.read()
                # Check for standard SEED RESP blockettes
                self.assertIn("B050F03", content)
                self.assertIn("FUR", content)
                self.assertIn("B052F04", content)
                self.assertTrue("Number of zeroes" in content or "B053F09" in content)
                self.assertTrue("Number of poles" in content or "B053F14" in content)

    def test_extract_sac_pzs_from_seed_inventory(self):
        inv = extract_inventory_from_seed(self.sample_seed_path)
        with tempfile.TemporaryDirectory() as td:
            paz_files = extract_sac_pzs_from_inventory(inv, output_dir=td)
            self.assertGreater(len(paz_files), 0)
            target = paz_files[0]
            self.assertTrue(os.path.basename(target).startswith("SAC_PZs_"))
            with open(target, "r") as f:
                content = f.read()
                self.assertIn("ZEROS 2", content)
                self.assertIn("POLES 5", content)
                self.assertIn("CONSTANT", content)

    def test_extract_seed_bundle_end_to_end_without_external_xml(self):
        st = load_waveform(self.sample_seed_path)
        with tempfile.TemporaryDirectory() as td:
            res = extract_seed_bundle(
                stream=st,
                output_dir=td,
                inventory=None,  # No external StationXML provided!
                seed_source=self.sample_seed_path,  # Extracted from SEED container
                extract_waveforms=True,
                waveform_format="SAC",
                subfolder_scheme="organized",
                extract_stationxml=True,
                extract_pazs=True,
                extract_resp=True,
                extract_station_csv=True,
            )

            self.assertGreater(len(res["waveform_files"]), 0)
            self.assertGreater(len(res["response_files"]), 0)
            self.assertGreater(len(res["paz_files"]), 0)
            self.assertGreater(len(res["metadata_files"]), 0)

            # Check that files actually exist on disk
            for f in res["waveform_files"] + res["response_files"] + res["paz_files"] + res["metadata_files"]:
                self.assertTrue(os.path.exists(f))

    def test_extract_responses_and_pazs_standalone(self):
        with tempfile.TemporaryDirectory() as td:
            res = extract_responses_and_pazs(
                source_or_inventory=self.sample_seed_path,
                output_dir=td,
                extract_pazs=True,
                extract_resp=True,
                extract_stationxml=True,
                extract_station_csv=True,
            )
            self.assertGreater(len(res["response_files"]), 0)
            self.assertGreater(len(res["paz_files"]), 0)
            self.assertGreater(len(res["metadata_files"]), 0)
            self.assertIsNotNone(res["inventory"])

    def test_pure_mseed_returns_none_gracefully(self):
        # Generate pure MiniSEED bytes without any station control blockettes
        st = obspy.read()
        buf = io.BytesIO()
        st.write(buf, format="MSEED")
        buf.seek(0)

        inv = extract_inventory_from_seed(buf)
        self.assertIsNone(inv)

    def test_station_coordinates_backfilled_from_channels_in_xml_and_paz(self):
        from obspy.core.inventory import Inventory, Network, Station, Channel, Response
        from obspy.core.inventory.response import ResponseStage, PolesZerosResponseStage
        from modules.data_processing.metadata import harmonize_inventory_coordinates

        # Replicate scenario: Station coordinates are 0.0, 0.0, 0.0
        # Channels have coordinates: 28.18852, 35.26749, 100.0
        net = Network("SA")
        sta = Station("AYUS", latitude=0.0, longitude=0.0, elevation=0.0)
        
        # Setup channel with valid response and coordinates
        stage = PolesZerosResponseStage(
            stage_sequence_number=1,
            stage_gain=1201.0,
            stage_gain_frequency=1.0,
            input_units="M/S",
            output_units="COUNTS",
            pz_transfer_function_type="LAPLACE (RADIANS/SECOND)",
            normalization_factor=308399.0,
            normalization_frequency=1.0,
            zeros=[0j, 0j],
            poles=[-0.0385 + 0.0365j, -0.0385 - 0.0365j]
        )
        resp = Response(response_stages=[stage])
        
        cha = Channel(
            code="HHE",
            location_code="",
            latitude=28.18852,
            longitude=35.26749,
            elevation=100.0,
            depth=0.0,
            response=resp
        )
        sta.channels.append(cha)
        net.stations.append(sta)
        inv = Inventory([net], source="test")

        # 1. Test harmonization directly
        harmonized = harmonize_inventory_coordinates(inv)
        h_sta = harmonized[0][0]
        self.assertAlmostEqual(float(h_sta.latitude), 28.18852, places=4)
        self.assertAlmostEqual(float(h_sta.longitude), 35.26749, places=4)
        self.assertAlmostEqual(float(h_sta.elevation), 100.0, places=1)

        # 2. Test StationXML serialization writes harmonized station coordinates
        xml_buf = io.BytesIO()
        harmonized.write(xml_buf, format="STATIONXML")
        xml_str = xml_buf.getvalue().decode("utf-8")
        self.assertIn("28.18852", xml_str)
        self.assertIn("35.26749", xml_str)

        # 3. Test SAC_PZs output writes harmonized station coordinates
        with tempfile.TemporaryDirectory() as td:
            paz_files = extract_sac_pzs_from_inventory(harmonized, output_dir=td)
            self.assertEqual(len(paz_files), 1)
            with open(paz_files[0], "r") as f:
                paz_content = f.read()
            self.assertIn("* LATITUDE          : 28.18852", paz_content)
            self.assertIn("* LONGITUDE         : 35.26749", paz_content)
            self.assertIn("* ELEVATION         : 100.0", paz_content)

    def test_existing_valid_station_coordinates_not_overwritten(self):
        from obspy.core.inventory import Inventory, Network, Station, Channel
        from modules.data_processing.metadata import harmonize_inventory_coordinates

        net = Network("SA")
        sta = Station("TEST", latitude=24.5000, longitude=39.5000, elevation=600.0)
        cha = Channel(
            code="BHZ",
            location_code="",
            latitude=24.5005,
            longitude=39.5005,
            elevation=605.0,
            depth=0.0
        )
        sta.channels.append(cha)
        net.stations.append(sta)
        inv = Inventory([net], source="test")

        harmonize_inventory_coordinates(inv)
        # Station coords should remain as they were
        self.assertAlmostEqual(float(sta.latitude), 24.5000, places=4)
        self.assertAlmostEqual(float(sta.longitude), 39.5000, places=4)
        self.assertAlmostEqual(float(sta.elevation), 600.0, places=1)


if __name__ == "__main__":
    unittest.main()

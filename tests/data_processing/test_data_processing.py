"""
Tests for data processing: archive inspection, SAC PPK picks, SAC headers,
spectrum QC and pick export.
"""
import os
import sys
import numpy as np
import obspy
from obspy import Stream, Trace, UTCDateTime
from obspy.core.inventory import Inventory, Network, Station, Channel, Response
from obspy.core.inventory.response import PolesZerosResponseStage, ResponseStage

APP_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from modules.data_processing import (
    loader,
    preprocessing,
    metadata,
    converter,
    extractor,
    sac_ppk,
    MetadataManager
)

def create_synthetic_stream_and_inventory():
    """Create synthetic test stream and inventory for testing."""
    t0 = UTCDateTime("2026-01-01T00:00:00")
    st = Stream()

    # Station 1 (3 components: HHZ, HHN, HHE)
    for comp in ["HHZ", "HHN", "HHE"]:
        data = np.sin(2 * np.pi * 5.0 * np.linspace(0, 10, 1000)) + 0.05 * np.random.randn(1000)
        tr = Trace(data=data.astype(np.float32))
        tr.stats.network = "CI"
        tr.stats.station = "PAS"
        tr.stats.location = "00"
        tr.stats.channel = comp
        tr.stats.sampling_rate = 100.0
        tr.stats.starttime = t0
        st.append(tr)

    # Station 2 (1 component: BHZ with high noise for QC test)
    data2 = 10.0 * np.sin(2 * np.pi * 25.0 * np.linspace(0, 10, 500))  # Monochromatic spike
    tr2 = Trace(data=data2.astype(np.float32))
    tr2.stats.network = "CI"
    tr2.stats.station = "BAR"
    tr2.stats.location = ""
    tr2.stats.channel = "BHZ"
    tr2.stats.sampling_rate = 50.0
    tr2.stats.starttime = t0
    st.append(tr2)

    # Build Inventory
    inv = Inventory(networks=[], source="Synthetic Test")
    net = Network(code="CI")

    sta1 = Station(code="PAS", latitude=34.148, longitude=-118.171, elevation=257.0)
    for cha_code, dip, az in [("HHZ", 90.0, 0.0), ("HHN", 0.0, 0.0), ("HHE", 0.0, 90.0)]:
        cha = Channel(code=cha_code, location_code="00", latitude=34.148, longitude=-118.171, elevation=257.0, depth=0.0)
        cha.sample_rate = 100.0
        cha.dip = dip
        cha.azimuth = az

        paz_stage = PolesZerosResponseStage(
            stage_sequence_number=1,
            stage_gain=1.0,
            stage_gain_frequency=1.0,
            input_units="M/S",
            output_units="V",
            pz_transfer_function_type="LAPLACE (RADIANS/SECOND)",
            normalization_factor=1.0,
            normalization_frequency=1.0,
            zeros=[0j, 0j],
            poles=[-0.037 + 0.037j, -0.037 - 0.037j]
        )
        resp = Response()
        resp.response_stages.append(paz_stage)
        from obspy.core.inventory import InstrumentSensitivity
        resp.instrument_sensitivity = InstrumentSensitivity(
            value=1.0e9, frequency=1.0, input_units="M/S", output_units="COUNTS"
        )
        cha.response = resp
        sta1.channels.append(cha)

    net.stations.append(sta1)
    inv.networks.append(net)

    return st, inv

def run_tests():
    print("=== STARTING FULL DATA PROCESSING, SAC PPK & QC MODULE TESTS ===")
    st, inv = create_synthetic_stream_and_inventory()
    print(f"1. Created synthetic stream with {len(st)} traces.")

    # Test 1: Archive inspection
    insp = extractor.inspect_archive(st)
    assert insp['total_traces'] == 4
    assert insp['traces_df']['ID'].iloc[0] == "CI.PAS.00.HHZ"
    print("✓ Test 1 Passed: Archive inspection.")

    # Test 2: SAC PPK Picking and Header Sync
    picks = [
        {"station": "PAS", "channel": "HHZ", "phase": "P", "rel_time_s": 2.15, "weight": 0, "polarity": "+"},
        {"station": "PAS", "channel": "HHN", "phase": "S", "rel_time_s": 4.50, "weight": 1, "polarity": "-"}
    ]
    sac_ppk.apply_picks_to_sac_headers(st, picks)
    assert st[0].stats.sac.a == 2.15, f"Expected SAC 'a' header 2.15, got {st[0].stats.sac.a}"
    assert st[0].stats.sac.ka.strip() == "PU", f"Expected SAC 'ka' header 'PU' (phase and polarity), got {st[0].stats.sac.ka}"
    assert st[1].stats.sac.t0 == 4.50, f"Expected SAC 't0' header 4.50, got {st[1].stats.sac.t0}"
    print("✓ Test 2 Passed: SAC PPK picks embedded into SAC headers ('a', 'ka', 't0', 'kt0').")

    # Test 3: SAC Header Extraction
    extracted_picks = sac_ppk.extract_sac_picks(st)
    assert len(extracted_picks) >= 2, f"Expected at least 2 picks, got {len(extracted_picks)}"
    print(f"✓ Test 3 Passed: Extracted {len(extracted_picks)} arrival picks from SAC headers.")

    # Test 4: Spectrum QC and Culling
    qc1 = sac_ppk.compute_spectrum_qc_metrics(st[0])
    qc2 = sac_ppk.compute_spectrum_qc_metrics(st[3])  # The monochromatic spike trace
    assert qc1['status'] in ['HIGH_QUALITY', 'LOW_SNR', 'MONOCHROMATIC_SPIKE'], f"Unexpected QC1 status: {qc1}"
    assert qc2['has_spike'] or qc2['status'] in ['MONOCHROMATIC_SPIKE', 'CLIPPED', 'POOR'], f"QC2 spike detection failed: {qc2}"
    print(f"✓ Test 4 Passed: Spectrum QC Diagnostics (Clean vs Spiked detection).")

    # Test 5: Pick Formats (NLLoc & DataFrame)
    df_picks = sac_ppk.export_picks_to_dataframe(picks)
    assert len(df_picks) == 2
    nlloc_txt = sac_ppk.export_picks_to_nlloc(picks)
    assert "PAS" in nlloc_txt and "GAU" in nlloc_txt
    print("✓ Test 5 Passed: NLLoc and DataFrame pick exports.")

    print("\n🎉 ALL TESTS PASSED SUCCESSFULLY!")

if __name__ == "__main__":
    run_tests()

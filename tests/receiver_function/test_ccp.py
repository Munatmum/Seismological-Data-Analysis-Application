"""
Unit tests for CCP migration and 3-D binning.

The behaviours that matter here are geometric: a conversion must be placed where it
happened rather than under the station, a depth outside the record must not contribute,
and a cell nobody illuminated must read as "no data" rather than as zero amplitude.

Run:  pytest tests/receiver_function/test_ccp.py -v
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from modules.receiver_function.core.ccp import (                                  # noqa: E402
    CCPParameters,
    build_ccp_volume,
    export_netcdf,
    geodetic_step,
    piercing_points,
)
from modules.receiver_function.core.models1d import EARTH_RADIUS_KM, load_model    # noqa: E402
from modules.receiver_function.core.synthetics import LayeredModel, synthetic_rf   # noqa: E402

DT = 0.05
NPTS = 1024
TSHIFT = 10.0


def _rf(h=35.0, rayp=0.06, gain=4.0):
    model = LayeredModel.single_crust(h, 6.3, 1.75)
    return synthetic_rf(model, rayp=rayp, dt=DT, npts=NPTS, tshift=TSHIFT,
                        gauss_a=2.5, conversion_gain=gain)


def _records(n=12, station_lat=17.6, station_lon=42.75, h=35.0):
    rng = np.random.default_rng(3)
    rayps = np.linspace(0.045, 0.078, n)
    bazs = np.linspace(0.0, 350.0, n)
    out = []
    for i, (p, baz) in enumerate(zip(rayps, bazs)):
        rf, time, _truth = _rf(h=h, rayp=float(p))
        out.append({"rf": rf, "time": time, "rayp": float(p), "baz": float(baz),
                    "station_lat": station_lat, "station_lon": station_lon,
                    "label": f"E{i}"})
    return out


# ===========================================================================
# Geodesy
# ===========================================================================

def test_zero_distance_returns_the_start_point():
    lat, lon = geodetic_step(17.6, 42.75, 123.0, 0.0)
    assert float(lat) == pytest.approx(17.6, abs=1e-9)
    assert float(lon) == pytest.approx(42.75, abs=1e-9)


def test_due_north_changes_only_latitude():
    lat, lon = geodetic_step(0.0, 0.0, 0.0, 111.1949)
    assert float(lat) == pytest.approx(1.0, abs=1e-3)
    assert float(lon) == pytest.approx(0.0, abs=1e-6)


def test_due_east_changes_only_longitude_on_the_equator():
    lat, lon = geodetic_step(0.0, 0.0, 90.0, 111.1949)
    assert float(lat) == pytest.approx(0.0, abs=1e-6)
    assert float(lon) == pytest.approx(1.0, abs=1e-3)


def test_longitude_wraps_across_the_antimeridian():
    _lat, lon = geodetic_step(0.0, 179.5, 90.0, 111.1949)
    assert -180.0 < float(lon) <= 180.0
    assert float(lon) < 0.0, "a step east of 179.5 must wrap to a negative longitude"


def test_distance_travelled_matches_the_request():
    lat, lon = geodetic_step(30.0, 10.0, 45.0, 200.0)
    phi1, phi2 = np.radians(30.0), np.radians(float(lat))
    dlam = np.radians(float(lon) - 10.0)
    central = np.arccos(np.clip(np.sin(phi1) * np.sin(phi2)
                                + np.cos(phi1) * np.cos(phi2) * np.cos(dlam), -1, 1))
    assert float(central * EARTH_RADIUS_KM) == pytest.approx(200.0, rel=1e-6)


def test_geodetic_step_broadcasts_over_distances():
    lat, lon = geodetic_step(17.6, 42.75, 90.0, np.array([0.0, 50.0, 100.0]))
    assert lat.shape == (3,) and lon.shape == (3,)
    assert np.all(np.diff(lon) > 0)


# ===========================================================================
# Piercing points
# ===========================================================================

def test_piercing_point_starts_at_the_station_and_moves_away():
    rf, time, _truth = _rf()
    depths = np.arange(0.0, 80.0, 2.0)
    point = piercing_points(rf, time, 0.06, 90.0, 17.6, 42.75, depths)

    assert float(point.latitude[0]) == pytest.approx(17.6, abs=1e-9)
    assert float(point.longitude[0]) == pytest.approx(42.75, abs=1e-9)
    assert np.all(np.diff(point.longitude) >= -1e-12), "must migrate steadily eastward"
    assert float(point.longitude[-1]) > 42.75


def test_piercing_offset_at_the_moho_matches_the_closed_form():
    """
    Offset is the closed-form integral of p / sqrt(1/Vs^2 - p^2) over the crust. For
    iasp91 (Vs = 3.36 to 20 km, 3.75 to 35 km) at p = 0.06 s/km that is 4.12 + 3.46 km.
    Checked against the analytic value rather than a guessed band, because the whole
    point of the correction is that the number is predictable.
    """
    model = load_model("iasp91")
    depths = np.arange(0.0, 60.0, 0.25)
    offsets = model.piercing_offsets(0.06, depths)
    at_moho = float(np.interp(35.0, depths, offsets))

    def leg(vs, thickness):
        return 0.06 / np.sqrt(1.0 / vs**2 - 0.06**2) * thickness

    expected = leg(3.360, 20.0) + leg(3.750, 15.0)
    assert at_moho == pytest.approx(expected, rel=2e-3), \
        f"offset at 35 km = {at_moho:.2f} km, closed form {expected:.2f} km"
    # Roughly 8 km: comparable to a 0.1 deg cell and to a typical bin radius, which is
    # why placing the conversion under the station smears a laterally varying interface.
    assert 5.0 < at_moho < 12.0


def test_piercing_offset_grows_with_ray_parameter():
    """Shallower incidence converts further from the station; a flat curve would mean
    the slowness term is being ignored."""
    model = load_model("iasp91")
    depths = np.arange(0.0, 40.0, 0.5)
    at_moho = [float(np.interp(35.0, depths, model.piercing_offsets(p, depths)))
               for p in (0.040, 0.055, 0.070, 0.085)]
    assert np.all(np.diff(at_moho) > 0.5), f"offsets {at_moho}"


def test_piercing_direction_follows_the_back_azimuth():
    rf, time, _truth = _rf()
    depths = np.arange(0.0, 60.0, 2.0)
    north = piercing_points(rf, time, 0.06, 0.0, 0.0, 0.0, depths)
    east = piercing_points(rf, time, 0.06, 90.0, 0.0, 0.0, depths)
    assert float(north.latitude[-1]) > 0.0 and abs(float(north.longitude[-1])) < 1e-6
    assert float(east.longitude[-1]) > 0.0 and abs(float(east.latitude[-1])) < 1e-6


def test_depths_outside_the_record_are_nan_not_zero():
    """
    Distinguishing "no data" from "zero amplitude" is what keeps the bottom of a section
    from filling with a bright artefact.
    """
    rf, time, _truth = _rf()
    deep = np.array([0.0, 35.0, 5000.0])
    point = piercing_points(rf, time, 0.06, 0.0, 0.0, 0.0, deep)
    assert np.isfinite(point.amplitude[1])
    assert np.isnan(point.amplitude[2])


def test_amplitude_at_the_moho_depth_is_the_conversion():
    """Migration must land the Ps pulse at the depth that produced it."""
    rf, time, _truth = _rf(h=35.0, gain=6.0)
    depths = np.arange(0.0, 70.0, 0.5)
    point = piercing_points(rf, time, 0.06, 0.0, 0.0, 0.0, depths,
                            model=load_model("iasp91"))
    band = (depths > 20.0) & (depths < 55.0)
    peak_depth = float(depths[band][int(np.argmax(point.amplitude[band]))])
    # iasp91 is not the synthetic's own velocity structure, so a few km of offset is
    # model error rather than a migration bug.
    assert peak_depth == pytest.approx(35.0, abs=6.0), f"peak at {peak_depth:.1f} km"


def test_length_mismatch_raises():
    rf, time, _truth = _rf()
    with pytest.raises(ValueError, match="samples but"):
        piercing_points(rf[:-4], time, 0.06, 0.0, 0.0, 0.0, np.arange(0.0, 40.0, 2.0))


# ===========================================================================
# Volume assembly
# ===========================================================================

def _params(**kw) -> CCPParameters:
    base = dict(depth_max=70.0, depth_step=2.0, lat_step=0.1, lon_step=0.1,
                bin_radius_km=40.0, min_hits=1)
    base.update(kw)
    return CCPParameters(**base)


def test_volume_has_consistent_shapes():
    volume = build_ccp_volume(_records(), _params())
    assert volume.amplitude.shape == (volume.latitude.size, volume.longitude.size,
                                      volume.depth.size)
    assert volume.hits.shape == volume.amplitude.shape
    assert volume.n_traces == 12


def test_volume_records_illumination_and_masks_empty_cells():
    volume = build_ccp_volume(_records(), _params(min_hits=3))
    masked = volume.masked_amplitude()
    assert np.any(np.isnan(masked)), "some cells should be under-illuminated"
    assert np.all(np.isfinite(masked[volume.hits >= 3]))
    assert 0.0 < volume.illuminated_fraction <= 1.0


def test_records_without_geometry_are_skipped_and_reported():
    records = _records(n=6)
    records[0]["rayp"] = None
    records[1]["station_lat"] = None
    volume = build_ccp_volume(records, _params())
    assert volume.n_traces == 4
    assert any("skipped" in w for w in volume.warnings)


def test_all_records_lacking_geometry_raises():
    records = _records(n=3)
    for record in records:
        record["baz"] = None
    with pytest.raises(ValueError, match="usable geometry"):
        build_ccp_volume(records, _params())


def test_empty_input_raises():
    with pytest.raises(ValueError, match="at least one receiver function"):
        build_ccp_volume([], _params())


def test_invalid_parameters_raise():
    for bad in (dict(depth_min=50.0, depth_max=10.0), dict(lat_step=0.0),
                dict(bin_radius_km=0.0), dict(min_hits=0)):
        with pytest.raises(ValueError):
            _params(**bad).validate()


def test_sparse_volume_warns_that_it_is_mostly_empty():
    """A nearly empty volume must say so rather than looking like a null result."""
    volume = build_ccp_volume(_records(n=3), _params(bin_radius_km=1.0, lat_step=0.02,
                                                    lon_step=0.02, min_hits=3))
    assert any("mostly empty" in w for w in volume.warnings)


def test_depth_section_shapes_and_selection():
    volume = build_ccp_volume(_records(), _params())
    axis, section = volume.depth_section(along="latitude")
    assert section.shape == (axis.size, volume.depth.size)
    axis2, section2 = volume.depth_section(along="longitude")
    assert section2.shape == (axis2.size, volume.depth.size)
    with pytest.raises(ValueError, match="latitude"):
        volume.depth_section(along="sideways")


def test_depth_of_extremum_finds_the_moho_band():
    volume = build_ccp_volume(_records(h=35.0), _params(min_hits=1))
    depths = volume.depth_of_extremum(depth_window=(20.0, 60.0))
    finite = depths[np.isfinite(depths)]
    assert finite.size > 0
    assert 20.0 <= float(np.median(finite)) <= 60.0


def test_depth_of_extremum_rejects_an_empty_window():
    volume = build_ccp_volume(_records(), _params(depth_max=40.0))
    with pytest.raises(ValueError, match="no depths inside"):
        volume.depth_of_extremum(depth_window=(500.0, 600.0))


def test_inverse_distance_weighting_changes_the_result():
    records = _records()
    boxcar = build_ccp_volume(records, _params(distance_weight_power=0.0))
    weighted = build_ccp_volume(records, _params(distance_weight_power=2.0))
    assert not np.allclose(np.nan_to_num(boxcar.amplitude),
                           np.nan_to_num(weighted.amplitude))


# ===========================================================================
# Export
# ===========================================================================

def test_export_writes_a_readable_file(tmp_path):
    volume = build_ccp_volume(_records(n=6), _params())
    path = export_netcdf(volume, str(tmp_path / "vol.nc"))
    assert os.path.exists(path)
    assert os.path.getsize(path) > 0
    # netCDF when a writer is present, .npz otherwise -- either is acceptable, but the
    # returned path must say which was actually written.
    assert path.endswith(".nc") or path.endswith(".npz")


def test_exported_arrays_round_trip_when_the_npz_fallback_is_used(tmp_path):
    volume = build_ccp_volume(_records(n=6), _params())
    path = export_netcdf(volume, str(tmp_path / "vol.nc"))
    if path.endswith(".npz"):
        loaded = np.load(path)
        assert loaded["amplitude"].shape == volume.amplitude.shape
        assert np.array_equal(loaded["hits"], volume.hits)

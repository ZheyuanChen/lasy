# -*- coding: utf-8 -*-
"""Tests of the EPOCH raw-binary exporter (lasy/utils/epoch_helper.py),
covering both lasy geometries (xyt, rt) and both EPOCH dimensionalities
(ndim_out = 2, 3).

The physics-level cross-check is rt-vs-xyt consistency: the SAME
cylindrically-symmetric Gaussian, constructed in both geometries and
propagated the same distance, must export to matching amplitude/phase
files (up to the rt path's radial-interpolation error).
"""

import numpy as np
import pytest

from lasy.laser import Laser
from lasy.profiles.gaussian_profile import GaussianProfile

WAVELENGTH = 0.8e-6
W0 = 5.0e-6
TAU = 30.0e-15 / np.sqrt(2.0 * np.log(2.0))
T_PEAK = 60.0e-15
T_LO, T_HI = 0.0, 120.0e-15
N_T = 48
N_R = 60
R_MAX = 4 * W0
PROP = -20.0e-6  # focus -> upstream boundary, a fraction of z_R (98 um)


def make_laser(dim):
    profile = GaussianProfile(WAVELENGTH, (1, 0), 1.0, W0, TAU, T_PEAK)
    if dim == "rt":
        laser = Laser(dim="rt", lo=(0, T_LO), hi=(R_MAX, T_HI),
                      npoints=(N_R, N_T), profile=profile)
    else:
        laser = Laser(dim="xyt", lo=(-R_MAX, -R_MAX, T_LO),
                      hi=(R_MAX, R_MAX, T_HI),
                      npoints=(2 * N_R, 2 * N_R, N_T), profile=profile)
    laser.propagate(PROP)
    return laser


def read_export(tmp_path, prefix, shape):
    amp = np.fromfile(tmp_path / f"{prefix}_amplitude.dat").reshape(shape)
    phase = np.fromfile(tmp_path / f"{prefix}_phase.dat").reshape(shape)
    meta = (tmp_path / f"{prefix}_metadata.txt").read_text()
    return amp, phase, meta


@pytest.fixture(scope="module")
def rt_laser():
    return make_laser("rt")


@pytest.fixture(scope="module")
def xyt_laser():
    return make_laser("xyt")


def test_xyt_3d_export(tmp_path, xyt_laser):
    xyt_laser.write_to_file(file_prefix="x3", file_format="epoch",
                            write_dir=str(tmp_path))
    amp, phase, meta = read_export(tmp_path, "x3", (N_T, 2 * N_R, 2 * N_R))
    assert np.isclose(amp.max(), 1.0)
    assert amp.min() >= 0.0
    # peak phase = +pi/2 exactly (carrier_phase_ref = 0)
    assert np.isclose(phase.flat[np.argmax(amp)], 0.5 * np.pi)
    assert f"n_tr1 = {2 * N_R}" in meta and f"n_t_points = {N_T}" in meta
    assert "source_geometry = xyt" in meta


def test_rt_2d_export_mirror_symmetric(tmp_path, rt_laser):
    rt_laser.write_to_file(file_prefix="r2", file_format="epoch2d",
                           write_dir=str(tmp_path))
    amp, phase, meta = read_export(tmp_path, "r2", (N_T, 2 * N_R))
    # r -> |y| construction must be even in the transverse axis (up to
    # the last-ulp asymmetry of linspace's negative vs positive halves)
    assert np.allclose(amp, amp[:, ::-1], atol=1e-9)
    assert np.allclose(phase * amp, (phase * amp)[:, ::-1], atol=1e-6)
    assert np.isclose(amp.max(), 1.0)
    # phi_ref is taken exactly on-axis in rt space, but the even-count
    # Cartesian axis has no r=0 sample -- the file's peak sample sits half
    # a cell off-axis, hence the loose (but still sub-mrad) tolerance.
    assert np.isclose(phase.flat[np.argmax(amp)], 0.5 * np.pi, atol=1e-3)
    # defaults: 2*n_r points spanning [-r_max, r_max]
    assert f"n_y = {2 * N_R}" in meta
    assert f"y_max = {R_MAX:.15e}" in meta
    assert "source_geometry = rt" in meta


def test_rt_3d_export_circular_symmetric(tmp_path, rt_laser):
    rt_laser.write_to_file(file_prefix="r3", file_format="epoch",
                           write_dir=str(tmp_path))
    amp, phase, _ = read_export(tmp_path, "r3", (N_T, 2 * N_R, 2 * N_R))
    kt = N_T // 2
    # (n_t, n_y, n_x) on a square grid: x<->y swap is a 90-degree rotation,
    # so a circularly-symmetric field must be transpose-invariant
    assert np.allclose(amp[kt], amp[kt].T, atol=1e-12)
    assert np.allclose(phase[kt] * amp[kt], (phase[kt] * amp[kt]).T,
                       atol=1e-9)
    # square-grid corners lie beyond r_max -> zero-filled amplitude
    assert amp[kt, 0, 0] == 0.0 and amp[kt, -1, -1] == 0.0


def test_rt_vs_xyt_consistency(tmp_path, rt_laser, xyt_laser):
    """Same beam, both geometries: exported 2D files must agree."""
    rt_laser.write_to_file(file_prefix="crt", file_format="epoch2d",
                           write_dir=str(tmp_path))
    # slice the xyt beam through its axis to match the rt through-axis cut
    xyt_laser.write_to_file(file_prefix="cxy", file_format="epoch2d",
                            write_dir=str(tmp_path), slice_coord=0.0)
    amp_rt, ph_rt, _ = read_export(tmp_path, "crt", (N_T, 2 * N_R))
    amp_xy, ph_xy, _ = read_export(tmp_path, "cxy", (N_T, 2 * N_R))
    # xyt's even-count axis has no exact y=0 sample, so its through-axis
    # slice sits half a cell off-axis, plus each geometry propagates with
    # its own spectral method -- tolerate a small amplitude-weighted error.
    assert np.max(np.abs(amp_rt - amp_xy)) < 0.02
    dphi = (ph_rt - ph_xy) * amp_rt
    assert np.max(np.abs(dphi)) < 0.05


def test_rt_transverse_overrides(tmp_path, rt_laser):
    npts, half = 150, 2 * W0
    rt_laser.write_to_file(file_prefix="ov", file_format="epoch2d",
                           write_dir=str(tmp_path),
                           transverse_points=npts, transverse_extent=half)
    amp, _, meta = read_export(tmp_path, "ov", (N_T, npts))
    assert f"n_y = {npts}" in meta
    assert f"y_max = {half:.15e}" in meta
    # cropped at 2*w(x_bnd) > w0: edge amplitude small but non-zero
    assert 0.0 < amp[N_T // 2, 0] < 0.5


def test_rt_carrier_phase_ref(tmp_path, rt_laser):
    ref = -0.37
    rt_laser.write_to_file(file_prefix="cp", file_format="epoch2d",
                           write_dir=str(tmp_path), carrier_phase_ref=ref)
    amp, phase, _ = read_export(tmp_path, "cp", (N_T, 2 * N_R))
    # same half-cell-off-axis tolerance as the mirror-symmetry test
    assert np.isclose(phase.flat[np.argmax(amp)], 0.5 * np.pi + ref,
                      atol=1e-3)


def test_rt_higher_modes_rejected(tmp_path):
    profile = GaussianProfile(WAVELENGTH, (1, 0), 1.0, W0, TAU, T_PEAK)
    laser = Laser(dim="rt", lo=(0, T_LO), hi=(R_MAX, T_HI),
                  npoints=(N_R, N_T), profile=profile,
                  n_azimuthal_modes=2)
    field = laser.grid.get_temporal_field()
    field[1] = 1e-3  # inject azimuthal structure the format can't hold
    laser.grid.set_temporal_field(field)
    with pytest.raises(NotImplementedError, match="azimuthal"):
        laser.write_to_file(file_prefix="hm", file_format="epoch",
                            write_dir=str(tmp_path))

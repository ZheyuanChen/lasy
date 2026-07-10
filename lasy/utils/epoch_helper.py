import os
import warnings
import numpy as np
from lasy.backend import to_cpu


def _seam_free_phase(E_cplx, amplitude):
    """Return the unwrapped envelope phase of ``E_cplx`` with no 2*pi wrap
    seams anywhere the amplitude is non-negligible.

    np.angle wraps to (-pi, pi]; EPOCH bilinearly interpolates the phase
    matrix onto its boundary grid, so wrap seams would corrupt the
    interpolated values. The phase must therefore be unwrapped -- but
    naively chaining np.unwrap along every axis is path-dependent: the
    transverse passes route through low-amplitude regions where the
    envelope phase is numerical noise, pick up spurious 2*pi branches
    there, and drag them back into the pulse (re-breaking temporal
    continuity). Instead:
      1. unwrap along t only, so every transverse column is smooth in time;
      2. build a seam-free transverse reference at the temporal peak, with
         unwrap paths that run through the beam core (for 3D: along x at
         the peak's y row, then along y anchored to that row; for 2D: a
         single unwrap along the transverse axis);
      3. shift each column by the exact multiple of 2*pi that matches it
         to that reference -- constant in t, so step 1's temporal
         smoothness is preserved.

    ``E_cplx``/``amplitude`` are (n_x, n_y, n_t) for 3D or
    (n_transverse, n_t) for 2D; time is always the last axis.
    """
    two_pi = 2.0 * np.pi
    phase = np.unwrap(np.angle(E_cplx), axis=-1)
    peak_idx = np.unravel_index(np.argmax(amplitude), amplitude.shape)

    if E_cplx.ndim == 3:
        i_pk, j_pk, k_pk = peak_idx
        slice_wrapped = np.angle(E_cplx[:, :, k_pk])
        row_aligned = np.unwrap(slice_wrapped[:, j_pk])      # along x at y_pk
        ref = np.unwrap(slice_wrapped, axis=1)               # along y, per x
        ref += (row_aligned - ref[:, j_pk])[:, None]
        branch_offsets = two_pi * np.round((ref - phase[:, :, k_pk]) / two_pi)
        phase += branch_offsets[:, :, None]
    else:
        k_pk = peak_idx[-1]
        ref = np.unwrap(np.angle(E_cplx[:, k_pk]))           # along transverse
        branch_offsets = two_pi * np.round((ref - phase[:, k_pk]) / two_pi)
        phase += branch_offsets[:, None]

    return phase, peak_idx


def write_to_epoch_file(dim, write_dir, file_prefix, grid, lambda0=None,
                        ndim_out=3, slice_coord=0.0, carrier_phase_ref=0.0):
    """
    Exports the laser envelope to raw binary files compatible with EPOCH's
    custom profile injection block.

    Conventions (must match the EPOCH-side reader, see load_phase_profile
    in custom_laser.f90):

      lasy : E_phys = Re[E_env * exp(-i w0 t)] = |E_env| * cos(w0 t - phi),
             where phi = angle(E_env)
      EPOCH: E_phys = amp * profile * sin(w0 t + phase), carrier generated
             internally, phase consumed as-is in radians

      =>  profile = |E_env| / max|E_env|   (normalised to [0, 1])
          phase   = -(phi - phi_ref) + pi/2 + carrier_phase_ref

    phi_ref is the envelope phase at the amplitude peak (on-axis, t_peak).
    Referencing to it removes the arbitrary global phase ("piston") that
    lasy's angular-spectrum propagator adds to the envelope; the absolute
    carrier-envelope phase is then set by ``carrier_phase_ref``.

    The peak field max|E_env| (in V/m) is reported so it can be used for
    the deck's `amp` parameter -- it is NOT stored in the binary files,
    which are headerless by EPOCH's convention.

    Parameters beyond the standard lasy ones:

    ndim_out : int (optional)
        3 (default) writes the full (n_t, n_y, n_x) C-order array for
        epoch3d's spatiotemporal path (Fortran (n_tr1, n_tr2, n_t), tr1
        fastest-varying). 2 slices the envelope at lasy-y nearest to
        ``slice_coord`` and writes (n_t, n_x) C-order for epoch2d's
        spatiotemporal path (Fortran (n_transverse, n_t), transverse
        fastest) -- the retained lasy x axis maps to EPOCH2d's transverse
        y axis. Note the slice is one plane of a 3D beam: EPOCH2d will
        propagate it with 2D (slab) physics, so downstream evolution
        differs from lasy's 3D prediction by the usual sqrt(w0/w) vs w0/w
        amplitude scaling and half-vs-full Gouy phase.

    slice_coord : float (optional)
        Only used for ndim_out=2: the lasy y coordinate (metres) to slice
        at. The nearest grid plane is used and recorded in the metadata.

    carrier_phase_ref : float (optional)
        Constant added to the stored phase (radians). The deck's own
        `phase` expression is ignored when use_phase_from_file = T, so any
        carrier-envelope reference the run needs (e.g. a Gouy-phase pin to
        match a native-deck comparison run) must be baked into the file
        here. Default 0 leaves the phase at the amplitude peak exactly
        +pi/2.
    """
    if dim == "rt":
        raise NotImplementedError(
            "EPOCH raw binary injection requires a Cartesian grid. "
            "Please use lasy's to_cartesian() method before exporting."
        )
    elif dim != "xyt":
        # lasy currently only defines "xyt" and "rt"; anything else means
        # the library has grown a new geometry this exporter predates.
        warnings.warn(f"Unusual grid dimension {dim}. Ensure the "
                      "output array shape matches EPOCH's expectations.")

    if ndim_out not in (2, 3):
        raise ValueError(f"ndim_out must be 2 or 3, got {ndim_out}")

    # Ensure output directory exists
    os.makedirs(write_dir, exist_ok=True)

    # File paths
    amplitude_file = os.path.join(write_dir, f"{file_prefix}_amplitude.dat")
    phase_file = os.path.join(write_dir, f"{file_prefix}_phase.dat")
    metadata_file = os.path.join(write_dir, f"{file_prefix}_metadata.txt")

    # Extract the complex envelope and move to CPU if using cupy backend.
    # get_temporal_field() re-syncs from the spectral representation if a
    # propagate() left the temporal field stale, and returns a copy.
    E_cplx = to_cpu(grid.get_temporal_field())

    if ndim_out == 2:
        # Slice one lasy-y plane out of the (n_x, n_y, n_t) envelope for
        # epoch2d. Normalisation and phase referencing all happen on the
        # slice, so the 2D files are self-consistent regardless of where
        # the 3D global peak sits.
        y_axis = np.real(np.asarray(grid.axes[1]))
        j_slice = int(np.argmin(np.abs(y_axis - slice_coord)))
        slice_actual = float(y_axis[j_slice])
        E_cplx = E_cplx[:, j_slice, :]

    # Calculate Amplitude and normalize to [0, 1] for EPOCH
    amplitude = np.abs(E_cplx)
    max_amp = np.max(amplitude)
    if max_amp > 0:
        amplitude = amplitude / max_amp

    # Calculate Phase and Reference (seam-free unwrap; see helper above)
    phase_lasy, peak_idx = _seam_free_phase(E_cplx, amplitude)

    # Find phi_ref (on-axis phase at peak time/intensity)
    phi_ref = phase_lasy[peak_idx]

    # Convert phase to EPOCH convention. The +pi/2 carrier offset turns
    # lasy's cos carrier into EPOCH's sin carrier: sin(x + pi/2) = cos(x).
    carrier_phase_offset = 0.5 * np.pi
    phase_epoch = (-(phase_lasy - phi_ref) + carrier_phase_offset
                   + carrier_phase_ref)

    # lasy's 'xyt' grid is (n_x, n_y, n_t); the 2D slice is (n_x, n_t).
    # EPOCH reads Fortran column-major with the transverse axis (tr1 in
    # 3D) fastest-varying and time slowest, so the C-order layout must be
    # (n_t, n_y, n_x) in 3D and (n_t, n_x) in 2D.
    if ndim_out == 3:
        amplitude = np.transpose(amplitude, (2, 1, 0))
        phase_epoch = np.transpose(phase_epoch, (2, 1, 0))
    else:
        amplitude = np.transpose(amplitude, (1, 0))
        phase_epoch = np.transpose(phase_epoch, (1, 0))

    # Ensure C-contiguous arrays for Fortran column-major output via .tofile()
    amp_out = np.ascontiguousarray(amplitude, dtype=np.float64)
    phase_out = np.ascontiguousarray(phase_epoch, dtype=np.float64)

    # Write to raw binary
    amp_out.tofile(amplitude_file)
    phase_out.tofile(phase_file)

    # The binary files are headerless, so everything the input deck needs
    # to declare (point counts, extents, peak field for `amp`) is written
    # to a small sidecar text file and echoed to stdout. The deck fragment
    # uses the exact element names accepted by the epoch2d/epoch3d deck
    # parsers (deck_laser_block.f90).
    n_x, n_y, n_t = grid.npoints
    metadata_lines = [
        f"peak_field_V_per_m = {max_amp:.15e}   (use for deck 'amp')",
        f"carrier_phase_ref = {carrier_phase_ref:.15e}",
    ]
    if lambda0 is not None:
        metadata_lines.append(f"lambda0 = {lambda0:.15e}")
    if ndim_out == 3:
        metadata_lines += [
            "# epoch3d deck fragment:",
            f"n_tr1 = {n_x}   (lasy x, fastest-varying on disk)",
            f"n_tr2 = {n_y}   (lasy y)",
            f"n_t_points = {n_t}   (slowest-varying on disk)",
            f"tr1_min = {grid.lo[0]:.15e}",
            f"tr1_max = {grid.hi[0]:.15e}",
            f"tr2_min = {grid.lo[1]:.15e}",
            f"tr2_max = {grid.hi[1]:.15e}",
            f"t_start = {grid.lo[2]:.15e}",
            f"t_end = {grid.hi[2]:.15e}",
        ]
    else:
        metadata_lines += [
            f"slice_coord_actual = {slice_actual:.15e}   (lasy y of slice)",
            "# epoch2d deck fragment (lasy x -> EPOCH transverse y):",
            f"n_y = {n_x}   (transverse, fastest-varying on disk)",
            f"n_t_points = {n_t}   (slowest-varying on disk)",
            f"y_min = {grid.lo[0]:.15e}",
            f"y_max = {grid.hi[0]:.15e}",
            f"t_start = {grid.lo[2]:.15e}",
            f"t_end = {grid.hi[2]:.15e}",
        ]
    with open(metadata_file, "w") as f:
        f.write("\n".join(metadata_lines) + "\n")

    print(f"EPOCH profiles exported to {write_dir}:")
    print(f" -> Amplitude: {amplitude_file}")
    print(f" -> Phase:     {phase_file}")
    print(f" -> Metadata:  {metadata_file}")
    for line in metadata_lines:
        print(f"    {line}")

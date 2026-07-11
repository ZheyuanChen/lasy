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
    (n_transverse, n_t) for 2D; time is always the last axis. The 2D
    branch is also used for an rt-geometry (n_r, n_t) mode-0 envelope:
    there the transverse unwrap path starts at index 0 = the beam axis,
    i.e. it runs from the core outward, exactly the path this scheme
    wants.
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


def _rt_to_cartesian(grid, ndim_out, transverse_points, transverse_extent):
    """Resample an rt-geometry (cylindrically symmetric) envelope onto the
    Cartesian transverse grid EPOCH's file-injection path needs.

    Returns ``(amplitude, phase_lasy, phi_ref, half, npts)`` where
    ``amplitude``/``phase_lasy`` are laid out exactly like the xyt path's
    arrays pre-transpose -- (n_x, n_y, n_t) for ndim_out=3, or
    (n_transverse, n_t) for ndim_out=2 -- so the two geometries share all
    downstream normalisation/convention/file-layout code.

    Method (validated in this project's EPOCH test campaigns before being
    folded into the exporter): interpolate the AMPLITUDE and the
    seam-free-UNWRAPPED PHASE separately (linear, in (r, t)), evaluating
    at r = |y| (2D) or r = sqrt(x^2 + y^2) (3D). Interpolating the complex
    field instead would average across the carrier-scale phase curvature
    of a tightly focused beam and dent the amplitude; interpolating a
    still-wrapped phase would smear its 2*pi seams. Because the unwrap
    happens in (r, t) -- where the transverse unwrap path runs from the
    beam axis outward -- the resampled Cartesian phase is seam-free by
    construction (it is even in r and continuous in t).

    The piston reference phi_ref is taken in rt space at the envelope
    peak (exactly on axis), NOT on the resampled grid: an even-count
    Cartesian axis has no r=0 sample, and the interpolated peak can shift
    by a cell, so referencing before resampling is both exact and
    resolution-independent.

    Points outside the stored radial extent get amplitude 0 (and phase 0:
    physically meaningless there, harmless because EPOCH multiplies by the
    amplitude) -- relevant for the corners of the 3D square grid, which
    always lie beyond r_max, and for any transverse_extent > r_max.
    """
    from scipy.interpolate import RegularGridInterpolator

    field = to_cpu(grid.get_temporal_field())
    # rt fields are stored per azimuthal mode, shape (2*n_modes-1, n_r, n_t).
    # Only the cylindrically-symmetric m=0 component is supported: EPOCH's
    # injection files are real amplitude/phase pairs for a single carrier,
    # while m != 0 modes carry exp(-i*m*theta) azimuthal structure that has
    # no representation in that format.
    if field.shape[0] > 1:
        nontrivial = [m for m in range(1, field.shape[0])
                      if np.any(field[m] != 0)]
        if nontrivial:
            raise NotImplementedError(
                "EPOCH export of rt grids is only implemented for "
                "cylindrically-symmetric envelopes (azimuthal mode m=0); "
                f"this grid has non-zero higher modes {nontrivial}."
            )
    env = field[0]                                   # (n_r, n_t)
    r_axis = np.real(np.asarray(grid.axes[0]))
    t_axis = np.real(np.asarray(grid.axes[1]))
    n_r = env.shape[0]

    amp_rt = np.abs(env)
    phase_rt, peak_idx_rt = _seam_free_phase(env, amp_rt)
    phi_ref = phase_rt[peak_idx_rt]

    half = float(transverse_extent) if transverse_extent is not None \
        else float(r_axis[-1])
    npts = int(transverse_points) if transverse_points is not None \
        else 2 * n_r

    amp_i = RegularGridInterpolator((r_axis, t_axis), amp_rt,
                                    bounds_error=False, fill_value=0.0)
    ph_i = RegularGridInterpolator((r_axis, t_axis), phase_rt,
                                   bounds_error=False, fill_value=0.0)
    tr = np.linspace(-half, half, npts)

    if ndim_out == 2:
        # (n_transverse, n_t), matching the xyt 2D slice layout.
        Rg, Tg = np.meshgrid(np.abs(tr), t_axis, indexing="ij")
        amplitude = amp_i((Rg, Tg))
        phase_lasy = ph_i((Rg, Tg))
    else:
        # (n_x, n_y, n_t), matching the xyt 3D layout. Filled one time
        # step at a time: full (npts, npts, n_t) query points would
        # transiently triple the (already large) output memory footprint.
        X2, Y2 = np.meshgrid(tr, tr, indexing="ij")
        Rg2 = np.sqrt(X2 ** 2 + Y2 ** 2)
        amplitude = np.empty((npts, npts, t_axis.size))
        phase_lasy = np.empty((npts, npts, t_axis.size))
        for it, t in enumerate(t_axis):
            Tg2 = np.full_like(Rg2, t)
            amplitude[:, :, it] = amp_i((Rg2, Tg2))
            phase_lasy[:, :, it] = ph_i((Rg2, Tg2))

    return amplitude, phase_lasy, phi_ref, half, npts


def write_to_epoch_file(dim, write_dir, file_prefix, grid, lambda0=None,
                        ndim_out=3, slice_coord=0.0, carrier_phase_ref=0.0,
                        transverse_points=None, transverse_extent=None):
    """
    Exports the laser envelope to raw binary files compatible with EPOCH's
    custom profile injection block.

    Both lasy geometries are supported, for both EPOCH dimensionalities:

      dim="xyt" : the stored Cartesian grid is written as-is (ndim_out=3)
                  or sliced at one lasy-y plane (ndim_out=2).
      dim="rt"  : the cylindrically-symmetric (azimuthal mode m=0)
                  envelope is resampled onto a Cartesian transverse grid
                  inside the exporter -- r = |y| for ndim_out=2,
                  r = sqrt(x^2 + y^2) for ndim_out=3 (see
                  ``_rt_to_cartesian``). Grids with non-zero higher
                  azimuthal modes are rejected: EPOCH's amplitude/phase
                  file pair cannot represent exp(-i*m*theta) structure.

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
        fastest-varying). 2 writes (n_t, n_transverse) C-order for
        epoch2d's spatiotemporal path (Fortran (n_transverse, n_t),
        transverse fastest). For dim="xyt" the 2D transverse axis is the
        retained lasy x axis of the slice at lasy-y nearest to
        ``slice_coord``; for dim="rt" it is the mirrored radial axis.
        Note either way the 2D file is one plane of a 3D beam: EPOCH2d
        will propagate it with 2D (slab) physics, so downstream evolution
        differs from lasy's 3D prediction by the usual sqrt(w0/w) vs w0/w
        amplitude scaling and half-vs-full Gouy phase.

    slice_coord : float (optional)
        Only used for dim="xyt" with ndim_out=2: the lasy y coordinate
        (metres) to slice at. The nearest grid plane is used and recorded
        in the metadata. (dim="rt" slices through the axis by symmetry.)

    carrier_phase_ref : float (optional)
        Constant added to the stored phase (radians). The deck's own
        `phase` expression is ignored when use_phase_from_file = T, so any
        carrier-envelope reference the run needs (e.g. a Gouy-phase pin to
        match a native-deck comparison run) must be baked into the file
        here. Default 0 leaves the phase at the amplitude peak exactly
        +pi/2.

    transverse_points : int (optional)
        Only used for dim="rt": number of points of the Cartesian
        transverse output axis (each axis, for ndim_out=3). Default
        2 * n_r, mirroring the stored radial resolution. Tightly focused
        beams may need substantially more radial points than a loose-focus
        rule of thumb suggests -- keep the output comparable to (or finer
        than) the EPOCH boundary grid it will be interpolated onto.

    transverse_extent : float (optional)
        Only used for dim="rt": half-width (metres) of the Cartesian
        transverse output axis, i.e. the axis spans [-extent, +extent].
        Default r_max, the full stored radial extent. A smaller value
        crops the (usually padded) radial tail; a larger one zero-fills.
    """
    if dim not in ("xyt", "rt"):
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

    slice_actual = None
    if dim == "rt":
        # Cylindrically-symmetric envelope: resample onto Cartesian inside
        # the exporter. Arrays come back in the xyt path's pre-transpose
        # layout, phase already seam-free-unwrapped and phi_ref already
        # taken (exactly on axis, in rt space -- see helper docstring).
        amplitude, phase_lasy, phi_ref, rt_half, rt_npts = _rt_to_cartesian(
            grid, ndim_out, transverse_points, transverse_extent)
        max_amp = np.max(amplitude)
        if max_amp > 0:
            amplitude = amplitude / max_amp
    else:
        # Extract the complex envelope and move to CPU if using cupy
        # backend. get_temporal_field() re-syncs from the spectral
        # representation if a propagate() left the temporal field stale,
        # and returns a copy.
        E_cplx = to_cpu(grid.get_temporal_field())

        if ndim_out == 2:
            # Slice one lasy-y plane out of the (n_x, n_y, n_t) envelope
            # for epoch2d. Normalisation and phase referencing all happen
            # on the slice, so the 2D files are self-consistent regardless
            # of where the 3D global peak sits.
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

    # The in-memory layout is (n_x, n_y, n_t) in 3D, (n_transverse, n_t)
    # in 2D (both geometries -- the rt path resamples into this layout).
    # EPOCH reads Fortran column-major with the transverse axis (tr1 in
    # 3D) fastest-varying and time slowest, so the C-order layout must be
    # (n_t, n_y, n_x) in 3D and (n_t, n_transverse) in 2D.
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
    if dim == "rt":
        n_t = grid.npoints[-1]
        tr_lo, tr_hi, n_tr = -rt_half, rt_half, rt_npts
    else:
        n_x, n_y, n_t = grid.npoints
        tr_lo, tr_hi, n_tr = grid.lo[0], grid.hi[0], n_x
    t_lo, t_hi = grid.lo[-1], grid.hi[-1]

    metadata_lines = [
        f"peak_field_V_per_m = {max_amp:.15e}   (use for deck 'amp')",
        f"carrier_phase_ref = {carrier_phase_ref:.15e}",
        f"source_geometry = {dim}",
    ]
    if lambda0 is not None:
        metadata_lines.append(f"lambda0 = {lambda0:.15e}")
    if ndim_out == 3:
        if dim == "rt":
            tr2_lo, tr2_hi, n_tr2 = tr_lo, tr_hi, n_tr
        else:
            tr2_lo, tr2_hi, n_tr2 = grid.lo[1], grid.hi[1], n_y
        metadata_lines += [
            "# epoch3d deck fragment:",
            f"n_tr1 = {n_tr}   "
            "(lasy x / Cartesian-resampled r, fastest-varying on disk)",
            f"n_tr2 = {n_tr2}   (lasy y / Cartesian-resampled r)",
            f"n_t_points = {n_t}   (slowest-varying on disk)",
            f"tr1_min = {tr_lo:.15e}",
            f"tr1_max = {tr_hi:.15e}",
            f"tr2_min = {tr2_lo:.15e}",
            f"tr2_max = {tr2_hi:.15e}",
            f"t_start = {t_lo:.15e}",
            f"t_end = {t_hi:.15e}",
        ]
    else:
        if dim == "rt":
            metadata_lines.append(
                "slice = through-axis by symmetry (r -> |y| mirror)")
        else:
            metadata_lines.append(
                f"slice_coord_actual = {slice_actual:.15e}   (lasy y of slice)")
        metadata_lines += [
            "# epoch2d deck fragment (transverse axis -> EPOCH y):",
            f"n_y = {n_tr}   (transverse, fastest-varying on disk)",
            f"n_t_points = {n_t}   (slowest-varying on disk)",
            f"y_min = {tr_lo:.15e}",
            f"y_max = {tr_hi:.15e}",
            f"t_start = {t_lo:.15e}",
            f"t_end = {t_hi:.15e}",
        ]
    with open(metadata_file, "w") as f:
        f.write("\n".join(metadata_lines) + "\n")

    print(f"EPOCH profiles exported to {write_dir}:")
    print(f" -> Amplitude: {amplitude_file}")
    print(f" -> Phase:     {phase_file}")
    print(f" -> Metadata:  {metadata_file}")
    for line in metadata_lines:
        print(f"    {line}")

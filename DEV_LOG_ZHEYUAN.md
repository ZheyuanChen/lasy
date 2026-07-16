# Development log: EPOCH raw-binary export

## Scope and baseline

This branch adds an exporter from a lasy laser envelope to the raw
amplitude-and-phase files consumed by the custom spatiotemporal laser-injection
path in the modified EPOCH code.

The comparison baseline is `upstream/development` at `41c653e` (the common
ancestor of the branch). The implementation is on `dev-zheyuan` at `aaacc68`
and consists of two commits:

- `83d2b3e`: initial EPOCH exporter for Cartesian (`xyt`) lasy grids, targeting
  both EPOCH2D and EPOCH3D;
- `aaacc68`: direct `rt`-geometry support, transverse resampling controls, and
  focused exporter tests.

Relative to the baseline, three files change: `lasy/laser.py` is extended,
`lasy/utils/epoch_helper.py` is added, and `tests/test_epoch_export.py` is
added. The existing openPMD `h5` and `bp` paths remain available.

## Why this is needed

Standard lasy writes openPMD output. The modified EPOCH reader instead expects
two headerless arrays: a normalised amplitude profile and a phase profile.
EPOCH reconstructs the carrier internally. Consequently, export requires more
than serialising lasy's complex envelope: it must also convert the phase
convention, remove an arbitrary envelope-phase piston, avoid phase-wrap seams,
and lay out the arrays in the order expected by the Fortran reader.

This is a paired modification: the new files are intended for the custom EPOCH
reader (including `load_phase_profile` in `custom_laser.f90`), not an unmodified
EPOCH release.

## User-facing interface

`Laser.write_to_file` now accepts two additional `file_format` values:

| `file_format` | EPOCH target | On-disk array shape |
| --- | --- | --- |
| `"epoch"` | EPOCH3D spatiotemporal injection | `(n_t, n_y, n_x)` |
| `"epoch2d"` | EPOCH2D spatiotemporal injection | `(n_t, n_transverse)` |

Both formats support both lasy geometries:

| lasy geometry | `"epoch"` | `"epoch2d"` |
| --- | --- | --- |
| `xyt` | writes the full Cartesian envelope | writes the nearest lasy-`y` plane requested by `slice_coord`; retained lasy `x` maps to EPOCH2D `y` |
| `rt` | resamples the mode-0 envelope using `r = sqrt(x^2 + y^2)` | mirrors the mode-0 envelope using `r = abs(y)` |

Typical calls are:

```python
# Full Cartesian x-y-t profile for EPOCH3D
laser.write_to_file(
    file_prefix="laser",
    file_format="epoch",
    write_dir="diags",
)

# Cartesian slice for EPOCH2D; the nearest stored y plane is used
laser.write_to_file(
    file_prefix="laser_2d",
    file_format="epoch2d",
    write_dir="diags",
    slice_coord=0.0,
    carrier_phase_ref=psi_boundary_2d,
)

# Cylindrical mode-0 envelope resampled for EPOCH3D
rt_laser.write_to_file(
    file_prefix="laser_rt",
    file_format="epoch",
    write_dir="diags",
    transverse_points=512,
    transverse_extent=20e-6,
)
```

The added keyword arguments are:

- `slice_coord=0.0`: used only by `xyt` to `epoch2d` export. It selects the
  nearest stored lasy-`y` plane; the actual coordinate is recorded in metadata.
- `carrier_phase_ref=0.0`: a constant phase in radians baked into the exported
  profile. This is needed because EPOCH ignores the deck's `phase` expression
  when phase is supplied from file. See the decision guide below.
- `transverse_points=None`: used only for `rt` export. It sets the number of
  points on each Cartesian transverse output axis; the default is `2 * n_r`.
- `transverse_extent=None`: used only for `rt` export. It sets the half-width of
  each Cartesian transverse axis; the default is the largest stored radius.

`save_as_vector_potential` continues to apply to the openPMD writers but is
ignored by the EPOCH formats, whose amplitude is always normalised to `[0, 1]`.
An unsupported `file_format` now raises `ValueError` at the dispatch point.

## Files produced

Each EPOCH export writes three files using the requested prefix:

- `<prefix>_amplitude.dat`: C-contiguous, headerless `float64` amplitude;
- `<prefix>_phase.dat`: C-contiguous, headerless `float64` phase in radians;
- `<prefix>_metadata.txt`: human-readable dimensions, extents, wavelength,
  source geometry, carrier reference, peak field, and an EPOCH deck fragment.

The same metadata are echoed to standard output. The binary amplitude is
dimensionless and normalised; its physical scale is not embedded in the file.
`peak_field_V_per_m` from the sidecar must therefore be supplied as the EPOCH
deck's `amp`. For `xyt`, this is the maximum of the exported full grid or 2D
slice. For `rt`, it is the maximum after Cartesian resampling.

The layout is chosen so that NumPy's C-order output matches the Fortran
column-major arrays used by EPOCH: the first transverse coordinate is fastest
and time is slowest. Reusing a prefix overwrites the three raw files; unlike
the openPMD path, the EPOCH filenames do not include `output_iteration`.

## Amplitude and phase conversion

Let the lasy complex envelope be

```text
E_env = |E_env| exp(i phi).
```

lasy and EPOCH use the carrier conventions

```text
lasy:  E_phys = Re[E_env exp(-i omega_0 t)]
              = |E_env| cos(omega_0 t - phi)

EPOCH: E_phys = amp * profile * sin(omega_0 t + phase).
```

The exporter therefore writes

```text
profile = |E_env| / max(|E_env|)
phase   = -(phi - phi_ref) + pi/2 + carrier_phase_ref.
```

`phi_ref` is the unwrapped envelope phase at the amplitude maximum. Removing
this piston makes the result insensitive to the arbitrary global phase added
by lasy's angular-spectrum propagation. The `pi/2` term converts lasy's cosine
carrier to EPOCH's sine carrier. With `carrier_phase_ref=0`, the reference
phase is consequently `+pi/2`.

### How to choose `carrier_phase_ref`

The exporter cannot determine this constant automatically because it defines
an absolute carrier-phase convention, not the spatial or temporal structure of
the envelope. The most general rule follows directly from the export formula
at the native-envelope reference peak:

```text
carrier_phase_ref = desired EPOCH phase at the envelope peak - pi/2
```

For `xyt` this reference is an exported grid sample. For `rt` it is selected on
the native radial grid before Cartesian interpolation, so the nearest exported
sample can differ slightly when an even-sized Cartesian axis omits `r=0`.

Angles are equivalent modulo `2*pi`; using a representative in `[-pi, pi)` is
usually easiest to inspect. Common choices are:

1. **No external absolute-phase reference:** use the default `0`. The stored
   phase at the envelope peak is then `pi/2`. This is normally sufficient for
   intensity-, fluence-, or envelope-level studies in which a uniform carrier
   shift has no physical consequence.
2. **Match an existing native EPOCH deck:** evaluate the constant part of the
   native deck's phase expression at the same boundary and reference point,
   then use

   ```text
   carrier_phase_ref = phase_const_native - pi/2.
   ```

   The file already contains wavefront curvature, temporal phase, and other
   non-constant structure from lasy. Only the constant phase pin should be
   matched; adding the quadratic curvature again would double-count it. Also,
   when `use_phase_from_file = T`, the modified EPOCH reader ignores the
   deck's `phase = ...` expression, so the constant must be supplied here.
3. **Match a paraxial Gaussian boundary source:** in the convention used by
   the AELP validation campaigns, the native deck uses

   ```text
   phase_const_native = pi/2 + psi_boundary,
   ```

   and therefore

   ```text
   carrier_phase_ref = psi_boundary.
   ```

   Use the signed beam coordinate
   `xi_boundary = x_boundary - x_focus`, so a source boundary before the
   focus has `xi_boundary < 0` and normally a negative Gouy pin. With Rayleigh
   range `z_R`, the dimension-correct choices are

   ```text
   EPOCH2D slab beam:  psi_boundary = 0.5 * atan(xi_boundary / z_R)
   EPOCH3D beam:       psi_boundary =       atan(xi_boundary / z_R).
   ```

   For example, the Campaign C boundary is at `xi_boundary = -2 z_R`, giving
   `carrier_phase_ref = -0.553574 rad` in EPOCH2D and `-1.107149 rad` in
   EPOCH3D. These produce native phase constants of `1.017222 rad` and
   `0.463648 rad`, respectively, after the exporter's `pi/2` offset.
4. **Set a deliberate CEP at the envelope peak:** account for the time origin
   as well as the desired CEP. Under the constant-frequency convention
   `E = sin(omega_0 t + phase)`, a desired cosine-form CEP `phi_CEP` at
   `t_peak` requires

   ```text
   carrier_phase_ref = phi_CEP - omega_0 * t_peak    (mod 2*pi).
   ```

   Thus a positive field maximum at the envelope peak corresponds to
   `phi_CEP = 0`. This rule assumes the lasy export time and the EPOCH deck use
   the same time origin. For few-cycle or otherwise CEP-sensitive work, verify
   that alignment explicitly by reconstructing
   `amplitude * sin(omega_0*t + phase)` from the exported files.

Do not choose the value by retaining lasy's raw phase piston after propagation:
that piston is method-dependent and is precisely what `phi_ref` removes.
Choose the pin from the intended physical reference—usually the matching
native-deck constant, a dimension-correct boundary Gouy phase, or a prescribed
CEP—and record it in the generator alongside the signed boundary coordinate
and dimensionality.

Before conversion, the phase is made seam-free. A simple multi-axis
`numpy.unwrap` is not sufficient because paths through low-amplitude regions
can acquire spurious `2*pi` branches. The implemented procedure:

1. unwraps each transverse column along time;
2. constructs a transverse reference at the temporal peak, with the path
   anchored through the beam core;
3. shifts each temporal column by an integer multiple of `2*pi` to match that
   reference without breaking temporal continuity.

This matters because EPOCH interpolates the phase profile at its boundary; an
unremoved wrap seam would otherwise be interpolated as a physical phase jump.

## Direct `rt`-geometry support

The second commit removes the need for callers to convert a cylindrically
symmetric lasy pulse themselves. The exporter reads the temporal field in
`(r, t)`, unwraps its phase in that native geometry, and linearly interpolates
amplitude and unwrapped phase separately onto the Cartesian EPOCH grid using
`scipy.interpolate.RegularGridInterpolator`.

Interpolating amplitude and phase separately is deliberate. Interpolating the
complex field can average over strong phase curvature and reduce the amplitude
of a tightly focused beam; interpolating a wrapped phase can smear a `2*pi`
seam. The piston reference is taken at the amplitude maximum on the original
`rt` grid before resampling, rather than at an interpolated Cartesian sample.
For the tested on-axis Gaussian this is exactly at `r=0`; more generally, the
reference follows the actual radial position of the envelope maximum. It does
not depend on whether an even-sized Cartesian output grid contains an `r=0`
point.

The EPOCH file pair represents one real amplitude and phase for a single
carrier. It cannot represent the `exp(-i m theta)` structure of higher
azimuthal modes. Export therefore supports the `m=0` component only and raises
`NotImplementedError` if any stored higher mode is non-zero.

The default Cartesian axis spans `[-r_max, r_max]` with `2 * n_r` points.
Coordinates beyond the stored radial domain receive zero amplitude. This
necessarily includes the corners of a square EPOCH3D output grid. The 3D
conversion is evaluated one time plane at a time to limit temporary memory
use, although the complete output amplitude and phase arrays are still held in
memory before writing.

## Differences from upstream lasy

| Area | Upstream baseline | This branch |
| --- | --- | --- |
| Output formats | openPMD `h5` and `bp` | retains both and adds `epoch` and `epoch2d` |
| EPOCH integration | none | raw amplitude/phase pair plus deck-ready metadata |
| Cartesian export | openPMD only | full EPOCH3D export or selectable EPOCH2D slice |
| Cylindrical export | openPMD only | internal mode-0 `rt` to Cartesian conversion for EPOCH2D/3D |
| Phase handling | stores the openPMD envelope | unwraps seams, removes piston, changes sign, and applies the cosine-to-sine offset |
| Physical scaling | openPMD field metadata/data | normalised profile plus separate `peak_field_V_per_m` |
| New public options | none of the EPOCH-specific options | `slice_coord`, `carrier_phase_ref`, `transverse_points`, and `transverse_extent` |
| Exporter tests | no EPOCH exporter tests | seven focused tests across both lasy geometries and both EPOCH dimensionalities |

## Validation

`tests/test_epoch_export.py` constructs the same propagated Gaussian pulse in
`xyt` and `rt` geometries and checks:

- normalisation, peak phase, metadata, and layout for `xyt` to EPOCH3D;
- mirror symmetry for `rt` to EPOCH2D;
- circular symmetry and zero-filled corners for `rt` to EPOCH3D;
- amplitude and amplitude-weighted phase consistency between equivalent `rt`
  and `xyt` EPOCH2D exports;
- `transverse_points` and `transverse_extent` overrides;
- application of `carrier_phase_ref`;
- rejection of non-zero higher azimuthal modes.

On 13 July 2026, the focused test file passed in a clean temporary Python 3.11
environment:

```text
.......                                                                  [100%]
7 passed in 2.85s
```

Python byte-compilation of the exporter and its tests also passed.
The pre-existing `tests/test_laser_profiles.py` regression file passed in the
same environment (`18 passed in 83.44s`), confirming that the existing lasy
laser construction and openPMD-writing tests were not broken by the dispatch
change.

## Limitations and PR considerations

- The output protocol is specific to the matching modified EPOCH reader; it is
  not a standard lasy or EPOCH interchange format.
- `rt` export is restricted to a cylindrically symmetric, non-zero `m=0`
  envelope. General azimuthal structure is not representable.
- The exported EPOCH2D field is a plane through a 3D beam. Its subsequent slab
  propagation does not reproduce 3D amplitude scaling or full Gouy phase.
- Phase in negligible-amplitude regions is numerically unimportant but can be
  arbitrary; comparisons should be amplitude-weighted.
- Tight-focus export requires enough radial and Cartesian resolution to
  resolve the phase. `transverse_points` should generally be comparable to or
  finer than the EPOCH boundary grid.
- The raw binary files contain no header, checksum, or embedded dtype/shape.
  Correct interpretation depends on the metadata sidecar and matching EPOCH
  deck values.
- This branch currently has minor pre-PR style findings in the changed Python
  files (Ruff docstring/import findings and one trailing-whitespace line).
  These are separate from the tested export behaviour and should be cleaned
  before submission.

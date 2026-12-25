# Interfaces

The pipeline sits between a camera and the Vesida network. Three contracts define that seat. Their
identifiers (I-01, I-02) come from the OpTA systems engineering in
[opta-engineering/SYSTEMS.md](https://github.com/project-vesida/opta-engineering/blob/main/SYSTEMS.md).

## I-01: sensor frames in

One FITS file per frame, 16-bit unsigned pixels, with these header keywords. `opta_pipeline.ingest.validate_header`
is the normative check; `load_frame` applies it.

| Keyword | Meaning |
|---|---|
| `DATE-OBS` | Frame mid-exposure time, ISO 8601 UTC (`YYYY-MM-DDThh:mm:ss.ffffff`) |
| `NODE-ID` | Station identifier, carried through to every tracklet record |
| `EXPTIME` | Exposure time, seconds |
| `INSTRUME` | Camera / sensor identifier |
| `GAIN` | Electrons per ADU, used to convert pixel values to electrons |
| `TEMP` | Sensor temperature, degrees Celsius |

Timing is the contract's hard part. The pipeline treats `DATE-OBS` as truth; the node is responsible for
stamping it from a GNSS-disciplined clock (interface I-05 in SYSTEMS.md). Rolling-shutter readout is
corrected inside the pipeline from `rolling_shutter.row_readout_us` in the config.

`opta_pipeline.ingest_video` turns a camera video or a PNG sequence into I-01 FITS for cameras that
cannot write FITS directly. It needs `ffmpeg` and `ffprobe` on the PATH.

## I-02: tracklet records out

A tracklet is a time-ordered set of astrometric positions of one moving object. `tracklets_to_records`
flattens tracklets into JSON records, one per observation:

```json
{"ra": 135.02, "dec": 45.01, "utc": 60000.0417,
 "sigma_ra": 3.2, "sigma_dec": 3.1,
 "object_id": "TRK-0001", "node_id": "NODE-01"}
```

`ra`, `dec` are degrees in the J2000 frame (the plate solve fits against J2000 catalog positions).
`utc` is Modified Julian Date. `sigma_ra`, `sigma_dec` are arcseconds. `object_id` is unique within a run;
tracklets from the blind track-and-stack path carry the `STK-` prefix. `node_id` is the I-01 `NODE-ID`.

## CCSDS Tracking Data Message

`opta_pipeline.tdm` writes the same tracklets as a CCSDS TDM (503.0-B-2, KVN), the interagency exchange
format for angles-only optical observations. One segment per tracklet, `ANGLE_TYPE = RADEC`,
`REFERENCE_FRAME = EME2000`, `PARTICIPANT_1` the station, `PARTICIPANT_2` the object. This is the format
a station hands to the Vesida catalog and to anyone else who consumes optical tracking data.

```python
from opta_pipeline.tdm import write_tdm
write_tdm(tracklets, "night.tdm", originator="VESIDA", participant_1="NODE-01")
```

## Reference catalog (I-03)

Plate solving needs star positions. The default backend is a procedural catalog (deterministic,
offline, good for tests and first light). For real sky use `GaiaDR3Catalog.from_extract` with a local
Gaia DR3 extract; `GaiaDR3Catalog.write_extract` defines the on-disk format.

## Lens calibration

By default the plate solve fits the lens distortion again in every frame. With few matched stars that is
noisy at the frame edge. The distortion can be measured once on a star-rich frame and kept:

```python
from opta_pipeline.config import PipelineConfig
from opta_pipeline.ingest import star_matches_from_corr
from opta_pipeline.lens import fit_lens_calibration

gate = PipelineConfig.default().astrometry.max_residual_arcsec
matches = star_matches_from_corr("corr.fits")
lens = fit_lens_calibration(matches, (2160, 3840), gate, node_id="NODE-01", temp_c=-3.5)
lens.save("lens.yaml")
```

The fit needs at least 100 matched stars, some of them in each corner of the frame. Use 400 or more if you
can: every later frame inherits the error of the calibration, and at 0.3 px centroid noise little more than
100 stars can already leave over 10 arcsec at a corner. Set
`astrometry.lens_calibration: lens.yaml` in the pipeline config to use the file; a relative path starts at
the folder of the config file. The default `null` keeps the fit per frame.

| Key | Meaning |
|---|---|
| `format_version` | 1 |
| `frame_shape` | `[height, width]` of the frames, pixels |
| `a1`, `a2` | A measured offset from the optical centre is multiplied by `1 + a1·r² + a2·r⁴`, with `r` = 1 at half the frame diagonal |
| `cx`, `cy` | Optical centre, pixels |
| `n_stars`, `rms_arcsec` | Stars in the fit and their 2-D RMS residual |
| `node_id`, `utc_mjd`, `temp_c` | Station, time (MJD) and temperature (degrees Celsius) of the calibration frame; each may be `null` |

A calibration holds for one lens, focus setting and frame shape. Frames of another shape raise a
`ValueError`. With a calibration, a plate fit on fewer than 8 stars always carries `accuracy_flag`, because
its residuals cannot show an error.

Temperature and focus change the lens. Collect star matches from frames of a night and check the file:

```python
from opta_pipeline.lens import LensCalibration, check_lens_calibration, update_lens_calibration

lens = LensCalibration.load("lens.yaml")
status = check_lens_calibration(lens, frames, gate)   # frames: one list of StarMatch per frame
if status.state == "stale":
    update_lens_calibration(lens, frames, gate, temp_c=4.0).save("lens-new.yaml")
```

| `status.state` | Meaning |
|---|---|
| `ok` | The newest three frames do not all show an error |
| `drifting` | They do; `corner_error_arcsec` is within the 10 arcsec budget |
| `stale` | They do, and the error is over the budget |
| `unknown` | Fewer than three frames could be judged |

The check needs 130 matches per frame. It drops mismatches first; at least 100 matches must remain, some of
them in each corner. Other frames are left out. At 0.3 px centroid noise use about 400 matches per frame:
with 130 the check mostly misses an optical centre that moved by 5 pixels (14 arcsec at the worst corner).

The refit shares one distortion between all frames and is pulled towards the old values, which count like
100 stars (`prior_stars`). The pipeline calls neither function by itself. Use frames taken high in the sky:
refraction near the horizon looks like a changed lens.

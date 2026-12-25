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
 "object_id": "TRK-0001", "node_id": "NODE-01",
 "predicted": false, "angle_kind": "STAR_RELATIVE"}
```

`ra`, `dec` are degrees in the J2000 frame (the plate solve fits against J2000 catalog positions).
`utc` is Modified Julian Date. `sigma_ra`, `sigma_dec` are arcseconds. `object_id` is unique within a run;
tracklets from the blind track-and-stack path carry the `STK-` prefix. `node_id` is the I-01 `NODE-ID`.

`predicted` is an optional key: the pipeline always writes it, and a reader treats a record without it
as unknown. `true` means that the target was too faint on this frame (local SNR below
`stacking.refine_snr_min`) and the position was computed as stack position + velocity x time.

- All predicted points of one `object_id` follow from one position and one velocity. They hold two
  independent quantities per axis, however many points there are. An orbit fit must not count them as
  independent measurements: leave them out, or reduce them to two points.
- Their `sigma_ra`, `sigma_dec` come from the SNR of the stack and the step of the velocity search, and
  grow away from the middle of the window (`opta_pipeline.likelihood.predicted_position_sigma_px`). The
  part for the trail within one exposure is empirical, set on simulated trails of 2.4 to 8 px. Not
  contained: the rolling-shutter error of the fitted velocity.
- Measured points keep a centroiding error of 0.3 px, whatever their SNR.

`angle_kind` is an optional key that says what `ra`, `dec` are. The pipeline always writes it, and a
reader treats a record without it as unknown. The setting `astrometry.annual_aberration_correction`
decides which of the two it is, one value for a whole run:

| `angle_kind` | Setting | Meaning |
|---|---|---|
| `STAR_RELATIVE` | `false` (default) | Position relative to the catalog places of the stars. The stars are seen displaced towards the Earth's velocity by up to 20.8 arcsec (annual aberration); a satellite moves with the Earth and is not. So its position is off by the same amount against the velocity. |
| `TOPOCENTRIC_ASTROMETRIC` | `true` | That offset is taken out: direction from the station in the axes of the GCRS (ICRS axes). |

A reader that corrects the aberration itself must do so for `STAR_RELATIVE` only, otherwise it is
corrected twice. In both cases the direction is from the station, not from the centre of the Earth, and
the light time from the satellite to the station is not removed: `utc` is the time of reception. The
aberration from the rotation of the Earth acts on stars and satellite alike and needs no correction.
Synthetic frames from `opta_pipeline.synth` contain no aberration; leave the setting off for them.

## CCSDS Tracking Data Message

`opta_pipeline.tdm` writes the same tracklets as a CCSDS TDM (503.0-B-2, KVN), the interagency exchange
format for angles-only optical observations. One segment per tracklet, `ANGLE_TYPE = RADEC`,
`REFERENCE_FRAME = EME2000`, `PARTICIPANT_1` the station, `PARTICIPANT_2` the object. This is the format
a station hands to the Vesida catalog and to anyone else who consumes optical tracking data.

A segment with predicted points says how many after `META_START`: `COMMENT VESIDA_PREDICTED_POINTS = 25`,
followed by a sentence in plain words. The TDM has no field for this on a single observation; which
points of a mixed segment are predicted is only in the I-02 records.

`COMMENT VESIDA_ANGLE_KIND = ...` gives the `angle_kind` of the segment. For `TOPOCENTRIC_ASTROMETRIC`
the metadata also has `CORRECTION_ABERRATION_YEARLY = 0.0056932` (the constant of aberration in degrees)
and `CORRECTIONS_APPLIED = YES`. The value only names the correction: the shift that was applied is a
vector and depends on the direction, so the original angles cannot be recreated from it. For
`STAR_RELATIVE` a sentence says that the aberration is not corrected, and there is no correction keyword.

```python
from opta_pipeline.tdm import write_tdm
write_tdm(tracklets, "night.tdm", originator="VESIDA", participant_1="NODE-01")
```

## Reference catalog (I-03)

Plate solving needs star positions. The default backend is a procedural catalog (deterministic,
offline, good for tests and first light). For real sky use `GaiaDR3Catalog.from_extract` with a local
Gaia DR3 extract; `GaiaDR3Catalog.write_extract` defines the on-disk format.

# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- ``requires`` keywords in ``config_definitions``, deprecating ``strict_config`` for more per-config control (#329).
- Action to automatically add Dependabot updates to changelog (#330).
- Initial test suite, which checks the various CASA tasks and arguments used throughout the pipeline (#324).
- Initial pip-installable version (#292).
- Added more detailed instructions for installing analysisUtils (#340).
- Included initial documentation (#348).
- Add badges to README.md (#358).
- Add support for multiple MSs in singledish pipeline (#365).
- Added .codecov.yml to configure codecov (#364).
- Add more control over multiscale clean scales (#362).
- Add tests for utilsLines, and tidy up formatting (#363).
- Added spectral-cube equivalent routines for postprocessing (#371).
- Add tests for scMoments, and tidy up formatting (#389).
- Speed up sdintimaging by replacing feather with custom uvcombine tasks (#376).
- Add tests for utilsResolutions, and tidy up formatting (#390).
- Improved convolution with spectral-cube, including new analytic support for small kernels (#385).
- Add tests for utilsLines, and tidy up formatting (#403).
- Add optional file string in derived for nonstandard workflows (#406).
- Use SD pipeline weights in single-dish linear mosaicking (#397).
- Expose ``min_pixperbeam`` for cube compression in ``loop_postprocess`` (#411).
- Allow override parameters in chunked imaging handler (#417).
- Added support for gridding multiple singledish mosaics in the singledish pipeline (#414).
- Set `singlescale_mask_absolute=True` as the default in imaging, reflecting actual imaging usage. (#418).
- Add optional tests to check if cube channels are noise only, and if so to mask them out (#399).
- Expose ``max_loops`` for multiscale and singlescale clean in ``loop_imaging`` and chunked ``run_imaging`` (#428).
- Support reading clean masks in ``ImagingChunkedHandler``, aligned per chunk, with the same primary beam mask fallback as ``ImagingHandler`` (#430).
- Add ``do_cleanup_in_gather`` to chunked ``run_imaging``, removing each stage's chunks as soon as that stage is gathered into cubes, to lower the peak disk usage (#438).
- Add the Band 3 SO lines ``so3sigma21`` (86.094 GHz) and ``so3sigma32`` (99.300 GHz) and the ``so`` line family to ``utilsLines`` (#442).
- Add ``scripts/download_from_keys.py``, which downloads from the ALMA archive the raw and auxiliary data of the members that a set of keys uses, unpacked into the layout of the ``ms_file_key`` paths (#443).

### Changed

- Refactored logging, and added tests (#338).
- Updated bespoke sdintimaging task, to align with latest CASA version (#347).
- If we don't have any model flux, then overwrite minimum number of major cycles (#359).
- Keep all 4 axes throughout postprocessing, to avoid slowdowns with re-adding degenerate axes (#353).
- Speed up sdintimaging by removing unneeded repeated slow operations (#376).
- Replaced analysisUtils MRS calculation with bespoke version, that accounts properly for concatenated observations (#393).
- Updated default values for setting automatic multiscales (#393).
- Use spectral-cube common beam calculations for common beams (#385).
- Mosaic weights are now generated after convolution and regridding, and will undo any primary beam corrections (#396).
- Don't skip making large mosaics (but keep the log messages to inform users this is happening) (#405).
- Begin removal of analysisUtils (#402).
- Expose clean_loop niter_saturation_perchan and cycleniter_saturation_value in ImagingHandler.loop_imaging and ImagingChunkedHandler.run_imaging (#444).

### Fixed

- Update auto-commit action in dependabot-changelog (#336)
- Add GH token into dependabot-changelog action (#335).
- Add checkout back into dependabot-changelog action (#334).
- Fix changelog path in dependabot-changelog action (#333).
- Don't retrigger workflows for dependabot (#332).
- check-changelog action now uses CHANGELOG.md (#331).
- Large-cube memory issues with channel-wise processing (#323)
- Fixed TP crash when different atmospheric correction types are used (#343).
- Calculation of additional number of channels in regrid mstransform call (#344).
- Fix stokes passed as integer string to imsubimage in 4D mosaic path (#349).
- Import recipe_phangs_flat_mask in handlerDerived (#357).
- Fix crash with using cleanmasks combined with new sdintimaging implementation (#360)
- Fixed crash if spectral/Stokes axis is swapped when making large mosaics (#366).
- Keep tests running on test matrix even if one fails (#379).
- Fixed typing on key import (#380).
- Skip the feather-config mosaic pass when nothing was feathered (#383).
- Fixed a wrong key name in the singledish pipeline (#384).
- Fix crashes in suggest_extraction_scheme for cont extraction (#352).
- Bugfix boolean operations (#391)
- Pass imaging_method to task_align_for_mosaic for sdintimaging (#400).
- Appropriately change spectral units from velocity to frequency when regridding (#398).
- Ensure fits import adds Stokes axis in feather routines (#407).
- Keep the clean loop records from ``ImagingChunkedHandler``, gathering the per-chunk records into one ``{image_root}_{stage}_record.txt`` per stage before the chunks are cleaned up (#445).
- Fixed regression in get_ghz_range_for_line (#409).
- Remove obsolete keywords so legacy singledish pipeline works again (#410).
- ``ImagingChunkedHandler`` skips linear mosaic targets rather than crashing (#413).
- Better calculation of singledish image size, to avoid huge images (#432)
- Avoid scalar-conversion errors with newer numpy in singledish pipeline (#433).
- Fix fracflux convergence passing on negative model flux (#439).
- Fix noise-z convergence never finding the pb image for sdintimaging (#439).

### Dependencies
- Bump actions/upload-artifact from 6 to 7 (#313).
- Bump casaplotms requirement from >=2.7.4 to >=2.8.2 (#320).
- Bump `codecov/codecov-action` from 5 to 7 ([#328](https://github.com/PhangsTeam/phangs_imaging_scripts/pull/328), [#351](https://github.com/PhangsTeam/phangs_imaging_scripts/pull/351))
- Bump `actions/checkout` from 5 to 7 ([#327](https://github.com/PhangsTeam/phangs_imaging_scripts/pull/327), [#361](https://github.com/PhangsTeam/phangs_imaging_scripts/pull/361))
- Bump `actions/setup-python` from 6 to 7 ([#367](https://github.com/PhangsTeam/phangs_imaging_scripts/pull/367))
- Bump `tarides/changelog-check-action` from 3 to 5 ([#368](https://github.com/PhangsTeam/phangs_imaging_scripts/pull/368), [#446](https://github.com/PhangsTeam/phangs_imaging_scripts/pull/446))
- Bump convolve-uv from >=0.2.0 to >=0.5.0 (#408)
- Bump `spectral-cube` from 0.6.7 to 0.7.0 ([#412](https://github.com/PhangsTeam/phangs_imaging_scripts/pull/412))

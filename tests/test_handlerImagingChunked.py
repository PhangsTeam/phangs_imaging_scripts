import importlib.util
import os

import pytest

# Load the key writer directly, since importing the phangsPipelineTests package
# pulls in the full (slow, side-effectful) legacy test suite
_spec = importlib.util.spec_from_file_location(
    "minimal_key_writer",
    os.path.join(os.path.dirname(__file__), "..", "phangsPipelineTests", "minimal_key_writer.py"),
)
_mkw = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mkw)
MinimalKeyWriter = _mkw.MinimalKeyWriter

_TARGET = "testgal_1"
_MOSAIC = "testgal"
_CONFIG = "C1"
_PRODUCT = "co21"


@pytest.fixture
def mosaic_key_handler(tmp_path):
    """KeyHandler where _MOSAIC is a linear mosaic of _TARGET, with no MS of its own."""

    from phangsPipeline import handlerKeys as kh

    writer = MinimalKeyWriter(
        key_dir=tmp_path / "keys",
        data_dir=tmp_path / "data",
        ms_root=tmp_path / "uvdata",
    )
    master_key = writer.write_all(
        target=_TARGET,
        config=_CONFIG,
        product=_PRODUCT,
        ms_filename="missing.ms",
        restfreq_GHz=230.538,
        ra="12h00m00.0s",
        dec="-30d00m00.0s",
    )

    # Add the mosaic as a target, and define it as a linear mosaic
    with open(os.path.join(writer.key_dir, "target_definitions.txt"), "a") as f:
        f.write(f"{_MOSAIC}\t12h00m00.0s\t-30d00m00.0s\t0\t15\n")
    with open(os.path.join(writer.key_dir, "linearmosaic_definitions.txt"), "a") as f:
        f.write(f"{_MOSAIC}\t{_TARGET}\n")

    cwd = os.getcwd()
    yield kh.KeyHandler(master_key=master_key)
    os.chdir(cwd)


@pytest.mark.casa
def test_chunked_handler_skips_linmos_target(mosaic_key_handler):
    """ImagingChunkedHandler should skip linear mosaic targets, rather than crash."""

    from phangsPipeline.handlerImagingChunked import ImagingChunkedHandler

    assert mosaic_key_handler.is_target_linmos(_MOSAIC)

    im_handler = ImagingChunkedHandler(
        target=_MOSAIC,
        config=_CONFIG,
        product=_PRODUCT,
        key_handler=mosaic_key_handler,
        make_temp_dir=False,
    )

    assert im_handler.skip_target
    assert im_handler.nchunks == 0

    # Neither of these should do anything, or raise
    im_handler.run_imaging(do_all=True)
    im_handler.task_complete_gather_into_cubes(root_name="all")


class _StubKeyHandler:
    """Minimal stand-in for KeyHandler, returning a fixed clean mask filename."""

    def __init__(self, cleanmask):
        self._cleanmask = cleanmask

    def get_cleanmask_filename(self, target=None, product=None):
        return self._cleanmask


class _StubCleanCall:
    """Minimal stand-in for CleanCall, supporting only get/set of parameters."""

    def __init__(self, **params):
        self._params = params

    def get_param(self, key):
        return self._params.get(key)

    def set_param(self, key, value, nowarning=False):
        self._params[key] = value


def _bare_chunked_handler(key_handler, imaging_dir, chunk_ranges, imaging_method="tclean"):
    """ImagingChunkedHandler with just enough state to exercise the mask tasks, without an MS."""

    from phangsPipeline.handlerImagingChunked import ImagingChunkedHandler

    handler = ImagingChunkedHandler.__new__(ImagingChunkedHandler)
    handler._kh = key_handler
    handler._dry_run = False
    handler.target = _TARGET
    handler.config = _CONFIG
    handler.product = _PRODUCT
    handler.imaging_method = imaging_method
    handler.chunk_params = {}
    for chunk_num, (chan_start, chan_end) in enumerate(chunk_ranges):
        image_name = f"cube_chan{chan_start}_{chan_end}"
        handler.chunk_params[chunk_num] = {
            "channel_range": [chan_start, chan_end],
            "image_name": image_name,
            "full_imagename": os.path.join(imaging_dir, image_name),
        }
    handler.nchunks = len(handler.chunk_params)
    return handler


@pytest.mark.casa
def test_chunked_read_clean_mask_aligns_per_chunk(tmp_path):
    """Each chunk gets the matching channel slice of the clean mask, on its own grid."""

    import numpy as np
    from astropy.io import fits

    from phangsPipeline import casaStuff

    nx, ny, nchan = 24, 20, 12
    chunk_ranges = [(0, 5), (6, 11)]

    def write_fits(filename, data, stokes=False):
        """Write a cube on a realistic CO(2-1) grid, optionally with a Stokes axis like tclean output."""
        header = fits.Header()
        header.update(
            CTYPE1="RA---SIN", CRVAL1=180.0, CDELT1=-0.5 / 3600, CRPIX1=nx // 2 + 1, CUNIT1="deg",
            CTYPE2="DEC--SIN", CRVAL2=-30.0, CDELT2=0.5 / 3600, CRPIX2=ny // 2 + 1, CUNIT2="deg",
            RESTFRQ=230.538e9, SPECSYS="LSRK", RADESYS="FK5", EQUINOX=2000.0,
        )
        if stokes:
            header.update(CTYPE3="STOKES", CRVAL3=1.0, CDELT3=1.0, CRPIX3=1.0)
            header.update(CTYPE4="FREQ", CRVAL4=230.5e9, CDELT4=1e6, CRPIX4=1.0, CUNIT4="Hz")
        else:
            header.update(CTYPE3="FREQ", CRVAL3=230.5e9, CDELT3=1e6, CRPIX3=1.0, CUNIT3="Hz")
        fits.PrimaryHDU(data=data, header=header).writeto(filename, overwrite=True)

    # Full-cube image to act as the dirty image, with axes ordered as tclean writes them
    full_fits = str(tmp_path / "full.fits")
    write_fits(full_fits, np.ones((nchan, 1, ny, nx), dtype=np.float32), stokes=True)
    full_image = str(tmp_path / "full.image")
    casaStuff.importfits(fitsimage=full_fits, imagename=full_image, overwrite=True)

    # Clean mask: a different box per channel, so a channel mix-up would show.
    # Expected values are in CASA (RA, Dec, Stokes, Freq) order
    expected = np.zeros((nx, ny, 1, nchan), dtype=np.float32)
    for chan in range(nchan):
        expected[chan:chan + 5, 2:8 + chan // 2, 0, chan] = 1.0
    mask_fits = str(tmp_path / "cleanmask.fits")
    write_fits(mask_fits, np.transpose(expected[:, :, 0, :]))

    handler = _bare_chunked_handler(_StubKeyHandler(mask_fits), str(tmp_path), chunk_ranges)

    # Per-chunk "dirty" images, cut from the full cube
    for params in handler.chunk_params.values():
        chan_start, chan_end = params["channel_range"]
        casaStuff.imsubimage(imagename=full_image, outfile=params["full_imagename"] + ".image",
                             chans=f"{chan_start}~{chan_end}", overwrite=True)

    handler.task_read_clean_mask()

    for params in handler.chunk_params.values():
        chan_start, chan_end = params["channel_range"]
        mask_name = params["full_imagename"] + ".mask"
        assert os.path.isdir(mask_name)

        myia = casaStuff.iatool()
        myia.open(mask_name)
        shape = list(myia.shape())
        data = myia.getchunk()
        myia.close()

        assert shape == [nx, ny, 1, chan_end - chan_start + 1]
        np.testing.assert_array_equal(data, expected[..., chan_start:chan_end + 1])


@pytest.mark.casa
def test_chunked_read_clean_mask_no_mask(tmp_path):
    """With no clean mask defined, nothing is written and nothing is raised."""

    handler = _bare_chunked_handler(_StubKeyHandler(None), str(tmp_path), [(0, 5)])
    handler.task_read_clean_mask()

    assert not os.path.exists(handler.chunk_params[0]["full_imagename"] + ".mask")


@pytest.mark.casa
def test_chunked_read_clean_mask_skips_missing_template(tmp_path):
    """A chunk without an image to align to is skipped, rather than raising."""

    mask_fits = tmp_path / "cleanmask.fits"
    mask_fits.write_text("")

    handler = _bare_chunked_handler(_StubKeyHandler(str(mask_fits)), str(tmp_path), [(0, 5)])
    handler.task_read_clean_mask()

    assert not os.path.exists(handler.chunk_params[0]["full_imagename"] + ".mask")


@pytest.mark.casa
@pytest.mark.parametrize(
    "mask_exists, params, expected_usemask, expected_pbmask",
    [
        # No mask on disk and no user mask: fall back to a pb mask at pblimit
        (False, {"usemask": "user", "mask": "", "pblimit": 0.2}, "pb", 0.2),
        # ... or at 0.5 if pblimit is not set
        (False, {"usemask": "user", "mask": "", "pblimit": None}, "pb", 0.5),
        # A user mask from the clean parameter file is kept
        (False, {"usemask": "user", "mask": "user.mask", "pblimit": 0.2}, "user", None),
        # A mask on disk (e.g. an aligned clean mask) is kept
        (True, {"usemask": "user", "mask": "", "pblimit": 0.2}, "user", None),
    ],
)
def test_chunked_pb_mask_fallback(tmp_path, mask_exists, params, expected_usemask, expected_pbmask):
    """Mirror ImagingHandler: use a pb mask only when no mask of any kind is in place."""

    handler = _bare_chunked_handler(_StubKeyHandler(None), str(tmp_path), [(0, 5)])
    imagename = handler.chunk_params[0]["full_imagename"]
    if mask_exists:
        os.makedirs(imagename + ".mask")

    clean_call = _StubCleanCall(imagename=imagename, **params)
    handler._use_pb_mask_if_no_mask(clean_call)

    assert clean_call.get_param("usemask") == expected_usemask
    assert clean_call.get_param("pbmask") == expected_pbmask


_STAGES = ["dirty", "singlescale", "multiscale", None]


def _gather_handler(tmp_path, chunk_ranges=((0, 5), (6, 11))):
    """Bare chunked handler with fake per-chunk products for every stage on disk."""

    handler = _bare_chunked_handler(_StubKeyHandler(None), str(tmp_path), list(chunk_ranges))
    handler.image_root = "cube"
    handler.skip_target = False
    handler._uses_tempdir = False
    handler._orig_imaging_dir = str(tmp_path) + os.sep
    handler._this_imaging_dir = str(tmp_path) + os.sep

    for params in handler.chunk_params.values():
        for stage in _STAGES:
            label = "" if stage is None else f"_{stage}"
            for ext in ["image", "residual", "psf"]:
                os.makedirs(f"{params['full_imagename']}{label}.{ext}")

    return handler


def _chunk_files(tmp_path):
    return sorted(f for f in os.listdir(tmp_path) if "_chan" in f)


def _stub_gather(handler, incomplete=()):
    """Replace the CASA concat with a stub reporting success except for the given stages."""

    calls = []

    def gather(root_name=None, remove_chunks=False, overwrite=False):
        calls.append(root_name)
        return root_name not in incomplete

    handler.task_gather_into_cube = gather
    return calls


@pytest.mark.casa
def test_gather_without_cleanup_keeps_chunks(tmp_path):
    """By default, gathering into cubes leaves every chunk on disk."""

    handler = _gather_handler(tmp_path)
    before = _chunk_files(tmp_path)
    calls = _stub_gather(handler)

    cwd = os.getcwd()
    try:
        handler.task_complete_gather_into_cubes(root_name="all")
    finally:
        os.chdir(cwd)

    assert calls == _STAGES
    assert _chunk_files(tmp_path) == before


@pytest.mark.casa
def test_gather_with_cleanup_removes_each_stage(tmp_path, monkeypatch):
    """With do_cleanup_in_gather, each stage's chunks go as soon as that stage is gathered."""

    handler = _gather_handler(tmp_path)
    calls = _stub_gather(handler)

    # Record what is left on disk when each stage is gathered
    on_disk = {}
    gather = handler.task_gather_into_cube

    def recording_gather(root_name=None, **kwargs):
        on_disk[root_name] = _chunk_files(tmp_path)
        return gather(root_name=root_name, **kwargs)

    handler.task_gather_into_cube = recording_gather

    cwd = os.getcwd()
    try:
        handler.task_complete_gather_into_cubes(root_name="all", do_cleanup_in_gather=True)
    finally:
        os.chdir(cwd)

    assert calls == _STAGES
    assert _chunk_files(tmp_path) == []

    # The dirty chunks are gone by the time the singlescale stage is gathered...
    assert not any("_dirty." in f for f in on_disk["singlescale"])
    assert any("_singlescale." in f for f in on_disk["singlescale"])
    # ... and the untagged chunks are still there for the final stage
    assert "cube_chan0_5.image" in on_disk[None]


@pytest.mark.casa
def test_gather_with_cleanup_keeps_incomplete_stage(tmp_path):
    """A stage whose cubes were not all made keeps its chunks, as do the untagged ones."""

    handler = _gather_handler(tmp_path)
    _stub_gather(handler, incomplete=("multiscale",))

    cwd = os.getcwd()
    try:
        handler.task_complete_gather_into_cubes(root_name="all", do_cleanup_in_gather=True)
    finally:
        os.chdir(cwd)

    left = _chunk_files(tmp_path)
    assert not any("_dirty." in f or "_singlescale." in f for f in left)
    assert any("_multiscale." in f for f in left)
    assert "cube_chan0_5.image" in left


@pytest.mark.casa
def test_gather_with_cleanup_single_untagged_stage_keeps_other_stages(tmp_path):
    """Gathering only the untagged stage must not remove the other stages' chunks."""

    handler = _gather_handler(tmp_path)
    before = _chunk_files(tmp_path)
    _stub_gather(handler)

    cwd = os.getcwd()
    try:
        handler.task_complete_gather_into_cubes(root_name=None, do_cleanup_in_gather=True)
    finally:
        os.chdir(cwd)

    assert _chunk_files(tmp_path) == before


@pytest.mark.casa
def test_gather_into_cube_reports_partial_chunks(tmp_path):
    """A stage with only some of its chunks on disk is reported as incomplete."""

    handler = _bare_chunked_handler(_StubKeyHandler(None), str(tmp_path), [(0, 5), (6, 11)])
    handler.image_root = "cube"
    handler._uses_tempdir = False
    handler._orig_imaging_dir = str(tmp_path) + os.sep

    cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        # Nothing on disk: nothing to lose, so complete
        assert handler.task_gather_into_cube(root_name="dirty") is True

        # One of two chunks on disk: incomplete
        os.makedirs(handler.chunk_params[0]["full_imagename"] + "_dirty.image")
        assert handler.task_gather_into_cube(root_name="dirty") is False
    finally:
        os.chdir(cwd)


@pytest.mark.casa
@pytest.mark.parametrize("copy_succeeds", [True, False])
def test_gather_into_cube_reports_unwritten_cube(tmp_path, copy_succeeds):
    """A stage is only complete if its cubes are on disk after gathering."""

    handler = _bare_chunked_handler(_StubKeyHandler(None), str(tmp_path), [(0, 5)])
    handler.image_root = "cube"
    handler._uses_tempdir = False
    handler._orig_imaging_dir = str(tmp_path) + os.sep

    for ext in ["image", "model", "residual", "mask", "pb", "psf"]:
        os.makedirs(f"{handler.chunk_params[0]['full_imagename']}_dirty.{ext}")

    # With a single chunk, gathering copies the chunk rather than concatenating.
    # A read-only imaging dir makes that copy fail
    if not copy_succeeds:
        os.chmod(tmp_path, 0o555)

    cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        assert handler.task_gather_into_cube(root_name="dirty") is copy_succeeds
    finally:
        os.chdir(cwd)
        os.chmod(tmp_path, 0o755)

    assert os.path.isdir(tmp_path / "cube_dirty.image") is copy_succeeds


@pytest.mark.casa
@pytest.mark.parametrize("do_cleanup_in_gather", [True, False])
def test_run_imaging_passes_cleanup_in_gather(tmp_path, do_cleanup_in_gather):
    """run_imaging passes do_cleanup_in_gather through to the cube gathering."""

    handler = _bare_chunked_handler(_StubKeyHandler(None), str(tmp_path), [(0, 5)])
    handler.skip_target = False
    handler.recipe = "phangsalma"
    handler.make_temp_dir = False
    handler._uses_tempdir = False
    handler._this_imaging_dir = str(tmp_path)

    calls = []
    handler.task_complete_gather_into_cubes = lambda **kwargs: calls.append(kwargs)

    cwd = os.getcwd()
    try:
        handler.run_imaging(
            do_dirty_image=False,
            do_revert_to_dirty=False,
            do_read_clean_mask=False,
            do_multiscale_clean=False,
            do_revert_to_multiscale=False,
            do_singlescale_mask=False,
            do_singlescale_clean=False,
            do_revert_to_singlescale=False,
            do_recombine_cubes=True,
            do_export_to_fits=False,
            do_cleanup=False,
            do_cleanup_in_gather=do_cleanup_in_gather,
        )
    finally:
        os.chdir(cwd)

    assert calls == [{"root_name": "all", "do_cleanup_in_gather": do_cleanup_in_gather}]


_RECORD_HEADER = "loopnum, deconvolver, niter, cycleniter, threshold, noise, model_flux, frac_delta_flux, noise_z_score\n"


def _write_chunk_record(handler, chunk_num, stage, nloops=2):
    """Write a clean loop record for a chunk, in the format clean_loop uses."""

    record_file = f"{handler.chunk_params[chunk_num]['full_imagename']}_{stage}_record.txt"
    with open(record_file, "w") as f:
        f.write(_RECORD_HEADER)
        f.write("# column 1: Loop number.\n")
        for loop in range(nloops):
            f.write(f"{loop}, {stage}, {10 * (loop + 1)}, 100, 0.1mJy/beam, 0.01, {chunk_num}.5, 0.1, 0.0\n")
    return record_file


def _read_rows(record_file):
    with open(record_file) as f:
        return [line.rstrip("\n") for line in f if line.strip() and not line.startswith("#")]


@pytest.mark.casa
def test_gather_clean_records(tmp_path):
    """Per-chunk records are gathered into one record per stage, with the chunk prepended."""

    handler = _gather_handler(tmp_path, chunk_ranges=((0, 5), (6, 11), (12, 17)))

    # The multiscale step was skipped for the last chunk, and no singlescale was run
    _write_chunk_record(handler, 0, "multiscale", nloops=2)
    _write_chunk_record(handler, 1, "multiscale", nloops=3)

    record_files = handler.task_gather_clean_records()

    out_file = os.path.join(str(tmp_path), "cube_multiscale_record.txt")
    assert record_files == [out_file]
    assert not os.path.exists(tmp_path / "cube_singlescale_record.txt")

    rows = _read_rows(out_file)
    assert rows[0] == "chunk, chan_start, chan_end, " + _RECORD_HEADER.rstrip("\n")
    assert len(rows) == 1 + 2 + 3
    assert rows[1].startswith("0, 0, 5, 0, multiscale, 10,")
    assert rows[-1].startswith("1, 6, 11, 2, multiscale, 30,")

    with open(out_file) as f:
        text = f.read()
    assert "# column 1: Loop number." in text
    assert text.count("# column 1: Loop number.") == 1
    assert "# No record for chunks (step not run or skipped): 2\n" in text


@pytest.mark.casa
def test_gather_clean_records_keeps_existing_without_chunks(tmp_path):
    """With no chunk records left, an already gathered record is not overwritten."""

    handler = _gather_handler(tmp_path)

    out_file = tmp_path / "cube_multiscale_record.txt"
    out_file.write_text("already gathered\n")

    assert handler.task_gather_clean_records() == []
    assert out_file.read_text() == "already gathered\n"


@pytest.mark.casa
@pytest.mark.parametrize("do_cleanup_in_gather", [True, False])
def test_complete_gather_keeps_clean_records(tmp_path, do_cleanup_in_gather):
    """Gathering into cubes keeps the clean records, even when the chunks are cleaned up."""

    handler = _gather_handler(tmp_path)
    _stub_gather(handler)

    for chunk_num in handler.chunk_params:
        for stage in ["multiscale", "singlescale"]:
            _write_chunk_record(handler, chunk_num, stage)

    cwd = os.getcwd()
    try:
        handler.task_complete_gather_into_cubes(root_name="all",
                                                do_cleanup_in_gather=do_cleanup_in_gather)
    finally:
        os.chdir(cwd)

    for stage in ["multiscale", "singlescale"]:
        rows = _read_rows(tmp_path / f"cube_{stage}_record.txt")
        assert len(rows) == 1 + 2 * 2
        assert rows[-1].startswith(f"1, 6, 11, 1, {stage},")

    if do_cleanup_in_gather:
        assert _chunk_files(tmp_path) == []


@pytest.mark.casa
def test_gather_clean_records_in_temp_dir(tmp_path):
    """With a temp dir in use, the records are gathered there, to be moved back with the cubes."""

    temp_dir = tmp_path / "temp"
    temp_dir.mkdir()

    handler = _bare_chunked_handler(_StubKeyHandler(None), str(temp_dir), [(0, 5)])
    handler.image_root = "cube"
    handler._uses_tempdir = True
    handler._orig_imaging_dir = str(tmp_path) + os.sep
    handler._this_imaging_dir = str(temp_dir)

    _write_chunk_record(handler, 0, "multiscale")

    assert handler.task_gather_clean_records() == [os.path.join(str(temp_dir), "cube_multiscale_record.txt")]
    assert not os.path.exists(tmp_path / "cube_multiscale_record.txt")


@pytest.mark.casa
def test_gather_clean_records_without_comments(tmp_path):
    """Records with blank lines and no column descriptions are still gathered."""

    handler = _gather_handler(tmp_path, chunk_ranges=((0, 5),))

    record_file = f"{handler.chunk_params[0]['full_imagename']}_singlescale_record.txt"
    with open(record_file, "w") as f:
        f.write(_RECORD_HEADER)
        f.write("\n")
        f.write("0, hogbom, 10, 100, 0.1mJy/beam, 0.01, 0.5, 0.1, 0.0\n")

    handler.task_gather_clean_records()

    out_file = tmp_path / "cube_singlescale_record.txt"
    assert _read_rows(out_file) == [
        "chunk, chan_start, chan_end, " + _RECORD_HEADER.rstrip("\n"),
        "0, 0, 5, 0, hogbom, 10, 100, 0.1mJy/beam, 0.01, 0.5, 0.1, 0.0",
    ]
    assert "numbered from after chan_end" not in out_file.read_text()


@pytest.mark.casa
def test_complete_gather_dry_run_skips_clean_records(tmp_path):
    """A dry run does not write the gathered records."""

    handler = _gather_handler(tmp_path)
    handler._dry_run = True
    _stub_gather(handler)
    _write_chunk_record(handler, 0, "multiscale")

    cwd = os.getcwd()
    try:
        handler.task_complete_gather_into_cubes(root_name="all")
    finally:
        os.chdir(cwd)

    assert not os.path.exists(tmp_path / "cube_multiscale_record.txt")


@pytest.mark.casa
def test_parallel_chunk_jobs_keep_clean_records(tmp_path):
    """Chunks imaged in separate jobs, each in its own temp dir, keep their records for a later gather job."""

    orig_dir = tmp_path / "imaging"
    orig_dir.mkdir()
    chunk_ranges = [(0, 5), (6, 11)]

    def chunk_job_handler(temp_name):
        temp_dir = tmp_path / temp_name
        temp_dir.mkdir()
        handler = _bare_chunked_handler(_StubKeyHandler(None), str(temp_dir), chunk_ranges)
        handler.image_root = "cube"
        handler.skip_target = False
        handler.recipe = "phangsalma"
        handler.make_temp_dir = True
        handler.copy_ms_to_temp = False
        handler._uses_tempdir = True
        handler._orig_imaging_dir = str(orig_dir)
        handler._this_imaging_dir = str(temp_dir)
        handler.full_vis_file = str(orig_dir / "cube.ms")
        return handler

    cwd = os.getcwd()
    try:
        # One job per chunk, each writing its record in its own temp dir
        for chunk_num in range(len(chunk_ranges)):
            handler = chunk_job_handler(f"temp_{chunk_num}")
            _write_chunk_record(handler, chunk_num, "multiscale")
            handler.run_imaging(
                chunk_num=chunk_num,
                do_dirty_image=False,
                do_revert_to_dirty=False,
                do_read_clean_mask=False,
                do_multiscale_clean=False,
                do_revert_to_multiscale=False,
                do_singlescale_mask=False,
                do_singlescale_clean=False,
                do_revert_to_singlescale=False,
                do_recombine_cubes=False,
            )
            assert not os.path.exists(tmp_path / f"temp_{chunk_num}")
            assert os.path.isfile(orig_dir / f"cube_chan{chunk_ranges[chunk_num][0]}_"
                                             f"{chunk_ranges[chunk_num][1]}_multiscale_record.txt")

        # A separate gather job, whose own temp dir was never made
        gather_handler = chunk_job_handler("temp_gather")
        os.rmdir(tmp_path / "temp_gather")
        _stub_gather(gather_handler)
        gather_handler.task_complete_gather_into_cubes(root_name="all", do_cleanup_in_gather=True)
    finally:
        os.chdir(cwd)

    rows = _read_rows(orig_dir / "cube_multiscale_record.txt")
    assert len(rows) == 1 + 2 * 2
    assert rows[1].startswith("0, 0, 5, ")
    assert rows[-1].startswith("1, 6, 11, ")

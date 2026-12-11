"""imagingHandler

This module makes images and cubes out of the uv data products created by uvdataHandler, imaging in
chunks of channels when cube sizes are large.

This code needs to be run inside CASA.

"""

import datetime
import glob
import logging
import os
import warnings
from copy import deepcopy, copy

import numpy as np

# Check casa environment by importing CASA-only packages
from .check_imports import is_casa_installed
casa_enabled = is_casa_installed()

logger = logging.getLogger(__name__)

if casa_enabled:
    logger.debug('casa_enabled = True')
else:
    logger.debug('casa_enabled = False')

if casa_enabled:

    from . import casaImagingRoutines as imr
    from . import casaMaskingRoutines as msr
    from . import casaStuff
    from . import handlerTemplate
    from . import utilsFilenames
    from . import utilsLines as lines
    from .clean_call import CleanCall, CleanCallFunctionDecorator
    from .utilsSingleDish import get_dish_diameter, prepare_sd_image, move_sd_psf

    class ImagingChunkedHandler(handlerTemplate.HandlerTemplate):

        ############
        # __init__ #
        ############

        def __init__(
            self,
            target,
            config,
            product,
            key_handler,
            dry_run = False,
            chunksize=10,
            imaging_method='tclean',
            recipe='phangsalma',
            set_cell_imsize_on_init=True,
            force_square=False,
            oversamp=5,
            check_overrides=True,
            make_temp_dir=True,
            temp_key=None,
            temp_path=None,
            copy_ms_to_temp=False,
            ):
            """
            Class to makes image cubes out of uv data for imaging a single spectral line.

            Parameters
            ----------
            target : str
                The target name.
            config : str
                The configuration name.
            product : str
                The product name.
            key_handler : dict
                The key handler dictionary.
            dry_run : bool, optional
                If True, do not actually make the images. Defaults to False.
            chunksize : int, optional
                The number of channels per image cube. Defaults to 10.
            imaging_method : str, optional
                The imaging method. Defaults to 'tclean'.
            recipe : str, optional
                The recipe. Defaults to 'phangsalma'.
            set_cell_imsize_on_init : bool, optional
                If True, set the cell size on initialization. Defaults to True.
            force_square : bool, optional
                If True, force the image size to be square. Defaults to False.
            oversamp : int, optional
                The oversampling factor of pixels per beam FWHM. Defaults to 5.
            check_overrides : bool, optional
                If True, apply user-set 'cell', 'deltara' and 'deltadec' overrides
                from the override key file, as in ImagingHandler. Defaults to True.
            make_temp_dir : bool, optional
                If True, make a temporary directory. Defaults to True.
            temp_key : str, optional
                The temporary key. Defaults to None.
            temp_path : str, optional
                The temporary path. Defaults to None. Set this to specify an independent path for the
                temporary directory that is unassociated with the default imaging directory.
            """

            # inherit template class
            super().__init__(key_handler = key_handler, dry_run = dry_run)

            # Check existence in the keyhandler
            assert target in self._kh.get_targets()
            assert config in self._kh.get_interf_configs()
            assert product in self._kh.get_line_products()

            self.target = target
            self.config = config
            self.product = product

            # Linear mosaic targets have no MS of their own, so there is nothing to image.
            # Skip them gracefully, as the standard ImagingHandler does
            self.skip_target = self._kh.is_target_linmos(self.target)
            if self.skip_target:
                logger.warning(f"Target {self.target} is a linear mosaic, so has no visibilities to image. "
                               "Skipping.")
                self.chunk_params = {}
                self.nchunks = 0
                return

            # Enforce that chunked imaging be used for cubes only.
            # Otherwise, there's no need for this approach:
            is_line_product = self.product in self._kh.get_line_products()
            if not is_line_product:
                raise Exception("ImagingChunkedHandler is only implemented for creating data cubes."
                                " Use the normal imaging approach for imaging continuum data.")

            if chunksize == 1:
                raise Exception("chunksize must be greater than 1.")

            self._orig_imaging_dir = self._kh.get_imaging_dir_for_target(self.target, changeto=True)

            # Get the visibility name
            self.vis_file = utilsFilenames.get_vis_filename(target=target, product=product,
                                                            config=config)

            self.full_vis_file = os.path.join(self._orig_imaging_dir, self.vis_file)

            self.image_root = utilsFilenames.get_cube_filename(target=target, product=product, config=config,
                                                               casa=True, casaext='')

            if imaging_method not in ['tclean', 'sdintimaging']:
                logger.error('imaging_method should be either tclean or sdintimaging')
                raise Exception('imaging_method should be either tclean or sdintimaging')

            self.imaging_method = imaging_method

            known_recipes = ['phangsalma']
            if recipe not in known_recipes:
                logger.error("Recipe not known " + recipe)
                return (None)
            self.recipe = recipe

            self.recipe_list = self._kh.get_imaging_recipes(config=config, product=product)

            # Line setup:
            this_line_tag = self._kh.get_line_tag_for_line_product(product=product)
            if this_line_tag not in lines.line_list.keys():
                logger.error("Did not find line in line_list " + this_line_tag)
                raise Exception("Did not find line in line_list " + this_line_tag)
            self.line_tag = this_line_tag

            self.rest_freq_ghz = lines.line_list[this_line_tag]

            # Make needed directories
            self._kh.make_missing_directories(imaging=True)

            # Want to call this only once, then use throughout
            # TODO: this will fail if false as we need it for the base call.
            # Could just not give the option and force computing this on init
            if set_cell_imsize_on_init:
                self.set_cube_cell_and_imsize(
                    force_square=force_square, oversamp=oversamp,
                    check_overrides=check_overrides)

            # Find the number of channels in the MS to image
            # This defaults to using all (assuming it's a staged MS)
            #TODO: handle not imaging all channels and spw != 0.
            self.set_channel_num(spw=0)

            # Build the initial clean call to define our channel chunk ranges.
            self.base_clean_call = CleanCall(self.recipe_list, use_chunks=True, nchan=self.nchan)

            self.chunksize = chunksize

            self.chunk_channel_starts, self.chunk_channel_ends = \
                self.base_clean_call.return_chunked_channel_ranges(chunksize=chunksize)

            # If we're moving things around, take note of that here
            self.make_temp_dir = make_temp_dir
            self.copy_ms_to_temp = copy_ms_to_temp

            if self.make_temp_dir:
                if temp_path is None:
                    if temp_key is None:
                        self.temp_key = datetime.datetime.now().strftime("%Y-%m-%d-%H-%M-%S-%f")
                    self._this_imaging_dir = f"{self._orig_imaging_dir}/temp_{self.image_root}_{self.temp_key}"
                else:
                    self._this_imaging_dir = temp_path

                if self.copy_ms_to_temp:
                    # The full visibility file will be in the imaging directory
                    self.full_vis_file = os.path.join(self._this_imaging_dir, self.vis_file)

            else:
                self._this_imaging_dir = self._orig_imaging_dir

            # Set a flag to check on whether we need to move clean-up the final products
            self._uses_tempdir = make_temp_dir

            self.configure_chunk_parameters()

        @property
        def tempdir_exists(self):
            """Return True if a temporary imaging directory was created and still exists on disk."""
            return self._uses_tempdir and os.path.isdir(self._this_imaging_dir)

        def set_channel_num(self, spw=0):
            '''
            Set number of channels from the linked MS.
            '''

            msmd = casaStuff.msmdtool()
            msmd.open(self.full_vis_file)
            self.nchan = msmd.nchan(spw)
            msmd.close()

            logger.info("Found {} channels in the vis file.".format(self.nchan))


        def configure_chunk_parameters(self):
            '''
            Create dictionaries with the required meta data for tracking the
            '''

            # Make a dictionary of the split MS names
            base_chunk_params = {'vis_name': None,
                                 'channel_range': [],
                                 'status': None}

            self.chunk_params = {}

            for chunk_num, (chan_start, chan_end) in enumerate(zip(self.chunk_channel_starts,
                                                                   self.chunk_channel_ends)):

                chan_end = int(chan_end)
                chan_start = int(chan_start)

                self.chunk_params[chunk_num] = deepcopy(base_chunk_params)

                # Channel range
                self.chunk_params[chunk_num]['channel_range'] = [chan_start, chan_end]

                # Vis file names
                chan_label = "{0}_{1}".format(chan_start, chan_end)

                # this_vis_name = "{0}_chan{1}".format(self.vis_file, chan_label)
                this_vis_name = self.full_vis_file

                self.chunk_params[chunk_num]['vis_name'] = this_vis_name

                self.chunk_params[chunk_num]['full_vis_name'] = self.full_vis_file

                # Image names

                this_image_name = "{0}_chan{1}".format(self.image_root, chan_label)
                self.chunk_params[chunk_num]['image_name'] = this_image_name

                full_imagename = "{0}/{1}".format(self._this_imaging_dir,
                                                  this_image_name)
                self.chunk_params[chunk_num]['full_imagename'] = full_imagename

            self.nchunks = len(self.chunk_params)

        ###############
        # _fname_dict #
        ###############

        def _fname_dict(
            self,
            imagename,
            imaging_method='tclean',
            ):
            """
            Handles file names used in the imaging processes.
            Cubes only for the chunked imaging process.
            """
            fname_dict = {}

            fname_dict['root'] = imagename
            fname_dict['suffix'] = ''
            if imaging_method == 'tclean':
                fname_dict['image'] = imagename + '.image'
                fname_dict['model'] = imagename + '.model'
                fname_dict['residual'] = imagename + '.residual'
                fname_dict['mask'] = imagename + '.mask'
                fname_dict['pb'] = imagename + '.pb'
                fname_dict['psf'] = imagename + '.psf'
                fname_dict['weight'] = imagename + '.weight'
                fname_dict['sumwt'] = imagename + '.sumwt'
            elif imaging_method == 'sdintimaging':
                fname_dict['image'] = imagename + '.joint.cube.image'
                fname_dict['model'] = imagename + '.joint.cube.model'
                fname_dict['residual'] = imagename + '.joint.cube.residual'
                fname_dict['mask'] = imagename + '.joint.cube.mask'
                fname_dict['pb'] = imagename + '.joint.cube.pb'
                fname_dict['psf'] = imagename + '.joint.cube.psf'
                fname_dict['weight'] = imagename + '.joint.cube.weight'
                fname_dict['sumwt'] = imagename + '.joint.cube.sumwt'

            return fname_dict


        def run_imaging(
                self,
                chunk_num=None,
                do_all=False,
                do_dirty_image=False,
                do_revert_to_dirty=False,
                do_read_clean_mask=False,
                skip_multiscale_if_mask_empty=True,
                do_multiscale_clean=False,
                do_revert_to_multiscale=False,
                do_singlescale_mask=False,
                singlescale_mask_high_snr=None,
                singlescale_mask_low_snr=None,
                singlescale_mask_absolute=True,
                skip_singlescale_if_mask_empty=True,
                do_singlescale_clean=False,
                do_revert_to_singlescale=False,
                do_recombine_cubes=False,
                do_export_to_fits=True,
                do_cleanup=True,
                do_cleanup_in_gather=False,
                convergence_fracflux=0.01,
                convergence_noise_z_threshold=None,
                singlescale_threshold_value=1.0,
                channel_noise_sigma_threshold=None,
                max_loops=20,
                niter_saturation_perchan=1000,
                cycleniter_saturation_value=1000,
                extra_ext_in=None,
                suffix_in=None,
                extra_ext_out=None,
                dynamic_sizing=True,
                force_square=False,
                overwrite=False,
                ):
            """
            Run the imaging process.

            The clean convergence is set by the convergence_fracflux and
            convergence_noise_z_threshold parameters.

            - convergence_fracflux is the fractional flux threshold between imaging loops.
                Convergence is reached when the fractional flux change is less than this value.
            - convergence_noise_z_threshold is the noise threshold in z-scores.
                Convergence is reached when the z-score test is less than this value. By default,
                this is disabled by setting to None. We suggest setting this to 2.0 when enabled
                as a conservative choice.

            Parameters
            ----------
            do_all : bool
                If True, do all steps.
            do_dirty_image : bool
                If True, make a dirty image.
            do_revert_to_dirty : bool
                If True, revert to dirty image.
            do_read_clean_mask : bool
                If True, read clean mask.
            skip_multiscale_if_mask_empty : bool
                If True, will not perform multiscale cleaning if 
                clean mask is empty
            do_multiscale_clean : bool
                If True, multiscale clean.
            do_revert_to_multiscale : bool
                If True, revert to multiscale clean.
            do_singlescale_mask : bool
                If True, make singlescale mask.
            singlescale_mask_high_snr : float
                High SNR threshold for singlescale mask.
            singlescale_mask_low_snr : float
                Low SNR threshold for singlescale mask.
            singlescale_mask_absolute : bool
                If True, use absolute threshold for singlescale mask. Default is True.
            do_singlescale_clean : bool
                If True, singlescale clean.
            do_revert_to_singlescale : bool
                If True, revert to singlescale clean.
            do_recombine_cubes : bool
                If True, gather the chunks into final cubes once all chunks are imaged.
            do_export_to_fits : bool
                If True, export ms data folders into fits-format image cube files.
            do_cleanup : bool
                If True, remove the per-chunk imaging products once the cubes are
                gathered and exported.
            do_cleanup_in_gather : bool
                If True, remove each stage's per-chunk imaging products as soon as
                that stage is gathered into cubes, rather than at the end. Lowers
                the peak disk usage, but means a stage cannot be re-gathered without
                re-imaging. Not switched on by do_all. Default is False.
            convergence_fracflux : float
                Fractional flux convergence threshold for multiscale clean. Default is 0.01.
            convergence_noise_z_threshold : float
                Noise convergence threshold for multiscale clean. Default is None. A suggested
                value to use is 2.0, i.e. the null hypothesis is rejected if the z-score is
                greater than 2.0.
            singlescale_threshold_value : float
                Threshold value for singlescale clean. Default is 1.0.
            channel_noise_sigma_threshold : float
                Threshold value for defining a channel as purely noise. Default is None,
                which will not perform this check.
            max_loops : int
                Maximum number of clean loops for the multiscale and singlescale
                clean stages. Default is 20.
            niter_saturation_perchan : float
                Maximum niter per channel for each clean call in the multiscale and
                singlescale clean loops. Default is 1000.
            cycleniter_saturation_value : float
                Maximum cycleniter for each clean call in the multiscale and
                singlescale clean loops. Default is 1000.
            extra_ext_in : str
                Extra extension for input files.
            suffix_in : str
                Suffix for input files.
            extra_ext_out : str
                Extra extension for output files.
            recipe : str
                The recipe. Default is 'phangsalma'.
            make_directories : bool
                Create missing directories.
            dynamic_sizing : bool
                Use dynamic sizing.
            force_square : bool
                Force the image size to be square.
            export_dirty : bool
                If True, export dirty images.
            export_multiscale : bool
                If True, export multiscale images.
            overwrite : bool
                Overwrite existing files.

            """

            if do_all:
                do_dirty_image = True
                # debateable ...
                do_revert_to_dirty = True
                do_read_clean_mask = True
                do_multiscale_clean = True
                # debateable ...
                do_revert_to_multiscale = True
                do_singlescale_mask = True
                do_singlescale_clean = True
                # debateable ...
                do_revert_to_singlescale = True
                do_export_to_fits = True
                do_cleanup = True

            if self.skip_target:
                logger.warning(f"Target {self.target} is a linear mosaic. Skipping imaging.")
                return

            cwd = os.getcwd()

            # Create the imaging directory if it doesn't exist
            if not os.path.exists(self._this_imaging_dir):
                os.makedirs(self._this_imaging_dir)

            # Change to the relevant directory
            os.chdir(self._this_imaging_dir)

            # Copy the MS to the temp directory if it doesn't exist
            if self.make_temp_dir and self.copy_ms_to_temp:
                if not os.path.exists(self.full_vis_file):
                    os.system(f"cp -r {os.path.join(self._orig_imaging_dir, self.vis_file)} {self._this_imaging_dir}")

            # print starting message
            logger.info("")
            logger.info("--------------------------------------------------------")
            logger.info("START: Imaging target " + self.target + " config " + self.config + " product " + self.product)
            logger.info("--------------------------------------------------------")
            logger.info('Imaging recipe: ' + self.recipe)

            if self.recipe == 'phangsalma':
                self.recipe_phangsalma_imaging(
                    chunk_num=chunk_num,
                    extra_ext_in=extra_ext_in,
                    suffix_in=suffix_in,
                    extra_ext_out=extra_ext_out,
                    # imaging_method_override=None,
                    do_dirty_image=do_dirty_image,
                    do_revert_to_dirty=do_revert_to_dirty,
                    do_read_clean_mask=do_read_clean_mask,
                    skip_multiscale_if_mask_empty=skip_multiscale_if_mask_empty,
                    do_multiscale_clean=do_multiscale_clean,
                    do_revert_to_multiscale=do_revert_to_multiscale,
                    do_singlescale_mask=do_singlescale_mask,
                    singlescale_mask_high_snr=singlescale_mask_high_snr,
                    singlescale_mask_low_snr=singlescale_mask_low_snr,
                    singlescale_mask_absolute=singlescale_mask_absolute,
                    do_singlescale_clean=do_singlescale_clean,
                    do_revert_to_singlescale=do_revert_to_singlescale,
                    do_recombine_cubes=do_recombine_cubes,
                    do_export_to_fits=do_export_to_fits,
                    do_cleanup=do_cleanup,
                    do_cleanup_in_gather=do_cleanup_in_gather,
                    convergence_fracflux=convergence_fracflux,
                    convergence_noise_z_threshold=convergence_noise_z_threshold,
                    channel_noise_sigma_threshold=channel_noise_sigma_threshold,
                    singlescale_threshold_value=singlescale_threshold_value,
                    max_loops=max_loops,
                    niter_saturation_perchan=niter_saturation_perchan,
                    cycleniter_saturation_value=cycleniter_saturation_value,
                    dynamic_sizing=dynamic_sizing,
                    force_square=force_square,
                    overwrite=overwrite,
                )

            os.chdir(cwd)

            # print ending message
            logger.info("--------------------------------------------------------")
            logger.info("END: Imaging target " + self.target + " config " + self.config + " product " + self.product)
            logger.info("--------------------------------------------------------")

        def return_valid_chunks(self, chunk_num=None):
            '''
            Allow specifying and validating running on a subset of chunk numbers.

            Parameters
            ----------
            chunk_num : int, list or None
                If None, will loop through all chunks. If a list or integer are given,
                this will loop through only the specified chunk numbers defined in
                `ImagingChunkedHandler.chunk_params`.

            Returns
            -------
            chunks_iter : list
                List of chunk numbers to be considered in a task.
            '''

            if chunk_num is None:
                chunks_iter = list(self.chunk_params.keys())
            else:
                if isinstance(chunk_num, list) or isinstance(chunk_num, np.ndarray):
                    chunks_iter = chunk_num
                elif isinstance(chunk_num, int):
                    chunks_iter = [chunk_num]
                else:
                    raise TypeError("Unable to parse chunk_num of given type {}. ".format(type(chunk_num)) +
                                    "chunk_num must be a list or integer.")

                # Ensure that all chunk numbers given are contained in self.chunk_params
                invalid_chunks = []
                for this_chunknum in chunks_iter:
                    if not this_chunknum in self.chunk_params:
                        invalid_chunks.append(this_chunknum)
                if len(invalid_chunks) > 0:
                    raise ValueError("Invalid chunk numbers given: {} ".format(invalid_chunks) +
                                     "Check self.chunk_params for valid chunk numbers.")

            return chunks_iter

        ##################################################################
        # Tasks - discrete steps on target, product, config combinations #
        ##################################################################

        # CASA Memo 13 shows that the MS splitting is likely not needed
        # https://drive.google.com/file/d/1_8JeN-MtDEqUYjRn7eIUbqcE0EyJeSqW/view

        # def task_split_chunked_vis(self, overwrite=False, chunk_num=None):
        #     '''
        #     Split out the specified chunk of channels.

        #     Parameters
        #     ----------
        #     overwrite : bool
        #         Overwrite an existing MS file for the chunk.
        #     chunk_num : int, list or None
        #         If None, will loop through all chunks. If a list or integer are given,
        #         this will loop through only the specified chunk numbers defined in
        #         `ImagingChunkedHandler.chunk_params`.
        #     '''

        #     chunks_iter = self.return_valid_chunks(chunk_num=chunk_num)

        #     # TODO: move to helper function.
        #     mytb = casaStuff.tbtool()
        #     mytb.open(self.full_vis_file, nomodify = True)
        #     colnames = mytb.colnames()
        #     if 'CORRECTED_DATA' in colnames:
        #         logger.info("Data has a CORRECTED column. Will use that.")
        #         use_column = 'CORRECTED'
        #     else:
        #         logger.info("Data lacks a CORRECTED column. Will use DATA column.")
        #         use_column = 'DATA'
        #     mytb.close()

        #     for ii, key in enumerate(chunks_iter):

        #         this_vis_chunk = self.chunk_params[key]['full_vis_name']
        #         chan_start, chan_stop = self.chunk_params[key]['channel_range']

        #         logger.info("Splitting chunk number {0} for channels {1}~{2}".format(ii, chan_start,
        #                                                                             chan_stop))

        #         if os.path.exists(this_vis_chunk):
        #             if overwrite:
        #                 os.system("rm -rf {}".format(this_vis_chunk))
        #             else:
        #                 logger.info("Chunked vis for channels {} already exists. Skipping".format(key))
        #                 continue

        #         #TODO: how to handle multiple SPWs? This assumes the data has been staged so that the
        #         # channel numbers would all match in frequency.

        #         casaStuff.split(vis=self.full_vis_file, outputvis=this_vis_chunk,
        #                         spw='*:{0}~{1}'.format(chan_start, chan_stop),
        #                         datacolumn=use_column)


        def task_split_cube_to_chunks(self, imagename, overwrite=False, chunk_num=None,
                                      specaxis_name="Frequency"):
            '''
            Split a given cube into the channel chunks.

            Parameters
            ----------
            overwrite : bool
                Overwrite an existing MS file for the chunk.
            chunk_num : int, list or None
                If None, will loop through all chunks. If a list or integer are given,
                this will loop through only the specified chunk numbers defined in
                `ImagingChunkedHandler.chunk_params`.
            '''

            chunks_iter = self.return_valid_chunks(chunk_num=chunk_num)

            myia = casaStuff.iatool()
            myrg = casaStuff.rgtool()

            myia.open(imagename)

            # Find the spectral axis
            csys = myia.coordsys()
            try:
                spec_axis = np.where(np.asarray(csys.names()) == specaxis_name)[0][0]
            except IndexError:
                myia.close()

                raise IndexError("Cannot find spectral axis" + specaxis_name + " in " +
                                str(csys.names()))

            # Check given number of channels
            cube_shape = list(myia.shape())
            ndims = len(cube_shape)

            for ii, key in enumerate(chunks_iter):

                chan_start, chan_stop = self.chunk_params[key]['channel_range']
                chan_label = "{0}_{1}".format(chan_start, chan_stop)

                logger.info("Splitting chunk number {0} for channels {1}~{2}".format(ii, chan_start,
                                                                                    chan_stop))

                this_chunk_imagename = "{0}_{1}".format(imagename, chan_label)

                if os.path.exists(this_chunk_imagename):
                    if overwrite:
                        os.system("rm -rf {}".format(this_chunk_imagename))
                    else:
                        logger.info("Chunked vis for channels {} already exists. Skipping".format(key))
                        continue

                lower_corner = [0] * ndims
                upper_corner = copy(cube_shape)

                # Set the channel
                lower_corner[spec_axis] = chan_start
                upper_corner[spec_axis] = chan_stop

                box = myrg.box(lower_corner, upper_corner)

                # Now make sliced image
                im_slice = myia.subimage(this_chunk_imagename,
                                         box)
                im_slice.done()

            myia.done()
            myia.close()


        def task_initialize_clean_call(
                self,
                chunk_num,
                stage='dirty',
        ):
            """
            Initialize a clean call object for a target, config, product
            combination and an imaging stage.
            """

            if not chunk_num in self.chunk_params:
                raise ValueError("chunk_num {} is not a valid chunk defined in chunk_params.".format(chunk_num))

            # Initialize from the base clean call mode on init
            clean_call = deepcopy(self.base_clean_call)

            vis_file = self.chunk_params[chunk_num]['vis_name']
            full_vis_file = self.chunk_params[chunk_num]['full_vis_name']

            if not os.path.isdir(full_vis_file):
                logger.error('Visibility file not found: ' + full_vis_file + " returning.")
                logger.error("vis_file for chunk does not exist. Run `task_split_chunked_vis` first.")
                return None

            if not hasattr(self, 'cell'):
                raise ValueError("Run self.set_cube_cell_and_imsize first.")
            clean_call.set_param('cell', self.cell, nowarning=True)
            clean_call.set_param('imsize', self.imsize, nowarning=True)

            # Set the visibility file (note that we assume we are in the working directory)

            clean_call.set_param('vis', self.full_vis_file, nowarning=True)

            # Set the output image file name (note no suffix for imaging root)
            image_root = self.chunk_params[chunk_num]['full_imagename']
            clean_call.set_param('imagename', image_root, nowarning=True)

            # Get the phase center associated with the target
            rastring, decstring = self._kh.get_phasecenter_for_target(target=self.target)
            phasecenter = 'J2000 {0} {1}'.format(rastring, decstring)
            clean_call.set_param('phasecenter', phasecenter)

            # Set the rest frequency or reference frequency
            if clean_call.get_param('specmode') != 'cube':
                logger.error('Line product detected but specmode is not cube.')
                raise Exception('Malformed clean call: Line product detected but specmode is not cube.')

            if stage == 'dirty':
                clean_call.set_param('deconvolver', 'hogbom')
            elif stage == 'multiscale':
                clean_call.set_param('deconvolver', 'multiscale')

                # Set the multiscale scales to use
                clean_call.set_multiscale_clean_scales(key_handler=self._kh,
                                                       config=self.config,
                                                       imaging_method=self.imaging_method,
                                                       )

            elif stage == 'singlescale':
                clean_call.set_param('deconvolver', 'hogbom')
            else:
                raise ValueError('stage must be one of [dirty, multiscale, singlescale].')

            clean_call.set_restfreq_ghz(self.rest_freq_ghz)

            # Set to the channel range given we split out max {chunksize} number of channels
            # Thus we can just specify -1 to image all channel in the split MS.
            chan_start, chan_end = self.chunk_params[chunk_num]['channel_range']
            nchan = (chan_end - chan_start) + 1
            clean_call.set_param('nchan', nchan)

            # Set start and width
            clean_call.set_param('start', chan_start)
            clean_call.set_param('width', 1)

            if self.imaging_method == 'sdintimaging':
                # Put in sdintimaging specific parameters to point at the SD image and PSF
                image_name = clean_call.get_param('imagename')
                clean_call.set_param('usedata', 'sdint')

                sdimage_name = image_name + '.sd'
                sdpsf_name = image_name + '.sd.psf'

                # If we haven't already generated the PSF, leave this blank so
                # the task will do it
                if not os.path.exists(sdpsf_name):
                    sdpsf_name = ''

                clean_call.set_param('sdimage', sdimage_name)
                clean_call.set_param('sdpsf', sdpsf_name)

            return (clean_call)

        def set_cube_cell_and_imsize(self, force_square=False, oversamp=5, check_overrides=True):
            '''
            Set a single cell and imsize for all chunks.

            This calls casaImagingRoutines.estimate_cell_and_imsize() first,
            then applies user-defined overrides (cell, deltara, deltadec; all in
            arcsec) if they exist, following ImagingHandler.task_pick_cell_and_imsize().
            '''

            logger.info("")
            logger.info("&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%")
            logger.info("Calculating target cell size and image size for:")
            logger.info(self.vis_file)
            logger.info("&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%")
            logger.info("")

            # Call the estimating routine
            if not self._dry_run:
                cell, imsize = \
                    imr.estimate_cell_and_imsize(self.full_vis_file,
                                                 oversamp,
                                                 force_square=force_square)
            else:
                cell, imsize = '0.1arcsec', [1000, 1000]
                logger.info('DRY RUN skips calling imr.estimate_cell_and_imsize()')

            imsize = [int(x) for x in imsize]

            logger.info('cell={0}; imsize={1}'.format(cell, imsize))

            # Check user-defined overriding parameters: cell deltara deltadec
            # (pixel size and width/height of the field of view in arcsec).
            # Search order: target_config_product -> target_config -> target -> all
            if check_overrides:
                override_keys = [
                    self.target + '_' + self.config + '_' + self.product,
                    self.target + '_' + self.config,
                    self.target,
                    'all',
                ]
                override_cell = None
                override_deltara = None
                override_deltadec = None
                for override_key in override_keys:
                    if override_cell is None:
                        override_cell = self._kh.get_overrides(override_key, 'cell')
                    if override_deltara is None:
                        override_deltara = self._kh.get_overrides(override_key, 'deltara')
                    if override_deltadec is None:
                        override_deltadec = self._kh.get_overrides(override_key, 'deltadec')

                orig_cell_arcsec = float(str(cell).replace('arcsec', ''))
                if override_cell is not None:
                    logger.info('applying overriding cell ' + str(override_cell) + ' arcsec')
                    cell_arcsec = np.abs(float(override_cell))
                    cell = str(cell_arcsec) + 'arcsec'
                else:
                    cell_arcsec = orig_cell_arcsec

                # Recompute imsize so the field of view is preserved (or overridden),
                # always using an even number of pixels
                orig_imsize = list(imsize)
                if override_deltara is not None:
                    logger.info('applying overriding deltara ' + str(override_deltara) + ' arcsec')
                    deltara = np.abs(float(override_deltara))
                else:
                    deltara = orig_imsize[0] * orig_cell_arcsec
                if override_deltara is not None or cell_arcsec != orig_cell_arcsec:
                    imsize[0] = int(np.ceil(deltara / cell_arcsec / 2.0) * 2)

                if override_deltadec is not None:
                    logger.info('applying overriding deltadec ' + str(override_deltadec) + ' arcsec')
                    deltadec = np.abs(float(override_deltadec))
                else:
                    deltadec = orig_imsize[1] * orig_cell_arcsec
                if override_deltadec is not None or cell_arcsec != orig_cell_arcsec:
                    imsize[1] = int(np.ceil(deltadec / cell_arcsec / 2.0) * 2)

                if any(x is not None for x in [override_cell, override_deltara, override_deltadec]):
                    logger.info('cell={0}; imsize={1} (after overrides)'.format(cell, imsize))

            self.cell, self.imsize = cell, imsize


        @CleanCallFunctionDecorator
        def task_setup_sdintimaging(
                self,
                clean_call=None,
                asvelocity=True,
                overwrite=False,
                chunk_num=None,
        ):
            """
            Regrid existing TP image to the staged MS

            Parameters
            ----------
            clean_call : CleanCall object
            asvelocity : bool
            overwrite : bool
            chunk_num : int or None

            """

            if clean_call is None:
                logger.warning("Require a clean_call object. Returning.")
                return None

            # Convert the fits file to an MS
            sd_fits_file = self._kh.get_sd_filename(target=self.target,
                                                    product=self.product,
                                                    )
            sd_image_file = clean_call.get_param('imagename') + '.sd'

            if not os.path.exists(sd_image_file) or overwrite:

                prepare_sd_image(
                    sd_fits_file=sd_fits_file,
                    sd_image_file=sd_image_file,
                    clean_call=clean_call,
                    asvelocity=asvelocity,
                )

                if chunk_num is not None:
                    start_chan = self.chunk_channel_starts[chunk_num]
                    end_chan = self.chunk_channel_ends[chunk_num]

                    casaStuff.imsubimage(
                        imagename=sd_image_file,
                        outfile=sd_image_file+"_chunked",
                        overwrite=True,
                        chans=f"{start_chan}~{end_chan}",
                    )
                    os.system(f"rm -rf {sd_image_file}")
                    os.system(f"mv {sd_image_file}_chunked {sd_image_file}")

            # If we're sdintimaging, set the dish diameter from the SD image file
            dishdia = get_dish_diameter(
                sdimage=sd_image_file,
            )
            clean_call.set_param("dishdia", dishdia)

            return sd_image_file, clean_call


        def task_gather_into_cube(self, root_name=None,
                                  remove_chunks=False,
                                  overwrite=False):
            '''
            Gather the chunked data into a final cube.

            Returns
            -------
            complete : bool
                True if every image type with chunks on disk now has a final
                cube, i.e. the chunks can safely be removed.
            '''

            if root_name is not None:
                root_name_label = "_{}".format(root_name)
            else:
                root_name_label = ""

            # These are the final cube names. We'll loop over cube products to concat together
            fname_dict = self._fname_dict(imagename="{0}{1}".format(self.image_root, root_name_label),
                                          imaging_method=self.imaging_method)

            del fname_dict['root']
            del fname_dict['suffix']

            # Make dictionary to track existing chunked image names
            chunk_fname_dict = dict.fromkeys(fname_dict)

            # We can't concat non cube products:
            skip_types = ['sumwt', 'weight']
            # If a temp dir was used but has since been removed, search the original imaging dir
            if not self.tempdir_exists:
                effective_imaging_dir = self._orig_imaging_dir
            else:
                effective_imaging_dir = self._this_imaging_dir

            # Track image types whose final cube could not be made
            incomplete_types = []

            # With the chunk names sorted, concat into cubes
            for img_type in fname_dict:

                chunk_fname_dict[img_type] = []

                missing_chunks = []

                logger.info("Concatenating chunks of type {} into a final cube".format(img_type))

                for chunk_num in self.chunk_params:

                    this_imagename = "{0}/{1}{2}.{3}".format(effective_imaging_dir,
                                                             self.chunk_params[chunk_num]['image_name'],
                                                             root_name_label, img_type)
                    logger.info("Image {} ".format(this_imagename))
                    if not os.path.exists(this_imagename):
                        #try sdintimaging:
                        this_imagename = "{0}/{1}{2}.joint.cube.{3}".format(
                            effective_imaging_dir,
                            self.chunk_params[chunk_num]['image_name'],
                            root_name_label, img_type)

                        if not os.path.exists(this_imagename):
                            missing_chunks.append(chunk_num)
                            continue

                    chunk_fname_dict[img_type].append(this_imagename)
                if img_type in skip_types:
                    continue

                if len(chunk_fname_dict[img_type]) != self.nchunks:
                    # Only a partial set of chunks is a problem: if none exist, there is
                    # nothing to lose by cleaning up
                    if len(chunk_fname_dict[img_type]) > 0:
                        incomplete_types.append(img_type)
                    logger.error("Existing imaging products for type {} do not match the expected number of chunks.".format(img_type) +
                                "This cube will not be made.")
                    if len(missing_chunks) > 0:
                        logger.error("Missing the following chunks for the {0}: {1}".format(img_type, missing_chunks))
                        logger.error("The concatenated cube cannot be made for {}".format(img_type))
                    continue

                if len(missing_chunks) > 0:
                    logger.error("Missing the following chunks for the {0}: {1}".format(img_type, missing_chunks))
                    logger.error("The concatenated cube cannot be made for {}".format(img_type))
                    continue
                if os.path.exists(fname_dict[img_type]):
                    if overwrite:
                        os.system("rm -rf {}".format(fname_dict[img_type]))
                    else:
                        logger.warn("Cube name {} already exists. Skipping.".format(fname_dict[img_type]) +
                                    " Enable overwrite=True to force writing a new version.")
                        continue

                # If only one chunk exists, just copy it
                if len(chunk_fname_dict[img_type]) == 1:
                    logger.info("Only one chunk found for {}. Copying instead of concatenating.".format(img_type))
                    os.system("cp -r {0} {1}".format(this_imagename, self._orig_imaging_dir+fname_dict[img_type]))

                # Otherwise concatenate
                else:
                    ia = casaStuff.image()
                    im = ia.imageconcat(outfile=fname_dict[img_type],
                        infiles=chunk_fname_dict[img_type])
                    im.done()
                    ia.close()

                if not (os.path.exists(fname_dict[img_type]) or
                        os.path.exists(self._orig_imaging_dir + fname_dict[img_type])):
                    logger.error(f"Cube {fname_dict[img_type]} was not written.")
                    incomplete_types.append(img_type)

            # (optional) clean up the per chunk imaging products
            if remove_chunks:
                logger.info("Removing chunked imaging products for image type {}".format(root_name))
                for img_type in list(chunk_fname_dict) + skip_types:
                    if chunk_fname_dict[img_type] is None or len(chunk_fname_dict[img_type]) == 0:
                        continue
                    for chunk_imagename in chunk_fname_dict[img_type]:
                        os.system("rm -rf {}".format(chunk_imagename))

            return len(incomplete_types) == 0


        @CleanCallFunctionDecorator
        def task_make_dirty_image(
                self,
                chunk_num=None,
                backup=True,
                gather_chunks_into_cube=False,
                remove_chunks=False,
        ):
            """
            Execute the attached clean call with zero iterations to create
            a dirty image.

            Set backup to True will make a copy of the dirty image as
            {imagename}_dirty.image
            """

            cwd = os.getcwd()

            chunks_iter = self.return_valid_chunks(chunk_num=chunk_num)

            logger.info("")
            logger.info("&%&%&%&%&%&%&%&%&%&%&%&%&%")
            logger.info("Making dirty images for {} chunks:".format(len(chunks_iter)))
            logger.info(str(chunks_iter))
            logger.info("&%&%&%&%&%&%&%&%&%&%&%&%&%")
            logger.info("")

            if not self._dry_run:

                os.chdir(self._this_imaging_dir)

                for ii, this_chunk_num in enumerate(chunks_iter):

                    # Make the chunk clean call:
                    this_clean_call = self.task_initialize_clean_call(this_chunk_num,
                                                                      stage='dirty',
                                                                      )

                    # Setup for sdintimaging
                    if self.imaging_method == "sdintimaging":
                        sd_image_file, this_clean_call = self.task_setup_sdintimaging(
                            clean_call=this_clean_call,
                            overwrite=False,
                            chunk_num=this_chunk_num,
                        )
                        if not sd_image_file:
                            logger.error('Error in setting up singledish for sdintimaging')
                            raise Exception("Error in setting up singledish for sdintimaging")

                    logger.info("")
                    logger.info("&%&%&%&%&%&%&%&%&%&%&%&%&%")
                    logger.info("Making dirty image for chunk {}:".format(this_chunk_num))
                    logger.info(str(this_clean_call.get_param('imagename')))
                    logger.info("This is {0} out of {1} to be imaged".format(ii+1, len(chunks_iter)))
                    logger.info("&%&%&%&%&%&%&%&%&%&%&%&%&%")
                    logger.info("")

                    imr.make_dirty_image(this_clean_call, imaging_method=self.imaging_method)
                    if backup:
                        imr.copy_imaging(
                            input_root=this_clean_call.get_param('imagename'),
                            output_root=this_clean_call.get_param('imagename') + '_dirty',
                            imaging_method=self.imaging_method,
                            wipe_first=True)

                    # If we're running sdintimaging, then we also need to move over the SD PSF
                    if self.imaging_method == "sdintimaging":
                        move_sd_psf(input_root=this_clean_call.get_param('imagename'))


            if gather_chunks_into_cube:
                self.task_gather_into_cube(root_name='dirty',
                                           remove_chunks=remove_chunks)

            os.chdir(cwd)


        @CleanCallFunctionDecorator
        def task_revert_to_imaging(
                self,
                clean_call=None,
                tag='dirty',
                chunk_num=None,
                revert_cube=False,
                verbose=False,
        ):
            """
            Reset the current imaging stack to an earlier imaging
            state. Requires a tag that will be used to define the old
            imaging moved into place. Wipes the current imaging.
            """

            chunks_iter = self.return_valid_chunks(chunk_num=chunk_num)

            if not self._dry_run:

                for ii, this_chunk_num in enumerate(chunks_iter):

                    # Make the chunk clean call:
                    this_clean_call = self.task_initialize_clean_call(this_chunk_num)

                    if verbose:
                        logger.info("")
                        logger.info("&%&%&%&%&%&%&%&%&%&%&%&%&%")
                        logger.info("Resetting to " + tag + " imaging:")
                        logger.info(str(this_clean_call.get_param('imagename')))
                        logger.info("This is chunk {0} out of {1}.".format(ii+1, len(chunks_iter)))
                        logger.info("&%&%&%&%&%&%&%&%&%&%&%&%&%")
                        logger.info("")

                    imr.copy_imaging(
                        input_root=this_clean_call.get_param('imagename') + '_' + tag,
                        output_root=this_clean_call.get_param('imagename'),
                        imaging_method=self.imaging_method,
                        wipe_first=True)

                    # If we're running sdintimaging, then we also need to move over the SD PSF
                    if self.imaging_method == "sdintimaging":
                        move_sd_psf(input_root=this_clean_call.get_param('imagename')  + '_' + tag,
                                    output_root=this_clean_call.get_param('imagename'),
                                    )


                # If it exists, try to revert the whole cube.
                if revert_cube:
                    raise NotImplementedError

                    if verbose:
                        logger.info("")
                        logger.info("&%&%&%&%&%&%&%&%&%&%&%&%&%")
                        logger.info("Resetting to " + tag + " imaging:")
                        logger.info(str(this_clean_call.get_param('imagename')))
                        logger.info("&%&%&%&%&%&%&%&%&%&%&%&%&%")
                        logger.info("")

                    imr.copy_imaging(
                        input_root=clean_call.get_param('imagename') + '_' + tag,
                        output_root=clean_call.get_param('imagename'),
                        imaging_method=imaging_method,
                        wipe_first=True)


        def task_read_clean_mask(
                self,
                chunk_num=None,
        ):
            """
            Identify the clean mask associated with the target and
            product, read it from disk (in FITS form) and align it to the
            astrometry and grid of the current imaging of each chunk.

            Each chunk's current image (typically the dirty image) is used
            as the template, so the mask is regridded onto that chunk's
            spatial grid and channel range only. This mirrors
            ImagingHandler.task_read_clean_mask().

            Parameters
            ----------
            chunk_num : int, list or None
                If None, will loop through all chunks. If a list or integer are given,
                this will loop through only the specified chunk numbers defined in
                `ImagingChunkedHandler.chunk_params`.
            """

            chunks_iter = self.return_valid_chunks(chunk_num=chunk_num)

            this_cleanmask = self._kh.get_cleanmask_filename(target=self.target, product=self.product)
            if this_cleanmask is None:
                logger.info("No clean mask found for target " + self.target + " product " + self.product)
                return ()

            logger.info("")
            logger.info("&%&%&%&%&%&%&%&%&%&%&%&%&%")
            logger.info(f"Reading and aligning clean mask for {len(chunks_iter)} chunks.")
            logger.info('From target ' + self.target + ' product ' + self.product)
            logger.info('Mask file: ' + this_cleanmask)
            logger.info("&%&%&%&%&%&%&%&%&%&%&%&%&%")
            logger.info("")

            if self._dry_run:
                return ()

            for ii, this_chunk_num in enumerate(chunks_iter):

                fname_dict = self._fname_dict(self.chunk_params[this_chunk_num]['full_imagename'],
                                              imaging_method=self.imaging_method)

                # As in ImagingHandler, align to the SD image grid for sdintimaging
                if self.imaging_method == 'sdintimaging':
                    template_name = fname_dict['image'].replace('.joint.', '.sd.')
                else:
                    template_name = fname_dict['image']

                if not os.path.isdir(template_name):
                    logger.warning(f"Template image not found for chunk {this_chunk_num}: {template_name}. "
                                   "Make the dirty image first. Skipping this chunk.")
                    continue

                logger.info(f"Aligning clean mask to chunk {this_chunk_num} ({ii + 1} of {len(chunks_iter)}): "
                            f"{fname_dict['mask']}")

                msr.import_and_align_mask(in_file=this_cleanmask,
                                          out_file=fname_dict['mask'],
                                          template=template_name,
                                          blank_to_match=True)

            return ()

        def _use_pb_mask_if_no_mask(self, clean_call):
            """
            If no mask exists on disk for this clean call (e.g. no clean mask
            was found, or none was supplied) and no user mask is defined in
            the clean parameter file, fall back to a primary beam based mask.
            This mirrors the check in ImagingHandler.recipe_phangsalma_imaging().
            """

            fname_dict = self._fname_dict(clean_call.get_param('imagename'),
                                          imaging_method=self.imaging_method)

            mask_name = fname_dict['mask']
            if os.path.isdir(mask_name):
                return

            logger.warning("I looked for this and did not find it: " + mask_name)
            if (clean_call.get_param('usemask') == "user") and (clean_call.get_param('mask') is not None) and (
                    clean_call.get_param('mask') != ''):
                logger.debug(f"Using the user mask \"{clean_call.get_param('mask')}\" "
                             "as defined in the clean parameter file.")
            else:
                logger.warning("No mask found, we will use a pblimit mask.")
                clean_call.set_param('usemask', 'pb')
                if clean_call.get_param('pblimit') is None:
                    clean_call.set_param('pbmask', 0.5)
                else:
                    clean_call.set_param('pbmask', clean_call.get_param('pblimit'))


        @CleanCallFunctionDecorator
        def task_multiscale_clean(
            self,
            chunk_num=None,
            convergence_fracflux=0.01,
            convergence_noise_z_threshold=None,
            channel_noise_sigma_threshold=None,
            max_loops=20,
            niter_saturation_perchan=1000,
            cycleniter_saturation_value=1000,
            backup=True,
            gather_chunks_into_cube=False,
            remove_chunks=False,
            skip_multiscale_if_mask_empty=True,
        ):
            """
            Run a multiscale clean loop to convergence. This task
            currently hardcodes some of the PHANGS-ALMA best choice
            parameters.

            Set backup to True will make a copy of the multiscale cleaned
            image as {imagename}_multiscale.image
            """

            cwd = os.getcwd()

            if self._dry_run:
                return ()

            chunks_iter = self.return_valid_chunks(chunk_num=chunk_num)
            target = self.target
            product = self.product
            config = self.config
            overwrite = False
            for ii, this_chunk_num in enumerate(chunks_iter):

                os.chdir(self._this_imaging_dir)

                # Make the chunk clean call:
                this_clean_call = self.task_initialize_clean_call(this_chunk_num, stage='multiscale')

                # Setup for sdintimaging
                if self.imaging_method == "sdintimaging":
                    sd_image_file, this_clean_call = self.task_setup_sdintimaging(
                        clean_call=this_clean_call,
                        overwrite=False,
                        chunk_num=this_chunk_num,
                    )
                    if not sd_image_file:
                        logger.error('Error in setting up singledish for sdintimaging')
                        raise Exception("Error in setting up singledish for sdintimaging")

                if this_clean_call.get_param('deconvolver') not in ['multiscale', 'mtmfs']:
                    logger.warning("I expected a multiscale or mtmfs deconvolver but got " + str(
                        this_clean_call.get_param('deconvolver')) + ".")
                    raise Exception("Incorrect clean call! Should have a multiscale or mtmfs deconvolver.")

                # If there is no mask in place (no clean mask found, or none
                # supplied), fall back to a primary beam based mask
                self._use_pb_mask_if_no_mask(this_clean_call)

                # If we've masked noise channels, make sure we use the mask
                if channel_noise_sigma_threshold is not None:
                    this_clean_call.set_param("usemask", "user")

                logger.info("")
                logger.info("&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%")
                logger.info("Running clean call to convergence for:")
                logger.info(this_clean_call.get_param('imagename'))
                logger.info("This is {0} out of {1} to be imaged".format(ii+1, len(chunks_iter)))
                logger.info("&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%")
                logger.info("")
                
                skip_this_step = False
                if skip_multiscale_if_mask_empty:
                    if self.imaging_method == 'sdintimaging':
                        mask_name = "{}.joint.cube.mask".format(self.chunk_params[this_chunk_num]['full_imagename'])
                    else:
                        mask_name = "{}.mask".format(self.chunk_params[this_chunk_num]['full_imagename'])

                    if os.path.exists(mask_name):
                        mask_stats = msr.stat_cube(cube_file=mask_name)
                        if mask_stats['sum'] == 0:
                            skip_this_step = True
                            logger.info("")
                            logger.info("The clean mask is empty and SKIP_MULTISCALE_IF_MASK_EMPTY is True. Skipping the multiscale clean step.")
                            logger.info("")

                if not skip_this_step:
                    imr.clean_loop(clean_call=this_clean_call,
                                imaging_method=self.imaging_method,
                                record_file=this_clean_call.get_param('imagename') + '_multiscale_record.txt',
                                niter_base_perchan=10,
                                niter_growth_model='geometric',
                                niter_growth_factor=2.0,
                                niter_saturation_perchan=niter_saturation_perchan,
                                niter_other_input=None,
                                cycleniter_base=100,
                                cycleniter_growth_model='linear',
                                cycleniter_growth_factor=1.0,
                                cycleniter_saturation_value=cycleniter_saturation_value,
                                cycleniter_other_input=None,
                                threshold_type='snr',
                                threshold_value=4.0,
                                min_loops=3,
                                max_loops=max_loops,
                                max_total_niter=None,
                                convergence_fracflux=convergence_fracflux,
                                convergence_totalflux=None,
                                convergence_fluxperniter=None,
                                use_absolute_delta=True,
                                stop_at_negative=True,
                                remask_each_loop=False,
                                force_dirty_image=False,
                                convergence_noise_z_threshold=convergence_noise_z_threshold,
                                )

                if backup:
                    imr.copy_imaging(
                        input_root=this_clean_call.get_param('imagename'),
                        output_root=this_clean_call.get_param('imagename') + '_multiscale',
                        imaging_method=self.imaging_method,
                        wipe_first=True)

                # If we're running sdintimaging, then we also need to move over the SD PSF
                if self.imaging_method == "sdintimaging":
                    move_sd_psf(input_root=this_clean_call.get_param('imagename'))

            if gather_chunks_into_cube:
                self.task_gather_into_cube(root_name='multiscale',
                                           remove_chunks=remove_chunks)

            os.chdir(cwd)

        @CleanCallFunctionDecorator
        def task_mask_noise_channels(
            self,
            chunk_num: int | None = None,
            channel_noise_sigma_threshold: float = 3.0,
        ):
            """
            Create a mask to remove noise-only channels

            Args:
                chunk_num (int, optional): Chunk number. Defaults
                    to None, which will loop over all chunks
                channel_noise_sigma_threshold (float, optional): Channel noise threshold.
                    Defaults to 3.
            """

            # get imagename

            imagename = self._fname_dict(self.image_root,
                                         imaging_method=self.imaging_method)['image']

            # print message
            logger.info("")
            logger.info("&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%")
            logger.info("Creating noise channel mask for:")
            logger.info(str(imagename))
            logger.info("&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%")
            logger.info("")

            if self._dry_run:
                return True

            chunks_iter = self.return_valid_chunks(chunk_num=chunk_num)

            for ii, this_chunk_num in enumerate(chunks_iter):
                logger.info("&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%")
                logger.info("Noise channel masking chunk {0} of {1}".format(ii, len(chunks_iter)))
                logger.info("&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%")

                image_root = self.chunk_params[this_chunk_num]["full_imagename"]

                # Noise channel mask
                msr.mask_noise_channels(
                    imaging_method=self.imaging_method,
                    cube_root=image_root,
                    sigma_threshold=channel_noise_sigma_threshold,
                    suffix_in="",
                    suffix_out="",
                    operation="AND",
                )

            return True


        @CleanCallFunctionDecorator
        def task_singlescale_mask(
                self,
                chunk_num=None,
                high_snr=None,
                low_snr=None,
                absolute=False,
                force_mask_by_cube=False,
        ):
            """
            Create a signal-to-noise based mask within the existing clean
            mask for deep cleaning. Used before running a deep single
            scale clean.

            If high_snr is None, will default to 4.0 (line imaging), or 2.5 (continuum imaging)

            If low_snr is None, will default to 2.0 (line imaging), or 1.0 (continuum imaging)
            """

            # get imagename

            imagename = self._fname_dict(self.image_root,
                                         imaging_method=self.imaging_method)['image']

            # print message
            logger.info("")
            logger.info("&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%")
            logger.info("Creating signal-to-noise based clean mask for:")
            logger.info(str(imagename))
            logger.info("&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%")
            logger.info("")

            if self._dry_run:
                return()

            # NOTE: we've removed the non-line defaults here as this approach should only be used for
            # line imaging.
            if high_snr is None:
                high_snr = 4.0
            if low_snr is None:
                low_snr = 2.0

            # Split here to force gather and mask using the whole cube vs. mask by individual channels:
            if force_mask_by_cube:

                raise NotImplementedError("Needs a routine to split the mask cube back into channels.")

                if not os.path.isdir(imagename):
                    logger.info("&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%")
                    logger.info("Creating the full line cube for signal masking.")
                    logger.info("&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%")
                    self.task_gather_into_cube(root_name='',
                                               remove_chunks=False)

                    if not os.path.isdir(imagename):
                        logger.error("Image not found: " + imagename)
                        logger.error("Cube construction failed. Check that all chunks have been imaged")
                        return ()

                # signal_mask
                msr.signal_mask(imaging_method=self.imaging_method,
                                cube_root=fname_dict['root'],
                                out_file=fname_dict['mask'],
                                suffix_in=fname_dict['suffix'],
                                suffix_out='',
                                operation='AND',
                                high_snr=high_snr,
                                low_snr=low_snr,
                                absolute=absolute)

                # TODO: add a channel splitting routine given a cube name

            else:

                # This path masks per channel:

                logger.info("&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%")
                logger.info("Applying signal masking on individual channels, not the whole cube.")
                logger.info("Enable `force_mask_by_cube` to enable signal masking on the whole cube.")
                logger.info("&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%")

                chunks_iter = self.return_valid_chunks(chunk_num=chunk_num)

                for ii, this_chunk_num in enumerate(chunks_iter):

                    logger.info("&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%")
                    logger.info("Signal masking chunk {0} of {1}".format(ii, len(chunks_iter)))
                    logger.info("&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%")

                    image_root = self.chunk_params[this_chunk_num]['full_imagename']
                    mask_name = "{}.mask".format(self.chunk_params[this_chunk_num]['full_imagename'])

                    # signal_mask
                    msr.signal_mask(imaging_method=self.imaging_method,
                                    cube_root=image_root,
                                    out_file=mask_name,
                                    suffix_in='',
                                    suffix_out='',
                                    operation='AND',
                                    high_snr=high_snr,
                                    low_snr=low_snr,
                                    absolute=absolute,
                                    do_roll=False)


        @CleanCallFunctionDecorator
        def task_singlescale_clean(
                self,
                chunk_num=None,
                convergence_fracflux=0.01,
                convergence_noise_z_threshold=None,
                gather_chunks_into_cube=False,
                remove_chunks=False,
                threshold_value=1.0,
                skip_singlescale_if_mask_empty=True,
                max_loops=20,
                niter_saturation_perchan=1000,
                cycleniter_saturation_value=1000,
                backup=True,
        ):
            """
            Run a singlescale clean loop to convergence. This task
            currently hardcodes some of the PHANGS-ALMA best choice
            parameters.

            Set backup to True will make a copy of the singlescale cleaned
            image as {imagename}_singlescale.image
            """

            cwd = os.getcwd()

            if self._dry_run:
                return ()


            chunks_iter = self.return_valid_chunks(chunk_num=chunk_num)

            for ii, this_chunk_num in enumerate(chunks_iter):

                os.chdir(self._this_imaging_dir)

                # Make the chunk clean call:
                this_clean_call = self.task_initialize_clean_call(this_chunk_num, stage='singlescale')

                # Setup for sdintimaging
                if self.imaging_method == "sdintimaging":
                    sd_image_file, this_clean_call = self.task_setup_sdintimaging(
                        clean_call=this_clean_call,
                        overwrite=False,
                        chunk_num=this_chunk_num,
                    )
                    if not sd_image_file:
                        logger.error('Error in setting up singledish for sdintimaging')
                        raise Exception("Error in setting up singledish for sdintimaging")

                if this_clean_call.get_param('deconvolver') not in ['hogbom','mtmfs']:
                    logger.warning("I expected a singlescale or mtmfs deconvolver but got: " + this_clean_call.get_param('deconvolver'))
                    raise Exception("Incorrect clean call! Should have a hogbom or mtmfs deconvolver.")

                logger.info("")
                logger.info("&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%")
                logger.info("Running clean call to convergence for:")
                logger.info(this_clean_call.get_param('imagename'))
                logger.info("This is {0} out of {1} to be imaged".format(ii+1, len(chunks_iter)))
                logger.info("&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%&%")
                logger.info("")

                # Moved this from single scale masking.
                # Add in before the single scale clean loop:
                this_clean_call.set_param('usemask', 'user')

                skip_this_step = False
                if skip_singlescale_if_mask_empty:
                    image_root = self.chunk_params[this_chunk_num]['full_imagename']
                    if self.imaging_method == 'sdintimaging':
                        mask_name = "{}.joint.cube.mask".format(self.chunk_params[this_chunk_num]['full_imagename'])
                    else:
                        mask_name = "{}.mask".format(self.chunk_params[this_chunk_num]['full_imagename'])

                    if os.path.exists(mask_name):
                        mask_stats = msr.stat_cube(cube_file=mask_name)
                        if mask_stats['sum'] == 0:
                            skip_this_step = True
                            logger.info("")
                            logger.info("The clean mask is empty and SKIP_SINGLESCALE_IF_MASK_EMPTY is True. Skipping the singlescale clean step.")
                            logger.info("")

                if not skip_this_step:
                    imr.clean_loop(
                        clean_call=this_clean_call,
                        imaging_method=self.imaging_method,
                        record_file=this_clean_call.get_param('imagename') + '_singlescale_record.txt',
                        niter_base_perchan=10,
                        niter_growth_model='geometric',
                        niter_growth_factor=2.0,
                        niter_saturation_perchan=niter_saturation_perchan,
                        niter_other_input=None,
                        cycleniter_base=100,
                        cycleniter_growth_model='linear',
                        cycleniter_growth_factor=1.0,
                        cycleniter_saturation_value=cycleniter_saturation_value,
                        cycleniter_other_input=None,
                        threshold_type='snr',
                        threshold_value=threshold_value,
                        min_loops=3,
                        max_loops=max_loops,
                        max_total_niter=None,
                        convergence_fracflux=convergence_fracflux,
                        convergence_totalflux=None,
                        convergence_fluxperniter=None,
                        use_absolute_delta=True,
                        stop_at_negative=False,
                        remask_each_loop=False,
                        force_dirty_image=False,
                        convergence_noise_z_threshold=convergence_noise_z_threshold,
                    )

                if backup:
                    imr.copy_imaging(
                        input_root=this_clean_call.get_param('imagename'),
                        output_root=this_clean_call.get_param('imagename') + '_singlescale',
                        imaging_method=self.imaging_method,
                        wipe_first=True)

                # If we're running sdintimaging, then we also need to move over the SD PSF
                if self.imaging_method == "sdintimaging":
                    move_sd_psf(input_root=this_clean_call.get_param('imagename'))

            if gather_chunks_into_cube:
                self.task_gather_into_cube(root_name='singlescale',
                                           remove_chunks=remove_chunks)

            os.chdir(cwd)

            return ()

        def task_gather_clean_records(self, stages=('multiscale', 'singlescale')):
            '''
            Gather the per-chunk clean loop records into one record file per stage.

            Each chunk's clean loop writes {chunk imagename}_{stage}_record.txt, which
            would otherwise be removed with the rest of the chunk in ``task_cleanup``.
            This writes {image_root}_{stage}_record.txt in the imaging directory, with
            the chunk number and channel range prepended to every row. Chunks without
            a record (e.g. the step was skipped because the mask was empty) are noted
            in the file header.

            If no chunk records exist for a stage (e.g. they were already gathered and
            cleaned up), any existing gathered record is left untouched.

            When chunks are imaged in separate jobs, each in its own temp dir, every
            chunk's records are moved back to the imaging directory with the rest of
            its products at the end of its job, so a later gather job finds them there.

            Parameters
            ----------
            stages : iterable of str
                The clean stages to gather records for.

            Returns
            -------
            record_files : list of str
                The gathered record files that were written.
            '''

            # If a temp dir was used but has since been removed, search the original imaging dir
            if not self.tempdir_exists:
                effective_imaging_dir = self._orig_imaging_dir
            else:
                effective_imaging_dir = self._this_imaging_dir

            record_files = []

            for stage in stages:

                header = None
                comments = []
                rows = []
                missing_chunks = []

                for this_chunk_num in self.chunk_params:

                    chan_start, chan_end = self.chunk_params[this_chunk_num]['channel_range']

                    chunk_record = os.path.join(effective_imaging_dir,
                                                "{0}_{1}_record.txt".format(
                                                    self.chunk_params[this_chunk_num]['image_name'],
                                                    stage))

                    if not os.path.isfile(chunk_record):
                        missing_chunks.append(this_chunk_num)
                        continue

                    with open(chunk_record, 'r') as f:
                        lines = [line.rstrip('\n') for line in f]

                    # Column descriptions are the same for every chunk, so keep the first only
                    first_record = header is None

                    this_header = None
                    for line in lines:
                        if line.strip() == '':
                            continue
                        if line.startswith('#'):
                            if first_record:
                                comments.append(line)
                            continue
                        if this_header is None:
                            this_header = line
                            continue
                        rows.append("{0}, {1}, {2}, {3}".format(this_chunk_num, chan_start, chan_end, line))

                    if header is None:
                        header = this_header

                if header is None:
                    logger.debug(f"No chunk clean records found for stage {stage}.")
                    continue

                out_file = os.path.join(effective_imaging_dir,
                                        "{0}_{1}_record.txt".format(self.image_root, stage))

                logger.info(f"Gathering {self.nchunks - len(missing_chunks)} chunk clean records for "
                            f"stage {stage} into {out_file}")
                if len(missing_chunks) > 0:
                    logger.warning(f"No {stage} clean record for chunks {missing_chunks}")

                with open(out_file, 'w') as f:
                    f.write("chunk, chan_start, chan_end, {}\n".format(header))
                    f.write("# Clean loop records for each chunk of the chunked imaging.\n")
                    f.write("# chunk: Chunk number.\n")
                    f.write("# chan_start, chan_end: First and last channel of the chunk.\n")
                    if len(comments) > 0:
                        f.write("# The remaining columns are as in each chunk's own record, "
                                "numbered from after chan_end:\n")
                    for line in comments:
                        f.write(line + "\n")
                    if len(missing_chunks) > 0:
                        f.write("# No record for chunks (step not run or skipped): {}\n".format(
                            ", ".join(str(c) for c in missing_chunks)))
                    for row in rows:
                        f.write(row + "\n")

                record_files.append(out_file)

            return record_files

        @CleanCallFunctionDecorator
        def task_complete_gather_into_cubes(self, root_name='all',
                                            remove_chunks=False, overwrite=False,
                                            do_cleanup_in_gather=False):
            '''
            Intended to create a final set of cubes.

            Parameters
            ----------
            root_name : str or None
                Which cube stage to gather ('dirty', 'singlescale', 'multiscale',
                None for the current imaging), or 'all' for every stage.
            remove_chunks : bool
                Passed to ``task_gather_into_cube``.
            overwrite : bool
                Overwrite existing cubes.
            do_cleanup_in_gather : bool
                If True, run ``task_cleanup`` on the chunks of each stage as soon as
                that stage's cubes are gathered, rather than keeping every chunk on
                disk until the end. This roughly halves the peak disk usage, but
                means a stage cannot be re-gathered without re-imaging. Chunks are
                only removed if every cube for that stage was made. Default False.
            '''

            if self.skip_target:
                logger.warning(f"Target {self.target} is a linear mosaic. Skipping gathering into cubes.")
                return

            accepted_root_names = ['dirty', 'singlescale', 'multiscale', None]

            if root_name == 'all':
                root_names = accepted_root_names
            else:
                if root_name not in accepted_root_names:
                    raise Exception("Cannot find {0} in accepted types: {1}".format(root_name, accepted_root_names))
                root_names = [root_name]

            # Gather the clean loop records before any chunks are cleaned up,
            # since cleaning up a chunk also removes its records
            if not self._dry_run:
                self.task_gather_clean_records()

            incomplete_roots = []

            for root in root_names:

                complete = self.task_gather_into_cube(root_name=root,
                                                      remove_chunks=remove_chunks,
                                                      overwrite=overwrite)

                if not complete:
                    incomplete_roots.append(root)

                if not do_cleanup_in_gather:
                    continue

                if not complete:
                    logger.warning(f"Not all cubes were made for stage {root}. Keeping its chunks.")
                    continue

                if root is None:
                    # Cleaning up with no tag removes every product of the chunk, tagged
                    # stages included, so only do it once all of those are safely gathered
                    other_roots = [r for r in accepted_root_names if r is not None]
                    if not all(r in root_names and r not in incomplete_roots for r in other_roots):
                        logger.warning("Not every stage was gathered into cubes. "
                                       "Keeping the untagged chunks, since removing them would remove all stages.")
                        continue

                logger.info(f"Cleaning up chunks for stage {root}")
                self.task_cleanup(tag=root)

        @CleanCallFunctionDecorator
        def task_export_to_fits(
                self,
                tag=None,
        ):
            """
            Export the results of a clean_call to FITS files. Optionally
            append _tag to the file.
            """

            if tag is not None:
                root_name_label = "_{}".format(tag)
            else:
                root_name_label = ""

            image_root = "{0}{1}".format(self.image_root, root_name_label)

            logger.info("")
            logger.info("&%&%&%&%&%&%&%&%&%&%&%&%&%")
            logger.info("Exporting to FITS:" + image_root)
            logger.info("&%&%&%&%&%&%&%&%&%&%&%&%&%")
            logger.info("")

            if not self._dry_run:
                imr.export_imaging_to_fits(image_root)

            return ()

        def task_cleanup(self, tag=None, chunk_num=None):
            '''
            Cleanup imaging products per chunk.

            Parameters
            ----------
            tag : str or None
                A tag to append to the image root. Defaults to None.
            chunk_num : int or None, optional
                The chunk number to clean up.
            '''

            if tag is not None:
                root_name_label = "_{}".format(tag)
            else:
                root_name_label = ""

            chunks_iter = self.return_valid_chunks(chunk_num=chunk_num)

            cwd = os.getcwd()
            # If a temp dir was used but has since been removed, search the original imaging dir
            if not self.tempdir_exists:
                effective_imaging_dir = self._orig_imaging_dir
            else:
                effective_imaging_dir = self._this_imaging_dir

            os.chdir(effective_imaging_dir)

            for ii, this_chunk_num in enumerate(chunks_iter):

                chan_start, chan_end = self.chunk_params[this_chunk_num]['channel_range']
                chan_label = "{0}_{1}".format(chan_start, chan_end)

                image_root = f"{self.image_root}_chan{chan_label}{root_name_label}"

                if not self._dry_run:

                    files_to_remove = glob.glob(f"{image_root}*")
                    for f in files_to_remove:
                        if os.path.exists(f):
                            cmd = f"rm -rf {f}"
                            logger.info(cmd)
                            os.system(cmd)

            os.chdir(cwd)

        #############################
        # recipe_imaging_one_target #
        #############################

        def recipe_phangsalma_imaging(
                self,
                chunk_num=None,
                extra_ext_in=None,
                suffix_in=None,
                extra_ext_out=None,
                do_dirty_image=True,
                do_revert_to_dirty=True,
                do_read_clean_mask=True,
                do_multiscale_clean=True,
                do_revert_to_multiscale=True,
                do_singlescale_mask=True,
                singlescale_mask_high_snr=None,
                singlescale_mask_low_snr=None,
                singlescale_mask_absolute=True,
                skip_singlescale_if_mask_empty=True,
                skip_multiscale_if_mask_empty=True,
                do_singlescale_clean=True,
                do_revert_to_singlescale=True,
                do_recombine_cubes=False,
                do_export_to_fits=True,
                do_cleanup=True,
                do_cleanup_in_gather=False,
                convergence_fracflux=0.01,
                convergence_noise_z_threshold=None,
                channel_noise_sigma_threshold=None,
                singlescale_threshold_value=1.0,
                max_loops=20,
                niter_saturation_perchan=1000,
                cycleniter_saturation_value=1000,
                dynamic_sizing=True,
                force_square=False,
                export_multiscale=False,
                overwrite=False,
        ):
            """
            PHANGS-ALMA basic imaging recipe.

            Major steps:

            (1) Dirty imaging
            (2) Align a broad clean mask (if present)
            (3) Lightly masked multiscale clean to S/N ~ 4
            (4) Heavily masked single scale clean until convergence
            (5) Export to FITS

            Operates by passing a "clean_call" object between steps. Can
            restart from any individual step.

            Input file names: {target}_{config}_{product}_{extra_ext_in}.ms{.suffix_in}

            Output file names: {target}_{config}_{product}_{extra_ext_out}.image

            imaging_method_override allows for some switches if you don't want to use a
            particular algorithm for a particular setup. This should be supplied as a
            dictionary containing 'target', 'config', and 'product' keys that match up
            with a particular setup (these can be lists or 'all'), and a 'new_imaging_method'
            key that the target/product/config setup should switch to (either tclean or sdintimaging)
            """

            # Get which chunks we'll loop over. If chunk_num is None, it's all of them
            if chunk_num is None:
                chunks_to_iter = range(self.nchunks)
            else:
                chunks_to_iter = [chunk_num]

            for chunk_to_iter in chunks_to_iter:

                # If we're sdintimaging, make sure we can do this, else fall back to tclean
                if self.imaging_method == 'sdintimaging':
                    sd_fits_file = self._kh.get_sd_filename(
                        target=self.target,
                        product=self.product,
                    )
                    feather_config = self._kh.get_feather_config_for_interf_config(interf_config=self.config)
                    if not sd_fits_file or not feather_config:
                        logger.warning('No singledish setup for %s, %s, %s, reverting to standard tclean' %
                                       (self.target, self.product, self.config))
                        self.imaging_method = 'tclean'

                # Make a dirty image (niter=0)
                if do_dirty_image:
                    self.task_make_dirty_image(chunk_num=chunk_to_iter,
                                               gather_chunks_into_cube=False,
                                               )

                # Reset the current imaging to the dirty image.
                if do_revert_to_dirty:
                    self.task_revert_to_imaging(chunk_num=chunk_to_iter,
                                                tag='dirty')

                # Read and align the clean mask to the astrometry of the image.
                if do_read_clean_mask:
                    self.task_read_clean_mask(chunk_num=chunk_to_iter)

                # Mask noise channels if we have a sigma threshold defined
                if channel_noise_sigma_threshold is not None:
                    self.task_mask_noise_channels(
                        chunk_num=chunk_to_iter,
                        channel_noise_sigma_threshold=channel_noise_sigma_threshold,
                    )

                # Run a multiscale clean until it converges.
                if do_multiscale_clean:
                    self.task_multiscale_clean(chunk_num=chunk_to_iter,
                                               convergence_fracflux=convergence_fracflux,
                                               convergence_noise_z_threshold=convergence_noise_z_threshold,
                                               channel_noise_sigma_threshold=channel_noise_sigma_threshold,
                                               skip_multiscale_if_mask_empty=skip_multiscale_if_mask_empty,
                                               max_loops=max_loops,
                                               niter_saturation_perchan=niter_saturation_perchan,
                                               cycleniter_saturation_value=cycleniter_saturation_value,
                                               gather_chunks_into_cube=False,
                                               )

                # Reset the current imaging to the results of the multiscale clean.
                if do_revert_to_multiscale:
                    self.task_revert_to_imaging(chunk_num=chunk_to_iter,
                                                tag='multiscale')

                # Make a signal-to-noise based mask for use in singlescale clean.
                if do_singlescale_mask:
                    self.task_singlescale_mask(chunk_num=chunk_to_iter,
                                               high_snr=singlescale_mask_high_snr,
                                               low_snr=singlescale_mask_low_snr,
                                               absolute=singlescale_mask_absolute)

                # Run a singlescale clean until it converges.
                if do_singlescale_clean:
                    self.task_singlescale_clean(chunk_num=chunk_to_iter,
                                                convergence_fracflux=convergence_fracflux,
                                                convergence_noise_z_threshold=convergence_noise_z_threshold,
                                                threshold_value=singlescale_threshold_value,
                                                skip_singlescale_if_mask_empty=skip_singlescale_if_mask_empty,
                                                max_loops=max_loops,
                                                niter_saturation_perchan=niter_saturation_perchan,
                                                cycleniter_saturation_value=cycleniter_saturation_value,
                                                gather_chunks_into_cube=False)

                # Reset the current imaging to the results of the singlescale clean.
                if do_revert_to_singlescale:
                    self.task_revert_to_imaging(chunk_num=chunk_to_iter,
                                                tag='singlescale')

            # Ensure products are re-combined into cubes. Do this in the current imaging directory
            if do_recombine_cubes:
                if chunk_num is None:
                    self.task_complete_gather_into_cubes(root_name='all',
                                                         do_cleanup_in_gather=do_cleanup_in_gather)

                    # Export the products of the current clean to FITS files.
                    if do_export_to_fits:
                        self.task_export_to_fits(tag=None)

                    # Do cleanup.
                    if do_cleanup:
                        self.task_cleanup(tag=None)

                else:
                    warnings.warn(f"Recombination of cubes requires all chunks to be run. Given only chunk {chunk_num}.")

            # If using a temp dir, remove after everything is complete:
            if self._uses_tempdir:

                # Find files to move, but don't move the MS if we've copied it over
                files_to_move = glob.glob(os.path.join(self._this_imaging_dir, "*"))
                if self.full_vis_file in files_to_move:
                    files_to_move.remove(self.full_vis_file)

                for f in files_to_move:

                    # If we're not overwriting and the file exists, then skip
                    out_name = os.path.join(self._orig_imaging_dir, os.path.basename(f))
                    if os.path.exists(out_name) and not overwrite:
                        logger.debug(f"{out_name} already exists and overwrite is False, skipping")
                        continue

                    os.system(f"rm -rf {out_name}")
                    cmd = f"mv -f {f} {self._orig_imaging_dir}"
                    logger.info(cmd)
                    os.system(cmd)

                # Forcibly remove the temp imaging directory
                os.system(f'rm -rf {self._this_imaging_dir}')

                # Move back to the original directory
                os.chdir(self._orig_imaging_dir)

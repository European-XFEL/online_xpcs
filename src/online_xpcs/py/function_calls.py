import numpy as np
import math 

from online_xpcs.online_xpcs.cpp_kernels import doXPCS_onlinemid

from online_xpcs.py.preparation import qMaskToqList
def is_data_valid(data, npDataType):
    '''
    check if data has desried nparray shape and has expected data type
    
    :param data: Description
    :param npDataType: Description
    '''
    if (data.ndims >= 2):
        print(f"Error in online_xpcs, data must be at least 2 dimensional, however it has dimension {data.ndims}")


def compute_ttcf_from_non_photonized_data_pythonreference(data,
                                  photonEnergy,
                                  qbinMask,
                                  numQRois,
                                  lit_frames=None,):
    '''
    this function computes the ttcf and photon count 
    statistics from 0 to 3 photons for each bunch and 
    each time_dimension
    
    :param data: np float array of shape (timeDim, slowScanDim, fastScanDim), assumed to be in keV, e.g. 
    :param photonEnergy: float value with photon energy in keV
    :param qbinMask: np.uint8 array of shape (slowScanDim, fastScanDim) 
        with values from -1 to up to and including numQRoi-1
        -1 : this is a pixel for which we do not want to conpute the ttcf
        0 and above: index of ROI 
    :param numQRois - integer that specifies how many ROIs there are

    output:
    output['count_pixel_ignored_due_to_mask'] 
    output['count_pixel_ignored_due_to_nans'] 
    output['count_pixel_ignored_due_to_below_threshold'] 
    output['count_pixel_ignored_due_to_above_threshold'] 
    output['timeresolved_photon_count_per_roi'] 
    output['TTCF']  shape = (numQRois, timeDimension, timeDimension)
    output['count']   shape = (numQRois,)
    output['sum']   shape=(numQRois, timeDimension)
    output['histogram_0_to_9']
    output['total_num_above_9_photons'] = np.sum(reshaped_data[:,any_roi_mask]>9)
    output['total_num_photons'] = np.sum(reshaped_data[:,any_roi_mask])

    
    '''
    if lit_frames is not None:
        data = data[lit_frames]

    timeDimension = data.shape[0]
    imageDimension = data.shape[1]*data.shape[2]

    

    # verify image dimension matches mask size
    if qbinMask.size != imageDimension:
        print(f"Error in compute_xpcs_python_reference.")
        print(f"Mask shape {qbinMask.shape} does not match")
        print(f"the data dimension {data.shape}.")
        
        return None

    output = dict()
    output['count_pixel_ignored_due_to_mask'] = 0
    output['count_pixel_ignored_due_to_nans'] = 0
    output['count_pixel_ignored_due_to_below_threshold'] = 0
    output['count_pixel_ignored_due_to_above_threshold'] = 0 
    # from all pixel in ROI (which have not been ignore due to nans)
    
    # reshape data to (timeDimension, imageDimension)
    reshaped_data = data.reshape((timeDimension, imageDimension))
    reshaped_qbinMask = qbinMask.reshape((imageDimension,))

    # from all pixel in data, based on ROI mask, how many are masked?
    #output['count_pixel_ignored_due_to_mask'] = np.sum(reshaped_qbinMask==-1)

    px_list = np.where(reshaped_qbinMask>-1)[0]
    print("type px list", type(px_list))
    print("px_list", px_list)
    output['count_pixel_ignored_due_to_mask'] = imageDimension-len(px_list)
    # for each pixel we go through time to investigate 
    # if there is a nan, a photonvalue below threhsold 
    # or a photon count above threhsjold
    # if so, we ignore that pixel for all times and note the reason why we ignore it:
    for px in px_list: #range(imageDimension): 
        for value in reshaped_data[:,px]:
            if math.isnan(value):
                output['count_pixel_ignored_due_to_nans'] += 1
                reshaped_qbinMask[px] = -1 
                break
            elif value < -1.5*photonEnergy:
                output['count_pixel_ignored_due_to_below_threshold'] += 1
                reshaped_qbinMask[px] = -1 
                break
            elif value > 50.5*photonEnergy:
                output['count_pixel_ignored_due_to_above_threshold'] += 1 
                reshaped_qbinMask[px] = -1
                break

    # photonize:
    # to avoid nan errors:
    # if there are nans, replace them with - 2 * photon energy
    reshaped_data[np.isnan(reshaped_data)] = -2 * photonEnergy
    reshaped_data = np.round(reshaped_data/photonEnergy).astype(np.int32)
    # in the code float values from -1.5 .. 0.5 photon energy gets rounded to 0 photons
    reshaped_data[reshaped_data==-1] = 0
    # for the unmasked pixels in each ROI we compute the 0, 1, 2, 3 photon counts per time in time dim and ROI:
    output['timeresolved_photon_count_per_roi'] = np.zeros(shape=(numQRois,timeDimension, 4))

    # TTCF
    output['TTCF'] = np.zeros(shape=(numQRois, timeDimension, timeDimension), dtype=np.int32)
    output['count'] =  np.zeros(shape=(numQRois,), dtype=np.int32)
    output['sum'] = np.zeros(shape=(numQRois, timeDimension), dtype=np.int32)

    for roi_idx in range(numQRois):
        this_roi_mask = reshaped_qbinMask==roi_idx
        output['timeresolved_photon_count_per_roi'][roi_idx, :, 0] = np.sum(reshaped_data[:, this_roi_mask] == 0, axis=1)
        output['timeresolved_photon_count_per_roi'][roi_idx, :, 1] = np.sum(reshaped_data[:, this_roi_mask] == 1, axis=1)
        output['timeresolved_photon_count_per_roi'][roi_idx, :, 2] = np.sum(reshaped_data[:, this_roi_mask] == 2, axis=1)
        output['timeresolved_photon_count_per_roi'][roi_idx, :, 3] = np.sum(reshaped_data[:, this_roi_mask] == 3, axis=1)
        masked_roi_multiply = np.where(this_roi_mask, 1, 0).astype(np.int32)    
        roi_data = reshaped_data*masked_roi_multiply
        output['TTCF'][roi_idx] = roi_data.dot(roi_data.T)
        output['count'][roi_idx] = np.sum(masked_roi_multiply)
        output['sum'][roi_idx] = np.sum(roi_data, axis=1)

    # histogram for all time and ROIs combined:
    output['histogram_0_to_9'] = np.zeros(shape=(10,), dtype=np.int32)
    any_roi_mask = reshaped_qbinMask>-1
    for ph in range(10):
        output['histogram_0_to_9'][ph] = np.sum(reshaped_data[:,any_roi_mask]==ph)
    
    # total number of pixel with more than 9 photons in ROI
    output['total_num_photons_above_9'] = np.sum(reshaped_data[:,any_roi_mask]>9)
    
    # total number of photons
    output['total_num_photons'] = np.sum(reshaped_data[:,any_roi_mask])

    return output




    
def compute_ttcf_from_non_photonized_float_data(data,
                                  photonEnergy,
                                  qbinMask,
                                  qBinList,
                                  numqBins,
                                  datamemoryfromotherdata=None,
                                  datamemoryforthisdata=None,
                                  docorrelationwithpreviousdata=None,
                                  lit_frames=None,):
    '''
    this function computes the ttcf and photon count 
    statistics from 0 to 3 photons for each bunch and 
    each time_dimension
    
    :param data: np float array of shape (timeDim, slowScanDim, fastScanDim), assumed to be in keV, e.g. 
    :param photonEnergy: float value with photon energy in keV
    :param qbinMask: np.uint8 array of shape (slowScanDim, fastScanDim) 
        with values from -1 to up to and including numQRoi-1
        -1 : this is a pixel for which we do not want to conpute the ttcf
        0 and above: index of ROI 
    :param numQRois - integer that specifies how many ROIs there are
    output:
    output['count_pixel_ignored_due_to_mask'] 
    output['count_pixel_ignored_due_to_nans'] 
    output['count_pixel_ignored_due_to_below_threshold'] 
    output['count_pixel_ignored_due_to_above_threshold'] 
    output['timeresolved_photon_count_per_roi'] 
    output['TTCF']  shape = (numQRois, timeDimension, timeDimension)
    output['count']   shape = (numQRois,)
    output['sum']   shape=(numQRois, timeDimension)
    output['histogram_0_to_9']
    output['total_num_photons_above_9'] = np.sum(reshaped_data[:,any_roi_mask]>9)
    output['total_num_photons'] = np.sum(reshaped_data[:,any_roi_mask])
    '''
    (_,slowScanDimension,fastScanDimension) = data.shape
    imageDimension = slowScanDimension*fastScanDimension

    if (data.dtype != np.float32):
        print("Warning in onlinexpcs: detector data must be of type np.float32 and not {data.dtype}")
        print("casting to float! dont make me do that please... it takes time.")
        data = data.astype(np.float32)

    if lit_frames is None:
        lit_frames = np.arange(data.shape[0], dtype=np.uint32)

        timeDimension = lit_frames.size
    else:
        timeDimension = data.shape[0]

    # allocate memory
    output = dict()     
    output['OffCorrelationValid_TODO'] = False # initialize this value to true, this will be set to False, if not all data provided computes the off correlation
    # memory for the TTCF data. the TTCF is symmetric thus we only store the off diagonal data to save memory and bandwidth.
    output['TTCF_packed']       = np.zeros(shape=(numqBins,int(timeDimension*(timeDimension+1)*0.5)), dtype=np.uint32)
    # memory for the sum of photons pr bin and bunch
    output['sum']                = np.zeros(shape=(numqBins,timeDimension),dtype=np.uint32)
    # memory for counting how many pixel we have per bin
    output['count']               = np.zeros(shape=(numqBins,),dtype=np.uint32)
    # memory for the TTCF off correlation
    output['TTCF_cross']             = np.zeros(shape=(numqBins,timeDimension,timeDimension), dtype=np.uint32)
    # memory for he sum of photons pr bin and bunch in the off correlation
    output['sum_cross']               = np.zeros(shape=(numqBins,timeDimension), dtype=np.uint32)
    # count [ (#1 #2 #3 #total ] number of photons for each bin and bunch
    output['timeresolved_photon_count_per_roi']  = np.zeros(shape=(numqBins,timeDimension,4), dtype=np.uint32)  
    photonHist = np.zeros(shape=(16,)).astype(np.uint32) 
    timing = np.zeros(shape=(3,)).astype(np.float32)
        
    
    numSlowBlocks = 2  # wtf, rthis should actually just be one!
    sparseMemSize = int(imageDimension * (1 + timeDimension + numSlowBlocks))
    mem_TODO = [np.zeros(shape=(sparseMemSize,)).astype(np.uint16),
                np.zeros(shape=(sparseMemSize,)).astype(np.uint16)]
        

    
    # add module specific output:
    # initialze photon Historgram data
    photonHist = np.zeros(shape=(16,)).astype(np.uint32) 
    timing = np.zeros(shape=(3,)).astype(np.float32)
    #will contain the photon count historgram:
    # photonHist[0, 1, 2, ... size-6] = number of mem cells with 0, 1, 2, ..., size-6 photons
    # photonHist[size-5] = number of mem cells with photon count between  size-5  and 50
    # photonHist[size-4] = number of photons counted
    # photonHist[size-3] = number of entire pixel mem cell rows that are excluded due to photon count above 50 (these are excluded from ttc)
    # photonHist[size-2] = number of entire pixel mem cell rows that are excluded due to photon count below -1 (these are excluded from ttc)
    # photonHist[size-1] = number of entire pixel mem cell rows that are excluded due to nans                  (these are excluded from ttc)
    ##############
    # compute the TTC parts, TTC_on, s_on, count as in fastXPCS package 
    # used donw the doXPCS_* function 
    # output['TTC_on'], output['s_on'], output['count']
    #start = time.time()
        
        #print(data.dtype)
        
        
    print("DEBUG DOING ONLINE MID")
    doXPCS_onlinemid(
        data, 
        lit_frames,
        lit_frames.size,
        photonEnergy, 
        qbinMask, 
        qBinList,
        output['TTCF_packed'], 
        output['sum'], 
        output['count'],
        photonHist,
        output['timeresolved_photon_count_per_roi'],
        mem_TODO[0],
        output['OffCorrelationValid_TODO'],
        mem_TODO[1],
        mem_TODO[1].size,
        output['TTCF_cross'],
        output['sum_cross'],
        timing)
    print("DEBUG DOING ONLINE MID END")
    
    output['histogram_0_to_9'] = photonHist[:10]
    output['total_num_photons_above_9'] = photonHist[10]
    output['total_num_photons'] = photonHist[11]
    output['count_pixel_ignored_due_to_mask'] = photonHist[15]
    output['count_pixel_ignored_due_to_nans'] = photonHist[14]
    output['count_pixel_ignored_due_to_below_threshold'] = photonHist[13]
    output['count_pixel_ignored_due_to_above_threshold'] = photonHist[12]
    
    
    return output
   



def compute_xpcs_from_non_photonized_float_detector_data(
        data,
        litFrames,
        qBinMask, 
        numBins,
        photonEnergy,
        numberOfQBins,
        ):
    '''
    '''

    data = 0

    return None


    xpcs_output_dict = dict()     

    


def compute_xpcs_from_detector_data_list(detector_data_list, lit_frames, xpcs_settings = None, xpcs_processing_memory = None):
    #accumulating_average = None, memoryForOffCorrelation = None):
    '''
    compute_xpcs_from_detector_data_list: computes the xpcs for the provided data.
    input: 
    detector_data_list: a list of tuples of the form (int, 3d-npArray), 
                        where the integer is the index of the module, 
                        and the 3d-npArray is of the form (bunches, slowscanDim, fastscanDim)
    xpcs_settings     : a dictionary that must contain the following entries:
                        xpcs_setting['numBins'] = number of q bins that are specified
                        xpcs_setting['photonEnergy'] = photon Energy in keV
                        xpcs_setting['qbins'] = dictionary that has key " f'module{module_nr}' " and has 
                                                entry of type npArray with shape (slowScan, fastScan) has to be int8_t
                        TODO
                        optional: 
                        xpcs_setting['settingsId'] = a unique identifier for this specific setting.
                                                    if this is set, then the collector will only
                                                    merge results that have the same ID
                                                    otherwise this is irrelevant. 
                                                    the use case for this is for online analysis
                                                    in order to ensure automatic detection of setting
                                                    updates
    memoryForOffCorrelation   : the 'memoryForOffCorrelation' from the previous computation. 
                                see output 'memoryForOffCorrelation' in output

    output:     
    memoryForOffCorrelation   : a dictionary that should be passed as input for the 
                                next computation if off correlation with this data is required.
    xpcs_output_dict  : a dictionary that contains the partially computed xpcs results of the provided detecotr data.
                        This variabel should be passed, together with other that from the other pannels, to the 
                        TODO (name of the collector function) which then computes the final TTC with and without cross 
                        correlation with the previous train, if possible.
    
    '''
    # init timing
    #xpcs_setup_time = time.perf_counter()
    group_processing_time = time.perf_counter()
    
    if False == did_we_get_valid_params(detector_data_list, xpcs_settings):
        return None, None
    
    # initialize processing memory if necessary
    if xpcs_processing_memory is None:
        xpcs_processing_memory = dict()
    if 'memory_for_current_and_prev_train' not in xpcs_processing_memory:
        xpcs_processing_memory['memory_for_current_and_prev_train'] = dict()
    
    # initalize output
    xpcs_output_dict = dict()     
    xpcs_output_dict['OffCorrelationValid'] = True # initialize this value to true, this will be set to False, if not all data provided computes the off correlation
    

    # get the detector data shape
    _, detectorData = detector_data_list[0]
    numBunches = lit_frames.size
    #print("numBunches from inside xpcs", numBunches) 
    xpcs_output_dict['numBunches'] = numBunches
    xpcs_output_dict['numBins'] = xpcs_settings['numBins']
    
    xpcs_output_dict = prepare_memory_for_xpcs_output(xpcs_output_dict, numBunches, xpcs_settings['numBins'])
    
    #print("xpcs_setup_time", time.perf_counter() -xpcs_setup_time)
    # process the modules
    for entry in detector_data_list:

        string_id, data = entry
        
        (numBunches_module,slowScan_module,fastScan_module) = data.shape
        
        #xpcs_processing_memory = init_processing_memory_for_module(xpcs_processing_memory, string_id, slowScan_module, fastScan_module)

        #if (numBunches_module != numBunches):
        #    print("ERROR when calling compute_xpcs_from_detector_data_list")
        #    print(f"module {string_id} has {numBunches_module} bunches, however based on the first entry in detector_data_list, we expect {numBunches} bunches!")
        #    print(f"skipping this module!")
        #    continue

        # verify qbin dictionary has entry for this module
        if not agipd_unique_string_id_to_source_module_no(string_id) < xpcs_settings['qbin'].shape[0]:
            print("ERROR when calling compute_xpcs_from_detector_data_list")
            print(f"xpcs_settings['qbin'] does not have needed 0 th dimension {xpcs_settings['qbin'].shape[0]} not {string_id} -> module id {agipd_unique_string_id_to_source_module_no(string_id)}")
            continue
        
        xpcs_processing_memory, computeOffCorrelation_module = allocate_memory_for_current_and_prev_train_for_module(xpcs_processing_memory, string_id, numBunches_module, slowScan_module, fastScan_module)
                
        if (data.dtype != np.dtype(np.float32)):
            print("data type not float32! not supported")
            print("casting to float!")
            data = data.astype(np.float32)
            
        # add module specific output:
        # initialze photon Historgram data
        photonHist = np.zeros(shape=(16,)).astype(np.uint32) 
        timing = np.zeros(shape=(3,)).astype(np.float32)
        #will contain the photon count historgram:
        # photonHist[0, 1, 2, ... size-6] = number of mem cells with 0, 1, 2, ..., size-6 photons
        # photonHist[size-5] = number of mem cells with photon count between  size-5  and 50
        # photonHist[size-4] = number of photons counted
        # photonHist[size-3] = number of entire pixel mem cell rows that are excluded due to photon count above 50 (these are excluded from ttc)
        # photonHist[size-2] = number of entire pixel mem cell rows that are excluded due to photon count below -1 (these are excluded from ttc)
        # photonHist[size-1] = number of entire pixel mem cell rows that are excluded due to nans                  (these are excluded from ttc)
        ##############
        # compute the TTC parts, TTC_on, s_on, count as in fastXPCS package 
        # used donw the doXPCS_* function 
        # output['TTC_on'], output['s_on'], output['count']
        #start = time.time()
        
        #print(data.dtype)
        current_memory, previous_memory = xpcs_processing_memory['memory_for_current_and_prev_train'][string_id]['memory'].get_current_and_prev_to_read_and_write()
        
        #doXPCS_naiv_transposed_with_photonization_fastDim_halfttcmem_photonHist_off_JoHist(
        process_time_python_call = time.perf_counter()
        doXPCS_onlinemid(
                data, 
                lit_frames,
                lit_frames.size,
                xpcs_settings['photonEnergy'], 
                xpcs_settings['qbin'][agipd_unique_string_id_to_source_module_no(string_id),:,:], 
                xpcs_settings['bin_lists'][string_id],
                xpcs_output_dict['TTC_on_packed'], 
                xpcs_output_dict['s_on'], 
                xpcs_output_dict['count'],
                photonHist,
                xpcs_output_dict['photonHistPerBunch'],
                current_memory,
                computeOffCorrelation_module,
                previous_memory,
                previous_memory.size,
                xpcs_output_dict['TTC_off'],
                xpcs_output_dict['s_off'],
                timing
            )
        process_time_python_call = time.perf_counter() - process_time_python_call
        module_specific_output = dict()
        module_specific_output['nr_masked'] = int(photonHist[15])            # number of entire pixel mem cell rows that are masked                  (these are excluded from ttc)
        module_specific_output['nr_nans'] = int(photonHist[14])       # number of entire pixel mem cell rows that are excluded due to nans                  (these are excluded from ttc)
        module_specific_output['nr_below_threshold'] = int(photonHist[13])  # number of entire pixel mem cell rows that are excluded due to photon count below -1 (these are excluded from ttc)
        module_specific_output['nr_above_threshold'] = int(photonHist[12])  # number of entire pixel mem cell rows that are excluded due to photon count above 50 (these are excluded from ttc)
        module_specific_output['num_photons'] = int(photonHist[11]) # total number of photons counted
        module_specific_output['photon_count_between_10_and_50'] = int(photonHist[10]) # number of counts of photons between 10 and 50
        module_specific_output['photon_hist'] = photonHist[:10] # count of photons from 0 to 9
        module_specific_output['process_time_photonize_tranpose_sparsify'] = float(0.000001*timing[0]) # from micro seconds to seconds
        module_specific_output['process_time_ttc'] = float(0.000001*timing[1]) # from micro seconds to seconds
        module_specific_output['process_time_python_call'] = float(process_time_python_call)#
        xpcs_output_dict['module'][string_id] = module_specific_output

        xpcs_output_dict['OffCorrelationValid'] = xpcs_output_dict['OffCorrelationValid'] and computeOffCorrelation_module
        
    #if (not ('settingsId' in xpcs_settings)):
    #    xpcs_output_dict['settingsId'] = 0
    #else:
    #    xpcs_output_dict['settingsId'] = xpcs_settings['settingsId']
    xpcs_output_dict['process_time_group'] = time.perf_counter() - group_processing_time
    
    return xpcs_processing_memory, xpcs_output_dict

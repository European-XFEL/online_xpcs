import numpy as np

import math 

from online_xpcs.online_xpcs.cpp_kernels import doXPCS_onlinemid, doG2_halves, hello_world_cython, compute_normalized_two_time_correlation

import time

#from online_xpcs.py.preparation import qMaskToqList

def is_data_valid(data, npDataType):
    '''
    check if data has desried nparray shape and has expected data type
    
    :param data: Description
    :param npDataType: Description
    '''
    if (data.ndims >= 2):
        print(f"Error in online_xpcs, data must be at least 2 dimensional, however it has dimension {data.ndims}")


def compute_normalized_two_time_correlation_float_python_ref(correlation, sum_x, sum_y, count):
    sum_prod = sum_x[:,:,None] * sum_y[:,None,:]
    sum_prod[sum_prod ==0 ] = 1
    normalized_two_time_correlation = \
        np.divide(
            count[:,None,None].astype(np.float64) * \
            correlation.astype(np.float64), 
            sum_prod.astype(np.float64),dtype=np.float64)
    return normalized_two_time_correlation.astype(np.float32)


def compute_normalized_two_time_correlation_float(correlation, sum_x, sum_y, count):
    # TODO DO CPP IMPL HERE
    #time_to_comp = time.perf_counter()
    output = np.zeros(shape=correlation.shape, dtype=np.float32)
    compute_normalized_two_time_correlation(correlation, sum_x, sum_y, count,output)
    #print("time_to_comp cpp",  time.perf_counter() - time_to_comp)
    #cpp_impl_result = output
    
    #time_to_comp = time.perf_counter()
    #python_ref = compute_normalized_two_time_correlation_float_python_ref(correlation, sum_x, sum_y, count)
    #print("time_to_comp ref",  time.perf_counter() - time_to_comp)
    
    return output
    
    
    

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
    #print("type px list", type(px_list))
    #print("px_list", px_list)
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
            elif value < -0.5*photonEnergy:
                output['count_pixel_ignored_due_to_below_threshold'] += 1
                reshaped_qbinMask[px] = -1 
                break
            elif value > 31.5*photonEnergy:
                output['count_pixel_ignored_due_to_above_threshold'] += 1 
                reshaped_qbinMask[px] = -1
                break

    # photonize:
    # to avoid nan errors:
    # if there are nans, replace them with - 2 * photon energy
    reshaped_data[np.isnan(reshaped_data)] = -2 * photonEnergy
    reshaped_data = np.round(reshaped_data/photonEnergy).astype(np.int32)
    
    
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


    
def g2_from_ttc_2_halves(ttc, litFrames):
    
    #print("UTISL DEBUG litFrames", normalized_litFrames, litFrames)
    numBins = ttc.shape[0]
    numBunches = litFrames[-1]+1 # numbunches after bunchpattern adaptation
    
    g2 = np.zeros(shape=(numBins, numBunches-1), dtype=np.float32)
    g2_first_half = np.zeros(shape=(numBins, numBunches-1), dtype=np.float32)
    g2_second_half = np.zeros(shape=(numBins, numBunches-1), dtype=np.float32)
    if (numBunches > 1):
        doG2_halves(ttc, litFrames, g2, g2_first_half, g2_second_half)
    return g2, g2_first_half, g2_second_half

    
def compute_ttcf_from_non_photonized_float_data( \
        data, # of shape  timeDimension x pixelDimension
        photonEnergy,   # photon energy in data
        online_xpcs_preparation, # prepared data from function call  prepperation
        output,   # output, generated by output preperation function
        timeslices=None,  # which timeslices to use, None means all, otherwise
        doCrossCorrelation=True    # correlate with data from previous data set
        ):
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
    #(_,slowScanDimension,fastScanDimension) = data.shape
    #imageDimension = slowScanDimension*fastScanDimension
    timeDimension = data.shape[0]
    data = data.reshape(timeDimension,-1)

    if (data.shape != online_xpcs_preparation['shape']):
        print("Error in online xpcs, preperation shape is {online_xpcs_preparation['shape']}")
        print("But the data.shape is {data.shape}. They must be equal")
        return None
    

    
    

    time_python_call = time.perf_counter()

    if (data.dtype != np.float32):
        print(f'Warning in onlinexpcs: detector data must be of type')
        print(f'np.float32 but is {data.dtype}')
        print('casting to float! dont make me do that please... it takes time.')
        time_to_cast = time.perf_counter()
        data = data.astype(np.float32)
        print(f'in fact {time.perf_counter() - time_to_cast} seconds')

    current_memory, previous_memory = \
        online_xpcs_preparation \
            ['pre_allocated_memory'].get_current_and_prev_to_read_and_write()
        
    timing = np.zeros(shape=(3,)).astype(np.float32)

    # compute normalized lit frames to add to output
    normalizedTimeslices=(
        (timeslices-timeslices[0])\
        /np.min(np.diff(timeslices))
        ).astype(np.int32)
    
    if 'normalizedLitFrames' not in output:
        output['normalizedTimeslices'] = normalizedTimeslices
    else:
        if not (np.array_equiv(output['normalizedTimeslices'],normalizedTimeslices)):
            print('Error! data does not have same lit frames!\
                   cant be processed together. return None! ')
            return None
    
    doXPCS_onlinemid(
        data, 
        timeslices,
        photonEnergy, 
        online_xpcs_preparation['roiMask'].reshape(-1), 
        online_xpcs_preparation['roiPxIdxList'],
        output['TTCF_packed'], 
        output['sum'], 
        output['count'],
        output['photonHist'],
        output['timeresolved_photon_count_per_roi'],
        current_memory,
        doCrossCorrelation,
        previous_memory,
        previous_memory.size,
        output['TTCF_cross'],
        output['sum_cross'],
        timing)

    timing[2] = time.perf_counter() - time_python_call
    
    return makeMetadata(timing)
   

def makeMetadata(metadata):
    return {
        'timeToTranposePhotonizeSparsify_cpp' : metadata[0] * 0.000001,
        'timeToDoTTCFFromSparseData_cpp' : metadata[1] * 0.000001, # time in seconds
        'timeToCallTTCFFunction_py' : metadata[2], # time in seconds
    }


def make_bunchpattern_ttcfadaptation_info(litFrames_nparray):
    if litFrames_nparray is None:
        return None
    litFrames=litFrames_nparray
    diff = np.diff(litFrames)
    if np.unique(diff).size == 1:
        return None
    
    minStep=np.min(diff)
    newSize=int(1+(litFrames[-1]-litFrames[0])/minStep)
    
    blockInfo = list()
    start=0
    for num, dif in enumerate(diff):
        if dif != minStep:
            blockSize = num-start+1
            newPos=int((litFrames[start]-litFrames[0])/minStep)
            info = (start, blockSize,newPos) 
            blockInfo.append(info)
            start = num+1
    # add rest
    blockInfo.append(
        (start, len(litFrames)-start, 
         int((litFrames[start]-litFrames[0])/minStep)))
    return blockInfo, newSize

def make_new_matrix(ttcfadaptation_info, oldMatrix, fill):
    if (np.ndim(oldMatrix) != 3):
        print("ERROR IN UTILS: MAKE NEW MATRIX __ dim is not 3", np.ndim(oldMatrix))
    newIdx, newSize = ttcfadaptation_info
    if newIdx is None:
        print("in utils: return old matrix")
        return oldMatrix
        
    newMatrix = np.empty(
        (oldMatrix.shape[0], newSize, newSize), 
        dtype=np.float32)
    newMatrix.fill(fill)
    
    for fsInfo in newIdx:
        for ssInfo in newIdx:
            new_ss_start = ssInfo[2]
            new_ss_end = ssInfo[2]+ssInfo[1]
            new_fs_start = fsInfo[2]
            new_fs_end = fsInfo[2]+fsInfo[1]
            old_ss_start = ssInfo[0]
            old_ss_end = ssInfo[0]+ssInfo[1]
            old_fs_start = fsInfo[0]
            old_fs_end = fsInfo[0]+fsInfo[1]
            newMatrix[:,new_ss_start:new_ss_end, 
                      new_fs_start:new_fs_end]\
                        =oldMatrix[:,old_ss_start:old_ss_end,
                                   old_fs_start:old_fs_end]
    return newMatrix


def FinalizeFromOutputList(outputList, ttcfFillValue = np.nan):
    '''
    ttcfFillValue: in case of lit frames being unevenly spaced, the ttcf is filled 
    with this value for missing data.
    '''

    time_to_finalize = time.perf_counter()
    if not isinstance(outputList, list):
        outputList=[outputList]
    
    result = dict()

    def add_or_init(key):
        if key not in result:
            result[key] = output[key]
        else:
            result[key] += output[key]
    
    keys = ['TTCF_packed',
            'sum',
            'count',
            'TTCF_cross',
            'sum_cross',
            'timeresolved_photon_count_per_roi',
            'photonHist']
        
    for output in outputList:
        for key in keys:
            add_or_init(key)
        
        if 'normalizedTimeslices' not in result:
            result['normalizedTimeslices'] = output['normalizedTimeslices']
        else:
            if not (
                np.array_equiv(
                    result['normalizedTimeslices'],
                    output['normalizedTimeslices'])):
                print('Error! normalized Lit Frames do not match from the different results, returning None')
                return None
    
    numBunches = result['timeresolved_photon_count_per_roi'].shape[1]
    numBins = result['timeresolved_photon_count_per_roi'].shape[0]
    
    TTCF_unpacked = unpack_ttc_on_packed(result['TTCF_packed'], numBunches, numBins)
    
    # this is upper triangular (as the two time correlation of the 
    # data with itself is a symmetric matrix we dont loose information here)
    result['ttc'] = compute_normalized_two_time_correlation_float(
        TTCF_unpacked, 
        result['sum'], 
        result['sum'], 
        result['count'])
    
    # this is a full matrix (non symmetric since this is the off correlation)
    ttc_off = compute_normalized_two_time_correlation_float(
        result['TTCF_cross'], 
        result['sum'], 
        result['sum_cross'], 
        result['count'])
    
    
    # make the symmetric off correlation
    off_mean = 0.5 * (ttc_off + np.transpose(ttc_off, (0, 2, 1)))
    
    # store the upper triangular part only
    result['ttc_off'] = np.triu(off_mean, k=1)
    result['ttc_on_minus_off'] = result['ttc'] - result['ttc_off']

    result['g2'], result['g2_first_half'], result['g2_second_half']\
         = g2_from_ttc_2_halves(
             result['ttc'], 
             result['normalizedTimeslices'])
    
    result['g2_off'], result['g2_off_first_half'], result['g2_off_second_half']\
         = g2_from_ttc_2_halves(
             result['ttc_on_minus_off'], 
             result['normalizedTimeslices'])
    
    patternInfo\
          = make_bunchpattern_ttcfadaptation_info(
              result['normalizedTimeslices'])

    if patternInfo is not None:
        fill = np.nan
        result['ttc']\
            = make_new_matrix(patternInfo, result['ttc'], fill)
        result['ttc_off']\
              = make_new_matrix(patternInfo, result['ttc_off'], fill)
        result['ttc_on_minus_off']\
              = make_new_matrix(patternInfo, result['ttc_on_minus_off'], fill)

    result['photon_histogram_per_bin_per_bunch'] \
        = result['timeresolved_photon_count_per_roi'][:,:,1:]
    
    result['photon_histogram_per_bin'] \
        = np.sum(result['photon_histogram_per_bin_per_bunch'],axis=1)
    
    result['photon_count_per_bin_per_bunch'] \
        = result['timeresolved_photon_count_per_roi'][:,:,0]
    
    result['histogram_0_to_9'] = result['photonHist'][:10]
    
    result['total_num_photons_above_9'] = result['photonHist'][10]
    result['total_num_photons'] = result['photonHist'][11]

    result['count_pixel_ignored_due_to_above_threshold'] = result['photonHist'][12]
    result['count_pixel_ignored_due_to_below_threshold'] = result['photonHist'][13]
    result['count_pixel_ignored_due_to_nans'] = result['photonHist'][14]
    #result['count_pixel_ignored_due_to_mask'] = result['photonHist'][15]

    # number of pixel per bin and total
    result['number_of_pixel_per_bin'] = result.pop('count')
    result['number_of_pixel_total'] = np.sum(result['number_of_pixel_per_bin'])

    
    result['kbar_total'] = 0
    result['photon_histogram_normalized'] \
        = np.zeros_like(result['histogram_0_to_9'])    
    
    if not ((result['number_of_pixel_total']) == 0):
        total_num = (result['number_of_pixel_total']*numBunches)
        result['kbar_total'] \
            = result['total_num_photons'] \
                / total_num
    
        result['photon_histogram_normalized'] \
            = result['histogram_0_to_9'] \
                / total_num
    
    result['kbar_per_bin_per_bunch'] = np.zeros((numBins,numBunches))
    result['photon_count_probability_per_bin_per_bunch'] \
        = np.zeros((numBins,numBunches,3))
    result['photon_histogram_normalized_per_bin'] = np.zeros((numBins, 3))
    
    for binNr in range(numBins):
        number_of_pixel = result['number_of_pixel_per_bin'][binNr]
        
        if number_of_pixel==0:
            continue
        
        result['kbar_per_bin_per_bunch'][binNr,:] \
            = result['photon_count_per_bin_per_bunch'][binNr,:] / number_of_pixel
        result['photon_count_probability_per_bin_per_bunch'][binNr,:,:] \
            = result['photon_histogram_per_bin_per_bunch'][binNr,:,:] \
                / number_of_pixel
        result['photon_histogram_normalized_per_bin'][binNr,:] \
            = result['photon_histogram_per_bin'][binNr,:] \
                / (number_of_pixel*numBunches)
        

    del result['sum']
    del result['sum_cross']
    del result['photonHist']
    del result['timeresolved_photon_count_per_roi']
    del result['TTCF_packed']
    del result['TTCF_cross']
    
    result['time_to_finalize'] = time.perf_counter()-time_to_finalize
    
    return result
    
        


def unpack_ttc_on_packed(packed, numBunches, numBins):
    unpacked = np.zeros(shape=(numBins,numBunches*numBunches)).astype(np.uint32)

    for i in range(numBunches):
        packed_start = numBunches*i - int(i*(i+1)*0.5) + i
        packed_row_length = numBunches-i
        row_i_from_packed = packed[:,(packed_start):(packed_start+packed_row_length)]
        #ttc_on[:,(i+i*numBunches):(i+i*numBunches+packed_row_length)] = row_i_from_packed
        # ignore main diagonal
        unpacked[:,(i+i*numBunches+1):(i+i*numBunches+packed_row_length)] = row_i_from_packed[:,1:]
    unpacked = unpacked.reshape(numBins, numBunches, numBunches)
    return unpacked


def collect_xpcs_output_to_result(xpcs_output_list, train_id = 0, delta_t = 1, litFrames=None):
    
    '''
    
    litFrames: ordered index list of lit frames from the agipd, e.g. [1, 3, 5, 7, 11, 13, 15] (note 9 missing, this is for the Guest and Girelli in beginning Mai 2026)



    TIMING INFO:  ttc and off coreelation computation is taking long ca 5 ms per task.

    computes the final xpcs results from a list of xpcs_output_dict provided from the onlinexpcsutils.compute_xpcs_from_detector_data_list function
    [(group number, xpcs_result),  (group number, xpcs_result), ... ]
    
    input: list of xpcs output dict, e.g., one from each module in a multimodule detector
    output: a dictionary with the following fields:

        ['numBins']
            : integer stating the number of bins 
        ['numBunches']
            : integer stating the number of bunches
        ['ttc'] 
            : np array of shape  (numBins, numBunches, numBunches)
            : the two time auto correlation of the data for each qbin
            : each (_, numBunches, numBunches) sub-matrix in is upper triangular, 
            : the rest, including the diagonal is set to zeros
            : (this is because the full ttc matrix is symmetric, so we dont need the entire matrix)
        ['ttc_off'] 
            : np array of shape  (numBins, numBunches, numBunches)
            : the two time cross correlation of the data with the 
            : 'memoryForOffCorrelation' provided into the 
            : compute_xpcs_from_detector_data_list function     
            : each (_, numBunches, numBunches) sub-matrix in is upper triangular,
            : the rest, including the diagonal is set to zeros
            : (this is because the full ttc off corelation matrix is symmetric, 
            : so we dont need the entire matrix)
        ['photon_histogram_per_bin_per_bunch'] 
            : np array of shape  (numBins, numBunches, 10)  
            : photon count histrogram for 0 to 9 photons
            : for each bin and ech bunch
        ['photon_count_per_bin_per_bunch'] 
            : np array of shape  (numBins, numBunches)
            : count of all photons within each bin and each bunch
        ['number_of_pixel_per_bin']
            : np array of shape  (numBins)
            : count of the number of pixels used for each bin
        ['number_of_pixel_total']
            : integer number
            : count the total number of pixel used 
            : sum of elements in (number_of_pixel_per_bin)
        ['kbar_total']
            : floating point number
            : number of photons per pixel for the processed images
        ['kbar_per_bin_per_bunch']
            : np array of shape (numBins, numBunches)
            : number of photons per pixel for each bin and each bunch
        ['photon_count_probability_per_bin_per_bunch']
            : np array of shape (numBins, numBunches, 10)
            : photon count probability for 0 - 9 photons for each bin and each bunch
        ['g2']
            : np array of shape (numBins, numBunches-1)
            : g2 function, i.e., the result of summing the ttc along the off diagonals
        ['g2_off']
            : np array of shape (numBins, numBunches-1)
            : g2 function, i.e., the result of summing the ttc along the off diagonals
        ['module_specific']
            : a dict contain the panel numbers as keys, and values being the following:
                ['nr_nans']                         : number of entire pixel mem cell rows that are excluded due to nans                  (these are excluded from ttc)
                ['nr_below_threshold']              : number of entire pixel mem cell rows that are excluded due to photon count below -1 (these are excluded from ttc)
                ['nr_above_threshold']              : number of entire pixel mem cell rows that are excluded due to photon count above 50 (these are excluded from ttc)
                ['num_photons']                     : number of photons counted
                ['photon_count_between_10_and_50']  : number of counts of photons between 10 and 50
                ['photon_hist']                     : count of photons from 0 to 9
    '''

    time_to_collect_xpcs_output_to_result = time.time()
    if isinstance(xpcs_output_list, tuple):
        print("WARNING automatic list conversion from tuple in collect_xpcs_output_to_result:")
        xpcs_output_list = [xpcs_output_list]

    # did we actually get some data?
    if len(xpcs_output_list) == 0:
        #print("ERROR when calling collect_xpcs_output_to_result:")
        #print("xpcs_output_list has lenght zero")
        return dict()
    
    
    ttc_on_unpacked = unpack_ttc_on_packed(sum_xpcs_output['TTC_on_packed'], sum_xpcs_output['numBunches'], sum_xpcs_output['numBins'])
    
    def compute_normalized_two_time_correlation_float(correlation, sum_x, sum_y, count):
        sum_prod = sum_x[:,:,None] * sum_y[:,None,:]
        sum_prod[sum_prod ==0 ] = 1
        normalized_two_time_correlation = np.divide(count[:,None,None].astype(np.float64) * correlation.astype(np.float64), sum_prod.astype(np.float64),dtype=np.float64)
        return normalized_two_time_correlation.astype(np.float32)
    
    
    # this is upper triangular (as the two time correlation of the data with itself is a symmetric matrix we dont loose information here)
    xpcs_result['ttc'] = compute_normalized_two_time_correlation_float(ttc_on_unpacked, sum_xpcs_output['s_on'], sum_xpcs_output['s_on'] , sum_xpcs_output['count'])
    # this is a full matrix (non symmetric since this is the off correlation)
    ttc_off = compute_normalized_two_time_correlation_float(sum_xpcs_output['TTC_off'], sum_xpcs_output['s_on'], sum_xpcs_output['s_off'], sum_xpcs_output['count'])
    
    # make the symmetric off correlation
    off_mean = 0.5 * (ttc_off + np.transpose(ttc_off, (0, 2, 1)))
    # store the upper triangular part only
    xpcs_result['ttc_off'] = np.triu(off_mean, k=1)
    xpcs_result['ttc_on_minus_off'] = xpcs_result['ttc'] - xpcs_result['ttc_off']
    

    
    # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #


    xpcs_result['photon_histogram_per_bin_per_bunch'] = sum_xpcs_output['photonHistPerBunch'][:,:,1:]
    xpcs_result['photon_count_per_bin_per_bunch'] = sum_xpcs_output['photonHistPerBunch'][:,:,0]
    
    xpcs_result['number_of_pixel_per_bin'] =  sum_xpcs_output['count']
    xpcs_result['number_of_pixel_total'] = np.sum(sum_xpcs_output['count'])
    
    # kbar = photon/pixel
    if ((xpcs_result['number_of_pixel_total']) == 0):
        xpcs_result['kbar_total'] = 0
    else:
        xpcs_result['kbar_total'] = total_number_of_photons / (xpcs_result['number_of_pixel_total']*sum_xpcs_output['numBunches'])
    
    xpcs_result['kbar_per_bin_per_bunch'] = np.zeros((sum_xpcs_output['numBins'],sum_xpcs_output['numBunches']))
    xpcs_result['photon_count_probability_per_bin_per_bunch'] = np.zeros((sum_xpcs_output['numBins'],sum_xpcs_output['numBunches'],3))
    for binNr in range(sum_xpcs_output['numBins']):
        number_of_pixel = xpcs_result['number_of_pixel_per_bin'][binNr]
        if number_of_pixel==0:
            continue
        xpcs_result['kbar_per_bin_per_bunch'][binNr,:] = xpcs_result['photon_count_per_bin_per_bunch'][binNr,:] / number_of_pixel
        xpcs_result['photon_count_probability_per_bin_per_bunch'][binNr,:,:] = xpcs_result['photon_histogram_per_bin_per_bunch'][binNr,:,:] / number_of_pixel
        
    if xpcs_result['number_of_pixel_total'] == 0:
        xpcs_result['photon_histogram_normalized'] = np.zeros_like(xpcs_result['photon_histogram'])    
    else:
        xpcs_result['photon_histogram_normalized'] = xpcs_result['photon_histogram']/(xpcs_result['number_of_pixel_total']*xpcs_result['numBunches'])  
    

    ## python 
    ## this is rather slow ~40-100ms for a 5x285x285 matrix
    def g2_from_ttc(ttc):
        numBins = ttc.shape[0]
        g2 = np.zeros(shape=(numBins, sum_xpcs_output['numBunches']-1))
        for qbinNr in range(numBins):
            g2[qbinNr,:] = np.array([np.nanmean(np.diagonal(ttc[qbinNr,:,:],offset=i)) for i in range(1,sum_xpcs_output['numBunches']-skip_last)])
        return g2
    
    ## c++ implementation 
    ## this is rather fast ~1-2ms  for a 5x285x285 matrix
    def g2_from_ttc_2(ttc):
        numBins = ttc.shape[0]
        numBunches = ttc.shape[1]
        g2 = np.zeros(shape=(numBins, numBunches-1), dtype=np.float32)

        doG2(ttc, g2)

        return g2

    xpcs_result['g2'], xpcs_result['g2_first_half'], xpcs_result['g2_second_half'] = g2_from_ttc_2_halves(xpcs_result['ttc'], litFrames)
    
    xpcs_result['g2_on_minus_off'], xpcs_result['g2_on_minus_off_first_half'], xpcs_result['g2_on_minus_off_second_half'] = g2_from_ttc_2_halves(xpcs_result['ttc_on_minus_off'], litFrames)
    
    xpcs_result['g2_time_axis'] = delta_t*np.arange(1,xpcs_result['g2'][0].size+1)

    xpcs_result['module_info'] = sum_xpcs_output['module']
    
    xpcs_result['time_to_collect_xpcs_output_to_result'] = time.time() - time_to_collect_xpcs_output_to_result
    return xpcs_result
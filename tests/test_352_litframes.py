import numpy as np

import online_xpcs
import math
import time

import online_xpcs.utilities.test_and_example as example_xpcs



###
###  UTILITY FUNCTIONS BEGIN
###
###



def utility_print_xpcs_output(output_dict, text, imageDimension):

    print("========= KEY PRINT", text)
    def spy_ndrray(arr):
        if arr.size > 7:
            val = arr.ravel()[:7]
            if (val.dtype == np.float32) or (val.dtype == np.float64):
                val = np.round(val,2)
            return val, True
        else:
            val = arr.ravel()
            return val, False
        
    for key, val in output_dict.items():
        try:
            shape=val.shape
            val, elipses = spy_ndrray(val)
            elips = ''
            if (elipses):
                elips = ' ... '
            print(key, shape, val, elips)
        except:
            print(key, val)

    print("======================================")
    #print(f"output from {text}:")
    #print("----------------------")
    #print('count_pixel_ignored_due_to_mask', output_dict['count_pixel_ignored_due_to_mask'] )
    #print('count_pixel_ignored_due_to_nans', output_dict['count_pixel_ignored_due_to_nans'] )
    #print('count_pixel_ignored_due_to_below_threshold', output_dict['count_pixel_ignored_due_to_below_threshold'] )
    #print('count_pixel_ignored_due_to_above_threshold', output_dict['count_pixel_ignored_due_to_above_threshold'] )
    #print('count', output_dict['count'])
    #print('histogram_0_to_9', output_dict['histogram_0_to_9'])
    #print('total_num_pixel_above_9', output_dict['total_num_photons_above_9'])
    #print('total_num_photons', output_dict['total_num_photons'])
    #print("NAN + MIN + MAX + BIN ")
    #print(f"{output_dict['count_pixel_ignored_due_to_nans']} + {output_dict['count_pixel_ignored_due_to_below_threshold']} + {output_dict['count_pixel_ignored_due_to_above_threshold']} + {output_dict['count']} = {output_dict['count_pixel_ignored_due_to_nans'] + output_dict['count_pixel_ignored_due_to_below_threshold'] + output_dict['count_pixel_ignored_due_to_above_threshold'] + np.sum(output_dict['count'])}")
    #print(f"imagedim - previous number = ", imageDimension - (output_dict['count_pixel_ignored_due_to_nans'] + output_dict['count_pixel_ignored_due_to_below_threshold'] + output_dict['count_pixel_ignored_due_to_above_threshold'] + np.sum(output_dict['count'])), "shoule equal masked pixel")
    #print("----------------------------------------")
    


def call_python_reference(data, photonEnergy, rois, numRois,lit_frames):
    data_c=data.copy()
    rois_c = rois.copy()
    
    timestamp = time.perf_counter()
    output_reference = online_xpcs.compute_ttcf_from_non_photonized_data_pythonreference(
        data_c, 
        photonEnergy, 
        rois_c, 
        numRois,
        lit_frames=lit_frames)
    
    timestamp2 = time.perf_counter()
    print(f"generate ref result in {timestamp2-timestamp}")
    utility_print_xpcs_output(output_reference, 'python reference', data_c.size/data_c.shape[0])

    return output_reference



def call_cpp_implementation(data, photonEnergy, rois, numRois,lit_frames):
    data_c=data.copy()
    rois_c = rois.copy()
    
    
    

    online_xpcs_prepartion = online_xpcs.preparation( \
            data_c.shape[0],
            data_c.shape[1],
            data_c.shape[2],
            numRois,
            rois_c)

    timestamp = time.perf_counter()

    output_online = online_xpcs.allocate_output_memory(numRois, 
                                    lit_frames.size)

    metadata = online_xpcs.compute_ttcf_from_non_photonized_float_data(
        data_c,
        photonEnergy, 
        online_xpcs_prepartion,
        output_online,
        lit_frames,
        False) 

    utility_print_xpcs_output(output_online, 'cpp implementation', data_c.size/data_c.shape[0])
    
    finalized_output_online = online_xpcs.FinalizeFromOutputList(output_online)

    utility_print_xpcs_output(finalized_output_online, 'cpp implementation finzalizarion!', data_c.size/data_c.shape[0])

    return finalized_output_online, output_online

###
###  UTILITY FUNCTIONS END
###


## TEST AGIPD DATA SHAPE
timeDim = 352
slowScanDim = 512
fastScanDim = 128
imageDimension = slowScanDim*fastScanDim
photonEnergy = 9.0

        # generate test data
test_data = example_xpcs.generateTestData(
    timeDim = timeDim, 
    slowScanDim=slowScanDim, 
    fastScanDim=fastScanDim,
    probBelowThreshold=0.005,
    probAboveThreshold=0.005,
    probNans=0.005,
    chanceOfPhotonPerPixel=0.1,
    photonEnergy=photonEnergy,
    sigma=0.16)


lit_frames = np.arange(1,timeDim,2, dtype=np.uint32)
index_of_bad_memory_cell_of_detector = np.where(lit_frames == 31)[0]
# we know that memory cell at index 31 is bad, so, we remove that from the
# list of lit frames that we want to use
lit_frames = np.delete(lit_frames,index_of_bad_memory_cell_of_detector)
print('lit_frames', lit_frames)


# make ROIs:
numRois = 4
rois = example_xpcs.generate_example_roi_array(
    slowScanDim,
    fastScanDim,
    numRois)


result_python_reference = call_python_reference(test_data, photonEnergy, rois, numRois, lit_frames)
finalized_output_online, result_online = call_cpp_implementation(test_data, photonEnergy, rois, numRois, lit_frames)



def test_count_pixel_ignored_due_to_nans():
    key = 'count_pixel_ignored_due_to_nans'
    python_ref_val = result_python_reference[key]
    cpp_ref_val = finalized_output_online[key]
    assert python_ref_val == cpp_ref_val

def test_count_pixel_ignored_due_to_below_threshold():
    key = 'count_pixel_ignored_due_to_below_threshold'
    python_ref_val = result_python_reference[key]
    cpp_ref_val = finalized_output_online[key]
    assert python_ref_val == cpp_ref_val

def test_count_pixel_ignored_due_to_above_threshold():
    key = 'count_pixel_ignored_due_to_above_threshold'
    python_ref_val = result_python_reference[key]
    cpp_ref_val = finalized_output_online[key]
    assert python_ref_val == cpp_ref_val

def test_pixel_count_per_bin():
    key = 'count'
    python_ref_val = result_python_reference[key]
    
    key = 'pixel_count_per_bin'
    cpp_ref_val = finalized_output_online[key]
    assert np.array_equal(python_ref_val, cpp_ref_val)

def test_total_num_photons():
    key = 'total_num_photons'
    python_ref_val = result_python_reference[key]
    cpp_ref_val = finalized_output_online[key]
    assert python_ref_val == cpp_ref_val

def test_histogram_0_to_9():
    key = 'histogram_0_to_9'
    python_ref_val = result_python_reference[key]
    cpp_ref_val = finalized_output_online[key]
    assert np.array_equal(python_ref_val, cpp_ref_val)

def test_total_num_photons_above_9():
    key = 'total_num_photons_above_9'
    python_ref_val = result_python_reference[key]
    cpp_ref_val = finalized_output_online[key]
    assert python_ref_val == cpp_ref_val

def test_sum():
    key = 'sum'
    python_ref_val = result_python_reference[key]
    cpp_ref_val = result_online[key]
    assert np.array_equal(python_ref_val,cpp_ref_val)

def test_bin_bunch_resolved_count():

    key = 'timeresolved_photon_count_per_roi'
    python_ref_val2 = result_python_reference[key][:,:,1:]
    cpp_ref_val2 = result_online[key][:,:,1:]
    assert np.array_equal(python_ref_val2, cpp_ref_val2)
    
def test_correlation_before_unpacked():
    key = 'TTCF'
    python_ref_val = result_python_reference[key]
    online_key = 'TTCF_packed'
    cpp_ref_val = result_online[online_key]

    online_line_idx = 0
    for ttcf_line_idx in range(python_ref_val.shape[1]-1):
        python_line = python_ref_val[:,ttcf_line_idx,ttcf_line_idx:]
        length = python_line.shape[1]
        online_line = cpp_ref_val[:,online_line_idx:(online_line_idx+length)]
        assert np.array_equal(python_line[1:], online_line[1:])
        online_line_idx+=length



def test_unpacked():
    key = 'TTCF'
    python_ref_val = result_python_reference[key]
    
    numBunches = result_online['timeresolved_photon_count_per_roi'].shape[1]
    numBins = result_online['timeresolved_photon_count_per_roi'].shape[0]
    
    cpp_ref_val = online_xpcs.unpack_ttc_on_packed(result_online['TTCF_packed'], numBunches, numBins)
    
    assert np.array_equal(np.triu(python_ref_val,k=1), np.triu(cpp_ref_val,k=1))
        

def test_ttcf_computation():
    
    TTCF_from_python = online_xpcs.compute_normalized_two_time_correlation_float_python_ref(
        result_python_reference['TTCF'],
        result_python_reference['sum'], 
        result_python_reference['sum'], 
        result_python_reference['count'])
    
    numBunches = result_online['timeresolved_photon_count_per_roi'].shape[1]
    numBins = result_online['timeresolved_photon_count_per_roi'].shape[0]
    
    TTCF_from_online = online_xpcs.compute_normalized_two_time_correlation_float(
        online_xpcs.unpack_ttc_on_packed(result_online['TTCF_packed'], numBunches, numBins),
        result_online['sum'], 
        result_online['sum'], 
        result_online['count'])
    
    
    assert np.allclose(
        np.triu(TTCF_from_online,k=1), 
        np.triu(TTCF_from_python,k=1)) 



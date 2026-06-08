import numpy as np

import online_xpcs
import math
import time

import online_xpcs.utilities.test_and_example as example_xpcs



def utility_print_xpcs_output(output_dict, text, imageDimension):
    print(f"output from {text}:")
    print("----------------------")
    print('count_pixel_ignored_due_to_mask', output_dict['count_pixel_ignored_due_to_mask'] )
    print('count_pixel_ignored_due_to_nans', output_dict['count_pixel_ignored_due_to_nans'] )
    print('count_pixel_ignored_due_to_below_threshold', output_dict['count_pixel_ignored_due_to_below_threshold'] )
    print('count_pixel_ignored_due_to_above_threshold', output_dict['count_pixel_ignored_due_to_above_threshold'] )
    print('count', output_dict['count'])
    print('histogram_0_to_9', output_dict['histogram_0_to_9'])
    print('total_num_pixel_above_9', output_dict['total_num_photons_above_9'])
    print('total_num_photons', output_dict['total_num_photons'])
    print("NAN + MIN + MAX + BIN ")
    print(f"{output_dict['count_pixel_ignored_due_to_nans']} + {output_dict['count_pixel_ignored_due_to_below_threshold']} + {output_dict['count_pixel_ignored_due_to_above_threshold']} + {output_dict['count']} = {output_dict['count_pixel_ignored_due_to_nans'] + output_dict['count_pixel_ignored_due_to_below_threshold'] + output_dict['count_pixel_ignored_due_to_above_threshold'] + np.sum(output_dict['count'])}")
    print(f"imagedim - previous number = ", imageDimension - (output_dict['count_pixel_ignored_due_to_nans'] + output_dict['count_pixel_ignored_due_to_below_threshold'] + output_dict['count_pixel_ignored_due_to_above_threshold'] + np.sum(output_dict['count'])), "shoule equal masked pixel")
    print("----------------------------------------")
    

    
def hello_world():


    print("hello world!")

    timeDim = 20
    slowScanDim = 512
    fastScanDim = 128
    imageDimension = slowScanDim*fastScanDim
    photonEnergy = 9.0

    test_data = example_xpcs.generateTestData(timeDim = timeDim, 
                                 slowScanDim=slowScanDim, 
                                 fastScanDim=fastScanDim,
                                 probBelowThreshold=0.005,
                                 probAboveThreshold=0.005,
                                 probNans=0.005,
                                 chanceOfPhotonPerPixel=0.1,
                                 photonEnergy=photonEnergy,
                                 sigma=0.16)

    
    print("test_data generated")
    print(f"type {type(test_data)}")
    print(f"shape {test_data.shape}")
    print(f"dims {test_data.ndim}")

    # make ROIs:
    numRois = 3
    rois = example_xpcs.generate_example_roi_array(slowScanDim,
                       fastScanDim,
                       numRois)
    
    #rois[:] = 1
    print("ROI array:")
    print(f"roi array shape {rois.shape}")
    print(f"roi array dtype {rois.dtype}")
    print(f"roi array min: {np.min(rois)} max: {np.max(rois)}")
    for roi_idx in range(-1, numRois):
        print(f"roi array has {np.sum(rois==roi_idx)} number of {roi_idx}")


    print("calling py reference...")
    test_data_reference = test_data.copy()
    rois_reference = rois.copy()
    timestamp = time.perf_counter()
    output_reference = online_xpcs.compute_ttcf_from_non_photonized_data_pythonreference(test_data_reference, photonEnergy, rois_reference, numRois)
    timestamp2 = time.perf_counter()
    print(f"...done {timestamp2-timestamp}")
    utility_print_xpcs_output(output_reference, 'python xpcs reference', imageDimension)

    print("calling cpp impl...")

    test_data_online = test_data.copy()
    rois_online = rois.copy()
    online_xpcs_prepartion = online_xpcs.preparation(timeDim, slowScanDim, fastScanDim, numRois, rois_online)
    
    timestamp = time.perf_counter()

    output_online = online_xpcs.allocate_output_memory(numRois, 
                                    timeDim)

    metadata = online_xpcs.compute_ttcf_from_non_photonized_float_data(
        test_data_online,
        photonEnergy, 
        online_xpcs_prepartion,
        output_online,
        np.arange(timeDim).astype(np.uint32),
        False) 

    output_online = online_xpcs.FinalizeFromOutputList(output_online)
        
    timestamp2 = time.perf_counter()
    print(f"...done {timestamp2-timestamp}")
    
    utility_print_xpcs_output(output_online, 'python xpcs online', imageDimension)
    online_xpcs.package_hello_world()

if __name__ == '__main__':
    hello_world()


# content of test_sample.py
def func(x):
    return x + 1



def generate_reference_result(data, photonEnergy, rois, numRois):
    data_c=data.copy()
    rois_c = rois.copy()
    

    timestamp = time.perf_counter()
    output_reference = online_xpcs.compute_ttcf_from_non_photonized_data_pythonreference(
        data_c, 
        photonEnergy, 
        rois_c, 
        numRois)
    timestamp2 = time.perf_counter()
    print(f"generate ref result in {timestamp2-timestamp}")
    utility_print_xpcs_output(output_reference, 'python xpcs reference', data_c.size/data_c.shape[0])

    return output_reference

def generate_result(data, photonEnergy, rois, numRois):
    data_c=data.copy()
    rois_c = rois.copy()
    

    timestamp = time.perf_counter()
    output_reference = online_xpcs.compute_ttcf_from_non_photonized_data_pythonreference(
        data_c, 
        photonEnergy, 
        rois_c, 
        numRois)
    timestamp2 = time.perf_counter()
    print(f"generate ref result in {timestamp2-timestamp}")
    utility_print_xpcs_output(output_reference, 'python xpcs reference', data_c.size/data_c.shape[0])

    return output_reference



class TestXPCS:

    timeDim = 20
    slowScanDim = 512
    fastScanDim = 128
    imageDimension = slowScanDim*fastScanDim
    photonEnergy = 9.0

    # generate test data
    test_data = example_xpcs.generateTestData(timeDim = timeDim, 
                                 slowScanDim=slowScanDim, 
                                 fastScanDim=fastScanDim,
                                 probBelowThreshold=0.005,
                                 probAboveThreshold=0.005,
                                 probNans=0.005,
                                 chanceOfPhotonPerPixel=0.1,
                                 photonEnergy=photonEnergy,
                                 sigma=0.16)

    # make ROIs:
    numRois = 3
    rois = example_xpcs.generate_example_roi_array(slowScanDim,
                       fastScanDim,
                       numRois)
    
    output_reference = generate_reference_result(test_data, photonEnergy, rois, numRois)

    print("calling cpp impl...")
    test_data_online = test_data.copy()
    rois_online = rois.copy()

    online_xpcs_prepartion = online_xpcs.preparation(timeDim, slowScanDim, fastScanDim, numRois, rois_online)
    
    timestamp = time.perf_counter()

    output_online = online_xpcs.allocate_output_memory(numRois, 
                                    timeDim)

    timestamp = time.perf_counter()

    litframes = np.arange(timeDim, dtype=np.uint32)
    metadata = online_xpcs.compute_ttcf_from_non_photonized_float_data(test_data_online, photonEnergy, online_xpcs_prepartion, output_online, litframes, False)
    print("metadata", metadata)
    output_online = online_xpcs.FinalizeFromOutputList([output_online])

    timestamp2 = time.perf_counter()
    print(f"...done {timestamp2-timestamp}")
    
    
    def test_num_nans(self):
        print("TEST CALLED: test_num_nans" )
        #assert out1['count_pixel_ignored_due_to_nans'] == out2['count_pixel_ignored_due_to_nans']





    



def test_XPCS():


    timeDim = 20
    slowScanDim = 512
    fastScanDim = 128
    imageDimension = slowScanDim*fastScanDim
    photonEnergy = 9.0

    # generate test data
    test_data = example_xpcs.generateTestData(timeDim = timeDim, 
                                 slowScanDim=slowScanDim, 
                                 fastScanDim=fastScanDim,
                                 probBelowThreshold=0.005,
                                 probAboveThreshold=0.005,
                                 probNans=0.005,
                                 chanceOfPhotonPerPixel=0.1,
                                 photonEnergy=photonEnergy,
                                 sigma=0.16)

    # make ROIs:
    numRois = 3
    rois = example_xpcs.generate_example_roi_array(slowScanDim,
                       fastScanDim,
                       numRois)
    
    print("calling py reference...")
    test_data_reference = test_data.copy()
    rois_reference = rois.copy()
    timestamp = time.perf_counter()
    output_reference = online_xpcs.compute_ttcf_from_non_photonized_data_pythonreference(test_data_reference, photonEnergy, rois_reference, numRois)
    timestamp2 = time.perf_counter()
    print(f"...done {timestamp2-timestamp}")
    utility_print_xpcs_output(output_reference, 'python xpcs reference', imageDimension)

    print("calling cpp impl...")
    test_data_online = test_data.copy()
    rois_online = rois.copy()

    online_xpcs_prepartion = online_xpcs.preparation(timeDim, slowScanDim, fastScanDim, numRois, rois_online)
    
    timestamp = time.perf_counter()

    output_online = online_xpcs.allocate_output_memory(numRois, 
                                    timeDim)

    timestamp = time.perf_counter()

    litframes = np.arange(timeDim, dtype=np.uint32)
    metadata = online_xpcs.compute_ttcf_from_non_photonized_float_data(test_data_online, photonEnergy, online_xpcs_prepartion, output_online, litframes, False)
    output_online = online_xpcs.FinalizeFromOutputList([output_online])

    timestamp2 = time.perf_counter()
    print(f"...done {timestamp2-timestamp}")
    

    def is_xpcs_output_equal(out1, out2):
        assert out1['count_pixel_ignored_due_to_nans'] == out2['count_pixel_ignored_due_to_nans']
        assert out1['count_pixel_ignored_due_to_below_threshold'] == out2['count_pixel_ignored_due_to_below_threshold']
        assert out1['count_pixel_ignored_due_to_above_threshold'] == out2['count_pixel_ignored_due_to_above_threshold']
        
        np.testing.assert_array_equal(out1['count'], out2['count'])

        np.testing.assert_array_equal(out1['histogram_0_to_9'], out2['histogram_0_to_9'])
        assert out1['total_num_photons'] == out2['total_num_photons'] 
        assert out1['total_num_photons_above_9'] == out2['total_num_photons_above_9'] 
        np.testing.assert_array_equal(out1['sum'], out2['sum'])
        np.testing.assert_array_equal(out1['timeresolved_photon_count_per_roi'], out2['timeresolved_photon_count_per_roi'])
        

        
        
    is_xpcs_output_equal(output_reference, output_reference)



def blub_test_XPCS_with_litframes():


    timeDim = 20
    slowScanDim = 512
    fastScanDim = 128
    imageDimension = slowScanDim*fastScanDim
    photonEnergy = 9.0

    # generate test data
    test_data = example_xpcs.generateTestData(timeDim = timeDim, 
                                 slowScanDim=slowScanDim, 
                                 fastScanDim=fastScanDim,
                                 probBelowThreshold=0.005,
                                 probAboveThreshold=0.005,
                                 probNans=0.005,
                                 chanceOfPhotonPerPixel=0.1,
                                 photonEnergy=photonEnergy,
                                 sigma=0.16)

    # make ROIs:
    numRois = 3
    rois = example_xpcs.generate_example_roi_array(slowScanDim,
                       fastScanDim,
                       numRois)
    
    litframes = np.arange(0, 15, 2, dtype=np.uint32)


    print("calling py reference...")

    test_data_reference = test_data.copy()
    rois_reference = rois.copy()
    timestamp = time.perf_counter()
    output_reference = online_xpcs.compute_ttcf_from_non_photonized_data_pythonreference(test_data_reference, photonEnergy, rois_reference, numRois, litframes)
    timestamp2 = time.perf_counter()
    print(f"...done {timestamp2-timestamp}")
    utility_print_xpcs_output(output_reference, 'python xpcs reference', imageDimension)

    print("calling cpp impl...")
    test_data_online = test_data.copy()
    rois_online = rois.copy()

    online_xpcs_prepartion = online_xpcs.preparation(timeDim, slowScanDim, fastScanDim, numRois, rois_online)
    
    timestamp = time.perf_counter()

    output_online = online_xpcs.allocate_output_memory(numRois, 
                                    litframes.size)

    timestamp = time.perf_counter()

    metadata = online_xpcs.compute_ttcf_from_non_photonized_float_data(test_data_online, photonEnergy, online_xpcs_prepartion, output_online, litframes, False)
    output_online = online_xpcs.FinalizeFromOutputList([output_online])

    timestamp2 = time.perf_counter()
    print(f"...done {timestamp2-timestamp}")
    

    def is_xpcs_output_equal(out1, out2):
        assert out1['count_pixel_ignored_due_to_nans'] == out2['count_pixel_ignored_due_to_nans']
        assert out1['count_pixel_ignored_due_to_below_threshold'] == out2['count_pixel_ignored_due_to_below_threshold']
        assert out1['count_pixel_ignored_due_to_above_threshold'] == out2['count_pixel_ignored_due_to_above_threshold']
        
        np.testing.assert_array_equal(out1['count'], out2['count'])

        np.testing.assert_array_equal(out1['histogram_0_to_9'], out2['histogram_0_to_9'])
        assert out1['total_num_photons'] == out2['total_num_photons'] 
        assert out1['total_num_photons_above_9'] == out2['total_num_photons_above_9'] 
        np.testing.assert_array_equal(out1['sum'], out2['sum'])
        np.testing.assert_array_equal(out1['timeresolved_photon_count_per_roi'], out2['timeresolved_photon_count_per_roi'])
        

        
        
    is_xpcs_output_equal(output_reference, output_reference)




    #assert func(3) == 5


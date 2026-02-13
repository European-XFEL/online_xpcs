import numpy as np

import online_xpcs
import math
import time

def generateTestData(timeDim=350, 
                       slowScanDim=512, 
                       fastScanDim=128, 
                       chanceOfPhotonPerPixel=0.02, 
                       probBelowThreshold=0.005, 
                       probAboveThreshold=0.005, 
                       probNans=0.005,
                       correlationPerBunch = 0.5,
                       photonized=False,
                       photonEnergy=9,
                       sigma=0.15):
    '''
    Docstring for generate_test_data
    
    :param timeDim: Description
    :param slowScanDim: Description
    :param fastScanDim: Description
    :param chanceOfPhotonPerPixel: Description
    :param photonEnergy: Description
    :param probBelowThreshold: Description
    :param probAboveThreshold: Description
    :param propNan: Description
    :param sigma: Description
    '''

    '''
    
    this is a function that generates a dummy panel dataset given a shape
    input: -shape, the shape of the data generated, 
            shape = (numBunches, panelSlowScanDim, panelFastScanDim)
            e.g. shape = (352, 512, 128)
            
            -chanceOfPhotonPerPixel, is the chance of measuring a photon per pixel
            e.g. 0.05 or 0.01, note that measuring 2 pixels then has chance 
            0.05**2 = 0.0025 and measureing 3 pixel has change 0.05**3
            
            -correlationPerBunch, is the correlation from one image to the next             
             if this is equal to 1, then it will be same image repeated numBunches times
             if this is equal to 0, then it will be complely uncorrelated, e.g., random
           
           -energy, the energy of a photon in keV, e.g., 8.2
             the position of the peaks for the 0, 1, 2, 3, ... photon hits is at
             respective integer multiples of this value 
            
            -photonized, a boolean that decides wheather the output is photonized (integer values)
             If not, then there is a gaussian noise added to the photonized values
            -sigma, the standard deviation of the gaussian noise added. at ~0.13 the pixels are still relatively well
            localized within +/- 0.5 around the integer values. if sigma >~ 0.13 then the peaks start to smear into one another
    '''
    
    data = np.zeros(shape=(timeDim, slowScanDim, fastScanDim), dtype=np.float32)
    
    imageDimension = slowScanDim*fastScanDim
    
    def getRandomImage(q=chanceOfPhotonPerPixel):
        '''
        this function generates a image with values 0, 1, 2, 3, ..., 6 exclusively
        the propability of getting a number is 'q' times less then the previous one.
        e.g., q = 0.01, then, for every one hundred '0's, there is one '1'.
        '''
        values = [0, 1, 2, 3, 4, 5, 6, -5, 70, np.nan]
        chance = [q**0, q**1, q**2, q**3, q**4, q**5, q**6, 
                  probBelowThreshold/timeDim, 
                  probAboveThreshold/timeDim, 
                  probNans/timeDim]
        
        return np.reshape(np.random.choice(
            values, 
            size=imageDimension, 
            p=chance/np.sum(chance)),(slowScanDim, fastScanDim))         
    
    def evolveImageFrom(image, c=correlationPerBunch):
        ''' 
        given one image, it will genreate a new one of the same dimension 
        which has approximately the correlation of 'c'
        '''
        randMask = np.reshape(np.random.choice(
            [0, 1], 
            size=imageDimension, 
            p=[1-c, c]),(slowScanDim, fastScanDim))     
         
        return np.where(randMask>=1, image, getRandomImage())

    # populate the first image
    data[0] = np.reshape(getRandomImage(), (slowScanDim, fastScanDim))

    # go through the bunches and populate the train 
    for pulseNr in range(1,timeDim):
        # slowly increasing the correlation
        correlationPerBunch += (1-correlationPerBunch)*0.01
        data[pulseNr] = evolveImageFrom(data[pulseNr-1], correlationPerBunch )

    # if we do not return photonized data, then add a gaussian noise 
    # and multiply with energy
    if (not photonized):
        data += sigma * np.random.standard_normal(size=(slowScanDim, fastScanDim))
        data *= photonEnergy

    return data.astype(np.float32)

def generate_roi_array(slowScanDim, fastScanDim,numRois):
    rois=np.zeros(shape=(slowScanDim, fastScanDim), dtype=np.int8)

    biggerDim = max(slowScanDim, fastScanDim)
    annulus_width = biggerDim / (numRois + 1)
    for ss_idx in range(slowScanDim):
        for fs_idx in range(fastScanDim):
            distance_from_origin = math.sqrt(ss_idx*ss_idx + fs_idx*fs_idx)
            annulus_num = int(
                math.floor((distance_from_origin - 0.5*annulus_width)
                           /annulus_width))
            if annulus_num < 0 or annulus_num>=numRois:
                rois[ss_idx,fs_idx] = -1
            else:
                rois[ss_idx,fs_idx] = annulus_num

    return rois    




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

    test_data = generateTestData(timeDim = timeDim, 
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
    rois = generate_roi_array(slowScanDim,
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
    rois_list = online_xpcs.qMaskToqList(rois_online, numRois)
    timestamp = time.perf_counter()


    output_online = online_xpcs.compute_ttcf_from_non_photonized_float_data(test_data_online, photonEnergy, rois_online, rois_list, numRois)
    timestamp2 = time.perf_counter()
    print(f"...done {timestamp2-timestamp}")
    
    utility_print_xpcs_output(output_online, 'python xpcs online', imageDimension)
    online_xpcs.package_hello_world()

if __name__ == '__main__':
    hello_world()


# content of test_sample.py
def func(x):
    return x + 1


def test_XPCS():


    timeDim = 20
    slowScanDim = 512
    fastScanDim = 128
    imageDimension = slowScanDim*fastScanDim
    photonEnergy = 9.0

    # generate test data
    test_data = generateTestData(timeDim = timeDim, 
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
    rois = generate_roi_array(slowScanDim,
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
    rois_list = online_xpcs.qMaskToqList(rois_online, numRois)
    timestamp = time.perf_counter()


    output_online = online_xpcs.compute_ttcf_from_non_photonized_float_data(test_data_online, photonEnergy, rois_online, rois_list, numRois)
    timestamp2 = time.perf_counter()
    print(f"...done {timestamp2-timestamp}")
    

    def is_xpcs_output_equal(out1, out2):
        assert out1['count_pixel_ignored_due_to_nans'] == out2['count_pixel_ignored_due_to_nans']
    
    is_xpcs_output_equal(output_reference, output_reference)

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
    


    #assert func(3) == 5


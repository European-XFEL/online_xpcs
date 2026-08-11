import numpy as np

def roiMaskToRoiPixelIdxList(roiMask, numRois): 
    '''
    Docstring for qMaskToqList
    
    :param roiMask: np array of shape [pixelDimension].int8  with values -1 up to numRois-1
    :param numRois: number of Rois 
    '''
    pixelDimension = roiMask.size
    roiPixelIdxList = np.ascontiguousarray(
        np.zeros(
            shape=(numRois, 
                   pixelDimension+1), 
                   dtype=np.uint32))

    for thisRoi in range(numRois):
        np_array_of_indeces_for_this_q_bin \
            = np.asarray(
                roiMask.reshape(-1) == thisRoi).nonzero()[0].astype(np.uint32)
        roiPixelIdxList[thisRoi][0] \
            = np_array_of_indeces_for_this_q_bin.size
        roiPixelIdxList[thisRoi][1:(np_array_of_indeces_for_this_q_bin.size+1)] \
            = np_array_of_indeces_for_this_q_bin.ravel()
        
    return roiPixelIdxList


class MemForThisAndPrevTrain():
    def __init__(self, timeDimension, pixelDimension):
        sparseMemSize = int(pixelDimension * 
                            (1 + timeDimension)) # for each pixel, space up to timeDimension and 1 additional uint16 to store how many non zero values are there or special numbers
        self.mem = [np.zeros(shape=(sparseMemSize,)).astype(np.uint16),
                    np.zeros(shape=(sparseMemSize,)).astype(np.uint16)]
        # sparse data format:
        # uint16:  11 bits for timedimension (from 0 to 2047), 5 bits (from 0 to 31) for photon values
        
        self.current = 0

    def get_current_and_prev_to_read_and_write(self):
        current = self.mem[self.current]
        prev = self.mem[self.current-1]
        if self.current == 0:
            self.current = 1
        else:
            self.current = 0
        
        return current, prev
    
def pre_allocate_memory(timeDimension, 
                        pixelDimension):

    return MemForThisAndPrevTrain(timeDimension, pixelDimension)
    

def preparation( \
        timeDimension, 
        pixelDimension, 
        numRois, 
        roiMask): 
    '''
    input:
        timeDimension : integer, timedimension of input data within which the correlation will be made
        pixelDimension : integer, number of pixel per image., e.g. slowscanDim * fastScanDim
        numROIs: number of Regions of Interest for which the pixels correlation will be averaged
        roiMask:  array of size pixelDimension of type int8 with values :  -1 masked, 0, 1, 2, .. numROIs - 1
    '''

    if timeDimension > 2047:
        print("online_xpcs ERROR in preparation(): timeDimension \
              can not be bigger than 2047")
        return None
    if pixelDimension > 4294967295:
        print("online_xpcs ERROR in preparation(): pixel dimension \
              may not exceed values that can be expressed as uint32")
        return None
    if numRois > 127:
        print("online_xpcs ERROR in preparation(): numRois \
              may not exceed value of 127")
        return None
    if (roiMask.size != pixelDimension):
        print(f"online_xpcs ERROR in preparation(): pixelDimension \
              (={pixelDimension}) does not match size of roiMask (={roiMask.size})")
        return None
        
    preparation = {
        'shape' : (timeDimension, pixelDimension),
        'numRois' : numRois,
        'roiMask' : roiMask,
        'pre_allocated_memory' : pre_allocate_memory( 
            timeDimension,
            pixelDimension
        ),  # this is memory used to store the previous trains data, 
            #used for off-correlation subtraction (as described in offline paper)
        'roiPxIdxList' : roiMaskToRoiPixelIdxList(
            roiMask,
            numRois)
        }
    
    return preparation


def allocate_output_memory(numRois, timeslicesDimension):
    '''
    alloacte output memory, used as memory 
    used as argument for 'output memory' in function call for
    'compute_ttcf_from_non_photonized_float_data'
    Note that the timesliceDimension here is the number of timeslices that shall be used
    from the detector data
    '''
    
    output = dict()     
    
    # memory for the TTCF data. 
    # the TTCF is symmetric thus we only store the off diagonal 
    # data to save memory and bandwidth.
    # TODO, ONLY COMPUTE OFF DIAGONAL, NOT THE DIAGONAL
    output['TTCF_packed'] = \
        np.zeros(
            shape=(
                numRois,
                int(timeslicesDimension*(timeslicesDimension+1)*0.5)), 
            dtype=np.uint32)
    
    # memory for the sum of photons pr bin and bunch
    output['sum'] = \
        np.zeros(
            shape=(
                numRois,
                timeslicesDimension),
            dtype=np.uint32)
    
    # memory for counting how many pixel we have per bin
    output['count'] = \
        np.zeros(
            shape=(
                numRois,),
            dtype=np.uint32)
    
    # memory for the TTCF off correlation
    output['TTCF_cross'] = \
        np.zeros(
            shape=(
                numRois,
                timeslicesDimension,
                timeslicesDimension),
            dtype=np.uint32)
    
    # memory for he sum of photons pr bin and bunch in the off correlation
    output['sum_cross'] = \
        np.zeros(
            shape=(
                numRois,
                timeslicesDimension), 
            dtype=np.uint32)
    
    # count [ (#total #1 #2 #3 ] number of photons for each bin and bunch
    output['timeresolved_photon_count_per_roi'] = \
        np.zeros(
            shape=(
                numRois,
                timeslicesDimension,
                4), 
                dtype=np.uint32)  
    
    output['photonHist'] = np.zeros(shape=(16,)).astype(np.uint32)

    return output


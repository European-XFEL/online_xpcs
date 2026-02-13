import numpy as np

def qMaskToqList(qMask, numBins): 
    '''
    Docstring for qMaskToqList
    
    :param qMask: np array of shape [fastScanDimension, slowScanDimension].uint8  with values -1 up to numBins-1
    :param numBins: number of 
    '''
    imageDimension = qMask.size
    mask_bin_index_lists = np.ascontiguousarray(np.zeros(shape=(numBins, imageDimension+1), dtype=np.uint32))

    for thisQBin in range(numBins):
        np_array_of_indeces_for_this_q_bin = np.where(qMask.reshape(-1) == thisQBin)[0].astype(np.uint32)
        mask_bin_index_lists[thisQBin][0] = np_array_of_indeces_for_this_q_bin.size
        mask_bin_index_lists[thisQBin][1:(np_array_of_indeces_for_this_q_bin.size+1)] = np_array_of_indeces_for_this_q_bin
        
    return mask_bin_index_lists
        

import numpy as np
import time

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


class MemForThisAndPrevTrain():
    def __init__(self, nr_bunches, slowScan_dim, fastScan_dim):
        numSlowBlocks = 2  # wtf, rthis should actually just be one!
        sparseMemSize = int(slowScan_dim*fastScan_dim * 
                            (1 + nr_bunches + numSlowBlocks))
        self.mem = [np.zeros(shape=(sparseMemSize,)).astype(np.uint16),
                    np.zeros(shape=(sparseMemSize,)).astype(np.uint16)]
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
                        slowScanDim, 
                        fastScanDim):

    return MemForThisAndPrevTrain(timeDimension, slowScanDim, fastScanDim)
    

def preparation( \
        timeDimension, 
        slowScanDimension, 
        fastScanDimension, 
        numQBins, 
        qMask):
    
    preparation = {
        'shape' : (timeDimension, slowScanDimension, fastScanDimension),
        'numQBins' : numQBins,
        'qMask' : qMask,
        'pre_allocated_memory' : pre_allocate_memory( 
            timeDimension,
            slowScanDimension,
            fastScanDimension
        ),
        'qBinAsList' : qMaskToqList(
            qMask,
            numQBins
        )
        }
    
    return preparation


def allocate_output_memory(numqBins, timeDimension):
    
    output = dict()     
    
    # memory for the TTCF data. 
    # the TTCF is symmetric thus we only store the off diagonal 
    # data to save memory and bandwidth.
    # TODO, ONLY COMPUTE OFF DIAGONAL, NOT THE DIAGONAL
    output['TTCF_packed'] = \
        np.zeros(
            shape=(
                numqBins,
                int(timeDimension*(timeDimension+1)*0.5)), 
            dtype=np.uint32)
    
    # memory for the sum of photons pr bin and bunch
    output['sum'] = \
        np.zeros(
            shape=(
                numqBins,
                timeDimension),
            dtype=np.uint32)
    
    # memory for counting how many pixel we have per bin
    output['count'] = \
        np.zeros(
            shape=(
                numqBins,),
            dtype=np.uint32)
    
    # memory for the TTCF off correlation
    output['TTCF_cross'] = \
        np.zeros(
            shape=(
                numqBins,
                timeDimension,
                timeDimension),
            dtype=np.uint32)
    
    # memory for he sum of photons pr bin and bunch in the off correlation
    output['sum_cross'] = \
        np.zeros(
            shape=(
                numqBins,
                timeDimension), 
            dtype=np.uint32)
    
    # count [ (#1 #2 #3 #total ] number of photons for each bin and bunch
    output['timeresolved_photon_count_per_roi'] = \
        np.zeros(
            shape=(
                numqBins,
                timeDimension,
                4), 
                dtype=np.uint32)  
    
    output['photonHist'] = np.zeros(shape=(16,)).astype(np.uint32)

    return output

from scipy.special import gamma
def Binomial_Gamma_Dist(kbar, ph, beta):
    M = 1/beta
    try:
        P_k = gamma(ph+M)/(gamma(M)*gamma(ph+1)) * (1+M/kbar.reshape(-1))**(-ph)*(1+kbar.reshape(-1)/M)**(-M)
    except:
        P_k = -1

    return P_k


def preperation_for_finalize():
    time_to_preperation_for_finalize = time.perf_counter()
    # 1. Define lookup axes (must be sorted in ascending order)
    
    def my_kbar_linspace(min = 0.0001, max = 5):
        current_val=min
        result = list()
        result.append(min)

        def stepsize(val):
            '''
            define step for current value:
            '''
            if val < 0.001:
                return 0.0001
            if val < 0.01:
                return 0.001
            if val < 0.1:
                return 0.01
            if val < 1:
                return 0.02
            if val < 10:
                return 0.1
        
        while current_val < max:
            step = stepsize(current_val)
            current_val+=step
            result.append(current_val)
        
        return np.array(result) 
        
    kbar_values = my_kbar_linspace()
    contrast = np.arange(0.0005, 1.15, 0.0005)

    data_matrix = np.zeros(shape=(4,kbar_values.size,contrast.size),
                           dtype=np.float32)     
    print(data_matrix.shape)             
    for ph in range(4):       
        for kbar_idx, kbar_val in enumerate(kbar_values):
            for cont_idx, cont_val in enumerate(contrast):
                data_matrix[ph,kbar_idx,cont_idx] \
                    = Binomial_Gamma_Dist(kbar_val, ph, cont_val)
    
    print("time_to_preperation_for_finalize", time.perf_counter() - time_to_preperation_for_finalize)
    return {
        'kbar_values' : kbar_values,
        'contrast_values' : contrast,
        'distribution' : data_matrix
    }


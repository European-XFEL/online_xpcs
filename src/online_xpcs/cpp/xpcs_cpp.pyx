import numpy as np
cimport numpy as np  # for np.ndarray
from libcpp cimport bool

# Numpy must be initialized. When using numpy from C or Cython you must
# _always_ do that, or you will have segfaults
np.import_array()

cdef extern from "<stdint.h>":
    ctypedef signed char int8_t
    ctypedef unsigned char uint8_t
    ctypedef unsigned short uint16_t
    ctypedef signed short int16_t
    ctypedef signed int int32_t
    ctypedef unsigned int uint32_t
    ctypedef signed long int int64_t
    ctypedef unsigned long long uint64_t
    

cdef extern from "numpy/arrayobject.h":
    void PyArray_ENABLEFLAGS(np.ndarray arr, int flags)

cdef extern from "xpcs_impl.h":
    void computeXPCS_onlinemid(float*&, uint32_t, short&, unsigned int*&, int,  float&, int8_t*&, unsigned int*&, int8_t&, unsigned int*&, unsigned int*&, unsigned int*&, unsigned int*&, unsigned int*&, short&, uint16_t*&, bool&, uint16_t*&, int&, unsigned int*&, unsigned int*&, float*&)
    void hello_world_cpp()
    void compute_normalized_two_time_correlation_impl(uint32_t, uint32_t, uint32_t*&, uint32_t*&,uint32_t*&,uint32_t*&, float*&)
    
    void compute_g2_halves(float*&, short&, short&, int32_t*&, float*&, float*&, float*&)
    


cpdef hello_world_cython():
    print("Hello world from cython, calling cpp:")
    hello_world_cpp()
    return 0


cpdef doXPCS_onlinemid(
    np.ndarray[np.float32_t, ndim=2] data, # shape: timeDimension x pixelDimension
    np.ndarray[np.uint32_t, ndim=1] timeslices, # shape: timeslicesDimension
    float photonEnergy,   # 
    np.ndarray[np.int8_t, ndim=1] roi,  # shape: pixelDimension with roinumbers (-1 masked, 0, 1,, ... numRois)
    np.ndarray[np.uint32_t, ndim=2] roiaslist,  # dim  numrois x (pixelDimension+1)
    np.ndarray[np.uint32_t, ndim=2] out_ttc_packed,   #
    np.ndarray[np.uint32_t, ndim=2] out_s,
    np.ndarray[np.uint32_t, ndim=1] out_count,
    np.ndarray[np.uint32_t, ndim=1] photonHist,
    np.ndarray[np.uint32_t, ndim=3] photonHistPerBunchPerQbin,
    np.ndarray[np.uint16_t, ndim=1] sparseCurrentTrain,
    bool doOffCorrelation,
    np.ndarray[np.uint16_t, ndim=1] sparsePreviousTrain,
    int sparseMemSize,    
    np.ndarray[np.uint32_t, ndim=3] out_off_ttc,
    np.ndarray[np.uint32_t, ndim=2] out_off_s,
    np.ndarray[np.float32_t, ndim=1] timing):

    computeXPCS_onlinemid(
        &data[0,0], 
        data.shape[0], 
        data.shape[1],
        &timeslices[0],
        timeslices.size,
        photonEnergy, 
        &roi[0], 
        &roiaslist[0,0],
        out_ttc_packed.shape[0],
        &out_ttc_packed[0,0], 
        &out_s[0,0], 
        &out_count[0], 
        &photonHist[0], 
        &photonHistPerBunchPerQbin[0,0,0], 
        photonHist.shape[0], 
        &sparseCurrentTrain[0], 
        doOffCorrelation,
        &sparsePreviousTrain[0], 
        sparseMemSize, 
        &out_off_ttc[0,0,0], 
        &out_off_s[0,0],
        &timing[0])
    
    return 0

cpdef doG2_halves(
    np.ndarray[np.float32_t, ndim=3] ttc,
    np.ndarray[np.int32_t, ndim=1] normalized_litframes,
    np.ndarray[np.float32_t, ndim=2] g2,
    np.ndarray[np.float32_t, ndim=2] g2_first_half,
    np.ndarray[np.float32_t, ndim=2] g2_second_half):
    
    compute_g2_halves(
        &ttc[0,0,0], # two time correlation
        ttc.shape[0], # numBins
        ttc.shape[1], # numBunches
        &normalized_litframes[0], # lit frames e.g. [0, 1, 3, 4] # always starts at 0, always minstep = 1 of size numBunches
        &g2[0,0],
        &g2_first_half[0,0],
        &g2_second_half[0,0]) 
    
    return 0

cpdef compute_normalized_two_time_correlation(
    np.ndarray[np.uint32_t, ndim=3] correlation,
    np.ndarray[np.uint32_t, ndim=2] sum_x,
    np.ndarray[np.uint32_t, ndim=2] sum_y,
    np.ndarray[np.uint32_t, ndim=1] count,
    np.ndarray[np.float32_t, ndim=3] output):
    
    
    numBins = correlation.shape[0]
    numBunches = correlation.shape[1]
    
    compute_normalized_two_time_correlation_impl(
        numBins,
        numBunches,
        &correlation[0,0,0],
        &sum_x[0,0],
        &sum_y[0,0],
        &count[0],
        &output[0,0,0])

    
    return 0


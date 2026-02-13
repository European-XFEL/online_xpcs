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
    ctypedef signed long int int64_t
    ctypedef unsigned long long uint64_t
    

cdef extern from "numpy/arrayobject.h":
    void PyArray_ENABLEFLAGS(np.ndarray arr, int flags)

cdef extern from "xpcs_impl.h":
    void computeXPCS_onlinemid(float*&, unsigned int*&, int, short&, float&, int8_t*&, unsigned int*&, int8_t&, unsigned int*&, unsigned int*&, unsigned int*&, unsigned int*&, unsigned int*&, short&, uint16_t*&, bool&, uint16_t*&, int&, unsigned int*&, unsigned int*&, float*&)
    void hello_world_cpp()
    


cpdef hello_world_cython():
    print("Hello world from cython, calling cpp:")
    hello_world_cpp()
    return 0


cpdef doXPCS_onlinemid(
    np.ndarray[np.float32_t, ndim=3] panelData, 
    np.ndarray[np.uint32_t, ndim=1] lit_frames,
    int num_lit_frames,
    float photonEnergy, 
    np.ndarray[np.int8_t, ndim=2] qbin, 
    np.ndarray[np.uint32_t, ndim=2] qbin_lists,  # dim  numBins x 512*128+1
    np.ndarray[np.uint32_t, ndim=2] out_ttc_packed,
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
        &panelData[0,0,0], 
        &lit_frames[0],
        num_lit_frames,
        panelData.shape[0], 
        photonEnergy, 
        &qbin[0,0], 
        &qbin_lists[0,0],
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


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
    #void computeXPCS(float*&, float, signed char*&, unsigned int*&)
    #void computeXPCS(float*&, short&, float&, int8_t*&, unsigned int*&)
    #void computeXPCS_naiv(float*&, short&, float&, int8_t*&, unsigned int*&)
    #void computeXPCS_naiv_transposed(float*&, short&, float&, int8_t*&, unsigned int*&)
    #void computeXPCS_naiv_transposed_with_vector(float*&, short&, float&, int8_t*&, unsigned int*&)
    #void computeXPCS_transposed_with_photonization_no_leftover(float*&, short&, float&, int8_t*&, unsigned int*&)
    void computeXPCS_transposed_with_photonization_no_leftover_fastDim(float*&, short&, float&, int8_t*&, unsigned int*&, unsigned int*&, unsigned int*&, unsigned int*&, short&)
    void computeXPCS_transposed_with_photonization_no_leftover_fastDim_halfttcmem(float*&, short&, float&, int8_t*&, unsigned int*&, unsigned int*&, unsigned int*&, unsigned int*&, short&)
    void computeXPCS_transposed_with_photonization_no_leftover_fastDim_halfttcmem_photonHist(float*&, short&, float&, int8_t*&, unsigned int*&, unsigned int*&, unsigned int*&, unsigned int*&, short&)
    void computeXPCS_transposed_with_photonization_no_leftover_fastDim_halfttcmem_photonHist_clean(float*&, short&, float&, int8_t*&, unsigned int*&, unsigned int*&, unsigned int*&, unsigned int*&, short&, uint16_t*&, uint16_t*&, int&, unsigned int*&, unsigned int*&)
    
    void computeXPCS_transposed_with_photonization_no_leftover_fastDim_halfttcmem_photonHist_clean_JoPlot(float*&, short&, float&, int8_t*&, unsigned int*&, unsigned int*&, unsigned int*&, unsigned int*&, unsigned int*&, short&, uint16_t*&, bool&, uint16_t*&, int&, unsigned int*&, unsigned int*&, float*&)
    #void computeXPCS_accumulating_sum(float*&, short&, float&, int8_t*&, int8_t*&, int8_t&, unsigned int*&, unsigned int*&, unsigned int*&, unsigned int*&, unsigned int*&, short&, uint16_t*&, bool&, uint16_t*&, int&, unsigned int*&, unsigned int*&, float*&, unsigned short*&, unsigned long long*&, unsigned long long*&, int8_t*&, int8_t*&, float*&, float*&, float*&, float*&, bool&, float&, bool&)
    void computeXPCS_onlinemid(float*&, unsigned int*&, int, short&, float&, int8_t*&, unsigned int*&, int8_t&, unsigned int*&, unsigned int*&, unsigned int*&, unsigned int*&, unsigned int*&, short&, uint16_t*&, bool&, uint16_t*&, int&, unsigned int*&, unsigned int*&, float*&)




    void computeXPCS_int16_transposed_with_photonization_no_leftover_fastDim_halfttcmem_photonHist_clean_JoPlot(int16_t*&, short&, float&, int8_t*&, unsigned int*&, unsigned int*&, unsigned int*&, unsigned int*&, unsigned int*&, short&, uint16_t*&, bool&, uint16_t*&, int&, unsigned int*&, unsigned int*&)
    
    void computeXPCS_float_int16_transposed_with_photonization_no_leftover_fastDim_halfttcmem_photonHist_clean_JoPlot(float*&, int16_t*&, short&, float&, int8_t*&, unsigned int*&, unsigned int*&, unsigned int*&, unsigned int*&, unsigned int*&, short&, uint16_t*&, bool&, uint16_t*&, int&, unsigned int*&, unsigned int*&)
    
    void computeXPCS_transposed_with_photonization_no_leftover_fastDim_halfttcmem_photonHist_clean_JoPlot_commonMode(float*&, short&, float&, float*&, int8_t*&, unsigned int*&, unsigned int*&, unsigned int*&, unsigned int*&, unsigned int*&, short&, uint16_t*&, uint16_t*&, int&, unsigned int*&, unsigned int*&)
    
    
    #void computeXPCS_transposed_with_photonization_no_leftover_fastDim_parallel_ttc(float*&, short&, float&, int8_t*&, short&, unsigned int*&, unsigned int*&, unsigned int*&)
    #void computeXPCS_transposed_with_photonization_no_leftover_fastDim_parallel_ttc_nointerleave(float*&, short&, float&, int8_t*&, short&, unsigned int*&, unsigned int*&, unsigned int*&)
    #void computeXPCS_transposed_with_photonization_no_leftover_fastDim_singleReadVec(float*&, short&, float&, int8_t*&, short&, unsigned int*&, unsigned int*&, unsigned int*&)
    void compute_g2(float*&, short&, short&, float*&)
    void compute_g2_halves(float*&, short&, short&, float*&, float*&, float*&)
    void hello_world_cpp()
    


cpdef hello_world_cython():
    print("Hello world from cython, calling cpp:")
    hello_world_cpp()
    return 0

# cpdef doXPCS(
#     np.ndarray[np.float32_t, ndim=3] panelData, 
#     float photonEnergy, 
#     np.ndarray[np.int8_t, ndim=2] qbin, 
#     np.ndarray[np.uint32_t, ndim=3] out_ttc):
#     
#     computeXPCS(&panelData[0,0,0], panelData.shape[0], photonEnergy, &qbin[0,0], &out_ttc[0,0,0])
#     
# 
#     # 1. Make sure that you have called np.import_array()
#     # http://gael-varoquaux.info/programming/
#     # cython-example-of-exposing-c-computed-arrays-in-python-without-data-copies.html
#     # 2. OWNDATA flag is important. It tells the NumPy to free data when the python object is deleted.
#     # https://stackoverflow.com/questions/23872946/force-numpy-ndarray-to-take-ownership-of-its-memory-in-cython/
#     # You can verify that the memory gets freed when Python object is deleted by using tools such as pmap.
#     #shape[0] = <np.npy_intp>(2)
#     #shape[1] = <np.npy_intp>(2)
#     
#     #cdef np.ndarray[float, ndim=2] a = np.PyArray_SimpleNewFromData(2, shape, np.NPY_FLOAT, out_ptr)
#     #PyArray_ENABLEFLAGS(a, np.NPY_OWNDATA)
#     return 1
# 
# cpdef doXPCS_naiv(
#     np.ndarray[np.float32_t, ndim=3] panelData, 
#     float photonEnergy, 
#     np.ndarray[np.int8_t, ndim=2] qbin, 
#     np.ndarray[np.uint32_t, ndim=3] out_ttc):
#     
#     computeXPCS_naiv(&panelData[0,0,0], panelData.shape[0], photonEnergy, &qbin[0,0], &out_ttc[0,0,0])
#     
# 
#     # 1. Make sure that you have called np.import_array()
#     # http://gael-varoquaux.info/programming/
#     # cython-example-of-exposing-c-computed-arrays-in-python-without-data-copies.html
#     # 2. OWNDATA flag is important. It tells the NumPy to free data when the python object is deleted.
#     # https://stackoverflow.com/questions/23872946/force-numpy-ndarray-to-take-ownership-of-its-memory-in-cython/
#     # You can verify that the memory gets freed when Python object is deleted by using tools such as pmap.
#     #shape[0] = <np.npy_intp>(2)
#     #shape[1] = <np.npy_intp>(2)
#     
#     #cdef np.ndarray[float, ndim=2] a = np.PyArray_SimpleNewFromData(2, shape, np.NPY_FLOAT, out_ptr)
#     #PyArray_ENABLEFLAGS(a, np.NPY_OWNDATA)
#     return 1
# 
# cpdef doXPCS_naiv_transposed(
#     np.ndarray[np.float32_t, ndim=3] panelData, 
#     float photonEnergy, 
#     np.ndarray[np.int8_t, ndim=2] qbin, 
#     np.ndarray[np.uint32_t, ndim=3] out_ttc):
#     
#     computeXPCS_naiv_transposed(&panelData[0,0,0], panelData.shape[0], photonEnergy, &qbin[0,0], &out_ttc[0,0,0])
#     
# 
#     # 1. Make sure that you have called np.import_array()
#     # http://gael-varoquaux.info/programming/
#     # cython-example-of-exposing-c-computed-arrays-in-python-without-data-copies.html
#     # 2. OWNDATA flag is important. It tells the NumPy to free data when the python object is deleted.
#     # https://stackoverflow.com/questions/23872946/force-numpy-ndarray-to-take-ownership-of-its-memory-in-cython/
#     # You can verify that the memory gets freed when Python object is deleted by using tools such as pmap.
#     #shape[0] = <np.npy_intp>(2)
#     #shape[1] = <np.npy_intp>(2)
#     
#     #cdef np.ndarray[float, ndim=2] a = np.PyArray_SimpleNewFromData(2, shape, np.NPY_FLOAT, out_ptr)
#     #PyArray_ENABLEFLAGS(a, np.NPY_OWNDATA)
#     return 1
# 
# cpdef doXPCS_naiv_transposed_vector(
#     np.ndarray[np.float32_t, ndim=3] panelData, 
#     float photonEnergy, 
#     np.ndarray[np.int8_t, ndim=2] qbin, 
#     np.ndarray[np.uint32_t, ndim=3] out_ttc):
#     
#     computeXPCS_naiv_transposed_with_vector(&panelData[0,0,0], panelData.shape[0], photonEnergy, &qbin[0,0], &out_ttc[0,0,0])
#     
# 
#     # 1. Make sure that you have called np.import_array()
#     # http://gael-varoquaux.info/programming/
#     # cython-example-of-exposing-c-computed-arrays-in-python-without-data-copies.html
#     # 2. OWNDATA flag is important. It tells the NumPy to free data when the python object is deleted.
#     # https://stackoverflow.com/questions/23872946/force-numpy-ndarray-to-take-ownership-of-its-memory-in-cython/
#     # You can verify that the memory gets freed when Python object is deleted by using tools such as pmap.
#     #shape[0] = <np.npy_intp>(2)
#     #shape[1] = <np.npy_intp>(2)
#     
#     #cdef np.ndarray[float, ndim=2] a = np.PyArray_SimpleNewFromData(2, shape, np.NPY_FLOAT, out_ptr)
#     #PyArray_ENABLEFLAGS(a, np.NPY_OWNDATA)
#     return 1
#     
# 
# cpdef doXPCS_naiv_transposed_with_photonization(
#     np.ndarray[np.float32_t, ndim=3] panelData, 
#     float photonEnergy, 
#     np.ndarray[np.int8_t, ndim=2] qbin, 
#     np.ndarray[np.uint32_t, ndim=3] out_ttc):
#     
#     computeXPCS_transposed_with_photonization_no_leftover(&panelData[0,0,0], panelData.shape[0], photonEnergy, &qbin[0,0], &out_ttc[0,0,0])
#     
# 
#     # 1. Make sure that you have called np.import_array()
#     # http://gael-varoquaux.info/programming/
#     # cython-example-of-exposing-c-computed-arrays-in-python-without-data-copies.html
#     # 2. OWNDATA flag is important. It tells the NumPy to free data when the python object is deleted.
#     # https://stackoverflow.com/questions/23872946/force-numpy-ndarray-to-take-ownership-of-its-memory-in-cython/
#     # You can verify that the memory gets freed when Python object is deleted by using tools such as pmap.
#     #shape[0] = <np.npy_intp>(2)
#     #shape[1] = <np.npy_intp>(2)
#     
#     #cdef np.ndarray[float, ndim=2] a = np.PyArray_SimpleNewFromData(2, shape, np.NPY_FLOAT, out_ptr)
#     #PyArray_ENABLEFLAGS(a, np.NPY_OWNDATA)
#     return 1
#     
# 

cpdef doXPCS_naiv_transposed_with_photonization_fastDim(
    np.ndarray[np.float32_t, ndim=3] panelData, 
    float photonEnergy, 
    np.ndarray[np.int8_t, ndim=2] qbin, 
    np.ndarray[np.uint32_t, ndim=3] out_ttc,
    np.ndarray[np.uint32_t, ndim=2] out_s,
    np.ndarray[np.uint32_t, ndim=1] out_count,
    np.ndarray[np.uint32_t, ndim=1] photonHist
    ):
    
    computeXPCS_transposed_with_photonization_no_leftover_fastDim(&panelData[0,0,0], panelData.shape[0], photonEnergy, &qbin[0,0], &out_ttc[0,0,0], &out_s[0,0], &out_count[0], &photonHist[0], photonHist.shape[0])
    

    # 1. Make sure that you have called np.import_array()
    # http://gael-varoquaux.info/programming/
    # cython-example-of-exposing-c-computed-arrays-in-python-without-data-copies.html
    # 2. OWNDATA flag is important. It tells the NumPy to free data when the python object is deleted.
    # https://stackoverflow.com/questions/23872946/force-numpy-ndarray-to-take-ownership-of-its-memory-in-cython/
    # You can verify that the memory gets freed when Python object is deleted by using tools such as pmap.
    #shape[0] = <np.npy_intp>(2)
    #shape[1] = <np.npy_intp>(2)
    
    #cdef np.ndarray[float, ndim=2] a = np.PyArray_SimpleNewFromData(2, shape, np.NPY_FLOAT, out_ptr)
    #PyArray_ENABLEFLAGS(a, np.NPY_OWNDATA)
    return 1



cpdef doXPCS_naiv_transposed_with_photonization_fastDim_halfttcmem(
    np.ndarray[np.float32_t, ndim=3] panelData, 
    float photonEnergy, 
    np.ndarray[np.int8_t, ndim=2] qbin, 
    np.ndarray[np.uint32_t, ndim=2] out_ttc_packed,
    np.ndarray[np.uint32_t, ndim=2] out_s,
    np.ndarray[np.uint32_t, ndim=1] out_count,
    np.ndarray[np.uint32_t, ndim=1] photonHist
    ):
    
    computeXPCS_transposed_with_photonization_no_leftover_fastDim_halfttcmem(&panelData[0,0,0], panelData.shape[0], photonEnergy, &qbin[0,0], &out_ttc_packed[0,0], &out_s[0,0], &out_count[0], &photonHist[0], photonHist.shape[0])
    

    # 1. Make sure that you have called np.import_array()
    # http://gael-varoquaux.info/programming/
    # cython-example-of-exposing-c-computed-arrays-in-python-without-data-copies.html
    # 2. OWNDATA flag is important. It tells the NumPy to free data when the python object is deleted.
    # https://stackoverflow.com/questions/23872946/force-numpy-ndarray-to-take-ownership-of-its-memory-in-cython/
    # You can verify that the memory gets freed when Python object is deleted by using tools such as pmap.
    #shape[0] = <np.npy_intp>(2)
    #shape[1] = <np.npy_intp>(2)
    
    #cdef np.ndarray[float, ndim=2] a = np.PyArray_SimpleNewFromData(2, shape, np.NPY_FLOAT, out_ptr)
    #PyArray_ENABLEFLAGS(a, np.NPY_OWNDATA)
    return 1

cpdef doXPCS_naiv_transposed_with_photonization_fastDim_halfttcmem_photonHist(
    np.ndarray[np.float32_t, ndim=3] panelData, 
    float photonEnergy, 
    np.ndarray[np.int8_t, ndim=2] qbin, 
    np.ndarray[np.uint32_t, ndim=2] out_ttc_packed,
    np.ndarray[np.uint32_t, ndim=2] out_s,
    np.ndarray[np.uint32_t, ndim=1] out_count,
    np.ndarray[np.uint32_t, ndim=1] photonHist
    ):
    
    computeXPCS_transposed_with_photonization_no_leftover_fastDim_halfttcmem_photonHist(&panelData[0,0,0], panelData.shape[0], photonEnergy, &qbin[0,0], &out_ttc_packed[0,0], &out_s[0,0], &out_count[0], &photonHist[0], photonHist.shape[0])
    

    # 1. Make sure that you have called np.import_array()
    # http://gael-varoquaux.info/programming/
    # cython-example-of-exposing-c-computed-arrays-in-python-without-data-copies.html
    # 2. OWNDATA flag is important. It tells the NumPy to free data when the python object is deleted.
    # https://stackoverflow.com/questions/23872946/force-numpy-ndarray-to-take-ownership-of-its-memory-in-cython/
    # You can verify that the memory gets freed when Python object is deleted by using tools such as pmap.
    #shape[0] = <np.npy_intp>(2)
    #shape[1] = <np.npy_intp>(2)
    
    #cdef np.ndarray[float, ndim=2] a = np.PyArray_SimpleNewFromData(2, shape, np.NPY_FLOAT, out_ptr)
    #PyArray_ENABLEFLAGS(a, np.NPY_OWNDATA)
    return 1



cpdef doXPCS_naiv_transposed_with_photonization_fastDim_halfttcmem_photonHist_off(
    np.ndarray[np.float32_t, ndim=3] panelData, 
    float photonEnergy, 
    np.ndarray[np.int8_t, ndim=2] qbin, 
    np.ndarray[np.uint32_t, ndim=2] out_ttc_packed,
    np.ndarray[np.uint32_t, ndim=2] out_s,
    np.ndarray[np.uint32_t, ndim=1] out_count,
    np.ndarray[np.uint32_t, ndim=1] photonHist,
    np.ndarray[np.uint16_t, ndim=1] sparseCurrentTrain,
    np.ndarray[np.uint16_t, ndim=1] sparsePreviousTrain,
    int sparseMemSize,
    np.ndarray[np.uint32_t, ndim=3] out_off_ttc,
    np.ndarray[np.uint32_t, ndim=2] out_off_s,
    ):
    
    computeXPCS_transposed_with_photonization_no_leftover_fastDim_halfttcmem_photonHist_clean(&panelData[0,0,0], panelData.shape[0], photonEnergy, &qbin[0,0], &out_ttc_packed[0,0], &out_s[0,0], &out_count[0], &photonHist[0], photonHist.shape[0], &sparseCurrentTrain[0], &sparsePreviousTrain[0], sparseMemSize, &out_off_ttc[0,0,0], &out_off_s[0,0])
    

    # 1. Make sure that you have called np.import_array()
    # http://gael-varoquaux.info/programming/
    # cython-example-of-exposing-c-computed-arrays-in-python-without-data-copies.html
    # 2. OWNDATA flag is important. It tells the NumPy to free data when the python object is deleted.
    # https://stackoverflow.com/questions/23872946/force-numpy-ndarray-to-take-ownership-of-its-memory-in-cython/
    # You can verify that the memory gets freed when Python object is deleted by using tools such as pmap.
    #shape[0] = <np.npy_intp>(2)
    #shape[1] = <np.npy_intp>(2)
    
    #cdef np.ndarray[float, ndim=2] a = np.PyArray_SimpleNewFromData(2, shape, np.NPY_FLOAT, out_ptr)
    #PyArray_ENABLEFLAGS(a, np.NPY_OWNDATA)
    return 1


cpdef doXPCS_naiv_transposed_with_photonization_fastDim_halfttcmem_photonHist_off_JoHist(
    np.ndarray[np.float32_t, ndim=3] panelData, 
    float photonEnergy, 
    np.ndarray[np.int8_t, ndim=2] qbin, 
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
    np.ndarray[np.float32_t, ndim=1] timing,
    ):
    
    computeXPCS_transposed_with_photonization_no_leftover_fastDim_halfttcmem_photonHist_clean_JoPlot(
        &panelData[0,0,0], 
        panelData.shape[0], 
        photonEnergy, 
        &qbin[0,0], 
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
    

    # 1. Make sure that you have called np.import_array()
    # http://gael-varoquaux.info/programming/
    # cython-example-of-exposing-c-computed-arrays-in-python-without-data-copies.html
    # 2. OWNDATA flag is important. It tells the NumPy to free data when the python object is deleted.
    # https://stackoverflow.com/questions/23872946/force-numpy-ndarray-to-take-ownership-of-its-memory-in-cython/
    # You can verify that the memory gets freed when Python object is deleted by using tools such as pmap.
    #shape[0] = <np.npy_intp>(2)
    #shape[1] = <np.npy_intp>(2)
    
    #cdef np.ndarray[float, ndim=2] a = np.PyArray_SimpleNewFromData(2, shape, np.NPY_FLOAT, out_ptr)
    #PyArray_ENABLEFLAGS(a, np.NPY_OWNDATA)
    return 1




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

#cpdef doXPCS_with_mask(
#    np.ndarray[np.float32_t, ndim=3] panelData, 
#    float photonEnergy, 
#    np.ndarray[np.int8_t, ndim=2] qbin, 
#    np.ndarray[np.int8_t, ndim=2] qbin_adaptive_mask, 
#    np.ndarray[np.uint32_t, ndim=2] out_ttc_packed,
#    np.ndarray[np.uint32_t, ndim=2] out_s,
#    np.ndarray[np.uint32_t, ndim=1] out_count,
#    np.ndarray[np.uint32_t, ndim=1] photonHist,
#    np.ndarray[np.uint32_t, ndim=3] photonHistPerBunchPerQbin,
#    np.ndarray[np.uint16_t, ndim=1] sparseCurrentTrain,
#    bool doOffCorrelation,
#    np.ndarray[np.uint16_t, ndim=1] sparsePreviousTrain,
#    int sparseMemSize,
#    np.ndarray[np.uint32_t, ndim=3] out_off_ttc,
#    np.ndarray[np.uint32_t, ndim=2] out_off_s,
#    np.ndarray[np.float32_t, ndim=1] timing,
#    np.ndarray[np.uint16_t, ndim=2] image_sum,
#    np.ndarray[np.uint64_t, ndim=2] accumulating_sum,
#    np.ndarray[np.uint64_t, ndim=2] accumulating_lit_bunch,
#    np.ndarray[np.int8_t, ndim=2] xValues,
#    np.ndarray[np.int8_t, ndim=2] yValues,
#    np.ndarray[np.float32_t, ndim=2] visual_mask,
#    np.ndarray[np.float32_t, ndim=2] visual_std_diff,
#    np.ndarray[np.float32_t, ndim=2] visual_mask_data,
#    np.ndarray[np.float32_t, ndim=2] visual_approx,
#    bool single_image_masking,
#    float single_image_masking_percentile,
#    bool single_image_masking_log
#    ):
#    
#    computeXPCS_accumulating_sum(
#        &panelData[0,0,0], 
#        panelData.shape[0], 
#        photonEnergy, 
#        &qbin[0,0], 
#        &qbin_adaptive_mask[0,0],
#        out_ttc_packed.shape[0],
#        &out_ttc_packed[0,0], 
#        &out_s[0,0], 
#        &out_count[0], 
#        &photonHist[0], 
#        &photonHistPerBunchPerQbin[0,0,0], 
#        photonHist.shape[0], 
#        &sparseCurrentTrain[0], 
#        doOffCorrelation,
#        &sparsePreviousTrain[0], 
#        sparseMemSize, 
#        &out_off_ttc[0,0,0], 
#        &out_off_s[0,0],
#        &timing[0],
#        &image_sum[0,0],
#        &accumulating_sum[0,0],
#        &accumulating_lit_bunch[0,0],
#        &xValues[0,0],
#        &yValues[0,0],
#        &visual_mask[0,0],
#        &visual_std_diff[0,0],
#        &visual_mask_data[0,0],
#        &visual_approx[0,0],
#        single_image_masking,
#        single_image_masking_percentile,
#        single_image_masking_log)
#
#    return 0


cpdef doXPCS_int16_naiv_transposed_with_photonization_fastDim_halfttcmem_photonHist_off_JoHist(
    np.ndarray[np.int16_t, ndim=3] panelData, 
    float photonEnergy, 
    np.ndarray[np.int8_t, ndim=2] qbin, 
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
    ):
    
    computeXPCS_int16_transposed_with_photonization_no_leftover_fastDim_halfttcmem_photonHist_clean_JoPlot(
        &panelData[0,0,0], 
        panelData.shape[0], 
        photonEnergy, 
        &qbin[0,0], 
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
        &out_off_s[0,0])
    

    # 1. Make sure that you have called np.import_array()
    # http://gael-varoquaux.info/programming/
    # cython-example-of-exposing-c-computed-arrays-in-python-without-data-copies.html
    # 2. OWNDATA flag is important. It tells the NumPy to free data when the python object is deleted.
    # https://stackoverflow.com/questions/23872946/force-numpy-ndarray-to-take-ownership-of-its-memory-in-cython/
    # You can verify that the memory gets freed when Python object is deleted by using tools such as pmap.
    #shape[0] = <np.npy_intp>(2)
    #shape[1] = <np.npy_intp>(2)
    
    #cdef np.ndarray[float, ndim=2] a = np.PyArray_SimpleNewFromData(2, shape, np.NPY_FLOAT, out_ptr)
    #PyArray_ENABLEFLAGS(a, np.NPY_OWNDATA)
    return 1


cpdef doXPCS_naiv_transposed_with_photonization_fastDim_halfttcmem_photonHist_off_JoHist_commonMode(
    np.ndarray[np.float32_t, ndim=3] panelData, 
    float photonEnergy, 
    np.ndarray[np.int8_t, ndim=2] qbin, 
    np.ndarray[np.uint32_t, ndim=2] out_ttc_packed,
    np.ndarray[np.uint32_t, ndim=2] out_s,
    np.ndarray[np.uint32_t, ndim=1] out_count,
    np.ndarray[np.uint32_t, ndim=1] photonHist,
    np.ndarray[np.uint32_t, ndim=3] photonHistPerBunchPerQbin,
    np.ndarray[np.uint16_t, ndim=1] sparseCurrentTrain,
    np.ndarray[np.uint16_t, ndim=1] sparsePreviousTrain,
    int sparseMemSize,
    np.ndarray[np.uint32_t, ndim=3] out_off_ttc,
    np.ndarray[np.uint32_t, ndim=2] out_off_s,
    np.ndarray[np.float32_t, ndim=1] commonmodes,
    ):
    
    computeXPCS_transposed_with_photonization_no_leftover_fastDim_halfttcmem_photonHist_clean_JoPlot_commonMode(&panelData[0,0,0], panelData.shape[0], photonEnergy, &commonmodes[0], &qbin[0,0], &out_ttc_packed[0,0], &out_s[0,0], &out_count[0], &photonHist[0], &photonHistPerBunchPerQbin[0,0,0], photonHist.shape[0], &sparseCurrentTrain[0], &sparsePreviousTrain[0], sparseMemSize, &out_off_ttc[0,0,0], &out_off_s[0,0])
    

    # 1. Make sure that you have called np.import_array()
    # http://gael-varoquaux.info/programming/
    # cython-example-of-exposing-c-computed-arrays-in-python-without-data-copies.html
    # 2. OWNDATA flag is important. It tells the NumPy to free data when the python object is deleted.
    # https://stackoverflow.com/questions/23872946/force-numpy-ndarray-to-take-ownership-of-its-memory-in-cython/
    # You can verify that the memory gets freed when Python object is deleted by using tools such as pmap.
    #shape[0] = <np.npy_intp>(2)
    #shape[1] = <np.npy_intp>(2)
    
    #cdef np.ndarray[float, ndim=2] a = np.PyArray_SimpleNewFromData(2, shape, np.NPY_FLOAT, out_ptr)
    #PyArray_ENABLEFLAGS(a, np.NPY_OWNDATA)
    return 1


cpdef doG2(
    np.ndarray[np.float32_t, ndim=3] ttc,
    np.ndarray[np.float32_t, ndim=2] g2):
    
    compute_g2(
        &ttc[0,0,0], # two time correlation
        ttc.shape[0], # numBins
        ttc.shape[1], # numBunches
        &g2[0,0]) 
    
    return 0

cpdef doG2_halves(
    np.ndarray[np.float32_t, ndim=3] ttc,
    np.ndarray[np.float32_t, ndim=2] g2,
    np.ndarray[np.float32_t, ndim=2] g2_first_half,
    np.ndarray[np.float32_t, ndim=2] g2_second_half):
    
    compute_g2_halves(
        &ttc[0,0,0], # two time correlation
        ttc.shape[0], # numBins
        ttc.shape[1], # numBunches
        &g2[0,0],
        &g2_first_half[0,0],
        &g2_second_half[0,0]) 
    
    return 0





    
    
#cpdef doXPCS_naiv_transposed_with_photonization_fastDim_parallel_ttc(
#    np.ndarray[np.float32_t, ndim=3] panelData, 
#    float photonEnergy, 
#    np.ndarray[np.int8_t, ndim=2] qbin, 
#    np.ndarray[np.uint32_t, ndim=3] out_ttc,
#    np.ndarray[np.uint32_t, ndim=2] out_s,
#    np.ndarray[np.uint32_t, ndim=1] out_count):
#    
#    computeXPCS_transposed_with_photonization_no_leftover_fastDim_parallel_ttc(&panelData[0,0,0], panelData.shape[0], photonEnergy, &qbin[0,0], out_count.shape[0], &out_ttc[0,0,0], &out_s[0,0], &out_count[0])
#    
#
#    # 1. Make sure that you have called np.import_array()
#    # http://gael-varoquaux.info/programming/
#    # cython-example-of-exposing-c-computed-arrays-in-python-without-data-copies.html
#    # 2. OWNDATA flag is important. It tells the NumPy to free data when the python object is deleted.
#    # https://stackoverflow.com/questions/23872946/force-numpy-ndarray-to-take-ownership-of-its-memory-in-cython/
#    # You can verify that the memory gets freed when Python object is deleted by using tools such as pmap.
#    #shape[0] = <np.npy_intp>(2)
#    #shape[1] = <np.npy_intp>(2)
#    
#    #cdef np.ndarray[float, ndim=2] a = np.PyArray_SimpleNewFromData(2, shape, np.NPY_FLOAT, out_ptr)
#    #PyArray_ENABLEFLAGS(a, np.NPY_OWNDATA)
#    return 1
#
#cpdef doXPCS_naiv_transposed_with_photonization_fastDim_parallel_ttc_nointerleave(
#    np.ndarray[np.float32_t, ndim=3] panelData, 
#    float photonEnergy, 
#    np.ndarray[np.int8_t, ndim=2] qbin, 
#    np.ndarray[np.uint32_t, ndim=3] out_ttc,
#    np.ndarray[np.uint32_t, ndim=2] out_s,
#    np.ndarray[np.uint32_t, ndim=1] out_count):
#    
#    computeXPCS_transposed_with_photonization_no_leftover_fastDim_parallel_ttc_nointerleave(&panelData[0,0,0], panelData.shape[0], photonEnergy, &qbin[0,0], out_count.shape[0], &out_ttc[0,0,0], &out_s[0,0], &out_count[0])
#    
#
#    # 1. Make sure that you have called np.import_array()
#    # http://gael-varoquaux.info/programming/
#    # cython-example-of-exposing-c-computed-arrays-in-python-without-data-copies.html
#    # 2. OWNDATA flag is important. It tells the NumPy to free data when the python object is deleted.
#    # https://stackoverflow.com/questions/23872946/force-numpy-ndarray-to-take-ownership-of-its-memory-in-cython/
#    # You can verify that the memory gets freed when Python object is deleted by using tools such as pmap.
#    #shape[0] = <np.npy_intp>(2)
#    #shape[1] = <np.npy_intp>(2)
#    
#    #cdef np.ndarray[float, ndim=2] a = np.PyArray_SimpleNewFromData(2, shape, np.NPY_FLOAT, out_ptr)
#    #PyArray_ENABLEFLAGS(a, np.NPY_OWNDATA)
#    return 1
#
#
#
#cpdef doXPCS_naiv_transposed_with_photonization_fastDim_singleRead(
#    np.ndarray[np.float32_t, ndim=3] panelData, 
#    float photonEnergy, 
#    np.ndarray[np.int8_t, ndim=2] qbin, 
#    np.ndarray[np.uint32_t, ndim=3] out_ttc,
#    np.ndarray[np.uint32_t, ndim=2] out_s,
#    np.ndarray[np.uint32_t, ndim=1] out_count):
#    
#    computeXPCS_transposed_with_photonization_no_leftover_fastDim_singleReadVec(&panelData[0,0,0], panelData.shape[0], photonEnergy, &qbin[0,0], out_count.shape[0], &out_ttc[0,0,0], &out_s[0,0], &out_count[0])
#    
#
#    # 1. Make sure that you have called np.import_array()
#    # http://gael-varoquaux.info/programming/
#    # cython-example-of-exposing-c-computed-arrays-in-python-without-data-copies.html
#    # 2. OWNDATA flag is important. It tells the NumPy to free data when the python object is deleted.
#    # https://stackoverflow.com/questions/23872946/force-numpy-ndarray-to-take-ownership-of-its-memory-in-cython/
#    # You can verify that the memory gets freed when Python object is deleted by using tools such as pmap.
#    #shape[0] = <np.npy_intp>(2)
#    #shape[1] = <np.npy_intp>(2)
#    
#    #cdef np.ndarray[float, ndim=2] a = np.PyArray_SimpleNewFromData(2, shape, np.NPY_FLOAT, out_ptr)
#    #PyArray_ENABLEFLAGS(a, np.NPY_OWNDATA)
#    return 1
#
#
#
#
#
#
#    
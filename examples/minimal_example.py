import online_xpcs.utilities.test_and_example as example_xpcs
import online_xpcs
import time
import numpy as np

###################################
### THIS IS A MINIMAL EXAMPLE  OF #
### THE ONLINE XPCS PACKAGE.      #
###################################

##################################
### STEP 0) GENERATE TEST DATA AND ROIS
##################################

###################
### STEP 0.A) 
## lets generate detector data

# lets say we have 100 images of size
# 256 x 256
timeDimension = 100
# the pixel dimensions 
slowScanDim = 256
fastScanDim = 256


# the following function call will generate data
# of shape (100, 256, 256)
# of type np.float32
# values around
# (0, 1, ... 7) * photonEnergy

photonEnergy = 9.2 
detectorData = example_xpcs.generateTestData(
        timeDim=timeDimension,
        slowScanDim=slowScanDim,
        fastScanDim=fastScanDim,
        photonEnergy=photonEnergy)

# the function also throws in some
# NaN values , values above 31 photons and 
# also below 0 photons.
# the pixel that have such values will be 
# ignored in the two time correlation computation


# the package allows to specify which timeslices of the data
# should be used in the computation, 
# e.g. the detector might be such that the first image
# e.g. detectorData[0,:,:] always is unusable due to 
# hardware issues or whatever,
# hence, we could want that only a subset of all
# 100 timeslices should be used
timeslices = np.arange(1,100, dtype=np.uint32)
print('timeslices', timeslices)
# we thus only use time data with index 1, 2, 3, ... 99.
# of course one could do
# detectorData = detectorData[timeslices]
# however, this makes an unnecessary copy and
# is significantly too slow for online purposes, therefore
# the package allows to pass 'timeslices' 
# which will properly cut out the data when the
# ttcf is actually computed


#################
### STEP 0.B)  
## generate rois

# lets make a 8 concentric 
# annuli around a corner of the (256, 256) data array 
# the generate_example_roi_array makes this easy for us
# in reality we generate rois based off of e.g. 
# q values of the pixels on the detector

## lets generate 8 rois
numRois = 8
roiMask = example_xpcs.generate_example_roi_array(slowScanDim, 
                                                     fastScanDim, 
                                                     numRois).astype(np.int8)


print("ROI count ", np.unique_counts(roiMask))

# Note that it is important that ROIs are an np array of type int8
# and has dimension 
# (slowScanDim, fastScanDim)  - the same as the dimensions
# of the expected data that this detector module will receive.
# Each pixel is assigned either a value from '0' to 'numRois-1'
# in which case it belongs to a roi.
# if a pixel has value '-1' then it is not included in a ROI, i.e.
# essentially masked.
# e.g. roi = np.zeros((slowScanDim, fastScanDim), dtype=np.int8)
# generates one ROI that encompasses the entire detector
    
############################
### STEP 1) ONLINE XPCS STEPS BEFORE ACTUAL COMPUTATION OF THE TTCF
######

## 1.A) ALLOCATE MEMORY 
# we need to allocate memory
# this needs to be done only once (no matter how much data 
# we subsequently want to process from that detector modules)

preparation = \
    online_xpcs.preparation( \
        timeDimension, # time dimension of the data (100)
        slowScanDim*fastScanDim, # pixelDimension of the detector
        numRois, # number of ROIs
        roiMask) # roi array of shape  '(slowScanDim,fastScanDim)'

#############################
### STEP 2) Process data:
# 


# we need to allocate output memory
output_memory = online_xpcs.allocate_output_memory(numRois, timeslices.size)
    

meta_data = \
    online_xpcs.compute_ttcf_from_non_photonized_float_data( \
        detectorData,  # detector data
        photonEnergy,   # photon energy
        preparation,    # preperation data
        output_memory,  # output memory 
        timeslices)     # timeslices
        
output = online_xpcs.FinalizeFromOutputList(
        [output_memory])


# output is dictionary that holds the following keys:
#'ttc'
#'ttc_off'
#'ttc_on_minus_off'
#'g2'
#'g2_first_half'
#'g2_second_half'
#'g2_off'
#'g2_off_first_half'
#'g2_off_second_half'
#'photon_histogram_per_bin_per_bunch'
#'photon_histogram_per_bin'
#'photon_count_per_bin_per_bunch'
#'photons_histogram_0_to_9'
#'total_num_photons_above_9'
#'total_num_photons'
#'count_pixel_ignored_due_to_above_threshold'
#'count_pixel_ignored_due_to_below_threshold'
#'count_pixel_ignored_due_to_nans'
#'number_of_pixel_per_bin'
#'number_of_pixel_total'
#'kbar_total'
#'kbar_per_bin'
#'kbar_per_bin_per_bunch'
#'photon_probability_total'
#'photon_probability_per_bin'
#'photon_probability_per_bin_per_bunch'





# here we call the python implementation reference for comparison
time_for_python_ref = time.perf_counter()

pyth_res = online_xpcs.compute_ttcf_from_non_photonized_data_pythonreference(detectorData,
                              photonEnergy,
                              roiMask,
                              numRois,
                              lit_frames=None)

time_for_python_ref = time.perf_counter() - time_for_python_ref
## end of python reference

########## END OF ANALYSIS,





## WHAT FOLLOWS IN THIS EXAMPLE IS FUNTIONS TO PLOT

def spy_ndrray(arr):
    if arr.size > 7:
        val = arr.ravel()[:7]
        if (val.dtype == np.float32) or (val.dtype == np.float64):
            val = np.round(val,2)
        return val, True
    else:
        val = arr.ravel()
        return val, False
        
for key, val in output.items():
    try:
        shape=val.shape
        val, elipses = spy_ndrray(val)
        elips = ''
        if (elipses):
            elips = ' ... '
        print(key, shape, val, elips)
    except:
        print(key, val)

        
print("PYTHON REf")
for key, val in pyth_res.items():
    try:
        shape=val.shape
        val, elipses = spy_ndrray(val)
        elips = ''
        if (elipses):
            elips = ' ... '
        print(key, shape, val, elips)
    except:
        print(key, val)


        

lines = []

header_line = 'data \ time [ms]       TransposePhotonizeSparsify      DoTTCFfromSparseData      TotalTimeToCallPythonFunction'
line_line   = '- - - - - - - - | - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -'
lines.append(header_line)


spacing = 25
    
t1 = meta_data['timeToTranposePhotonizeSparsify_cpp']
t2 = meta_data['timeToDoTTCFFromSparseData_cpp']
t3 = meta_data['timeToCallTTCFFunction_py']

t1 = np.round(t1*1000,2)
t2 = np.round(t2*1000,2)
t3 = np.round(t3*1000,2)

st1 = (f'{t1:.2f}').ljust(spacing)
st2 = (f'{t2:.2f}').ljust(spacing)
st3 = (f'{t3:.2f}').ljust(spacing)
        
line = f'  data               |         {st1} {st2} {st3}'
lines.append(line)

for line in lines:
    print(line)
        
print(f'///////////////////////////////')    
print('time_for_python_ref' , time_for_python_ref)
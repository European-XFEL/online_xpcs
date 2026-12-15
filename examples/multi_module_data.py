import online_xpcs.utilities.test_and_example as example_xpcs
import online_xpcs
import time
import numpy as np

###################################
### THIS IS AN EXAMPLE USECASE OF #
### THE ONLINE XPCS PACKAGE.      #
### In FACT THIS IS PRETTY MUCH
### THE USECASE OF THE MID 
### INSTUMENT AT EuXFEL
#################################

##################################
### STEP 0) GENERATE TEST DATA AND ROIS
##################################

###################
### STEP 0.A) 
## lets generate data for 4 modules, 
## e.g., 4 modules that form a quadrant
## of the AGIPD detector 
## used at the MID instrument

# 4 unique identifiers of the modules, here strings
# we will use them as as dictionary keys momentarily
agipd_module_names_Q1 = ('Q1M1', 'Q1M2', 'Q1M3', 'Q1M4')
agipd_module_names_Q2 = ('Q2M1', 'Q2M2', 'Q2M3', 'Q2M4')
                      
# the agipd can take up to 352 images with e.g. 220 ns spacing
timeDimension = 352
# the pixel dimensions of the agipd are
slowScanDim = 512
fastScanDim = 128

# to show case what we can do with this package, 
# lets assume the xray is set up to run at a repetition rate, e.g. bunch spacing, that makes
# every second timestep of the detector data contain diffraction data, every other is essentially 
# just a dark, and we dont want to include that in the data analysis
<<<<<<< HEAD
lit_frames = np.arange(1,351,2, dtype=np.uint32)
index_of_bad_memory_cell_of_detector = np.where(lit_frames == 31)[0]
# we know that memory cell at index 31 is bad, so, we remove that from the
# list of lit frames that we want to use
lit_frames = np.delete(lit_frames,index_of_bad_memory_cell_of_detector)
print('lit_frames', lit_frames)
=======
# we can specify a vector of which images of the data we want
timeslices = np.arange(1,timeDimension,2, dtype=np.uint32)
index_of_bad_timeslice_of_detector = np.where(timeslices == 31)[0]
# we know that timeslice of index 31 is always bad, so, we remove that from the
# list of timeslices that we want to use
timeslices = np.delete(timeslices,index_of_bad_timeslice_of_detector)
print('timeslices', timeslices)
>>>>>>> 873f9807e8a432b7df472f52eb08cc3398d13bfd

# lets generate data with this photon energy
photonEnergy = 9.2 

def generateTestDataForUniqueIds(
        uniqueStrIds, 
        timeDimension, 
        slowScanDim, 
        fastScanDim, 
        photonEnergy):

    testData= dict()

    for unique_id in uniqueStrIds:
        # this generates a dictionary
        # each has as a value a np array of type float32 
        # with shape (timeDimension, slowScanDim, fastScanDim)
        # here filled with values from  (0 ... 7) *photonEnergy 
        # with some gaussian noise ontop
        # and, additionally, NaN-values, and values below 0 and above 31 photons 
        # this is simulating a distribution of values that would be present
        # at a low photon count XPCS experiment at, e.g., MID
        # Note that it is important for the online_xpcs package that the data
        # is of type float32.
        # it is build into the assumptions
        # the data generated here is a signal that has some correlation over time
        generatedData = example_xpcs.generateTestData(
                chanceOfPhotonPerPixel=0.1,
                timeDim=timeDimension,
                slowScanDim=slowScanDim,
                fastScanDim=fastScanDim,
                photonEnergy=photonEnergy,
<<<<<<< HEAD
                correlationPerBunch=0.0)
=======
                chanceOfPhotonPerPixel=0.04)
>>>>>>> 873f9807e8a432b7df472f52eb08cc3398d13bfd
        testData[unique_id] = generatedData
        # in a real use case, this data naturally comes from the detector
        # or an (online) calibration pipeline. 
    
    return testData

# prepare a dict that will have
# the data for a short time series
timeseries_test_data_Q1 = dict()
timeseries_test_data_Q2 = dict()

random_timestamp = 1221874
timestamps = range(random_timestamp, random_timestamp+3)

for timestamp in timestamps:

    timeseries_test_data_Q1[timestamp]\
        = generateTestDataForUniqueIds(
            agipd_module_names_Q1,
            timeDimension,
            slowScanDim,
            fastScanDim,
            photonEnergy)

    timeseries_test_data_Q2[timestamp]\
        = generateTestDataForUniqueIds(
            agipd_module_names_Q2,
            timeDimension,
            slowScanDim,
            fastScanDim,
            photonEnergy)

#################
### STEP 0.B)  
## generate rois for each of the 4 detector modules,
## lets generate 8 rois
numRois = 8

# lets make a square ROI array, making 8 concentric 
# annuli around a corner of the array.
# the generate_example_roi_array makes this easy for us
# in reality we generate rois based off of e.g. 
# q values of the pixels on the detector

square_roi_array = example_xpcs.generate_example_roi_array(slowScanDim, 
                                                     4*fastScanDim, 
                                                     numRois)

ROIs_Q1 = {
    'Q1M1' : square_roi_array[:,(0*fastScanDim):(1*fastScanDim)].astype(np.int8), 
    'Q1M2' : square_roi_array[:,(1*fastScanDim):(2*fastScanDim)].astype(np.int8), 
    'Q1M3' : square_roi_array[:,(2*fastScanDim):(3*fastScanDim)].astype(np.int8), 
    'Q1M4' : square_roi_array[:,(3*fastScanDim):(4*fastScanDim)].astype(np.int8), 
}

ROIs_Q2 = {
    'Q2M1' : square_roi_array[:,(0*fastScanDim):(1*fastScanDim)].astype(np.int8), 
    'Q2M2' : square_roi_array[:,(1*fastScanDim):(2*fastScanDim)].astype(np.int8), 
    'Q2M3' : square_roi_array[:,(2*fastScanDim):(3*fastScanDim)].astype(np.int8), 
    'Q2M4' : square_roi_array[:,(3*fastScanDim):(4*fastScanDim)].astype(np.int8), 
}

for key, roi in ROIs_Q1.items():
    print("ROI count for ", key, np.unique_counts(roi))

# Note that it is important that ROIs are an np array of type int8
# and has dimension 
# (slowScanDim, fastScanDim)  - the same as the dimensions
# of the expected data that this detector module will receive
    
############################
### STEP 1) ONLINE XPCS STEPS BEFORE ACTUAL COMPUTATION OF THE TTCF
######

## 1.A) ALLOCATE MEMORY 
# for each detector module we need to allocate memory
# this needs to be done only once (no matter how much data 
# we subsequently want to process from that detector modules)

preparation_Q1 = dict()
for unique_id in agipd_module_names_Q1:
    preparation_Q1[unique_id] = \
        online_xpcs.preparation( \
            timeDimension,
            slowScanDim*fastScanDim,
            numRois,
            ROIs_Q1[unique_id])

preparation_Q2 = dict()
for unique_id in agipd_module_names_Q2:
    preparation_Q2[unique_id] = \
        online_xpcs.preparation( \
            timeDimension,
            slowScanDim*fastScanDim,
            numRois,
            ROIs_Q2[unique_id])


preparation_finalize = online_xpcs.preperation_for_finalize()

#############################
### STEP 2) Process data:
# 
output_per_timestamp = dict()

for timestamp in timestamps:
    print(f'===============================')
    print(f'Proccsing timestamp {timestamp}')

    ## FOR Q1

    # for this timestamp, get the 
    # simulated detector data for the 
    # for the 4 detector modules in quadrant 1
    Q1_data = timeseries_test_data_Q1[timestamp]

    # alocate output memory, this needs to be done every time. Note that this
    # memory allocation does not change with the number of data that it processed
    # at once, in this scenraio, data from 4 different detector modules
    time_to_allocate = time.perf_counter()
    output_memory_Q1 = online_xpcs.allocate_output_memory(numRois, timeslices.size)
    print(f'time_to_allocate {time.perf_counter() - time_to_allocate}')

    # initialize a dict to put the meta data that get from processing 
    # (timing information)
    meta_data_Q1 = dict()
    
    # iterate over the detector module data in the quadrant
    for unique_id in agipd_module_names_Q1:
        meta_data_Q1[unique_id] = \
            online_xpcs.compute_ttcf_from_non_photonized_float_data( \
                Q1_data[unique_id], # detector data
                photonEnergy,       # photon energy
                preparation_Q1[unique_id],  # preperation data
                output_memory_Q1,           # output memory 
                timeslices)                 # timeslices


    ## FOR Q2
    Q2_data = timeseries_test_data_Q2[timestamp]
    output_memory_Q2 = online_xpcs.allocate_output_memory(numRois, timeslices.size)
    meta_data_Q2 = dict()

    for unique_id in agipd_module_names_Q2:
        meta_data_Q2[unique_id] = \
            online_xpcs.compute_ttcf_from_non_photonized_float_data( \
                Q2_data[unique_id],
                photonEnergy,   
                preparation_Q2[unique_id],
                output_memory_Q2,
                timeslices)


    # combine and finalize the xpcs result
    output = online_xpcs.FinalizeFromOutputList(
        preparation_finalize,
        [output_memory_Q1, output_memory_Q2])


    # store output in dictionary
    output_per_timestamp[timestamp] = output


########## END OF ANALYSIS,

## WHAT FOLLOWS IN THIS EXAMPLE IS FUNTIONS TO PLOT

    def spy_ndrray(arr):
        if arr.size > 7:
            val = arr.ravel()[:7]
            if (val.dtype == np.float32) or (val.dtype == np.float64):
                val = np.round(val,5)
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

    
    lines = []

    header_line = 'data \ time [ms]       TransposePhotonizeSparsify      DoTTCFfromSparseData      TotalTimeToCallPythonFunction'
    line_line   = '- - - - - - - - | - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -'
    lines.append(header_line)


    spacing = 25
    for  unique_id in agipd_module_names_Q1:
        t1 = meta_data_Q1[unique_id]['timeToTranposePhotonizeSparsify_cpp']
        t2 = meta_data_Q1[unique_id]['timeToDoTTCFFromSparseData_cpp']
        t3 = meta_data_Q1[unique_id]['timeToCallTTCFFunction_py']

        t1 = np.round(t1*1000,2)
        t2 = np.round(t2*1000,2)
        t3 = np.round(t3*1000,2)

        st1 = (f'{t1:.2f}').ljust(spacing)
        st2 = (f'{t2:.2f}').ljust(spacing)
        st3 = (f'{t3:.2f}').ljust(spacing)
        
        line = f'  {unique_id}               |         {st1} {st2} {st3}'
        lines.append(line)

    for  unique_id in agipd_module_names_Q2:
        t1 = meta_data_Q2[unique_id]['timeToTranposePhotonizeSparsify_cpp']
        t2 = meta_data_Q2[unique_id]['timeToDoTTCFFromSparseData_cpp']
        t3 = meta_data_Q2[unique_id]['timeToCallTTCFFunction_py']

        t1 = np.round(t1*1000,2)
        t2 = np.round(t2*1000,2)
        t3 = np.round(t3*1000,2)
        st1 = (f'{t1:.2f}').ljust(spacing)
        st2 = (f'{t2:.2f}').ljust(spacing)
        st3 = (f'{t3:.2f}').ljust(spacing)
        
        line = f'  {unique_id}               |         {st1} {st2} {st3}'
        lines.append(line)

    for line in lines:
        print(line)
        
    
    print(f'///////////////////////////////')



import matplotlib.pyplot as plt
import os 
import shutil
outdir = 'multi_module_data_output/'
shutil.rmtree(outdir,ignore_errors=True)
from pathlib import Path
Path(outdir).mkdir(parents=True, exist_ok=True)


this_timestamp = timestamps[0]

this_result = output_per_timestamp[this_timestamp]

def save_result_to_files(result):

    for roi_idx, ttcf in enumerate(result['ttc']):
        
        plt.figure()
        plt.imshow(ttcf, cmap='viridis', interpolation='None')
        plt.colorbar()  
        plt.savefig(f'{outdir}/TTCF_roi{roi_idx}.png')
        plt.close('all')

    
    numBunches = lit_frames.size
    for ph in range(3):
        
        if ph == 0:
            clr = 'red'
        if ph == 1:
            clr = 'blue'
        if ph == 2:
            clr = 'green'
        
        for roi in range(numRois):
            plt.figure(figsize=(10, 10))
    
            contrast = result['contrast_via_gamma_fit_per_bin_per_bunch'][roi, :, ph]
            x = np.arange(numBunches)
            plt.scatter(x, contrast, c=clr, s=1, alpha=0.5)

            
            contrast = result['contrast_estimate_per_bin_per_bunch'][roi, :, ph]
            x = np.arange(numBunches)
            plt.scatter(x, contrast, c='orange', s=4, alpha=0.5, marker='o')


            contrast = result['contrast_via_gamma_fit_per_bin'][roi, ph]
            x = np.arange(numBunches)
            plt.plot(x, np.ones_like(x)*contrast, color=clr)

            contrast = result['contrast_estimate_per_bin'][roi, ph] 
            x = np.arange(numBunches)
            plt.plot(x, np.ones_like(x)*contrast, color=clr, marker='x')



            plt.savefig(f'{outdir}/contrast_{roi}_{ph}.png')
            plt.close('all')

    # finalize prep look up table
    plt.figure()
    kbar_vals = preparation_finalize['kbar_values']
    data = kbar_vals
    plt.figure()
    plt.scatter(np.arange(data.size),data,s=2)
    plt.savefig(f'{outdir}/kbar_val_lookup.png')
    plt.close('all')
    
    plt.figure()
    beta_vals = preparation_finalize['contrast_values']
    data = beta_vals
    plt.figure()
    plt.scatter(np.arange(data.size),data,s=2)
    plt.savefig(f'{outdir}/contrast_val_lookup.png')
    plt.close('all')
    
    plt.figure()
    distribution = preparation_finalize['distribution']
    plt.figure()

    x = []
    y = []
    z = []
    for ph in range(4):
        if ph == 0:
            clr = 'red'
        if ph == 1:
            clr = 'blue'
        if ph == 2:
            clr = 'green'
        if ph == 3:
            clr = 'yellow'
        for kbar_idx, kbar in enumerate(kbar_vals):
            dat = distribution[ph,kbar_idx]
            nonnans =np.sum(~np.isnan(dat))
            
            if dat[~np.isnan(dat)].size == 0:
                continue

            this_kbar_val = np.ones_like(dat)*kbar            
            x.append(this_kbar_val[~np.isnan(dat)].tolist())
            y.append(beta_vals[~np.isnan(dat)].tolist())
            z.append(dat[~np.isnan(dat)].tolist())
                
    plt.scatter(x,y,z)
    plt.savefig(f'{outdir}/contrast_val_lookup.png')
    plt.close('all')

    plt.figure(figsize=(10,10))
    #diff = np.reshape(result['contrast_via_gamma_fit_per_bin_per_bunch'] - result['contrast_per_bin_per_bunch'], -1)

    plt.plot(np.arange(diff.size), diff)
    plt.savefig(f'{outdir}/contrast_val_lookup_diff.png')
    plt.close('all')

    
            
    



save_result_to_files(this_result)

    
    
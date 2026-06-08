import online_xpcs.utilities.test_and_example as example_xpcs
import online_xpcs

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
agipd_module_names_Q1 = ('Q1M1',) #, 'Q1M2', 'Q1M3', 'Q1M4')
agipd_module_names_Q2 = ('Q2M1',) #, 'Q2M2', 'Q2M3', 'Q2M4')
                      
# the agipd can take up to 352 images with e.g. 220 ns spacing
timeDimension = 352  
# the pixel dimensions are
slowScanDim = 512
fastScanDim = 128

#lit_frames = np.arange(16, 352, 2, dtype=np.uint32)
lit_frames = np.arange(16, dtype=np.uint32)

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
        # this generates a dictionary with 4 entries, 
        # each has as a value a np array of type float32 
        # with shape (timeDimension, slowScanDim, fastScanDim)
        # here filled with values from  0 ... 7 *photonEnergy 
        # with some gaussian noise ontop
        # and, additionally, NaN-values. 
        # this is simulating a distribution of values that would be present
        # at a low photon count XPCS experiment at, e.g., MID
        # Note that it is important for the online_xpcs package that the data
        # is of type float32.
        # it is build into the assumptions
        # the data generated here is a signal that has some correlation over time
        generatedData = example_xpcs.generateTestData(
                timeDim=timeDimension,
                slowScanDim=slowScanDim,
                fastScanDim=fastScanDim,
                photonEnergy=photonEnergy)
        print("test data", np.unique_counts(generatedData))    
        testData[unique_id] = generatedData
            

        # in a real use case, this data naturally comes from the detector
        # or an (online) calibration pipeline. 
    
    return testData

test_data_Q1 = generateTestDataForUniqueIds(
    agipd_module_names_Q1,
    timeDimension,
    slowScanDim,
    fastScanDim,
    photonEnergy)

test_data_Q2 = generateTestDataForUniqueIds(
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
# q values of the pixels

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
# we subsequently want to analyze from that detector modules)


preparation_Q1 = dict()

for unique_id in agipd_module_names_Q1:
    print("unique ud", unique_id)
    preparation_Q1[unique_id] = \
        online_xpcs.preparation( \
            timeDimension,
            slowScanDim,
            fastScanDim,
            numRois,
            ROIs_Q1[unique_id])

preparation_Q2 = dict()

for unique_id in agipd_module_names_Q2:
    preparation_Q2[unique_id] = \
        online_xpcs.preparation( \
            timeDimension,
            slowScanDim,
            fastScanDim,
            numRois,
            ROIs_Q2[unique_id])



#############################
### STEP 2) Process data:
# 

## FOR Q1
output_memory_Q1 = online_xpcs.allocate_output_memory(numRois, lit_frames.size)

meta_data_Q1 = dict()
for unique_id in agipd_module_names_Q1:
    meta_data_Q1[unique_id] = \
        online_xpcs.compute_ttcf_from_non_photonized_float_data( \
            test_data_Q1[unique_id], # detector data
            photonEnergy,
            preparation_Q1[unique_id],
            output_memory_Q1,
            lit_frames,
            doCrossCorrelation=False
            )

    

## FOR Q2
output_memory_Q2 = online_xpcs.allocate_output_memory(numRois, lit_frames.size)
meta_data_Q2 = dict()

for unique_id in agipd_module_names_Q2:
    meta_data_Q2[unique_id] = \
        online_xpcs.compute_ttcf_from_non_photonized_float_data( \
            test_data_Q2[unique_id], # detector data
            photonEnergy,
            preparation_Q2[unique_id],
            output_memory_Q2,
            lit_frames,
            doCrossCorrelation=False
            )

print("meta data:", meta_data_Q1)
print("meta data:", meta_data_Q2)

output = online_xpcs.FinalizeFromOutputList(
    [output_memory_Q1, 
     output_memory_Q2])



print(output)




#


    



'''
agipd_module_names_Q2 = ('Q2M1', 'Q2M2', 'Q2M3', 'Q2M4') 

test_data_Q2 = dict()
for unique_id in agipd_module_names_Q2:
    test_data_Q2[unique_id] = online_xpcs.generateTestData(timeDim=timeDimension,
                                                        slowScanDim=slowScanDim,
                                                        fastScanDim=fastScanDim,
                                                        photonEnergy=photonEnergy)

ROIs_Q2 = dict()
ROIs_Q2['Q2M1'] = square_roi_array[:,(0*fastScanDim):(1*fastScanDim)]
ROIs_Q2['Q2M2'] = square_roi_array[:,(1*fastScanDim):(2*fastScanDim)]
ROIs_Q2['Q2M3'] = square_roi_array[:,(2*fastScanDim):(3*fastScanDim)]
ROIs_Q2['Q2M4'] = square_roi_array[:,(3*fastScanDim):(4*fastScanDim)]

'''
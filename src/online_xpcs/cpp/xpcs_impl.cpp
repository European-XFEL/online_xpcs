
#include <array>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <memory>
#include <random>

#include <optional>

// #include <memory_resource>
#include <vector>

// #include <data.h>
#include <xpcs_impl.h>

// taskflow
// #include <taskflow_/taskflow.hpp>
#include <task_thread_pool.hpp>

#define PRINT 0
#define PRINT_ERRORCODE 0


void hello_world_cpp()
{
    std::cout << "Hello world cpp\n";
    
}

void compute_normalized_two_time_correlation_impl(
    std::uint32_t numBins,
    std::uint32_t numBunches,
    std::uint32_t* correlation, // shape  numBins x numBunches x numBunches
    std::uint32_t* sum_x, // shape  numBins x numBunches
    std::uint32_t* sum_y, // shape  numBins x numBunches
    std::uint32_t* count, // shape  numBins
    float* output)
{
    
    auto compute_ttcf_for_bin = [numBunches, correlation, sum_x, sum_y, count,output](std::uint32_t qbin){
        
        const auto qbin_numBunches = qbin*numBunches;
        auto this_correlation = correlation+qbin_numBunches*numBunches; // shape numBunches x numBunches
        auto this_sum_x = sum_x + qbin_numBunches; // shape numBucnhes
        auto this_sum_y = sum_y + qbin_numBunches; // shape numBunches
        auto this_output = output+qbin_numBunches*numBunches; // shape numBunches x numBunches
        
        std::vector<float> inv_fs_sum_vec(numBunches);
        for (std::uint32_t fs = 0; fs<numBunches; ++fs)
        {
            const auto val = this_sum_y[fs];
            inv_fs_sum_vec[fs] = (val == 0) ? 1 : 1.0f/static_cast<float>(val);
        }

        const auto this_count = static_cast<float>(count[qbin]);
        
        std::size_t inv_fs_sum_offset{0};

        for (std::uint32_t ss = 0; ss<numBunches; ++ss)
        {
            const auto val = this_sum_x[ss];
            const auto inv_ss_sum = (val == 0) ? 1 : 1.0f/static_cast<float>(val); 

            for (std::uint32_t fs = 0; fs<numBunches; ++fs, inv_fs_sum_offset+=1)
            {
                const auto inv_fs_sum = inv_fs_sum_vec[fs];
                const auto this_cor = static_cast<float>(*(this_correlation+inv_fs_sum_offset));
                
                *(this_output+inv_fs_sum_offset) = this_count * this_cor * inv_fs_sum * inv_ss_sum;
            } 
        } 
    };

    for (std::uint32_t qbin = 0; qbin < numBins ; qbin++)
    {
        compute_ttcf_for_bin(qbin);
    }
    
}

#define ERRORCODE_NAN 0x8000
#define ERRORCODE_BELOWZERO 0x4000
#define ERRORCODE_ABOVE31 0x2000
#define ERRORCODE_MASKED 0x1000

void tranposePhotonizeSparsify_float(
    task_thread_pool::task_thread_pool &pool, // threadpool
    const float *data,       // data of shape  timeDimension x pixelDimension
    short timeDimension,     //  timeDimension, no larger than 2047, 11 bit
    std::uint32_t pixelDimension, // pixelDimension
    unsigned int *timeslices,
    int timeslicesDimension,
    std::uint16_t *outmemory,  // shape:  pixelDimension  x  (1+timeDimension)  
    float photonEnergy,                       // photon energy in [keV]
    std::int8_t *roi // shape: pixelDimension                       // bin mask data of shape <slow scan dim x fast scan dim> with value -1 (ignore) and 0... numBins -1
    )

    // photonizes data to 0 .. 31 photons.  anything outside of that is ignored.
    // optimized to assume data has highest likelyhood to have 0s
    //  16 bits  =   5 bit for photons, 11 bits for timePosition
    // outmemory, for every pixel has 16 bit vector available,
    // first entry is info about this pixel:
    
    //   Nan - 1st bit,
    //   Below Zero val - 2nd bit
    //   Above31 - 3rd bit
    //   Pixel not part of ROI - 4th bit
    //   5th bit unused.
    //   vector length, last: 11 bits

    //   all remaining uint16 values for this pixel are filled with values for the psarse format:
    //   first 5 bits: from 0 to 31  photons
    //   last 11 bits: which time-position this value has
{
    
    const auto numThreads = pool.get_num_threads();
    const auto pixelBatchSize = pixelDimension/numThreads; // rounded down division
    const float halfPhotonEnergy = photonEnergy*0.5f;

    auto tranposePhotonizeSparsify_timeslice = [photonEnergy, halfPhotonEnergy](
        const float *data, 
        const std::uint16_t timeslice_idx,
        const std::size_t numpixel,
        std::uint16_t* data_out,
        const std::size_t data_out_stride,
        const std::int8_t* roi)
    {
        
        const float halfPhotonLower = -halfPhotonEnergy;

        for (auto pixelIdx = 0 ; pixelIdx<numpixel; pixelIdx++)
        {
            
            auto this_out = data_out+pixelIdx*data_out_stride;
            
            float val = data[pixelIdx]; // read in value from detector                         
            const auto this_roi = roi[pixelIdx]; // ROI nr for this pixel

#if PRINT || PRINT_ERRORCODE
std::cout << " this val " << val << " THIS OUT " << this_out[0] << "\n";
#endif
            
            if (halfPhotonLower <= val && val < halfPhotonEnergy)
            { // 0 photon, return right away   approx 95 percent of cases are here
#if PRINT
std::cout << " -> 0 ph \n";
#endif
                continue; }
            
            if ((this_out[0] >> 12)>0)
            {
                continue;
            }
            
            // might actually be a photon...
            // check for ROI
            if (this_roi < 0) {
                this_out[0] |= ERRORCODE_MASKED; // add masked flag
#if PRINT
std::cout << " -> Masked  " << this_out[0] << "\n";
#endif
                continue; }

            if (!std::isfinite(val))
            { // check for nan
                this_out[0] |= ERRORCODE_NAN; // add nan flag
#if PRINT_ERRORCODE

    std::cout << " -> Nan  " << this_out[0] << "\n";
#endif
                continue; }

            if (val < halfPhotonLower)
            { // below 0 photon threshold
                this_out[0] |= ERRORCODE_BELOWZERO; // add below zero flag
#if PRINT_ERRORCODE

    std::cout << "this pixel val " << val << "\n";

    std::cout << " -> Below 0  " << this_out[0] << "\n";
#endif
                continue; }

            if (val > 31.5f*photonEnergy)
            { // avove 31 photons, too much that we care 
                this_out[0] |= ERRORCODE_ABOVE31; // add below zero flag
#if PRINT_ERRORCODE

    std::cout << "this pixel val " << val << "\n";

    std::cout << " -> above 31  " << this_out[0] << "\n";
#endif
                continue; }
    
            // TODO compare with std::round
            std::uint16_t photonized{1};
            std::uint16_t current_vec_length = this_out[0] & 2047; // 0b0000'0111'1111'1111;
#if PRINT

    std::cout << "current vec length " << current_vec_length << "\n";
#endif
            bool photonized_found{false};
            // get current pos
            while (!photonized_found)
            {
                val -= photonEnergy;
                if (val < halfPhotonEnergy)
                {
                    this_out[1+current_vec_length] = (photonized << 11) | timeslice_idx;
                    this_out[0] = (this_out[0] & 0xF000) | (current_vec_length+1);
#if PRINT_ERRORCODE

    std::cout << "this pixel val " << val+photonized*photonEnergy<< "\n";

    std::cout << " -> photons:  " << photonized << " | " << (this_out[1+current_vec_length] >> 11) << " len: " << current_vec_length << " " << (this_out[0] & 2047) << " slice : " << (this_out[1+current_vec_length] & 2047) << " | " << timeslice_idx << "    " << this_out[0] << " ) ) \n";
#endif
                    // first 5 bit are for photonized value
                    photonized_found = true;
                }
                ++photonized;
            }
        }

    };
    
    auto tranposePhotonizeSparsify_block = [=](
        const float* data_in, 
        const std::size_t data_in_stride, 
        const std::size_t numpixel, 
        std::uint16_t *data_out, 
        const std::size_t data_out_stride,
        const std::int8_t* roi)
        {
        
        // init data out:
        for (auto pixelIdx = 0 ; pixelIdx<numpixel; pixelIdx++)
        {
            auto this_out = data_out+pixelIdx*data_out_stride;
            this_out[0] = 0;
        }

        // run trough the data
        for(std::uint16_t timeslice_idx = 0; timeslice_idx<timeslicesDimension; timeslice_idx++)
        {
            
            auto this_timeslice = timeslices[timeslice_idx];
            auto this_slice = data_in + this_timeslice*data_in_stride;
 
            tranposePhotonizeSparsify_timeslice(
                this_slice, 
                timeslice_idx,
                numpixel,
                data_out,
                data_out_stride,
                roi);
        }
    };

    
    std::size_t currentpixelblock_start{0};

    while(currentpixelblock_start + pixelBatchSize <= pixelDimension)
    {   
        const auto this_datablock = data+currentpixelblock_start;
        auto this_outmemory = outmemory+currentpixelblock_start*(1+timeDimension);
        const auto this_roi = roi+currentpixelblock_start;
        
        pool.submit_detach(
            tranposePhotonizeSparsify_block,
                this_datablock,
                pixelDimension,
                pixelBatchSize,
                this_outmemory,
                static_cast<std::size_t>(1+timeDimension),
                this_roi);


        
        currentpixelblock_start += pixelBatchSize;
    }

    const auto pixel_leftover = pixelDimension - currentpixelblock_start;
    if (pixel_leftover>0)
    {
        const auto this_datablock = data+currentpixelblock_start;
        auto this_outmemory = outmemory+currentpixelblock_start*(1+timeDimension);
        const auto this_roi = roi+currentpixelblock_start;

        pool.submit_detach(
            tranposePhotonizeSparsify_block,
                this_datablock,
                pixelDimension,
                pixel_leftover,
                this_outmemory,
                static_cast<std::size_t>(1+timeDimension),
                this_roi);

    }
    
    pool.wait_for_tasks();
}


void computeXPCS_onlinemid(
    float *data, // data of detector in units [keV] of shape < numBunches x slow scan dim x fast scan dim > Note Slow Scan Dim and Fast Scan Dim are hardcoded to be 512 x 128, i.e. for AGIPD
    short timeDimension, // specifies the slowest dimenstion size of panelData, see above. 
    std::uint32_t pixelDimension,
    unsigned int *timeslices, 
    int timeslicesDimension,
    float photonEnergy, // photon energy in [keV] 
    std::int8_t *roi, // bin mask data of shape <slow scan dim x fast scan dim> with value -1 (ignore) and 0... numBins -1  
    // that define in which q bin the corresponding pixel should be
    unsigned int *roi_list,
    std::int8_t numROIs, // number of bins in the qbin mask 
    unsigned int *ttc_out, // ptr to the output memory of the ttcf. the TTCF is symmetric thus we only store the off diagonal data to save memory and bandwidth.
    // it is a uint32 array of shape  < numBins x numBunches*(numBunches+1)*0.5 >
    unsigned int *s_out, // ptr to the output memory for the sum of photons pr bin and bunch of type uint32, has shape  <numbins x numBunches>
    unsigned int *count_out, // memory for counting how many pixel we have per bin , has shape < numBins >
    unsigned int *photonCount, // memort for photon counting of shape <numPhotonsCount>  (see function argument two below)
    unsigned int *PhotonCountPerBunchPerQbin, // has shape <numBunches x numBins x 4>  were the last dimension contains the counts total#, 1, 2 and 3 photons respectively
    short numPhotonsCount, // number that indicates the shape of the photonCount memory. ( two entries up)
    std::uint16_t *memoryForSparse_out, // memory where we write the data from this train, i.e., panelData in a sparse format
    bool doOffCorrelation, // boolean flag to indicate if we should do the off subtraction or not.
    std::uint16_t *memoryForSparsePrevTrain, // memory of the previous panel Data provided in a sparse format
    int size, // size of the memort for sparse, this is checked with a hardcoded expected size. 
    unsigned int *ttc_off_out, // memory for the TTCF off computation <nr_bins,nr_bunches,nr_bunches>
    unsigned int *s_off_out, // memory for the sum of photons in the off corelation, shape <nr_bins,nr_bunches>
    float *timing // memory to write timing information in, has shape <3>
    )
{
    constexpr std::size_t photonCountSize{16};
    
    // using namespaces for timing
    using std::chrono::duration;
    using std::chrono::duration_cast;
    using std::chrono::high_resolution_clock;
    using std::chrono::microseconds;

    // init timing clocks
    auto t1 = high_resolution_clock::now();
    auto t2 = high_resolution_clock::now();

    // threadpool
    
    static const unsigned int numHardwareThreads = std::thread::hardware_concurrency();
    static task_thread_pool::task_thread_pool pool{numHardwareThreads};
    
    t1 = high_resolution_clock::now(); // timing of the tranposing, photonize, sparsify function    
    tranposePhotonizeSparsify_float(
        pool, 
        data, 
        timeDimension,
        pixelDimension, 
        timeslices,
        timeslicesDimension,
        memoryForSparse_out,  
        photonEnergy, 
        roi);

    t2 = high_resolution_clock::now();
    timing[0] = static_cast<float>(duration_cast<microseconds>(t2 - t1).count());

    // memoryForSparse now contains the sparsefied data

            
    const std::int32_t imageOutDim = (timeslicesDimension * (timeslicesDimension + 1)) >> 1; // dimension of the TTCF autocorrelation
    const std::int32_t ttc_off_dimension = timeslicesDimension * timeslicesDimension; // dimension of the TTCF off correlation

    t1 = high_resolution_clock::now();

    auto photonCountPerBin = std::make_unique<unsigned int[]>(photonCountSize*numROIs);

    auto do_ttcf_for_bin = [&](std::size_t roiNr, unsigned int* photonCount)
    {

        const auto thisRoiNumPixel = roi_list[roiNr*(pixelDimension+1)];

#if PRINT
std::cout << "this roi" << roiNr << "thisRoiNumPixel" << thisRoiNumPixel << "\n";
#endif
        
        


        for (std::size_t pixelNr = 0; pixelNr<thisRoiNumPixel; pixelNr++)
        {
        
        // translate pixel number to pixel Idx of the image
        const std::size_t pixelIdx = roi_list[roiNr*(pixelDimension+1) + 1 + pixelNr];
        
        // read data from this pixelIdx from sparse data        
        auto thisPixelSparseTimeseriesData = memoryForSparse_out + pixelIdx*(1+timeDimension);

#if PRINT_ERRORCODE
std::cout << "pixelNr" << pixelNr << " pixel idx " << pixelIdx << " " << thisPixelSparseTimeseriesData[0] << " >> " << ((*thisPixelSparseTimeseriesData) >> 12) << " " << ((*thisPixelSparseTimeseriesData) & 2047) << "\n";
#endif

        auto length = (*thisPixelSparseTimeseriesData) & 2047;
        
#if PRINT
if (length > 0)
{
    std::cout << "pixel " << pixelNr << "\n";
    std::cout << "length " << length << "\n";
}
#endif
        
        
        
        
        auto const thisPixelErrorcode = (*thisPixelSparseTimeseriesData) >> 12;
        // 
#if PRINT
if (thisPixelErrorcode>0)
    std::cout << "thisPixelErrorcode" << thisPixelErrorcode << "\n";
#endif
        if (thisPixelErrorcode & 8){
            // increment nan count
            photonCount[14] += 1; 
            continue;}
        if (thisPixelErrorcode & 4){
            // increment below min (0 ph) count
            photonCount[13] += 1; 
            continue;}
        if (thisPixelErrorcode & 2){
            // increment above max (31 photons) count
            photonCount[12] += 1; 
            continue;}
        
    
        const auto thisPixelSparseTimeseriesData_PreviousData = memoryForSparsePrevTrain + pixelIdx*(1+timeDimension);
        const auto thisPixelErrorcode_PrevTrain = (*thisPixelSparseTimeseriesData_PreviousData) >> 12;
        
        // assemble the data for the past train:
        if (doOffCorrelation && (thisPixelErrorcode_PrevTrain > 0))
        {
            continue;
        }
        
        // if we reach here
        // we only compute auto and off correlation if both prev and current row is valid
        // note that this is a nice computational simplication. In theory we do not have to do this,
        // however, it would increase bookkeeping. For now, this seems OK.
        // we are about to do a correlation! increase the counter for the corresponding bin!
        photonCount[0] += timeslicesDimension - length;
        count_out[roiNr] += 1;

        
        const auto length_prevdata = (*thisPixelSparseTimeseriesData_PreviousData) & 2047;
        
        for (auto countY = 1; countY <= length; countY++)
        {
            // get the index in time (at most 2047)
            const auto timeIdx = thisPixelSparseTimeseriesData[countY] & 2047; // 0b0000'0111'1111'1111;
            
            // get the photon value (at most 31)
            const auto ph = (thisPixelSparseTimeseriesData[countY] >> 11); // 0b1111'1000'0000'0000) >> 11;
#if PRINT
std::cout << "timeslice idx" << timeIdx << " photons: " << ph << "\n";
#endif


            auto joPhotonCountIndex = roiNr * (timeslicesDimension * 4) + timeIdx * 4;
            // photon statistics for below 10 ph
            if (ph < 10)
            {
                if (ph < 4) // only ph = 1, 2 or 3
                {
                    PhotonCountPerBunchPerQbin[joPhotonCountIndex + ph] += 1;
                }
                photonCount[ph] += 1;
            }
            else
            {   
                // increment histogram 
                // that counts above 9 photons 
                photonCount[10] += 1;
            }
            // increment total photon count
            photonCount[11] += ph;
            // increment bunchresolved photon count
            PhotonCountPerBunchPerQbin[joPhotonCountIndex + 0] += ph;
            
            // offset due to mem saving:
            auto offset = (timeIdx * (timeIdx + 1)) >> 1;

            // add up photons and bin count
            s_out[roiNr * timeslicesDimension + timeIdx] += static_cast<unsigned int>(ph);

            // why do we compuite the digonal?
            ttc_out[(timeIdx + timeslicesDimension * timeIdx - offset) + imageOutDim * roiNr] += ph * ph;
            
            // compute product with rest of entries in this row
            for (int countX = countY + 1; countX <= length; countX++)
            {
                const auto ix = thisPixelSparseTimeseriesData[countX] & 2047; // 0b0000'0111'1111'1111;
                const auto ph_x = (thisPixelSparseTimeseriesData[countX] >> 11); // 0b1111'1000'0000'0000) >> 11;
                ttc_out[(ix + timeslicesDimension * timeIdx - offset) + imageOutDim * roiNr] += ph * ph_x;
            }
            
            
            // OFF CORRELATION:
            if (doOffCorrelation)
            {
                for (int countX_off = 1; countX_off <= length_prevdata; countX_off++)
                {
                    const auto ix = thisPixelSparseTimeseriesData_PreviousData[countX_off] & 2047; // 0b0000'0111'1111'1111;
                    const auto ph_x = (thisPixelSparseTimeseriesData_PreviousData[countX_off] >> 11); // 0b1111'1000'0000'0000) >> 11;

                    if (countY == 1)
                    {
                        // only run though this once: i.e., first iteration of outer loop, maybe move this into the row Data assembly?
                        // std::cout << "s_off add" << static_cast<unsigned int>(valueX);
                        s_off_out[roiNr * timeslicesDimension + ix] += static_cast<unsigned int>(ph_x);
                    }
                    /////
                    // std::cout << "ttc off add" << static_cast<unsigned int>(valueX * valueY);
                    ttc_off_out[(ix + timeslicesDimension * timeIdx) + ttc_off_dimension * roiNr] += ph * ph_x;
                }
            }
            
        }        
        }

    };
    for (std::size_t binNr = 0; binNr< numROIs; binNr++)
    {
        auto this_photon_count = photonCountPerBin.get() + binNr*photonCountSize;
        pool.submit_detach(   
            do_ttcf_for_bin,
            binNr, 
            this_photon_count);
    }

    pool.wait_for_tasks();
    
    
    // sum up photon count
    for (std::size_t binNr = 0; binNr< numROIs; binNr++)
    {
        auto this_photon_count = photonCountPerBin.get() + binNr*photonCountSize;
        for (std::size_t idx = 0; idx < photonCountSize; idx++)
        {
            photonCount[idx] += this_photon_count[idx];
        }
    }
    
    t2 = high_resolution_clock::now();
    timing[1] = static_cast<float>(duration_cast<microseconds>(t2 - t1).count());
}


void compute_g2_halves(float* ttc, short numBins, short numBunches, std::int32_t* litFrames, float* g2_out, float* g2_out_first_half,  float* g2_out_second_half)
{
    static task_thread_pool::task_thread_pool pool{32};
                    
    const auto num_rows_to_read = static_cast<int>(std::floor(static_cast<float>(numBunches)*0.5f));

    const auto numBunches_out = litFrames[numBunches-1]+1;
    
    for (short numBin = 0; numBin < numBins; ++numBin)
    {
        pool.submit_detach(
            [=]()
            {
                // input
                float *thisBinData = ttc + numBunches * numBunches * numBin;
                
                // output addresses
                float *thisBinG2 = g2_out + (numBunches_out - 1) * numBin;
                float *thisBinG2_first = g2_out_first_half + (numBunches_out - 1) * numBin;
                float *thisBinG2_second = g2_out_second_half + (numBunches_out - 1) * numBin;
                
                std::vector<std::int16_t> count(numBunches_out - 1, 0);
                std::vector<std::int16_t> count_first_half(numBunches_out - 1, 0);
                std::vector<std::int16_t> count_second_half(numBunches_out - 1, 0);
                std::vector<float> sum(numBunches_out - 1, 0.0f);
                std::vector<float> sum_first_half(numBunches_out - 1, 0.0f);
                std::vector<float> sum_second_half(numBunches_out - 1, 0.0f);

                for (auto row = 0; row < numBunches - 1; ++row)
                {
                    for (auto diag = 0; diag < numBunches - 1 - row; ++diag)
                    {
                        auto pos = (numBunches * row) + row + 1 + diag;
                        auto valuePtr = thisBinData + pos;
                        float value = *valuePtr;
                        if (!std::isfinite(value))
                        {
                            continue;
                        }
                        const auto litFrames_idx_larger = litFrames[row + 1 + diag];
                        const auto litFrames_idx_smaller = litFrames[row];
                        const auto g2_idx = litFrames_idx_larger-litFrames_idx_smaller-1;
                        
                        //if (numBin == 2)
                        //{
                        //    std::cout << "value: (r,d)=(" << row << "," << diag << ") value:" << value << " diag idx " << g2_idx << "\n";
                        //}
                        

                        count[g2_idx] += 1;
                        sum[g2_idx] += value;
                        if ((row < num_rows_to_read) && (diag < numBunches - 1 - 2*row))
                        {
                            count_first_half[g2_idx] += 1;
                            sum_first_half[g2_idx] += value;
                        }
                        else
                        {
                            count_second_half[g2_idx] += 1;
                            sum_second_half[g2_idx] += value;
                        }

                    }
                }

                for (auto idx = 0; idx < numBunches_out - 1; ++idx)
                {
                    auto this_count = count[idx];
                    
                    if (this_count == 0)
                    {
                        thisBinG2[idx] = INFINITY;
                        continue;
                    }

                    
                    thisBinG2[idx] = sum[idx] / static_cast<float>(this_count);

                    
                }

                for (auto idx = 0; idx < numBunches_out - 1; ++idx)
                {
                    auto this_count = count_first_half[idx];
                    if (this_count == 0)
                    {
                        thisBinG2_first[idx] = INFINITY;
                        continue;
                    }
                    thisBinG2_first[idx] = sum_first_half[idx] / static_cast<float>(this_count);
                }

                for (auto idx = 0; idx < numBunches_out - 1; ++idx)
                {
                    auto this_count = count_second_half[idx];
                    if (this_count == 0)
                    {
                        thisBinG2_second[idx] = INFINITY;
                        continue;
                    }
                    thisBinG2_second[idx] = sum_second_half[idx] / static_cast<float>(this_count);
                }
            });
    }


    pool.wait_for_tasks();
}



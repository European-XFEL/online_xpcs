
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

//def compute_normalized_two_time_correlation_float_python_ref(correlation, sum_x, sum_y, count):
//    sum_prod = sum_x[:,:,None] * sum_y[:,None,:]
//    sum_prod[sum_prod == 0 ] = 1
//    normalized_two_time_correlation = \
//        np.divide(
//            count[:,None,None].astype(np.float64) * \
//            correlation.astype(np.float64), 
//            sum_prod.astype(np.float64),dtype=np.float64)
//    return normalized_two_time_correlation.astype(np.float32)



void computeXPCS_onlinemid(
    float *panelData, // data of detector in units [keV] of shape < numBunches x slow scan dim x fast scan dim > Note Slow Scan Dim and Fast Scan Dim are hardcoded to be 512 x 128, i.e. for AGIPD
    unsigned int *lit_frames, 
    int num_lit_frames,
    short numBunches, // specifies the slowest dimenstion size of panelData, see above. 
    float photonEnergy, // photon energy in [keV] 
    std::int8_t *qbin, // bin mask data of shape <slow scan dim x fast scan dim> with value -1 (ignore) and 0... numBins -1  
    // that define in which q bin the corresponding pixel should be
    unsigned int *qbin_list,
    std::int8_t numBins, // number of bins in the qbin mask 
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
    auto sparseDataShape = tranposePhotonizeSparsify<float>(
        pool, 
        panelData, 
        numBunches, 
        memoryForSparse_out, 
        size, 
        photonEnergy, 
        qbin,
        lit_frames,
        num_lit_frames);
    if (sparseDataShape.fastDim == 0)
    {
        return;
    }
    t2 = high_resolution_clock::now();
    timing[0] = static_cast<float>(duration_cast<microseconds>(t2 - t1).count());

    // memoryForSparse now contains the sparsefied data

    // we now have a bit packet array  sparse_after_transpose
    // we now need to run through it row by row and assemble the sparse data from the blocks
    // and then compute the TTC as we know it.
        
    constexpr uint16_t INVALID_ROW_NAN = 65535;
    constexpr uint16_t INVALID_ROW_MIN = 65534;// memoryForSparse now contains the sparsefied dat
    constexpr uint16_t INVALID_ROW_MAX = 65533;
    constexpr uint16_t INVALID_ROW_MASKED = 65532;
    constexpr uint16_t INVALID_ROW = 65531;
    
    const std::int32_t imageOutDim = (num_lit_frames * (num_lit_frames + 1)) >> 1; // dimension of the TTCF autocorrelation
    const std::int32_t ttc_off_dimension = num_lit_frames * num_lit_frames; // dimension of the TTCF off correlation

    t1 = high_resolution_clock::now();

    auto photonCountPerBin = std::make_unique<unsigned int[]>(photonCountSize*numBins);

    auto do_ttcf_for_bin = [num_lit_frames, ttc_off_dimension, ttc_off_out, s_off_out, imageOutDim, ttc_out, s_out, PhotonCountPerBunchPerQbin, count_out, memoryForSparsePrevTrain, doOffCorrelation, qbin_list, numBunches, memoryForSparse_out, sparseDataShape](std::size_t binNr, unsigned int* photonCount)
    {
        const auto num_pixel = qbin_list[binNr*(512*128+1)];

        std::vector<std::uint16_t> rowData{static_cast<std::size_t>(num_lit_frames)};
        std::vector<std::uint16_t> rowDataPastTrain{static_cast<std::size_t>(num_lit_frames)};

        for (std::size_t pixelNr = 0; pixelNr<num_pixel; pixelNr++)
        {
            const std::size_t rowNr = qbin_list[binNr*(512*128+1) + 1 + pixelNr];
        
        rowData.clear();
        rowDataPastTrain.clear();

        // assemble the data for the current train
        bool invalidRow = false;
        auto rowStart = rowNr * sparseDataShape.outSlowDim + 1;
        for (std::size_t slowBlockNr = 0; slowBlockNr < sparseDataShape.numSlowBlocks; slowBlockNr++)
        {
            auto slowBlockStart = rowStart + slowBlockNr * (numBunches + 1);
            // get number of values in this part of the vector:
            auto numElements = memoryForSparse_out[slowBlockStart];

            if (numElements > INVALID_ROW)
            {
                invalidRow = true;

                switch (numElements)
                {
                // THIS WILL NEVER HAPPEN because we only run thourfh non masked herecase INVALID_ROW_MASKED:
                //    // std::cout << "INVALID MASKED ROW found  " << rowNr <<  "\n";
                //    photonCount[15] += 1;
                //    break;
                case INVALID_ROW_NAN:
                    // std::cout << "INVALID NAN ROW found  " << rowNr <<  "\n";
                    photonCount[14] += 1;
                    break;
                case INVALID_ROW_MIN:
                    // std::cout << "INVALID MIN ROW found  " << rowNr <<  "\n";
                    photonCount[13] += 1;
                    break;
                case INVALID_ROW_MAX:
                    // std::cout << "INVALID MAX ROW found  " << rowNr <<  "\n";
                    photonCount[12] += 1;
                    break;
                default:
                    // std::cout << "INVALID DEFAULT ROW found  " << rowNr <<  "\n";
                    break;
                }
                break;
            }
            rowData.insert(rowData.end(), memoryForSparse_out + slowBlockStart + 1, memoryForSparse_out + slowBlockStart + 1 + numElements);
        }
        if (invalidRow)
        {
            continue;
        }

        if (doOffCorrelation)
        { // assemble the data for the past train:
            bool invalidRow_pastTrain = false;
            auto rowStart_pastTrain = rowNr * sparseDataShape.outSlowDim + 1;
            for (std::size_t slowBlockNr = 0; slowBlockNr < sparseDataShape.numSlowBlocks; slowBlockNr++)
            {
                auto slowBlockStart = rowStart_pastTrain + slowBlockNr * (numBunches + 1);
                // get number of values in this part of the vector:
                auto numElements = memoryForSparsePrevTrain[slowBlockStart];

                if (numElements > INVALID_ROW)
                {
                    invalidRow_pastTrain = true;
                    break;
                }

                rowDataPastTrain.insert(rowDataPastTrain.end(), memoryForSparsePrevTrain + slowBlockStart + 1, memoryForSparsePrevTrain + slowBlockStart + 1 + numElements);
            }
            if (invalidRow_pastTrain)
            {
                continue;
            }
        }

        // we only compute auto and off correlation if both prev and current row is valid
        // note that this is a nice computational simplication. In theory we do not have to do this,
        // however, it would increase bookkeeping. For now, this seems OK.

        // we are about to do a correlation! increase the counter for the corresponding bin!
        count_out[binNr] += 1;

        for (auto countY = 0; countY < rowData.size(); countY++)
        {
            // get the index in time (at most 511)
            auto iy = rowData[countY] & 511; // 0b0000'0001'1111'1111;
            // get the photon value (at most 127)
            auto valueY = (rowData[countY] & 65024) >> 9; // 0b1111'1110'0000'0000) >> 9;

            auto joPhotonCountIndex = binNr * (num_lit_frames * 4) + iy * 4;
            // photon statistics
            if (valueY < 10)
            {
                if (valueY < 4) // only valueY = 1, 2 or 3
                {
                    PhotonCountPerBunchPerQbin[joPhotonCountIndex + valueY] += 1;
                }
                photonCount[valueY] += 1;
            }
            else
            {
                photonCount[10] += 1;
            }
            photonCount[11] += valueY;
            // add the number of photons
            PhotonCountPerBunchPerQbin[joPhotonCountIndex + 0] += valueY;
            
            
            // offset due to mem saving:
            auto offset = (iy * (iy + 1)) >> 1;

            // add up photons and bin count
            s_out[binNr * num_lit_frames + iy] += static_cast<unsigned int>(valueY);

            // why do we compuite the digonal?
            ttc_out[(iy + num_lit_frames * iy - offset) + imageOutDim * binNr] += valueY * valueY;
            
            // compute product with rest of entries in this row
            for (int countX = countY + 1; countX < rowData.size(); countX++)
            {
                auto ix = rowData[countX] & 511;              // 0b0000'0001'1111'1111;            // get the index
                auto valueX = (rowData[countX] & 65024) >> 9; // & 0b1111'1110'0000'0000) >> 9; // get the value

                ttc_out[(ix + num_lit_frames * iy - offset) + imageOutDim * binNr] += valueX * valueY;
            }
            
            
            // OFF CORRELATION:
            if (doOffCorrelation)
            {
                for (int countX_off = 0; countX_off < rowDataPastTrain.size(); countX_off++)
                {
                    auto ix = rowDataPastTrain[countX_off] & 511;              // 0b0000'0001'1111'1111;            // get the index
                    auto valueX = (rowDataPastTrain[countX_off] & 65024) >> 9; // & 0b1111'1110'0000'0000) >> 9; // get the value

                    if (countY == 0)
                    {
                        // only run though this once: i.e., first iteration of outer loop, maybe move this into the row Data assembly?
                        // std::cout << "s_off add" << static_cast<unsigned int>(valueX);
                        s_off_out[binNr * num_lit_frames + ix] += static_cast<unsigned int>(valueX);
                    }
                    /////
                    // std::cout << "ttc off add" << static_cast<unsigned int>(valueX * valueY);
                    ttc_off_out[(ix + num_lit_frames * iy) + ttc_off_dimension * binNr] += valueX * valueY;
                }
            }
            
        }

        photonCount[0] += num_lit_frames - rowData.size();
        }

    };
    for (std::size_t binNr = 0; binNr< numBins; binNr++)
    {
        auto this_photon_count = photonCountPerBin.get() + binNr*photonCountSize;
        pool.submit_detach(   
            do_ttcf_for_bin,
            binNr, 
            this_photon_count);
    }

    pool.wait_for_tasks();
    
    
    // sum up photon count
    for (std::size_t binNr = 0; binNr< numBins; binNr++)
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

    //std::cout << "c++ liframes ";
    //for (int i = 0; i<numBunches; i++)
    //{
    //    std::cout << " " << litFrames[i];
    //}
    //std::cout << "\n";
    const auto num_rows_to_read = static_cast<int>(std::floor(static_cast<float>(numBunches)*0.5f));

    const auto numBunches_out = litFrames[numBunches-1]+1;
    
    //std::cout << "C++ numbunches " << numBunches << "\n";
    //std::cout << "C++ numbunches out " << numBunches_out << "\n";
//
    //std::cout << "C++ numbins " << numBins << "\n";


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



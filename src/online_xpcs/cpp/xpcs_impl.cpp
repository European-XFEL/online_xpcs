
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
    
    // static tf::Executor executor(32); // can be changed
    std::cout << "threadpool...\n";
    
    static task_thread_pool::task_thread_pool pool{32};

    std::cout << "transposing...\n";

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
    constexpr uint16_t INVALID_ROW_MIN = 65534;
    constexpr uint16_t INVALID_ROW_MAX = 65533;
    constexpr uint16_t INVALID_ROW_MASKED = 65532;
    constexpr uint16_t INVALID_ROW = 65531;
    
    
    const std::int32_t imageOutDim = (num_lit_frames * (num_lit_frames + 1)) >> 1; // dimension of the TTCF autocorrelation
    const std::int32_t ttc_off_dimension = num_lit_frames * num_lit_frames; // dimension of the TTCF off correlation

/*
    t1 = high_resolution_clock::now();

    // divide row nr up by bin!
    // then need to assemble individual photonCount
    // count_out[binNr]   count out is laready per bin
    // PhotonCountPerBunchPerQbin  is already per bin also 
    // s_out also has a bin dimension
    for (std::size_t rowNr = 0; rowNr < sparseDataShape.fastDim; rowNr++)
    {
        // if the pixel is masked or not in any q bin, ignore this pixel
        auto binNr = qbin[rowNr];
        if (binNr < 0)
        {
            continue;
        }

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
                case INVALID_ROW_MASKED:
                    // std::cout << "INVALID MASKED ROW found  " << rowNr <<  "\n";
                    photonCount[15] += 1;
                    break;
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
            // get the index
            auto iy = rowData[countY] & 511; // 0b0000'0001'1111'1111;
            // get the value
            auto valueY = (rowData[countY] & 65024) >> 9; // 0b1111'1110'0000'0000) >> 9;

            auto joPhotonCountIndex = binNr * (numBunches * 4) + iy * 4;
            // photon statistics
            if (valueY < 10)
            {
                if (valueY < 4)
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
            s_out[binNr * numBunches + iy] += static_cast<unsigned int>(valueY);

            // why do we compuite the digonal?
            ttc_out[(iy + numBunches * iy - offset) + imageOutDim * binNr] += valueY * valueY;

            for (int countX = countY + 1; countX < rowData.size(); countX++)
            {
                auto ix = rowData[countX] & 511;              // 0b0000'0001'1111'1111;            // get the index
                auto valueX = (rowData[countX] & 65024) >> 9; // & 0b1111'1110'0000'0000) >> 9; // get the value

                ttc_out[(ix + numBunches * iy - offset) + imageOutDim * binNr] += valueX * valueY;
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
                        s_off_out[binNr * numBunches + ix] += static_cast<unsigned int>(valueX);
                    }
                    /////
                    // std::cout << "ttc off add" << static_cast<unsigned int>(valueX * valueY);
                    ttc_off_out[(ix + numBunches * iy) + ttc_off_dimension * binNr] += valueX * valueY;
                }
            }
        }
        photonCount[0] += numBunches - rowData.size();
    }

    t2 = high_resolution_clock::now();
    timing[1] = static_cast<float>(duration_cast<microseconds>(t2 - t1).count());
    */
    t1 = high_resolution_clock::now();

    // divide row nr up by bin!
    // then need to assemble individual photonCount
    // count_out[binNr]   count out is laready per bin
    // PhotonCountPerBunchPerQbin  is already per bin also 
    // s_out also has a bin dimension

    auto photonCountPerBin = std::make_unique<unsigned int[]>(photonCountSize*numBins);

    auto do_ttcf_for_bin = [num_lit_frames, ttc_off_dimension, ttc_off_out, s_off_out, imageOutDim, ttc_out, s_out, PhotonCountPerBunchPerQbin, count_out, memoryForSparsePrevTrain, doOffCorrelation, qbin_list, numBunches, memoryForSparse_out, sparseDataShape](std::size_t binNr, unsigned int* photonCount)
    {
        const auto num_pixel = qbin_list[binNr*(512*128+1)];

        std::vector<std::uint16_t> rowData{static_cast<std::size_t>(num_lit_frames)};
        std::vector<std::uint16_t> rowDataPastTrain{static_cast<std::size_t>(num_lit_frames)};

        for (std::size_t pixelNr = 0; pixelNr<num_pixel; pixelNr++)
        {
            const std::size_t rowNr = qbin_list[binNr*(512*128+1) + 1 + pixelNr];
                // if the pixel is masked or not in any q bin, ignore this pixel
        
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
            // get the index
            auto iy = rowData[countY] & 511; // 0b0000'0001'1111'1111;
            // get the value
            auto valueY = (rowData[countY] & 65024) >> 9; // 0b1111'1110'0000'0000) >> 9;

            auto joPhotonCountIndex = binNr * (num_lit_frames * 4) + iy * 4;
            // photon statistics
            if (valueY < 10)
            {
                if (valueY < 4)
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
    
    std::cout << "threadpool...finished TTCF\n";
    
    // sum up photon count
    for (std::size_t binNr = 0; binNr< numBins; binNr++)
    {
        auto this_photon_count = photonCountPerBin.get() + binNr*photonCountSize;
        for (std::size_t idx = 0; idx < photonCountSize; idx++)
        {
            photonCount[idx] += this_photon_count[idx];
        }
    }
    
    std::cout << "threadpool...finished summing photon count\n";
    
    t2 = high_resolution_clock::now();
    timing[2] = static_cast<float>(duration_cast<microseconds>(t2 - t1).count());

    std::cout << "all done \n";
    
}



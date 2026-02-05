#include <cstdint>
#include <task_thread_pool.hpp>
#include <iostream>
// void computeXPCS(float* panelData, float photonEnergy, std::int8_t* qbin, std::uint32_t* ttc_out)
// void computeXPCS(float* panelData, float photonEnergy, signed char* qbin, unsigned int* ttc_out)
// void computeXPCS(float* panelData, float photonEnergy, float* qbin, float* ttc_out)
// void computeXPCS(float* panelData, short numBunches, float photonEnergy, std::int8_t* qbin, unsigned int* ttc_out);
// void computeXPCS_naiv(float* panelData, short numBunches, float photonEnergy, std::int8_t* qbin, unsigned int* ttc_out);
// void computeXPCS_naiv_transposed(float* panelData, short numBunches, float photonEnergy, std::int8_t* qbin, unsigned int* ttc_out);
// void computeXPCS_naiv_transposed_with_vector(float* panelData, short numBunches, float photonEnergy, std::int8_t* qbin, unsigned int* ttc_out);
// void computeXPCS_transposed_with_photonization_no_leftover(float* panelData, short numBunches, float photonEnergy, std::int8_t* qbin, unsigned int* ttc_out);
// void computeXPCS_transposed_with_photonization_no_leftover_fastDim(float* panelData, short numBunches, float photonEnergy, std::int8_t* qbin, unsigned int* ttc_out);

void hello_world_cpp();

void computeXPCS_transposed_with_photonization_no_leftover_fastDim(float *panelData, short numBunches, float photonEnergy, std::int8_t *qbin, unsigned int *ttc_out, unsigned int *s_out, unsigned int *count_out, unsigned int *photonCount, short numPhotonsCount);
void computeXPCS_transposed_with_photonization_no_leftover_fastDim_halfttcmem(float *panelData, short numBunches, float photonEnergy, std::int8_t *qbin, unsigned int *ttc_out, unsigned int *s_out, unsigned int *count_out, unsigned int *photonCount, short numPhotonsCount);
void computeXPCS_transposed_with_photonization_no_leftover_fastDim_halfttcmem_photonHist(
    float *panelData,
    short numBunches,
    float photonEnergy,
    std::int8_t *qbin,
    unsigned int *ttc_out,
    unsigned int *s_out,
    unsigned int *count_out,
    unsigned int *photonCount,
    short numPhotonsCount);

void computeXPCS_transposed_with_photonization_no_leftover_fastDim_halfttcmem_photonHist_clean(
    float *panelData,
    short numBunches,
    float photonEnergy,
    std::int8_t *qbin,
    unsigned int *ttc_out,
    unsigned int *s_out,
    unsigned int *count_out,
    unsigned int *photonCount,
    short numPhotonsCount,
    std::uint16_t *memoryForSparse_out,
    std::uint16_t *memoryForSparsePrevTrain,
    int size,
    unsigned int *ttc_off_out,
    unsigned int *s_off_out);

void computeXPCS_transposed_with_photonization_no_leftover_fastDim_halfttcmem_photonHist_clean_JoPlot(
    float *panelData,
    short numBunches,
    float photonEnergy,
    std::int8_t *qbin,
    unsigned int *ttc_out,
    unsigned int *s_out,
    unsigned int *count_out,
    unsigned int *photonCount,
    unsigned int *PhotonCountPerBunchPerQbin, // has dimension  numBunches*numBins*3  (we count 1, 2 and 3 photons)
    short numPhotonsCount,
    std::uint16_t *memoryForSparse_out,
    bool doOffCorrelation,
    std::uint16_t *memoryForSparsePrevTrain,
    int size,
    unsigned int *ttc_off_out,
    unsigned int *s_off_out,
    float *timing);

void computeXPCS_accumulating_sum(
    float *panelData,
    short numBunches,
    float photonEnergy,
    std::int8_t *qbin,
    std::int8_t *qbin_adaptive_mask,
    std::int8_t numBins,
    unsigned int *ttc_out,
    unsigned int *s_out,
    unsigned int *count_out,
    unsigned int *photonCount,
    unsigned int *PhotonCountPerBunchPerQbin, // has dimension  numBunches*numBins*3  (we count 1, 2 and 3 photons)
    short numPhotonsCount,
    std::uint16_t *memoryForSparse_out,
    bool doOffCorrelation,
    std::uint16_t *memoryForSparsePrevTrain,
    int size,
    unsigned int *ttc_off_out,
    unsigned int *s_off_out,
    float *timing,
    std::uint16_t *image_sum,
    std::uint64_t *accumulating_sum,
    std::uint64_t *accumulating_nr_lit_bunch,
    std::int8_t *xValues, // x values for the fitting, a 64 x 1024 array that specifies which values to use
    std::int8_t *yValues, // y values for the fitting, a 64 x 1024 array that specifies which values to use
    float *visual_mask,
    float *visual_std_diff,
    float *visual_mask_data,
    float *visual_approx,
    bool single_image_masking,
    float single_image_masking_percentile,
    bool single_image_masking_log);

void computeXPCS_onlinemid(
    float *panelData,
    unsigned int *lit_frames,
    int num_lit_frames,
    short numBunches,
    float photonEnergy,
    std::int8_t *qbin,
    unsigned int *qbin_list,
    std::int8_t numBins,
    unsigned int *ttc_out,
    unsigned int *s_out,
    unsigned int *count_out,
    unsigned int *photonCount,
    unsigned int *PhotonCountPerBunchPerQbin, // has dimension  numBunches*numBins*3  (we count 1, 2 and 3 photons)
    short numPhotonsCount,
    std::uint16_t *memoryForSparse_out,
    bool doOffCorrelation,
    std::uint16_t *memoryForSparsePrevTrain,
    int size,
    unsigned int *ttc_off_out,
    unsigned int *s_off_out,
    float *timing);

void computeXPCS_int16_transposed_with_photonization_no_leftover_fastDim_halfttcmem_photonHist_clean_JoPlot(
    short *panelData, // std::int16_t
    short numBunches,
    float photonEnergy,
    std::int8_t *qbin,
    unsigned int *ttc_out,
    unsigned int *s_out,
    unsigned int *count_out,
    unsigned int *photonCount,
    unsigned int *PhotonCountPerBunchPerQbin, // has dimension  numBunches*numBins*3  (we count 1, 2 and 3 photons)
    short numPhotonsCount,
    std::uint16_t *memoryForSparse_out,
    bool doOffCorrelation,
    std::uint16_t *memoryForSparsePrevTrain,
    int size,
    unsigned int *ttc_off_out,
    unsigned int *s_off_out);

void computeXPCS_float_int16_transposed_with_photonization_no_leftover_fastDim_halfttcmem_photonHist_clean_JoPlot(
    float *panelData_float,
    short *panelData_short,
    short numBunches,
    float photonEnergy,
    std::int8_t *qbin,
    unsigned int *ttc_out,
    unsigned int *s_out,
    unsigned int *count_out,
    unsigned int *photonCount,
    unsigned int *PhotonCountPerBunchPerQbin, // has dimension  numBunches*numBins*3  (we count 1, 2 and 3 photons)
    short numPhotonsCount,
    std::uint16_t *memoryForSparse_out,
    bool doOffCorrelation,
    std::uint16_t *memoryForSparsePrevTrain,
    int size,
    unsigned int *ttc_off_out,
    unsigned int *s_off_out);

void computeXPCS_transposed_with_photonization_no_leftover_fastDim_halfttcmem_photonHist_clean_JoPlot_commonMode(
    float *panelData,
    short numBunches,
    float photonEnergy,
    float *commonModes,
    std::int8_t *qbin,
    unsigned int *ttc_out,
    unsigned int *s_out,
    unsigned int *count_out,
    unsigned int *photonCount,
    unsigned int *PhotonCountPerBunchPerQbin, // has dimension  numBunches*numBins*3  (we count 1, 2 and 3 photons)
    short numPhotonsCount,
    std::uint16_t *memoryForSparse_out,
    std::uint16_t *memoryForSparsePrevTrain,
    int size,
    unsigned int *ttc_off_out,
    unsigned int *s_off_out);

// void computeXPCS_transposed_with_photonization_no_leftover_fastDim_parallel_ttc(float *panelData, short numBunches, float photonEnergy, std::int8_t *qbin, short numBins, unsigned int *ttc_out, unsigned int *s_out, unsigned int *count_out);
// void computeXPCS_transposed_with_photonization_no_leftover_fastDim_parallel_ttc_nointerleave(float *panelData, short numBunches, float photonEnergy, std::int8_t *qbin, short numBins, unsigned int *ttc_out, unsigned int *s_out, unsigned int *count_out);
// void computeXPCS_transposed_with_photonization_no_leftover_fastDim_singleReadVec(float *panelData, short numBunches, float photonEnergy, std::int8_t *qbin, short numBins, unsigned int *ttc_out, unsigned int *s_out, unsigned int *count_out);

void compute_g2(float *ttc, short numBins, short numBunches, float *g2_out);
void compute_g2_halves(float *ttc, short numBins, short numBunches, float *g2_out, float *g2_out_first_half, float *g2_out_second_half);

struct SparseDataShape
{
    std::size_t fastDim;
    std::size_t outSlowDim;
    std::size_t numSlowBlocks;
};

struct sparseDataRepresentation
{
    std::uint16_t *memory{nullptr}; // this is the memory where the sparse data represenataion is stored.
    std::uint32_t memSize{0};

    // the memory has the following layout:
    //
    // _____________________  fast dimension of size (1 + numBunches), 1 value for a flag, the rest for the data
    // | FLAG for row #0 |
    // | FLAG for row #1 |
    // |
    // |
    // |
    // |
    // |
    // | number of pixel (slow scan x fast scan)
    // | (slow dimension)
    //
    //
    //

    sparseDataRepresentation(std::uint16_t *memPtr, std::uint32_t memSize) : memory(memPtr), memSize(memSize) {};

    template <typename T>
    void fill_memory_with_tranpose_photonize_sparsify(
        task_thread_pool::task_thread_pool &pool, // threadpool
        const T *panelData,                       // data of detector in units [keV] of shape < numBunches x slow scan dim x fast scan dim > Note Slow Scan Dim and Fast Scan Dim are hardcoded to be 512 x 128, i.e. for AGIPD
        std::uint16_t numBunches,                 // number of bunches
        std::uint16_t slowScanDim,                // slow scan dimension
        std::uint16_t fastScanDim,                // fast scan dimension
        float photonEnergy,                       // photon energy in [keV]
        std::int8_t *qbin,                        // bin mask data of shape <slow scan dim x fast scan dim> with value -1 (ignore) and 0... numBins -1
        std::uint32_t fastBlockSizeDim = 1024     // 2048; // 1024; // can be changed
    )
    {
        const std::size_t pixelDimension = slowScanDim * fastScanDim;

        // verify that the block size divides the pixel dimension without remaineder
        // because the job of transposing, photonizing and sparsifying will be divided up into job sizes that we assume
        // to exacly divide the number of available pixel.
        if (pixelDimension % fastBlockSizeDim != 0)
        {
            std::cout << "Error in sparseDataRepresentation:: slowScanDim*fastScanDim % fastBlockSizeDim != 0 " << slowScanDim * fastScanDim << " % " << fastBlockSizeDim << " = " << pixelDimension % fastBlockSizeDim << "\n";
            return;
        }

        // ensure that enough memory is available:
        if (memsize_needed(numBunches, pixelDimension) > memSize)
        {
            std::cout << " Error in sparseDataRepresentation:: memory size " << memSize << " is not large enough. should be at least   " << memsize_needed(numBunches, pixelDimension) << "\n";
            return;
        }

        std::size_t pixelDimStart{0};
        while (pixelDimStart < pixelDimension)
        {
            std::cout << "DEBUG: tranposing data for px " << pixelDimStart << " up to " << pixelDimStart + fastBlockSizeDim << " ) \n";
            // submit task to tranpse_photonoze and spartfy  data from

            pixelDimStart += fastBlockSizeDim;
        }
    }

private:
    template <typename T>
    void tranpose_photonize_sparsify(
        const T *data,       // ptr to the data from where to read
        std::size_t slowDim, // size of the data we read from slow dim
        std::size_t fastDim, // size of the data fast Dim,
        float photonEnergy,
        std::int8_t *qbin,
        std::uint16_t *output_mem)
    {
    }

    // C++20 make_unique_for_overwrite
    template <class T>
        requires(!std::is_array_v<T>)
    std::shared_ptr<T> make_shared_for_overwrite()
    {
        return std::shared_ptr<T>(new T);
    }

    template <class T>
        requires std::is_unbounded_array_v<T>
    std::shared_ptr<T> make_shared_for_overwrite(std::size_t n)
    {
        return std::shared_ptr<T>(new std::remove_extent_t<T>[n]);
    }

    template <class T, class... Args>
        requires std::is_bounded_array_v<T>
    void make_shared_for_overwrite(Args &&...) = delete;

    inline constexpr std::size_t memsize_needed(std::size_t numBunches,    // number of bunches
                                                std::size_t pixelDimension // slow scan dimension
    ) const
    {
        return (1 + numBunches) * pixelDimension;
    };
};

template <typename T>
SparseDataShape tranposePhotonizeSparsify(
    task_thread_pool::task_thread_pool &pool, // threadpool
    const T *panelData,                       // data of detector in units [keV] of shape < numBunches x slow scan dim x fast scan dim > Note Slow Scan Dim and Fast Scan Dim are hardcoded to be 512 x 128, i.e. for AGIPD
    short numBunches,                         // number of bunches
    std::uint16_t *memoryForSparse,           // the memory where to put the sparsified data
    int size,                                 // size of the memort for sparse, this is checked with a hardcoded expected size.
    float photonEnergy,                       // photon energy in [keV]
    std::int8_t *qbin                         // bin mask data of shape <slow scan dim x fast scan dim> with value -1 (ignore) and 0... numBins -1
) {};

template <typename T>
SparseDataShape tranposePhotonizeSparsify(
    task_thread_pool::task_thread_pool &pool, // threadpool
    const T *panelData,                       // data of detector in units [keV] of shape < numBunches x slow scan dim x fast scan dim > Note Slow Scan Dim and Fast Scan Dim are hardcoded to be 512 x 128, i.e. for AGIPD
    short numBunches,                         // number of bunches
    std::uint16_t *memoryForSparse,           // the memory where to put the sparsified data
    int size,                                 // size of the memort for sparse, this is checked with a hardcoded expected size.
    float photonEnergy,                       // photon energy in [keV]
    std::int8_t *qbin,                        // bin mask data of shape <slow scan dim x fast scan dim> with value -1 (ignore) and 0... numBins -1
    unsigned int *lit_frames,
    int num_lit_frames)
{
    if constexpr (std::is_same_v<float, T>)
    {
        // std::cout << "FLOAT IN CPP\n";
    }
    if constexpr (std::is_same_v<std::int16_t, T>)
    {
        // std::cout << "std::int16_t IN CPP\n";
    }

#if PRINT
    auto t1 = high_resolution_clock::now();
#endif

    constexpr std::uint32_t fastBlockSizeDim = 2048;   // 2048; // 1024; // can be changed
    const std::uint32_t slowBlockSizeDim = numBunches; // can be changed

    constexpr std::size_t fastDim = 128 * 512;
    const std::size_t slowDim = numBunches;

    const std::int32_t numSlowBlocks = numBunches / slowBlockSizeDim + 1;

    const std::size_t outSlowDim = 1 + numBunches + numSlowBlocks;

    //  [  binNr  numElements numBunches ]
    //  bitpack uint16_t: value (7 bits), index (9 bits)
    //  1 extra for qbin
    //  1 uint16_t for each SlowBlocks that we need to keep track of the number of elements in it.
    //    this uint16_t will be set to 65535 in order to invalidate it
    constexpr std::uint16_t INVALID_ROW = 65532;
    constexpr std::uint16_t INVALID_ROW_NAN = 65535;
    constexpr std::uint16_t INVALID_ROW_MIN = 65534;
    constexpr std::uint16_t INVALID_ROW_MAX = 65533;

    if (size != fastDim * (1 + numBunches + numSlowBlocks))
    {
        std::cout << "ERROR: memory for sparse data has size " << size << " but " << fastDim * (1 + numBunches + numSlowBlocks) << " is needed!\n";
        return SparseDataShape{0, 0, 0};
    }

    // const std::size_t sparseSize = fastDim * (1 + numBunches + numSlowBlocks);
    //  this memory comes from outside!!!! ensure that it has the correct size!!
    // auto sparse_after_transpose = std::unique_ptr<std::uint16_t[]>(new std::uint16_t[sparseSize]);

    const T *in_ptr = panelData;
    std::uint16_t *out_ptr = memoryForSparse;

    // for photonization
    float halfPhoton = photonEnergy * 0.5f;
    T negativeCutoff;
    T positiveCutoff;

    if constexpr (std::is_same_v<float, T>)
    {
        negativeCutoff = photonEnergy * -1.5f;
        positiveCutoff = photonEnergy * 50.5f;
    }
    if constexpr (std::is_same_v<std::int16_t, T>)
    {
        negativeCutoff = -1;
        positiveCutoff = 50;
    }

    // add regular patches
    std::size_t fastBlockPos = 0;
    std::size_t slowBlockPos = 0;
    std::size_t fastBlockNum = 0;
    std::size_t slowBlockNum = 0;

    // std::cout << "step 1\n";
    // tf::Taskflow taskflow;

    // t1 = high_resolution_clock::now();
    // auto sparse_after_transpose = std::unique_ptr<std::uint16_t[]>(new std::uint16_t[32*numPhotonsCount]);
    if (slowDim >= slowBlockSizeDim && fastDim >= fastBlockSizeDim)
    {

        while (slowBlockPos + slowBlockSizeDim <= slowDim)
        {
            fastBlockPos = 0;
            fastBlockNum = 0;
            while (fastBlockPos + fastBlockSizeDim <= fastDim)
            {
                pool.submit_detach(
                    [num_lit_frames, lit_frames, in_ptr, out_ptr, qbin, fastBlockSizeDim, slowBlockSizeDim, fastBlockPos, slowBlockPos, fastDim, slowDim, slowBlockNum, fastBlockNum, numBunches, outSlowDim, halfPhoton, negativeCutoff, positiveCutoff, photonEnergy, INVALID_ROW, INVALID_ROW_MAX, INVALID_ROW_MIN, INVALID_ROW_NAN]()
                    {
                        std::size_t current_lit_frames_num = 0;
                        float _halfPhoton = halfPhoton;
                        for (std::size_t slow = 0; slow < slowBlockSizeDim; slow++)
                        {
                            if (current_lit_frames_num == num_lit_frames)
                            {
                                // if(fastBlockNum==0)
                                // {
                                //    std::cout << "slow = " << slow << " exceeded num_lit_frames " << num_lit_frames << "\n";
                                // }
                                break;
                            }
                            if (slow != lit_frames[current_lit_frames_num])
                            {
                                // if(fastBlockNum==0)
                                //{

                                //    std::cout << "slow dim " << slow << " does not match currently lit frame" << lit_frames[current_lit_frames_num] << "\n";
                                //}
                                continue;
                            }
                            //if (fastBlockNum == 0)
                            //{

                            //    // std::cout << "slow dim " << slow << " is lit!\n";
                            //}
                            for (std::size_t fast = 0; fast < fastBlockSizeDim; fast++)
                            {

                                // if the bin Nr is -2 (pixel is statically masked or not in any q bin, ship)
                                auto binNr = qbin[fastBlockPos + fast];
                                if (binNr < 0)
                                {
                                    continue;
                                }

                                //  only do this for slow==0:
                                //  set size of this row to 0;
                                auto rowStart = (fastBlockPos + fast) * outSlowDim + 1;
                                auto slowBlockStart = rowStart + slowBlockNum * (numBunches + 1);
                                if (current_lit_frames_num == 0)
                                {
                                    out_ptr[slowBlockStart] = 0;
                                }
                                else if (out_ptr[slowBlockStart] > INVALID_ROW)
                                {
                                    // invaluid row found
                                    continue;
                                }
                                // get the value at the given position
                                T value = in_ptr[fastBlockPos + slowBlockPos * fastDim + fast + slow * fastDim];

                                // values that get rounded to -2 photons or below are treated as NaNs: we invalidate the entire row
                                // values that are above positive cutoff (50 or more photons) are treated as NaNs: we invalidate the entire row

                                if constexpr (std::is_same_v<float, T>)
                                {
                                    if (!std::isfinite(value))
                                    {
                                        // invalidate row for this block
                                        out_ptr[slowBlockStart] = INVALID_ROW_NAN;
                                        continue;
                                    }
                                }

                                if (value < negativeCutoff)
                                {
                                    // invalidate row for this block
                                    out_ptr[slowBlockStart] = INVALID_ROW_MIN;
                                    continue;
                                }
                                if (value > positiveCutoff)
                                {
                                    //  invalidate row for this block
                                    out_ptr[slowBlockStart] = INVALID_ROW_MAX;
                                    continue;
                                }

                                if constexpr (std::is_same_v<float, T>)
                                {

                                    _halfPhoton = photonEnergy * 0.5f;

                                    // values that get rounded to -1 or 0 count as 0
                                    if (value < _halfPhoton)
                                    {
                                        //  do nothing
                                        continue;
                                    }

                                    for (std::uint16_t uintValue = 1; uintValue < 50; uintValue++)
                                    {
                                        _halfPhoton += photonEnergy;
                                        if (value < _halfPhoton)
                                        {
                                            // pixel number in the row
                                            const std::uint16_t pos = static_cast<std::uint16_t>(current_lit_frames_num);
                                            const std::uint16_t bitpackedValues = (uintValue << 9) | (pos);

                                            // std::cout << "ROW " << fastBlockPos + fast << "  COLUMN  " << pos << " value " << uintValue << "\n";

                                            // increment the size of the vector and get the size back
                                            std::uint16_t idx = (++out_ptr[slowBlockStart]);
                                            // and store the bt packed value in this position
                                            out_ptr[slowBlockStart + idx] = bitpackedValues;
                                            break;
                                        }
                                    }
                                }
                                if constexpr (std::is_same_v<std::int16_t, T>)
                                {
                                    const std::uint16_t pos = static_cast<std::uint16_t>(current_lit_frames_num);
                                    if (value == -1)
                                    {
                                        value = 0;
                                    }
                                    const std::uint16_t bitpackedValues = (static_cast<std::uint16_t>(value) << 9) | (pos);

                                    // increment the size of the vector and get the size back
                                    std::uint16_t idx = (++out_ptr[slowBlockStart]);
                                    // and store the bt packed value in this position
                                    out_ptr[slowBlockStart + idx] = bitpackedValues;
                                    break;
                                }
                            }
                            current_lit_frames_num += 1;
                        }
                    });
                fastBlockPos += fastBlockSizeDim;
                fastBlockNum += 1;
            }

            slowBlockPos += slowBlockSizeDim;
            slowBlockNum += 1;
        }
    }

    std::size_t fastEnd = fastBlockPos;
    std::size_t slowEnd = slowBlockPos;

    std::size_t fastLeftover = fastDim - fastEnd;
    std::size_t slowLeftover = slowDim - slowEnd;

    // check for leftovers
    if (fastLeftover != 0 && slowDim >= slowBlockSizeDim)
    {
        std::cout << "leftover fast\n";
        slowBlockPos = 0;
        slowBlockNum = 0;
        while (slowBlockPos + slowBlockSizeDim <= slowDim)
        {
            pool.submit_detach(
                [in_ptr, out_ptr, fastLeftover, slowBlockSizeDim, fastEnd, slowBlockPos, fastDim, slowDim]()
                {
                    for (std::size_t fast = 0; fast < fastLeftover; fast++)
                    {
                        for (std::size_t slow = 0; slow < slowBlockSizeDim; slow++)
                        {
                            out_ptr[slowBlockPos + fastEnd * slowDim + slow + fast * slowDim] = in_ptr[fastEnd + slowBlockPos * fastDim + fast + slow * fastDim];
                        }
                    }
                });
            slowBlockPos += slowBlockSizeDim;
            slowBlockNum += 1;
        }

        slowBlockPos += slowBlockSizeDim;
        slowBlockNum += 1;
    }

    // check for leftovers
    if (slowLeftover != 0 && fastDim >= fastBlockSizeDim)
    {
        std::cout << "leftover slow\n";
        fastBlockPos = 0;
        fastBlockNum = 0;
        while (fastBlockPos + fastBlockSizeDim < fastDim)
        {
            pool.submit_detach(
                [in_ptr, out_ptr, fastBlockSizeDim, slowLeftover, fastBlockPos, slowEnd, fastDim, slowDim]()
                {
                    for (std::size_t fast = 0; fast < fastBlockSizeDim; fast++)
                    {
                        for (std::size_t slow = 0; slow < slowLeftover; slow++)
                        {
                            out_ptr[slowEnd + fastBlockPos * slowDim + slow + fast * slowDim] = in_ptr[fastBlockPos + slowEnd * fastDim + fast + slow * fastDim];
                        }
                    }
                });
            fastBlockPos += fastBlockSizeDim;
            fastBlockNum += 1;
        }

        fastBlockPos += fastBlockSizeDim;
        fastBlockNum += 1;
    }

    if (slowLeftover != 0 && fastLeftover != 0)
    {
        std::cout << "leftover croner\n";
        pool.submit_detach(
            [in_ptr, out_ptr, fastLeftover, slowLeftover, fastEnd, slowEnd, fastDim, slowDim]()
            {
                for (std::size_t fast = 0; fast < fastLeftover; fast++)
                {
                    for (std::size_t slow = 0; slow < slowLeftover; slow++)
                    {
                        out_ptr[slowEnd + fastEnd * slowDim + slow + fast * slowDim] = in_ptr[fastEnd + slowEnd * fastDim + fast + slow * fastDim];
                    }
                }
            });
    }

    pool.wait_for_tasks();

#if PRINT
    t2 = high_resolution_clock::now();
    auto us_int_transposing = static_cast<std::int64_t>(duration_cast<microseconds>(t2 - t1).count());
    std::cout << "transposing and photonizing us:" << us_int_transposing << "\n";

    t1 = high_resolution_clock::now();
#endif

    return SparseDataShape{fastDim, outSlowDim, slowBlockNum};
}

template <typename T>
SparseDataShape tranposePhotonizeSparsify(
    task_thread_pool::task_thread_pool &pool,
    const T *panelData,
    short numBunches,
    std::uint16_t *memoryForSparse,
    int size,
    float photonEnergy,
    std::int8_t *qbin,
    std::uint16_t *image_sum,
    std::uint64_t *accumulating_sum,
    std::uint64_t *accumulating_nr_lit_bunch)
{
    if constexpr (std::is_same_v<float, T>)
    {
        // std::cout << "FLOAT IN CPP\n";
    }
    if constexpr (std::is_same_v<std::int16_t, T>)
    {
        // std::cout << "std::int16_t IN CPP\n";
    }

#if PRINT
    auto t1 = high_resolution_clock::now();
#endif

    constexpr std::uint32_t fastBlockSizeDim = 2048;   // 2048; // 1024; // can be changed
    const std::uint32_t slowBlockSizeDim = numBunches; // can be changed

    constexpr std::size_t fastDim = 128 * 512;
    const std::size_t slowDim = numBunches;

    const std::int32_t numSlowBlocks = numBunches / slowBlockSizeDim + 1;

    const std::size_t outSlowDim = 1 + numBunches + numSlowBlocks;

    //  [  binNr  numElements numBunches ]
    //  bitpack uint16_t: value (7 bits), index (9 bits)
    //  1 extra for qbin
    //  1 uint16_t for each SlowBlocks that we need to keep track of the number of elements in it.
    //    this uint16_t will be set to 65535 in order to invalidate it
    constexpr std::uint16_t INVALID_ROW = 65531;
    constexpr std::uint16_t INVALID_ROW_NAN = 65535;
    constexpr std::uint16_t INVALID_ROW_MIN = 65534;
    constexpr std::uint16_t INVALID_ROW_MAX = 65533;
    constexpr std::uint16_t INVALID_MASKED = 65532;
    constexpr std::uint16_t DONT_USE_IN_SINGLE_IMAGE_MASK = 0; // 32768;

    if (size != fastDim * (1 + numBunches + numSlowBlocks))
    {
        std::cout << "ERROR: memory for sparse data has size " << size << " but " << fastDim * (1 + numBunches + numSlowBlocks) << " is needed!\n";
        return SparseDataShape{0, 0, 0};
    }

    // const std::size_t sparseSize = fastDim * (1 + numBunches + numSlowBlocks);
    //  this memory comes from outside!!!! ensure that it has the correct size!!
    // auto sparse_after_transpose = std::unique_ptr<std::uint16_t[]>(new std::uint16_t[sparseSize]);

    const T *in_ptr = panelData;
    std::uint16_t *out_ptr = memoryForSparse;

    // for photonization
    float halfPhoton = photonEnergy * 0.5f;
    T negativeCutoff;
    T positiveCutoff;

    if constexpr (std::is_same_v<float, T>)
    {
        negativeCutoff = photonEnergy * -1.5f;
        positiveCutoff = photonEnergy * 50.5f;
    }
    if constexpr (std::is_same_v<std::int16_t, T>)
    {
        negativeCutoff = -1;
        positiveCutoff = 50;
    }

    // add regular patches
    std::size_t fastBlockPos = 0;
    std::size_t slowBlockPos = 0;
    std::size_t fastBlockNum = 0;
    std::size_t slowBlockNum = 0;

    // std::cout << "step 1\n";
    // tf::Taskflow taskflow;

    // t1 = high_resolution_clock::now();
    // auto sparse_after_transpose = std::unique_ptr<std::uint16_t[]>(new std::uint16_t[32*numPhotonsCount]);
    if (slowDim >= slowBlockSizeDim && fastDim >= fastBlockSizeDim)
    {

        while (slowBlockPos + slowBlockSizeDim <= slowDim)
        {
            fastBlockPos = 0;
            fastBlockNum = 0;
            while (fastBlockPos + fastBlockSizeDim <= fastDim)
            {
                pool.submit_detach(
                    [in_ptr, out_ptr, qbin, fastBlockSizeDim, slowBlockSizeDim, fastBlockPos, slowBlockPos, fastDim, slowDim, slowBlockNum, fastBlockNum, numBunches, outSlowDim, halfPhoton, negativeCutoff, positiveCutoff, photonEnergy, INVALID_ROW, INVALID_ROW_MAX, INVALID_ROW_MIN, INVALID_ROW_NAN, image_sum, accumulating_sum, accumulating_nr_lit_bunch]()
                    {
                        float _halfPhoton = halfPhoton;
                        for (std::size_t slow = 0; slow < slowBlockSizeDim; slow++)
                        {

                            for (std::size_t fast = 0; fast < fastBlockSizeDim; fast++)
                            {

                                // if the bin Nr is -2 (pixel is statically masked or not in any q bin, ship)
                                auto binNr = qbin[fastBlockPos + fast];
                                if (binNr < 0)
                                {
                                    continue;
                                }

                                //  only do this for slow==0:
                                //  set size of this row to 0;
                                auto rowStart = (fastBlockPos + fast) * outSlowDim + 1;
                                auto slowBlockStart = rowStart + slowBlockNum * (numBunches + 1);
                                if (slow == 0)
                                {
                                    out_ptr[slowBlockStart] = 0;
                                }
                                else if (out_ptr[slowBlockStart] > INVALID_ROW)
                                {
                                    // invaluid row found
                                    continue;
                                }
                                // get the value at the given position
                                T value = in_ptr[fastBlockPos + slowBlockPos * fastDim + fast + slow * fastDim];

                                // values that get rounded to -2 photons or below are treated as NaNs: we invalidate the entire row
                                // values that are above positive cutoff (50 or more photons) are treated as NaNs: we invalidate the entire row

                                if constexpr (std::is_same_v<float, T>)
                                {
                                    if (!std::isfinite(value))
                                    {
                                        // invalidate row for this block
                                        out_ptr[slowBlockStart] = INVALID_ROW_NAN;
                                        image_sum[fastBlockPos + fast] = DONT_USE_IN_SINGLE_IMAGE_MASK;
                                        // accumulating_sum[fastBlockPos + fast] += 64*numBunches;
                                        // accumulating_nr_lit_bunch[fastBlockPos + fast] += 64*numBunches;
                                        continue;
                                    }
                                }

                                if (value < negativeCutoff)
                                {
                                    // invalidate row for this block
                                    out_ptr[slowBlockStart] = INVALID_ROW_MIN;
                                    image_sum[fastBlockPos + fast] = DONT_USE_IN_SINGLE_IMAGE_MASK;

                                    // accumulating_sum[fastBlockPos + fast] += 64*numBunches;
                                    // accumulating_nr_lit_bunch[fastBlockPos + fast] += 64*numBunches;
                                    continue;
                                }
                                if (value > positiveCutoff)
                                {
                                    //  invalidate row for this block
                                    out_ptr[slowBlockStart] = INVALID_ROW_MAX;
                                    image_sum[fastBlockPos + fast] = DONT_USE_IN_SINGLE_IMAGE_MASK;
                                    // accumulating_sum[fastBlockPos + fast] += 64*numBunches;
                                    // accumulating_nr_lit_bunch[fastBlockPos + fast] += 64*numBunches;
                                    continue;
                                }

                                if constexpr (std::is_same_v<float, T>)
                                {

                                    _halfPhoton = photonEnergy * 0.5f;

                                    // values that get rounded to -1 or 0 count as 0
                                    if (value < _halfPhoton)
                                    {
                                        //  do nothing
                                        continue;
                                    }

                                    for (std::uint16_t uintValue = 1; uintValue < 50; uintValue++)
                                    {
                                        _halfPhoton += photonEnergy;
                                        if (value < _halfPhoton)
                                        {
                                            // pixel number in the row
                                            const std::uint16_t pos = static_cast<std::uint16_t>(slowBlockPos + slow);
                                            const std::uint16_t bitpackedValues = (uintValue << 9) | (pos);
                                            image_sum[fastBlockPos + fast] += static_cast<std::uint16_t>(uintValue);
                                            accumulating_sum[fastBlockPos + fast] += static_cast<std::uint64_t>(uintValue);
                                            // accumulating_nr_lit_bunch[fastBlockPos + fast] += 1;
                                            //  std::cout << "ROW " << fastBlockPos + fast << "  COLUMN  " << pos << " value " << uintValue << "\n";

                                            // increment the size of the vector and get the size back
                                            std::uint16_t idx = (++out_ptr[slowBlockStart]);
                                            // and store the bt packed value in this position
                                            out_ptr[slowBlockStart + idx] = bitpackedValues;
                                            break;
                                        }
                                    }
                                }
                                if constexpr (std::is_same_v<std::int16_t, T>)
                                {
                                    const std::uint16_t pos = static_cast<std::uint16_t>(slowBlockPos + slow);
                                    if (value == -1)
                                    {
                                        value = 0;
                                    }
                                    const std::uint16_t bitpackedValues = (static_cast<std::uint16_t>(value) << 9) | (pos);

                                    // increment the size of the vector and get the size back
                                    std::uint16_t idx = (++out_ptr[slowBlockStart]);
                                    // and store the bt packed value in this position
                                    out_ptr[slowBlockStart + idx] = bitpackedValues;
                                    break;
                                }
                            }
                        }
                    });
                fastBlockPos += fastBlockSizeDim;
                fastBlockNum += 1;
            }

            slowBlockPos += slowBlockSizeDim;
            slowBlockNum += 1;
        }
    }

    std::size_t fastEnd = fastBlockPos;
    std::size_t slowEnd = slowBlockPos;

    std::size_t fastLeftover = fastDim - fastEnd;
    std::size_t slowLeftover = slowDim - slowEnd;

    // check for leftovers
    if (fastLeftover != 0 && slowDim >= slowBlockSizeDim)
    {
        std::cout << "leftover fast\n";
        slowBlockPos = 0;
        slowBlockNum = 0;
        while (slowBlockPos + slowBlockSizeDim <= slowDim)
        {
            pool.submit_detach(
                [in_ptr, out_ptr, fastLeftover, slowBlockSizeDim, fastEnd, slowBlockPos, fastDim, slowDim]()
                {
                    for (std::size_t fast = 0; fast < fastLeftover; fast++)
                    {
                        for (std::size_t slow = 0; slow < slowBlockSizeDim; slow++)
                        {
                            out_ptr[slowBlockPos + fastEnd * slowDim + slow + fast * slowDim] = in_ptr[fastEnd + slowBlockPos * fastDim + fast + slow * fastDim];
                        }
                    }
                });
            slowBlockPos += slowBlockSizeDim;
            slowBlockNum += 1;
        }

        slowBlockPos += slowBlockSizeDim;
        slowBlockNum += 1;
    }

    // check for leftovers
    if (slowLeftover != 0 && fastDim >= fastBlockSizeDim)
    {
        std::cout << "leftover slow\n";
        fastBlockPos = 0;
        fastBlockNum = 0;
        while (fastBlockPos + fastBlockSizeDim < fastDim)
        {
            pool.submit_detach(
                [in_ptr, out_ptr, fastBlockSizeDim, slowLeftover, fastBlockPos, slowEnd, fastDim, slowDim]()
                {
                    for (std::size_t fast = 0; fast < fastBlockSizeDim; fast++)
                    {
                        for (std::size_t slow = 0; slow < slowLeftover; slow++)
                        {
                            out_ptr[slowEnd + fastBlockPos * slowDim + slow + fast * slowDim] = in_ptr[fastBlockPos + slowEnd * fastDim + fast + slow * fastDim];
                        }
                    }
                });
            fastBlockPos += fastBlockSizeDim;
            fastBlockNum += 1;
        }

        fastBlockPos += fastBlockSizeDim;
        fastBlockNum += 1;
    }

    if (slowLeftover != 0 && fastLeftover != 0)
    {
        std::cout << "leftover croner\n";
        pool.submit_detach(
            [in_ptr, out_ptr, fastLeftover, slowLeftover, fastEnd, slowEnd, fastDim, slowDim]()
            {
                for (std::size_t fast = 0; fast < fastLeftover; fast++)
                {
                    for (std::size_t slow = 0; slow < slowLeftover; slow++)
                    {
                        out_ptr[slowEnd + fastEnd * slowDim + slow + fast * slowDim] = in_ptr[fastEnd + slowEnd * fastDim + fast + slow * fastDim];
                    }
                }
            });
    }

    pool.wait_for_tasks();

#if PRINT
    t2 = high_resolution_clock::now();
    auto us_int_transposing = static_cast<std::int64_t>(duration_cast<microseconds>(t2 - t1).count());
    std::cout << "transposing and photonizing us:" << us_int_transposing << "\n";

    t1 = high_resolution_clock::now();
#endif

    return SparseDataShape{fastDim, outSlowDim, slowBlockNum};
}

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


struct sortStruct {
    double vecData;
    int indxs;
};

int stretch2CornersFunc(double* x, double* y, int N,
                        char stretch2CornersOpt,
                        int* sample_inds, int sampleSize) {
    return 0;
}

int _partition( struct sortStruct dataVec[], int l, int r) {
   double pivot;
   int i, j;
   struct sortStruct t;

   pivot = dataVec[l].vecData;
   i = l; j = r+1;
   while(1)    {
        do ++i; while( dataVec[i].vecData <= pivot && i <= r );
        do --j; while( dataVec[j].vecData > pivot );
        if( i >= j ) break;
        t = dataVec[i];
        dataVec[i] = dataVec[j];
        dataVec[j] = t;
   }
   t = dataVec[l];
   dataVec[l] = dataVec[j];
   dataVec[j] = t;
   return j;
}

void quickSort( struct sortStruct dataVec[], int l, int r) {
   int j;
   if( l < r ) {
        j = _partition( dataVec, l, r);
        quickSort( dataVec, l, j-1);
        quickSort( dataVec, j+1, r);
   }
}


void TLS_AlgebraicPlaneFitting(double* x, double* y,
		double* z, double* mP, int N) {
    int i;
    double x_mean, y_mean, z_mean, x_x_sum, y_y_sum;
	double x_y_sum, x_z_sum, y_z_sum, a,b,c, D;

    x_mean = 0;
    y_mean = 0;
    z_mean = 0;
    x_x_sum = 0;
    y_y_sum = 0;
    x_y_sum = 0;
    x_z_sum = 0;
    y_z_sum = 0;
    for (i=0;i<N;i++) {
        x_mean += x[i];
        y_mean += y[i];
        z_mean += z[i];
    }          
    x_mean = x_mean/N;
    y_mean = y_mean/N;
    z_mean = z_mean/N;
    
    for (i=0;i<N;i++) {
        x_x_sum += (x[i] - x_mean) * (x[i] - x_mean);
        y_y_sum += (y[i] - y_mean) * (y[i] - y_mean);
        x_y_sum += (x[i] - x_mean) * (y[i] - y_mean);
        x_z_sum += (x[i] - x_mean) * (z[i] - z_mean);
        y_z_sum += (y[i] - y_mean) * (z[i] - z_mean);
    }
    D = x_x_sum*y_y_sum - x_y_sum * x_y_sum;
    std::cout << "D:" << D << "\n";
    std::cout << (y_y_sum * x_z_sum - x_y_sum * y_z_sum) << "\n";
    std::cout << (x_x_sum * y_z_sum - x_y_sum * x_z_sum) << "\n";
    std::cout << "a " << (y_y_sum * x_z_sum - x_y_sum * y_z_sum)/D << "\n";
    std::cout << "b " << (x_x_sum * y_z_sum - x_y_sum * x_z_sum)/D << "\n";
    //if(fabs(D)>0.00001) {
    if(fabs(D)>0.00001) {
        a = (y_y_sum * x_z_sum - x_y_sum * y_z_sum)/D;
        b = (x_x_sum * y_z_sum - x_y_sum * x_z_sum)/D;
    }
    else {
        a = 0;
        b = 0;
    }
    std::cout << "a set to " << a << "\n";
    std::cout << "b set to " << b << "\n";
    c = z_mean - a*x_mean - b*y_mean;
    mP[0] = a;
    mP[1] = b;
    mP[2] = c;
}

double MSSE(double* error, int vecLen, double MSSE_LAMBDA,
           int k, double minimumResidual) {
    
    int i;
    double estScale, cumulative_sum, cumulative_sum_perv;
    struct sortStruct* sortedSqError;

    if((vecLen < k) || (vecLen<=0))
        return(-1);
    
    sortedSqError =
    		(struct sortStruct*) malloc(vecLen * sizeof(struct sortStruct));
    for (i = 0; i < vecLen; i++) {
        sortedSqError[i].vecData  = error[i]*error[i];
        sortedSqError[i].indxs = i;
    }
    quickSort(sortedSqError,0,vecLen-1);
    
    i=0;
    cumulative_sum = 0;
    while( (i < vecLen) && ( (i<k) ||
    		(sortedSqError[i].vecData < minimumResidual*minimumResidual) ) ){
        cumulative_sum += sortedSqError[i].vecData;
        i++;
    }
    cumulative_sum_perv = cumulative_sum;
    while (i < vecLen){
                                              
        if ( MSSE_LAMBDA*MSSE_LAMBDA * cumulative_sum_perv <
        		(double)(i)*sortedSqError[i].vecData )
            break;
        cumulative_sum_perv = cumulative_sum;
        cumulative_sum += sortedSqError[i].vecData ;
        i++;
    }
    cumulative_sum_perv = cumulative_sum;
    //Officially i - rho, and rho = 1 mostly here
    estScale = fabs(sqrt(cumulative_sum_perv / (double)(i-1)));

    free(sortedSqError);
    return estScale;
}

void RobustAlgebraicPlaneFitting(double* x, double* y, double* z, 
                                 double* mP, double* mP_Init,
                                 int N, double likelyRatio,
								 double certainRatio,
                                 double MSSE_LAMBDA,
								 char stretch2CornersOpt,
                                 double minimumResidual,
								 char optIters) {
    double model[3];
    int i, iter, cnt;
    int sampleSize;
    int isStretchingPossible=0;
    double* residual;
    double* sample_x;
    double* sample_y;
    double* sample_z;
    int* sample_inds;
    struct sortStruct* errorVec;
    double* sortedX;
    double* sortedY;

    errorVec = (struct sortStruct*) malloc(N * sizeof(struct sortStruct));
    
    sortedX = (double*) malloc(N * sizeof(double));
    sortedY = (double*) malloc(N * sizeof(double));
    residual = (double*) malloc(N * sizeof(double));
    
    sampleSize = (int)(N*likelyRatio)- (int)(N*certainRatio);
    std::cout << "sample size " << sampleSize << "\n";
    sample_x = (double*) malloc(sampleSize * sizeof(double));
    sample_y = (double*) malloc(sampleSize * sizeof(double));
    sample_z = (double*) malloc(sampleSize * sizeof(double));
    sample_inds = (int*) malloc(sampleSize * sizeof(int));

    cnt = 0;
    for(i=(int)(N*certainRatio); i<(int)(N*likelyRatio); i++)
        sample_inds[cnt++] = i;
    
    model[0] = mP_Init[0];
    model[1] = mP_Init[1];
    model[2] = mP_Init[2];
    for(iter=0; iter<optIters; iter++) {
        
        for (i = 0; i < N; i++) {
            errorVec[i].vecData  =
            		fabs(z[i] - (model[0]*x[i] + model[1]*y[i] + model[2]));
            errorVec[i].indxs = i;
        }
        quickSort(errorVec,0,N-1);
        
  
//        if(stretch2CornersOpt>0) {
//            for(i=0; i<(int)(N*likelyRatio); i++) {
//                sortedX[i] = x[errorVec[i].indxs];
//                sortedY[i] = y[errorVec[i].indxs];
//            }
//            isStretchingPossible = stretch2CornersFunc(sortedX, sortedY,
//            		(int)(N*likelyRatio),
//					stretch2CornersOpt,
//					sample_inds,
//					sampleSize);
//            if(isStretchingPossible==0) {
//                cnt = 0;
//                for(i=(int)(N*certainRatio);
//                		i<(int)(N*likelyRatio);
//                		i++)
//                    sample_inds[cnt++] = i;
//            }
//        }

        for(i=0; i<sampleSize; i++) {
            sample_x[i] = x[errorVec[sample_inds[i]].indxs];
            sample_y[i] = y[errorVec[sample_inds[i]].indxs];
            sample_z[i] = z[errorVec[sample_inds[i]].indxs];
        }
        TLS_AlgebraicPlaneFitting(sample_x, sample_y,
        		sample_z, model, sampleSize);
    }

    mP[0] = model[0];
    mP[1] = model[1];
    mP[2] = model[2];
    
    for (i = 0; i < N; i++)
        residual[i]  = z[i] - (model[0]*x[i] + model[1]*y[i] + model[2]);
    
    mP[3] = MSSE(residual, N, MSSE_LAMBDA, (int)(N*likelyRatio), minimumResidual);

    free(residual);
    free(errorVec);
    free(sortedX);
    free(sortedY);
    free(sample_inds);
    free(sample_x);
    free(sample_y);
    free(sample_z);
}


struct alignas(64) RunningStats
{

    struct Stats
    {
        std::size_t numValues;
        std::size_t numNans;
        float mean;
        float std;
        float skew;
        float kurt;
    };

    std::size_t numValues{0};
    std::size_t numNans{0};
    float mean{0.0f};
    float m2{0.0f};
    float m3{0.0f};
    float m4{0.0f};

    // continue to compute
    void add(float value)
    {
        auto isFinite = std::isfinite(value);
        if (!isFinite)
        {
            numNans += 1;
            return;
        }
        float n1 = numValues;
        numValues += 1;
        auto delta = value - mean;
        auto delta_n = delta / static_cast<float>(numValues);
        auto delta_n2 = delta_n * delta_n;
        auto term1 = delta * delta_n * n1;

        mean += delta_n;
        m4 += term1 * delta_n2 * (numValues * numValues - 3 * numValues + 3) + 6 * delta_n2 * m2 - 4 * delta_n * m3;
        m3 += term1 * delta_n * (numValues - 2) - 3 * delta_n * m2;
        m2 += term1;
    }

    Stats getValue() const
    {
        Stats out{numValues, numNans, 0.0f, 0.0f, 0.0f, 0.0f};
        if (out.numValues == 0)
        {
            return out;
        }

        out.mean = mean;

        if (m2 == 0.0f)
        {
            return out;
        }

        float numValues_inv = 1 / static_cast<float>(numValues);
        out.std = m2 * numValues_inv;
        out.skew = sqrt(static_cast<float>(numValues)) * m3 / pow(m2, 1.5);
        out.kurt = static_cast<float>(numValues) * m4 / (m2 * m2) - 3.0f;

        return out;
    }
};

struct alignas(64) RunningMeanAndSTD
{

    struct Stats
    {
        float mean;
        float std;
    };

    std::size_t numValues{0};
    float mean{0.0f};
    float m2{0.0f};
    
    // continue to compute
    void add(float value)
    {
        float n1 = numValues;
        numValues += 1;
        float delta = value - mean;
        float delta_n = delta / static_cast<float>(numValues);
        float term1 = delta * delta_n * n1;

        mean += delta_n;
        m2 += term1;
    }

    Stats getValue() const
    {

        Stats out{0.0f, 0.0f};
        if (numValues == 0)
        {
            return out;
        }

        out.mean = mean;

        if (m2 == 0.0f)
        {
            return out;
        }

        float numValues_inv = 1 / static_cast<float>(numValues);
        out.std = m2 * numValues_inv;
        std::cout << "out stat mean, std = " << out.mean << " " << out.std << "\n";
        return out;
    }
};


// void computeXPCS(double* panelData, float photonEnergy, float* qbin, float* ttc_out)
// void computeXPCS(float* panelData, float photonEnergy, signed char* qbin, unsigned int* ttc_out)
// void computeXPCS(float* panelData, float photonEnergy, signed char* qbin, unsigned int* ttc_out)
// void computeXPCS(float *panelData, short numBunches, float photonEnergy, std::int8_t *qbin, unsigned int *ttc_out)
//{
//    tf::Executor executor;
//
//    std::cout << "hello from c++\n";
//    std::cout << "photon energy " << photonEnergy << "\n";
//    std::cout << "panel data :: numBunches " << numBunches << "\n"
//              << panelData[0] << " " << panelData[1] << " " << panelData[2] << " ... \n";
//    std::cout << "qbin" << static_cast<int16_t>(qbin[0]) << " " << static_cast<int16_t>(qbin[1]) << " " << static_cast<int16_t>(qbin[200]) << " " << static_cast<int16_t>(qbin[300]) << "\n";
//    std::cout << "Hello?\n";
//    if (qbin[200] == 9)
//    {
//        std::cout << "minus NINE!\n";
//    }
//    else
//    {
//        std::cout << "WTF\n";
//    }
//    std::cout << "Hello?\n";
//    // const auto dims = (*in).shape;
//    const std::size_t fs = 10;          // dims[0];
//    const std::size_t ss = 10;          // dims[1];
//    const std::size_t memoryCells = 55; // dims[2];
//
//    auto mem = std::make_shared<Storage<float>>(std::vector<std::size_t>{fs, ss, memoryCells});
//    std::cout << "blub";
//    std::shared_ptr<Storage<float>> data = TranposeFromImageToTime_v3_block_tf_no_struct_one_taskflow<float>(mem, 3, 3, executor);
//    std::cout << "blib";
//
//    ttc_out[0] = 1;
//}

/*

void computeXPCS_naiv(float *panelData, short numBunches, float photonEnergy, std::int8_t *qbin, unsigned int *ttc_out)
{

    // ttc out: unsigned int of size numQbin x numBunches x numBunches:
    constexpr std::int32_t fastDim = 128;
    constexpr std::int32_t slowDim = 512;

    constexpr std::int32_t imageDim = 128 * 512;

    const std::int32_t imageOutDim = numBunches * numBunches;
    // panel data has dimension  numBunches x slowDim x fastDim

    // iterate through all panelData

    for (int ss = 0; ss < slowDim; ++ss)
    {
        for (int fs = 0; fs < fastDim; ++fs)
        {
            int mempos = ss * fastDim + fs;
            std::int8_t iBin = qbin[mempos];
            if (iBin == -1)
                continue;

            for (int bunchX = 0; bunchX < numBunches; ++bunchX)
            {
                float valueX = panelData[bunchX * imageDim + mempos];
                int iValueX = std::round(valueX / photonEnergy);

                if (iValueX == 0)
                    continue;

                for (int bunchY = bunchX; bunchY < numBunches; ++bunchY)
                {
                    float valueY = panelData[bunchY * imageDim + mempos];
                    int iValueY = std::round(valueY / photonEnergy);

                    if (iValueY == 0)
                        continue;

                    ttc_out[(bunchY + numBunches * bunchX) + imageOutDim * iBin] += iValueX * iValueY;
                }
            }
        }
    }
}

std::uint8_t floatToPhoton_test(float *panelData, int numValues, float photonEnergy)
{
    int repeats = 10;

    using std::chrono::duration;
    using std::chrono::duration_cast;
    using std::chrono::high_resolution_clock;
    using std::chrono::milliseconds;

    auto t1 = high_resolution_clock::now();
    auto t2 = high_resolution_clock::now();

    int totalSum = 0;
    float photonInv = 1 / photonEnergy;

    t1 = high_resolution_clock::now();

    for (int count = 0; count < repeats; count++)
    {
        for (int i = 0; i < numValues; ++i)
        {
            float valueY = panelData[i];
            int iValueY = std::round(valueY / photonEnergy);
            totalSum += iValueY;
        }
    }
    t2 = high_resolution_clock::now();

    auto ms_int = duration_cast<milliseconds>(t2 - t1);
    std::cout << "time for photon 1 " << ms_int.count() << " value is " << totalSum << "\n";

    totalSum = 0;
    t1 = high_resolution_clock::now();

    for (int count = 0; count < repeats; count++)
    {
        for (int i = 0; i < numValues; ++i)
        {
            float valueY = panelData[i];
            int iValueY = std::round(valueY / photonEnergy);
            if (iValueY == 0)
                continue;
            totalSum += iValueY;
        }
    }
    t2 = high_resolution_clock::now();

    ms_int = duration_cast<milliseconds>(t2 - t1);
    std::cout << "time for photon 1.2 " << ms_int.count() << " value is " << totalSum << "\n";

    totalSum = 0;
    t1 = high_resolution_clock::now();

    for (int count = 0; count < repeats; count++)
    {
        for (int i = 0; i < numValues; ++i)
        {
            float valueY = panelData[i];
            int iValueY = std::round(valueY * photonInv);
            totalSum += iValueY;
        }
    }
    t2 = high_resolution_clock::now();

    ms_int = duration_cast<milliseconds>(t2 - t1);
    std::cout << "time for photon 2 " << ms_int.count() << " value is " << totalSum << "\n";

    totalSum = 0;
    t1 = high_resolution_clock::now();

    for (int count = 0; count < repeats; count++)
    {
        for (int i = 0; i < numValues; ++i)
        {
            float valueY = panelData[i];
            int iValueY = std::round(valueY * photonInv);
            if (iValueY == 0)
                continue;
            totalSum += iValueY;
        }
    }
    t2 = high_resolution_clock::now();

    ms_int = duration_cast<milliseconds>(t2 - t1);
    std::cout << "time for photon 3 " << ms_int.count() << " value is " << totalSum << "\n";

    totalSum = 0;
    t1 = high_resolution_clock::now();

    for (int count = 0; count < repeats; count++)
    {
        for (int i = 0; i < numValues; ++i)
        {
            float valueY = panelData[i];
            int iValueY = static_cast<int>(std::round(valueY * photonInv));
            if (iValueY > 0)
                totalSum += iValueY;
        }
    }
    t2 = high_resolution_clock::now();

    ms_int = duration_cast<milliseconds>(t2 - t1);
    std::cout << "time for photon 3.5 " << ms_int.count() << " value is " << totalSum << "\n";

    totalSum = 0;
    float halfPhoton = photonEnergy * 0.5f;
    t1 = high_resolution_clock::now();

    for (int count = 0; count < repeats; count++)
    {
        for (int i = 0; i < numValues; ++i)
        {
            halfPhoton = photonEnergy * 0.5f;
            float valueY = panelData[i];
            if (valueY < halfPhoton)
                continue;
            for (int value = 1; value < 10; value++)
            {
                halfPhoton += photonEnergy;

                if (valueY < halfPhoton)
                {
                    totalSum += value;
                    break;
                }
            }
        }
    }
    t2 = high_resolution_clock::now();

    ms_int = duration_cast<milliseconds>(t2 - t1);
    std::cout << "time for photon 4 " << ms_int.count() << " value is " << totalSum << "\n";

    totalSum = 0;

    t1 = high_resolution_clock::now();

    halfPhoton = photonEnergy * 0.5f;
    for (int count = 0; count < repeats; count++)
    {
        for (int i = 0; i < numValues; ++i)
        {
            float valueY = panelData[i] - halfPhoton;
            if (valueY < 0)
                continue;

            for (int value = 1; value < 10; value++)
            {
                valueY -= photonEnergy;
                if (valueY < 0)
                {
                    totalSum += value;
                    break;
                }
            }
        }
    }
    t2 = high_resolution_clock::now();

    ms_int = duration_cast<milliseconds>(t2 - t1);
    std::cout << "time for photon 5 " << ms_int.count() << " value is " << totalSum << "\n";

    return 0;
}

void computeXPCS_naiv_transposed(float *panelData, short numBunches, float photonEnergy, std::int8_t *qbin, unsigned int *ttc_out)
{
    tf::Executor executor;

    // ttc out: unsigned int of size numQbin x numBunches x numBunches:
    constexpr std::int32_t fastDim = 128;
    constexpr std::int32_t slowDim = 512;

    // floatToPhoton_test(panelData, fastDim*slowDim*numBunches, photonEnergy);

    // constexpr std::int32_t imageDim = 128 * 512;

    const std::int32_t imageOutDim = numBunches * numBunches;

#if PRINT
    using std::chrono::duration;
    using std::chrono::duration_cast;
    using std::chrono::high_resolution_clock;
    using std::chrono::milliseconds;
#endif


    std::vector<std::size_t> slowBlock;
#if PRINT
    auto t1 = high_resolution_clock::now();
#endif
    std::shared_ptr<Storage<float>> data = TranposeFromImageToTime_v3_block_tf_no_struct_one_taskflow_fromPtr_AGIPD<float>(panelData, numBunches, 32, 32, executor);
#if PRINT
    auto t2 = high_resolution_clock::now();
    auto ms_int = duration_cast<milliseconds>(t2 - t1);
    std::cout << "time for transposing " << ms_int.count() << "\n";
#endif

    // panel data has dimension  numBunches x slowDim x fastDim

    // iterate through all panelData

    for (int ss = 0; ss < slowDim; ++ss)
    {
        for (int fs = 0; fs < fastDim; ++fs)
        {
            int pixelNr = ss * fastDim + fs;
            std::int8_t iBin = qbin[pixelNr];
            int mempos = pixelNr * numBunches;
            if (iBin == -1)
                continue;

            for (int bunchX = 0; bunchX < numBunches; ++bunchX)
            {
                float valueX = data->ptr[mempos + bunchX];
                int iValueX = std::round(valueX / photonEnergy);

                if (iValueX == 0)
                    continue;

                for (int bunchY = bunchX; bunchY < numBunches; ++bunchY)
                {
                    float valueY = data->ptr[mempos + bunchY];
                    int iValueY = std::round(valueY / photonEnergy);

                    if (iValueY == 0)
                        continue;

                    ttc_out[(bunchY + numBunches * bunchX) + imageOutDim * iBin] += iValueX * iValueY;
                }
            }
        }
    }
}



struct Measurement
{
    int numThreads{0};
    std::int64_t time{0};
    std::size_t fastBlock{0};
    std::size_t slowBlock{0};
};

bool compare(Measurement x, Measurement y) { return (x.time < y.time); }

void testTranspose(const float *panelData, short numBunches)
{
    using std::chrono::duration;
    using std::chrono::duration_cast;
    using std::chrono::high_resolution_clock;
    using std::chrono::microseconds;

    auto t1 = high_resolution_clock::now();
    auto t2 = high_resolution_clock::now();

    int numRepeats = 20;

    std::shared_ptr<Storage<float>> data{};

    std::vector<std::size_t> BlockSizesFast{512, 1024, 2048, 4096, 4096 * 2, 4096 * 4}; // BlockSizesFast{2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096};
    std::vector<std::size_t> BlockSizesSlow{16, 32, 64, 128, 256, 352};                 // BlockSizesSlow{2, 4, 8, 16, 32, 64, 128, 256, 352};
    std::vector<int> numThreads{24, 28, 32, 40, 48, 56, 64};

    // good canditate  32  2048   352
    // but alas, we need to check on the onlince machine also


   //     slurm_nodename max-exfl275   slurm_cpus 128
   //     threads  fastSize   slowSize   time
   //         64      2048        16   15387.3
   //         64      1024        16   15709.2
   //         64      4096        16   16333.2
   //         56      2048        16   16806.8
   //         56      1024        16   17353.3
   //         56      4096        16   17710.9
   //         48      2048        16   19054.7
   //         48      1024        16   19353.3
//
   //     slurm_nodename max-exfl287   slurm_cpus 128
//
   //         64      2048        16     15742
   //         64      1024        16     15869
   //         64      4096        16   16948.3
   //         56      2048        16   17488.2
   //         56      1024        16   17654.9
   //         56      4096        16   18450.7
   //         48      2048        16   19267.8
   //         64       512        16   19694.1
   //         48      1024        16   19695.6



    std::vector<Measurement> measurements;

    for (int threads : numThreads)
    {
        tf::Executor executor(threads);

        for (const auto blockSizeFast : BlockSizesFast)
        {
            for (const auto blockSizeSlow : BlockSizesSlow)
            {
                t1 = high_resolution_clock::now();
                for (int rep = 0; rep < numRepeats; rep++)
                {
                    data = TranposeFromImageToTime_v3_block_tf_no_struct_one_taskflow_fromPtr_AGIPD<float>(panelData, numBunches, blockSizeFast, blockSizeSlow, executor);
                }
                t2 = high_resolution_clock::now();
                auto us_int = static_cast<std::int64_t>(duration_cast<microseconds>(t2 - t1).count());
                measurements.emplace_back(Measurement{threads, us_int, blockSizeFast, blockSizeSlow});
            }
        }
    }

    std::sort(measurements.begin(), measurements.end(), compare);

    // print
    for (auto meas : measurements)
    {
        std::cout << std::setw(10) << meas.numThreads << std::setw(10) << meas.fastBlock << std::setw(10) << meas.slowBlock << std::setw(10) << static_cast<float>(meas.time) / static_cast<float>(numRepeats) << "\n";
    }
}

void computeXPCS_naiv_transposed_with_vector(float *panelData, short numBunches, float photonEnergy, std::int8_t *qbin, unsigned int *ttc_out)
{
    // testTranspose(panelData, numBunches);

    tf::Executor executor;

    constexpr std::int32_t fastDim = 128;
    constexpr std::int32_t slowDim = 512;

    const std::int32_t imageOutDim = numBunches * numBunches;

    std::shared_ptr<Storage<float>> data = TranposeFromImageToTime_v3_block_tf_no_struct_one_taskflow_fromPtr_AGIPD<float>(panelData, numBunches, 32, 32, executor);

    float halfPhoton = photonEnergy * 0.5f;
    const float negativeCutoff = photonEnergy * -1.5f;
    const float positiveCutoff = photonEnergy * 50.0f;

    struct SparseElement
    {
        std::uint16_t index;
        std::uint16_t value;
    };
    // iterate through all panelData

    std::vector<SparseElement> values(numBunches);

    // std::array<int,6> DEBUG_count{0,0,0,0,0,0};

    for (int ss = 0; ss < slowDim; ++ss)
    {
        for (int fs = 0; fs < fastDim; ++fs)
        {
            int pixelNr = ss * fastDim + fs;
            std::int8_t iBin = qbin[pixelNr];
            int mempos = pixelNr * numBunches;
            if (iBin == -1)
            {
                continue;
            }

            bool rowWithoutNans = true;
            values.clear();

            // std::cout << "vector capacity" << values.capacity() << " size " << values.size() << " \n";
            //  process row
            for (std::uint16_t bunchX = 0; bunchX < numBunches; ++bunchX)
            {
                float valueX = data->ptr[mempos + bunchX];

                // values that get runded to -2 photons or below are treated as NaNs: we invalidate the entire row
                // values that are above positive cutoff (50 or more photons) are treated as NaNs: we invalidate the entire row
                if (valueX < negativeCutoff || valueX > positiveCutoff || !std::isnormal(valueX))
                {
                    rowWithoutNans = false;
                    break;
                }

                halfPhoton = photonEnergy * 0.5f;

                // values that get rounded to -1 or 0 count as 0
                if (valueX < halfPhoton)
                {
                    // DEBUG_count[0] += 1;
                    continue;
                }
                for (int value = 1; value < 6; value++)
                {
                    halfPhoton += photonEnergy;
                    if (valueX < halfPhoton)
                    {
                        // DEBUG_count[value] += 1;
                        values.push_back({bunchX, value});
                        break;
                    }
                }
            }
            // std::cout << "value size: " << values.size() << "\n";
            if (!rowWithoutNans)
            {
                continue;
            }

            for (int countY = 0; countY < values.size(); countY++)
            {
                auto iy = values[countY].index;
                auto valueY = values[countY].value;

                ttc_out[(iy + numBunches * iy) + imageOutDim * iBin] += valueY * valueY;

                for (int countX = countY + 1; countX < values.size(); countX++)
                {
                    auto ix = values[countX].index;
                    auto valueX = values[countX].value;

                    ttc_out[(ix + numBunches * iy) + imageOutDim * iBin] += valueX * valueY;
                }
            }
        }
    }
}

inline std::uint8_t valueToInt(float value)
{
    return 0;
}

*/

/*

void computeXPCS_transposed_with_photonization_no_leftover(float *panelData, short numBunches, float photonEnergy, std::int8_t *qbin, unsigned int *ttc_out)
{

    tf::Executor executor(32);                       // can be changed
    constexpr std::uint32_t fastBlockSizeDim = 2048; // 1024; // can be changed
    const std::uint32_t slowBlockSizeDim = numBunches;  // can be changed

    constexpr std::size_t fastDim = 128 * 512;
    const std::size_t slowDim = numBunches;

    const std::int32_t imageOutDim = numBunches * numBunches;

    const std::int32_t numSlowBlocks = numBunches / slowBlockSizeDim + 1;

    // std::cout << "numSlowBlocks " << numSlowBlocks << "\n";
    //  [  binNr  numElements numBunches ]
    //  bitpack uint16_t: value (7 bits), index (9 bits)
    //  1 extra for qbin
    //  1 uint16_t for each SlowBlocks that we need to keep track of the number of elements in it.
    //    this uint16_t will be set to 65535 in order to invalidate it
    constexpr uint16_t INVALID_ROW = 65535;
    const std::size_t sparseSize = fastDim * (1 + numBunches + numSlowBlocks);
    // std::vector<std::uint16_t> sparse_after_transpose{sparseSize};
    // auto sparse_after_transpose = std::make_unique_for_overwrite<int[]>(sparseSize);
    auto sparse_after_transpose = std::unique_ptr<std::uint16_t[]>(new std::uint16_t[sparseSize]);
    const std::size_t outSlowDim = 1 + numBunches + numSlowBlocks;
    // # TODO! make this allocation outside! this memory can be initalized once only

    const float *in_ptr = panelData;
    std::uint16_t *out_ptr = sparse_after_transpose.get();

    // for photonization
    float halfPhoton = photonEnergy * 0.5f;
    const float negativeCutoff = photonEnergy * -1.5f;
    const float positiveCutoff = photonEnergy * 50.0f;

    // add regular patches
    std::size_t fastBlockPos = 0;
    std::size_t slowBlockPos = 0;
    std::size_t fastBlockNum = 0;
    std::size_t slowBlockNum = 0;

    // std::cout << "step 1\n";
    tf::Taskflow taskflow;

    if (slowDim >= slowBlockSizeDim && fastDim >= fastBlockSizeDim)
    {
        while (slowBlockPos + slowBlockSizeDim <= slowDim)
        {
            fastBlockPos = 0;
            fastBlockNum = 0;
            while (fastBlockPos + fastBlockSizeDim <= fastDim)
            {
                taskflow.emplace(
                    [in_ptr, out_ptr, fastBlockSizeDim, slowBlockSizeDim, fastBlockPos, slowBlockPos, fastDim, slowDim, slowBlockNum, fastBlockNum, numBunches, outSlowDim, halfPhoton, negativeCutoff, positiveCutoff, photonEnergy]()
                    {
                        float _halfPhoton = halfPhoton;
                        for (std::size_t fast = 0; fast < fastBlockSizeDim; fast++)
                        {
                            // only do this for slow==0:
                            // set size of this row to 0;
                            auto rowStart = (fastBlockPos + fast) * outSlowDim + 1;
                            auto slowBlockStart = rowStart + slowBlockNum * (numBunches + 1);
                            out_ptr[slowBlockStart] = 0;
                            for (std::size_t slow = 0; slow < slowBlockSizeDim; slow++)
                            {
                                // get the value at the given position
                                const float value = in_ptr[fastBlockPos + slowBlockPos * fastDim + fast + slow * fastDim];

                                // values that get rounded to -2 photons or below are treated as NaNs: we invalidate the entire row
                                // values that are above positive cutoff (50 or more photons) are treated as NaNs: we invalidate the entire row
                                if (value < negativeCutoff || value > positiveCutoff || !std::isnormal(value))
                                {
                                    // invalidate row for this block
                                    out_ptr[slowBlockStart] = INVALID_ROW;
                                    break;
                                }

                                _halfPhoton = photonEnergy * 0.5f;

                                // values that get rounded to -1 or 0 count as 0
                                if (value < _halfPhoton)
                                {
                                    // do nothing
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
                                        // increment the size of the vector and get the size back
                                        std::uint16_t idx = (++out_ptr[slowBlockStart]);
                                        // and store the bt packed value in this position
                                        out_ptr[slowBlockStart + idx] = bitpackedValues;
                                        break;
                                    }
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
            taskflow.emplace(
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
            taskflow.emplace(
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
        taskflow.emplace(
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
    executor.run(taskflow).wait();

    // we now have a bit packet array  sparse_after_transpose
    // we now need to run through it row by row and assemble the sparse data from the blocks
    // and then compute the TTC as we know it.
    std::vector<std::uint16_t> rowData{numBunches};
    // std::cout << "row cap" << rowData.capacity() << "\n";

    for (std::size_t rowNr = 0; rowNr < fastDim; rowNr++)
    {
        rowData.clear();

        auto binNr = qbin[rowNr];
        if (binNr == -1)
        {
            continue;
        }

        bool invalidRow = false;
        auto rowStart = rowNr * outSlowDim + 1;
        for (std::size_t slowBlockNr = 0; slowBlockNr < slowBlockNum; slowBlockNr++)
        {
            auto slowBlockStart = rowStart + slowBlockNr * (numBunches + 1);
            // get number of values in this part of the vector:
            auto numElements = out_ptr[slowBlockStart];

            if (numElements == INVALID_ROW)
            {
                invalidRow = true;
                break;
            }
            rowData.insert(rowData.end(), out_ptr + slowBlockStart + 1, out_ptr + slowBlockStart + 1 + numElements);
        }
        if (invalidRow)
        {
            continue;
        }

        // do ttc
        for (auto countY = 0; countY < rowData.size(); countY++)
        {
            auto iy = rowData[countY] & 0b0000'0001'1111'1111;            // get the index
            auto valueY = (rowData[countY] & 0b1111'1110'0000'0000) >> 9; // get the value

            ttc_out[(iy + numBunches * iy) + imageOutDim * binNr] += valueY * valueY;

            for (int countX = countY + 1; countX < rowData.size(); countX++)
            {
                auto ix = rowData[countX] & 0b0000'0001'1111'1111;            // get the index
                auto valueX = (rowData[countX] & 0b1111'1110'0000'0000) >> 9; // get the value

                ttc_out[(ix + numBunches * iy) + imageOutDim * binNr] += valueX * valueY;
            }
        }
    }

    /*

    //////////////////////////////////
    //////////////////////////////////
    //////////////////////////////////
    //////////////////////////////////
    //////////////////////////////////

        if (slowDim >= slowBlockSizeDim && fastDim >= fastBlockSizeDim)
        {
            while (slowBlockPos + slowBlockSizeDim <= slowDim)
            {

                fastBlockPos = 0;
                while (fastBlockPos + fastBlockSizeDim <= fastDim)
                {

                    taskflow.emplace(
                        [in_ptr, out_ptr, fastBlockSizeDim, slowBlockSizeDim, fastBlockPos, slowBlockPos, fastDim, slowDim, photonEnergy]()
                        {
                            for (std::size_t fast = 0; fast < fastBlockSizeDim; fast++)
                            {
                                for (std::size_t slow = 0; slow < slowBlockSizeDim; slow++)
                                {
                                    T value = in_ptr[fastBlockPos + slowBlockPos * fastDim + fast + slow * fastDim];
                                    std::uint8_t writeValue = 0;

                                    if (value < photonEnergy*0.5f)
                                        //out_ptr[slowBlockPos + fastBlockPos * slowDim + slow + fast * slowDim];
                                    //for (int countValue = 0; countValue < )
                                    if (value < photonEnergy*0.5f)
                                        //out_ptr[slowBlockPos + fastBlockPos * slowDim + slow + fast * slowDim];

                                    out_ptr[slowBlockPos + fastBlockPos * slowDim + slow + fast * slowDim] = in_ptr[fastBlockPos + slowBlockPos * fastDim + fast + slow * fastDim];
                                }
                            }
                        });
                    fastBlockPos += fastBlockSizeDim;
                }

                slowBlockPos += slowBlockSizeDim;
            }
        }









        std::shared_ptr<Storage<float>> photonizedData = TranposeFromImageToTime_v3_block_tf_no_struct_one_taskflow_fromPtr_AGIPD<float>(panelData, numBunches, 32, 32, executor);

        float halfPhoton = photonEnergy * 0.5f;
        const float negativeCutoff = photonEnergy * -1.5f;
        const float positiveCutoff = photonEnergy * 50.0f;

        struct SparseElement
        {
            std::uint16_t index;
            std::uint16_t value;
        };
        // iterate through all panelData

        std::vector<SparseElement> values(numBunches);

        // std::array<int,6> DEBUG_count{0,0,0,0,0,0};

        for (int ss = 0; ss < slowDim; ++ss)
        {
            for (int fs = 0; fs < fastDim; ++fs)
            {
                int pixelNr = ss * fastDim + fs;
                std::int8_t iBin = qbin[pixelNr];
                int mempos = pixelNr * numBunches;
                if (iBin == -1)
                {
                    continue;
                }

                bool rowWithoutNans = true;
                values.clear();

                // std::cout << "vector capacity" << values.capacity() << " size " << values.size() << " \n";
                //  process row
                for (std::uint16_t bunchX = 0; bunchX < numBunches; ++bunchX)
                {
                    float valueX = data->ptr[mempos + bunchX];

                    // values that get runded to -2 photons or below are treated as NaNs: we invalidate the entire row
                    // values that are above positive cutoff (50 or more photons) are treated as NaNs: we invalidate the entire row
                    // if (valueX < negativeCutoff || valueX > positiveCutoff || !std::isnormal(valueX))
                    //{
                    //    rowWithoutNans = false;
                    //    break;
                    // }

                    halfPhoton = photonEnergy * 0.5f;

                    // values that get rounded to -1 or 0 count as 0
                    if (valueX < halfPhoton)
                    {
                        // DEBUG_count[0] += 1;
                        continue;
                    }
                    for (int value = 1; value < 6; value++)
                    {
                        halfPhoton += photonEnergy;
                        if (valueX < halfPhoton)
                        {
                            // DEBUG_count[value] += 1;
                            values.push_back({bunchX, value});
                            break;
                        }
                    }
                }
                // std::cout << "value size: " << values.size() << "\n";
                if (!rowWithoutNans)
                {
                    continue;
                }

                for (int countY = 0; countY < values.size(); countY++)
                {
                    auto iy = values[countY].index;
                    auto valueY = values[countY].value;

                    ttc_out[(iy + numBunches * iy) + imageOutDim * iBin] += valueY * valueY;

                    for (int countX = countY + 1; countX < values.size(); countX++)
                    {
                        auto ix = values[countX].index;
                        auto valueX = values[countX].value;

                        ttc_out[(ix + numBunches * iy) + imageOutDim * iBin] += valueX * valueY;
                    }
                }
            }
        }

}


void computeXPCS_transposed_with_photonization_no_leftover_fastDim(float *panelData, short numBunches, float photonEnergy, std::int8_t *qbin, unsigned int *ttc_out, unsigned int *s_out, unsigned int *count_out)
{
#if PRINT

    using std::chrono::duration;
    using std::chrono::duration_cast;
    using std::chrono::high_resolution_clock;
    using std::chrono::microseconds;

    auto t1 = high_resolution_clock::now();
    auto t2 = high_resolution_clock::now();

    t1 = high_resolution_clock::now();
#endif

    static tf::Executor executor(32); // can be changed

#if PRINT
    t2 = high_resolution_clock::now();
    auto us_int_exec = static_cast<std::int64_t>(duration_cast<microseconds>(t2 - t1).count());
    std::cout << "trheadpool us " << us_int_exec << "\n";
#endif

    constexpr std::uint32_t fastBlockSizeDim = 2048; // 1024; // can be changed
    const std::uint32_t slowBlockSizeDim = numBunches;  // can be changed

    constexpr std::size_t fastDim = 128 * 512;
    const std::size_t slowDim = numBunches;

    const std::int32_t imageOutDim = numBunches * numBunches;

    const std::int32_t numSlowBlocks = numBunches / slowBlockSizeDim + 1;

    // std::cout << "numSlowBlocks " << numSlowBlocks << "\n";
    //  [  binNr  numElements numBunches ]
    //  bitpack uint16_t: value (7 bits), index (9 bits)
    //  1 extra for qbin
    //  1 uint16_t for each SlowBlocks that we need to keep track of the number of elements in it.
    //    this uint16_t will be set to 65535 in order to invalidate it
    constexpr uint16_t INVALID_ROW = 65535;
    const std::size_t sparseSize = fastDim * (1 + numBunches + numSlowBlocks);
    // std::vector<std::uint16_t> sparse_after_transpose{sparseSize};
    // auto sparse_after_transpose = std::make_unique_for_overwrite<int[]>(sparseSize);
#if PRINT
    t1 = high_resolution_clock::now();
#endif

    auto sparse_after_transpose = std::unique_ptr<std::uint16_t[]>(new std::uint16_t[sparseSize]);

#if PRINT
    t2 = high_resolution_clock::now();
    auto us_int = static_cast<std::int64_t>(duration_cast<microseconds>(t2 - t1).count());
    std::cout << "allocating mem  us " << us_int << "\n";
#endif
    const std::size_t outSlowDim = 1 + numBunches + numSlowBlocks;
    // # TODO! make this allocation outside! this memory can be initalized once only

    const float *in_ptr = panelData;
    std::uint16_t *out_ptr = sparse_after_transpose.get();

    // for photonization
    float halfPhoton = photonEnergy * 0.5f;
    const float negativeCutoff = photonEnergy * -1.5f;
    const float positiveCutoff = photonEnergy * 50.0f;

    // add regular patches
    std::size_t fastBlockPos = 0;
    std::size_t slowBlockPos = 0;
    std::size_t fastBlockNum = 0;
    std::size_t slowBlockNum = 0;

    // std::cout << "step 1\n";
    tf::Taskflow taskflow;

    // t1 = high_resolution_clock::now();

    if (slowDim >= slowBlockSizeDim && fastDim >= fastBlockSizeDim)
    {
        while (slowBlockPos + slowBlockSizeDim <= slowDim)
        {
            fastBlockPos = 0;
            fastBlockNum = 0;
            while (fastBlockPos + fastBlockSizeDim <= fastDim)
            {
                taskflow.emplace(
                    [in_ptr, out_ptr, fastBlockSizeDim, slowBlockSizeDim, fastBlockPos, slowBlockPos, fastDim, slowDim, slowBlockNum, fastBlockNum, numBunches, outSlowDim, halfPhoton, negativeCutoff, positiveCutoff, photonEnergy]()
                    {
                        float _halfPhoton = halfPhoton;
                        for (std::size_t slow = 0; slow < slowBlockSizeDim; slow++)
                        {

                            for (std::size_t fast = 0; fast < fastBlockSizeDim; fast++)
                            {
                                // auto binNr = qbin[fastBlockPos + fast];
                                // if (binNr == -1)
                                //{
                                //     continue;
                                // }
                                //  only do this for slow==0:
                                //  set size of this row to 0;
                                auto rowStart = (fastBlockPos + fast) * outSlowDim + 1;
                                auto slowBlockStart = rowStart + slowBlockNum * (numBunches + 1);
                                if (slow == 0)
                                {
                                    out_ptr[slowBlockStart] = 0;
                                }
                                else if (out_ptr[slowBlockStart] == INVALID_ROW)
                                {
                                    continue;
                                }
                                // get the value at the given position
                                const float value = in_ptr[fastBlockPos + slowBlockPos * fastDim + fast + slow * fastDim];

                                // values that get rounded to -2 photons or below are treated as NaNs: we invalidate the entire row
                                // values that are above positive cutoff (50 or more photons) are treated as NaNs: we invalidate the entire row

                                if (!std::isfinite(value))
                                {
                                    // invalidate row for this block
                                    out_ptr[slowBlockStart] = INVALID_ROW;
                                    continue;
                                }
                                if (value < negativeCutoff)
                                {

                                    // invalidate row for this block
                                    out_ptr[slowBlockStart] = INVALID_ROW;
                                    continue;
                                }
                                if (value > positiveCutoff)
                                {
                                    // std::cout << "INVALID ROW set  " << fastBlockPos + fast << "   above positive cutoff " << positiveCutoff << " : " << value << "\n";
                                    //  invalidate row for this block
                                    out_ptr[slowBlockStart] = INVALID_ROW;
                                    continue;
                                }

                                _halfPhoton = photonEnergy * 0.5f;

                                // values that get rounded to -1 or 0 count as 0
                                if (value < _halfPhoton)
                                {
                                    // std::cout << "ROW " << fastBlockPos + fast << "  COLUMN  " << slowBlockPos + slow << " value " << value << "\n";
                                    // std::cout << "IS BELOW HALF PHOTON  " << _halfPhoton << "\n";
                                    //  do nothing
                                    continue;
                                }

                                // std::cout << "ROW " << fastBlockPos + fast << "  COLUMN  " << slowBlockPos + slow << " value " << value << "\n";

                                for (std::uint16_t uintValue = 1; uintValue < 50; uintValue++)
                                {
                                    _halfPhoton += photonEnergy;
                                    if (value < _halfPhoton)
                                    {
                                        // pixel number in the row
                                        const std::uint16_t pos = static_cast<std::uint16_t>(slowBlockPos + slow);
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
            taskflow.emplace(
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
            taskflow.emplace(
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
        taskflow.emplace(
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
    //    t2 = high_resolution_clock::now();
    //   auto us_int_makingtask = static_cast<std::int64_t>(duration_cast<microseconds>(t2 - t1).count());
    //    std::cout << "us_int_makingtask  us:" << us_int_makingtask << "\n";

#if PRINT
    t1 = high_resolution_clock::now();
#endif
    executor.run(taskflow).wait();

#if PRINT
    t2 = high_resolution_clock::now();
    auto us_int_transposing = static_cast<std::int64_t>(duration_cast<microseconds>(t2 - t1).count());
    std::cout << "transposing and photonizing us:" << us_int_transposing << "\n";

    t1 = high_resolution_clock::now();
#endif

    // we now have a bit packet array  sparse_after_transpose
    // we now need to run through it row by row and assemble the sparse data from the blocks
    // and then compute the TTC as we know it.
    std::vector<std::uint16_t> rowData{numBunches};
    // std::cout << "row cap" << rowData.capacity() << "\n";

    for (std::size_t rowNr = 0; rowNr < fastDim; rowNr++)
    {
        rowData.clear();

        auto binNr = qbin[rowNr];
        if (binNr == -1)
        {
            continue;
        }

        bool invalidRow = false;
        auto rowStart = rowNr * outSlowDim + 1;
        for (std::size_t slowBlockNr = 0; slowBlockNr < slowBlockNum; slowBlockNr++)
        {
            auto slowBlockStart = rowStart + slowBlockNr * (numBunches + 1);
            // get number of values in this part of the vector:
            auto numElements = out_ptr[slowBlockStart];

            if (numElements == INVALID_ROW)
            {
                invalidRow = true;
                break;
            }
            rowData.insert(rowData.end(), out_ptr + slowBlockStart + 1, out_ptr + slowBlockStart + 1 + numElements);
        }
        if (invalidRow)
        {
            std::cout << "row " << rowNr << "invalid\n";
            continue;
        }

        count_out[binNr] += 1;

        // do ttc
        for (auto countY = 0; countY < rowData.size(); countY++)
        {
            auto iy = rowData[countY] & 0b0000'0001'1111'1111;            // get the index
            auto valueY = (rowData[countY] & 0b1111'1110'0000'0000) >> 9; // get the value

            // add up photons and bin count
            s_out[binNr * numBunches + iy] += static_cast<unsigned int>(valueY);

            ttc_out[(iy + numBunches * iy) + imageOutDim * binNr] += valueY * valueY;

            for (int countX = countY + 1; countX < rowData.size(); countX++)
            {
                auto ix = rowData[countX] & 0b0000'0001'1111'1111;            // get the index
                auto valueX = (rowData[countX] & 0b1111'1110'0000'0000) >> 9; // get the value

                ttc_out[(ix + numBunches * iy) + imageOutDim * binNr] += valueX * valueY;
            }
        }
    }

#if PRINT
    t2 = high_resolution_clock::now();
    auto us_int_ttc = static_cast<std::int64_t>(duration_cast<microseconds>(t2 - t1).count());
    std::cout << "ttc  us:" << us_int_ttc << "\n";
#endif
}

*/

void computeXPCS_transposed_with_photonization_no_leftover_fastDim(float *panelData, short numBunches, float photonEnergy, std::int8_t *qbin, unsigned int *ttc_out, unsigned int *s_out, unsigned int *count_out, unsigned int *photonCount, short numPhotonsCount)
{
#if PRINT

    using std::chrono::duration;
    using std::chrono::duration_cast;
    using std::chrono::high_resolution_clock;
    using std::chrono::microseconds;

    auto t1 = high_resolution_clock::now();
    auto t2 = high_resolution_clock::now();

    t1 = high_resolution_clock::now();
#endif

    // static tf::Executor executor(32); // can be changed
    task_thread_pool::task_thread_pool pool{32};
#if PRINT
    t2 = high_resolution_clock::now();
    auto us_int_exec = static_cast<std::int64_t>(duration_cast<microseconds>(t2 - t1).count());
    std::cout << "trheadpool us " << us_int_exec << "\n";
#endif

    constexpr std::uint32_t fastBlockSizeDim = 2048;   // 1024; // can be changed
    const std::uint32_t slowBlockSizeDim = numBunches; // can be changed

    constexpr std::size_t fastDim = 128 * 512;
    const std::size_t slowDim = numBunches;

    const std::int32_t imageOutDim = numBunches * numBunches;

    const std::int32_t numSlowBlocks = numBunches / slowBlockSizeDim + 1;

    // std::cout << "numSlowBlocks " << numSlowBlocks << "\n";
    //  [  binNr  numElements numBunches ]
    //  bitpack uint16_t: value (7 bits), index (9 bits)
    //  1 extra for qbin
    //  1 uint16_t for each SlowBlocks that we need to keep track of the number of elements in it.
    //    this uint16_t will be set to 65535 in order to invalidate it
    constexpr uint16_t INVALID_ROW = 65535;
    const std::size_t sparseSize = fastDim * (1 + numBunches + numSlowBlocks);
    // std::vector<std::uint16_t> sparse_after_transpose{sparseSize};
    // auto sparse_after_transpose = std::make_unique_for_overwrite<int[]>(sparseSize);
#if PRINT
    t1 = high_resolution_clock::now();
#endif

    auto sparse_after_transpose = std::unique_ptr<std::uint16_t[]>(new std::uint16_t[sparseSize]);

#if PRINT
    t2 = high_resolution_clock::now();
    auto us_int = static_cast<std::int64_t>(duration_cast<microseconds>(t2 - t1).count());
    std::cout << "allocating mem  us " << us_int << "\n";
#endif
    const std::size_t outSlowDim = 1 + numBunches + numSlowBlocks;
    // # TODO! make this allocation outside! this memory can be initalized once only

    const float *in_ptr = panelData;
    std::uint16_t *out_ptr = sparse_after_transpose.get();

    // for photonization
    float halfPhoton = photonEnergy * 0.5f;
    const float negativeCutoff = photonEnergy * -1.5f;
    const float positiveCutoff = photonEnergy * 50.5f;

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
                    [in_ptr, out_ptr, numPhotonsCount, photonCount, fastBlockSizeDim, slowBlockSizeDim, fastBlockPos, slowBlockPos, fastDim, slowDim, slowBlockNum, fastBlockNum, numBunches, outSlowDim, halfPhoton, negativeCutoff, positiveCutoff, photonEnergy]()
                    {
                        float _halfPhoton = halfPhoton;
                        for (std::size_t slow = 0; slow < slowBlockSizeDim; slow++)
                        {

                            for (std::size_t fast = 0; fast < fastBlockSizeDim; fast++)
                            {
                                // auto binNr = qbin[fastBlockPos + fast];
                                // if (binNr == -1)
                                //{
                                //     continue;
                                // }
                                //  only do this for slow==0:
                                //  set size of this row to 0;
                                auto rowStart = (fastBlockPos + fast) * outSlowDim + 1;
                                auto slowBlockStart = rowStart + slowBlockNum * (numBunches + 1);
                                if (slow == 0)
                                {
                                    out_ptr[slowBlockStart] = 0;
                                }
                                else if (out_ptr[slowBlockStart] == INVALID_ROW)
                                {
                                    continue;
                                }
                                // get the value at the given position
                                const float value = in_ptr[fastBlockPos + slowBlockPos * fastDim + fast + slow * fastDim];

                                // values that get rounded to -2 photons or below are treated as NaNs: we invalidate the entire row
                                // values that are above positive cutoff (50 or more photons) are treated as NaNs: we invalidate the entire row

                                if (!std::isfinite(value))
                                {
                                    // invalidate row for this block
                                    out_ptr[slowBlockStart] = INVALID_ROW;
                                    // photonCount[numPhotonsCount-1] += 1;
                                    continue;
                                }
                                if (value < negativeCutoff)
                                {
                                    //[numPhotonsCount-2] += 1;
                                    // invalidate row for this block
                                    out_ptr[slowBlockStart] = INVALID_ROW;
                                    continue;
                                }
                                if (value > positiveCutoff)
                                {
                                    // std::cout << "INVALID ROW set  " << fastBlockPos + fast << "   above positive cutoff " << positiveCutoff << " : " << value << "\n";
                                    //  invalidate row for this block
                                    out_ptr[slowBlockStart] = INVALID_ROW;
                                    // photonCount[numPhotonsCount-3] += 1;
                                    continue;
                                }

                                _halfPhoton = photonEnergy * 0.5f;

                                // values that get rounded to -1 or 0 count as 0
                                if (value < _halfPhoton)
                                {
                                    // std::cout << "ROW " << fastBlockPos + fast << "  COLUMN  " << slowBlockPos + slow << " value " << value << "\n";
                                    // std::cout << "IS BELOW HALF PHOTON  " << _halfPhoton << "\n";
                                    //  do nothing
                                    // photonCount[0] += 1;
                                    continue;
                                }

                                // std::cout << "ROW " << fastBlockPos + fast << "  COLUMN  " << slowBlockPos + slow << " value " << value << "\n";

                                for (std::uint16_t uintValue = 1; uintValue < 50; uintValue++)
                                {
                                    _halfPhoton += photonEnergy;
                                    if (value < _halfPhoton)
                                    {
                                        // if(uintValue < numPhotonsCount - 4)
                                        //{
                                        //     photonCount[uintValue] += 1;
                                        // }
                                        // else
                                        //{
                                        //     photonCount[numPhotonsCount - 4] += 1;
                                        // }
                                        //  pixel number in the row
                                        const std::uint16_t pos = static_cast<std::uint16_t>(slowBlockPos + slow);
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
    //    t2 = high_resolution_clock::now();
    //   auto us_int_makingtask = static_cast<std::int64_t>(duration_cast<microseconds>(t2 - t1).count());
    //    std::cout << "us_int_makingtask  us:" << us_int_makingtask << "\n";

#if PRINT
    t1 = high_resolution_clock::now();
#endif

    pool.wait_for_tasks();
#if PRINT
    t2 = high_resolution_clock::now();
    auto us_int_transposing = static_cast<std::int64_t>(duration_cast<microseconds>(t2 - t1).count());
    std::cout << "transposing and photonizing us:" << us_int_transposing << "\n";

    t1 = high_resolution_clock::now();
#endif

    // we now have a bit packet array  sparse_after_transpose
    // we now need to run through it row by row and assemble the sparse data from the blocks
    // and then compute the TTC as we know it.
    std::vector<std::uint16_t> rowData{numBunches};
    // std::cout << "row cap" << rowData.capacity() << "\n";

    for (std::size_t rowNr = 0; rowNr < fastDim; rowNr++)
    {
        rowData.clear();

        auto binNr = qbin[rowNr];
        if (binNr == -1)
        {
            continue;
        }

        bool invalidRow = false;
        auto rowStart = rowNr * outSlowDim + 1;
        for (std::size_t slowBlockNr = 0; slowBlockNr < slowBlockNum; slowBlockNr++)
        {
            auto slowBlockStart = rowStart + slowBlockNr * (numBunches + 1);
            // get number of values in this part of the vector:
            auto numElements = out_ptr[slowBlockStart];

            if (numElements == INVALID_ROW)
            {
                invalidRow = true;
                break;
            }
            rowData.insert(rowData.end(), out_ptr + slowBlockStart + 1, out_ptr + slowBlockStart + 1 + numElements);
        }
        if (invalidRow)
        {
            continue;
        }

        count_out[binNr] += 1;

        // do ttc
        for (auto countY = 0; countY < rowData.size(); countY++)
        {
            auto iy = rowData[countY] & 511;              // 0b0000'0001'1111'1111;            // get the index
            auto valueY = (rowData[countY] & 65024) >> 9; // 0b1111'1110'0000'0000) >> 9; // get the value

            // add up photons and bin count
            s_out[binNr * numBunches + iy] += static_cast<unsigned int>(valueY);

            ttc_out[(iy + numBunches * iy) + imageOutDim * binNr] += valueY * valueY;

            for (int countX = countY + 1; countX < rowData.size(); countX++)
            {
                auto ix = rowData[countX] & 511;              // 0b0000'0001'1111'1111;            // get the index
                auto valueX = (rowData[countX] & 65024) >> 9; // & 0b1111'1110'0000'0000) >> 9; // get the value

                ttc_out[(ix + numBunches * iy) + imageOutDim * binNr] += valueX * valueY;
            }
        }
    }

#if PRINT
    t2 = high_resolution_clock::now();
    auto us_int_ttc = static_cast<std::int64_t>(duration_cast<microseconds>(t2 - t1).count());
    std::cout << "ttc  us:" << us_int_ttc << "\n";
#endif
}

void computeXPCS_transposed_with_photonization_no_leftover_fastDim_halfttcmem(float *panelData, short numBunches, float photonEnergy, std::int8_t *qbin, unsigned int *ttc_out, unsigned int *s_out, unsigned int *count_out, unsigned int *photonCount, short numPhotonsCount)
{

#if PRINT

    using std::chrono::duration;
    using std::chrono::duration_cast;
    using std::chrono::high_resolution_clock;
    using std::chrono::microseconds;

    auto t1 = high_resolution_clock::now();
    auto t2 = high_resolution_clock::now();

    t1 = high_resolution_clock::now();
#endif

    // static tf::Executor executor(32); // can be changed
    task_thread_pool::task_thread_pool pool{32};
#if PRINT
    t2 = high_resolution_clock::now();
    auto us_int_exec = static_cast<std::int64_t>(duration_cast<microseconds>(t2 - t1).count());
    std::cout << "trheadpool us " << us_int_exec << "\n";
#endif

    constexpr std::uint32_t fastBlockSizeDim = 2048;   // 1024; // can be changed
    const std::uint32_t slowBlockSizeDim = numBunches; // can be changed

    constexpr std::size_t fastDim = 128 * 512;
    const std::size_t slowDim = numBunches;

    const std::int32_t imageOutDim = numBunches * (numBunches + 1) >> 1;

    const std::int32_t numSlowBlocks = numBunches / slowBlockSizeDim + 1;

    // std::cout << "numSlowBlocks " << numSlowBlocks << "\n";
    //  [  binNr  numElements numBunches ]
    //  bitpack uint16_t: value (7 bits), index (9 bits)
    //  1 extra for qbin
    //  1 uint16_t for each SlowBlocks that we need to keep track of the number of elements in it.
    //    this uint16_t will be set to 65535 in order to invalidate it
    constexpr uint16_t INVALID_ROW = 65535;
    const std::size_t sparseSize = fastDim * (1 + numBunches + numSlowBlocks);
    // std::vector<std::uint16_t> sparse_after_transpose{sparseSize};
    // auto sparse_after_transpose = std::make_unique_for_overwrite<int[]>(sparseSize);
#if PRINT
    t1 = high_resolution_clock::now();
#endif

    auto sparse_after_transpose = std::unique_ptr<std::uint16_t[]>(new std::uint16_t[sparseSize]);

#if PRINT
    t2 = high_resolution_clock::now();
    auto us_int = static_cast<std::int64_t>(duration_cast<microseconds>(t2 - t1).count());
    std::cout << "allocating mem  us " << us_int << "\n";
#endif
    const std::size_t outSlowDim = 1 + numBunches + numSlowBlocks;
    // # TODO! make this allocation outside! this memory can be initalized once only

    const float *in_ptr = panelData;
    std::uint16_t *out_ptr = sparse_after_transpose.get();

    // for photonization
    float halfPhoton = photonEnergy * 0.5f;
    const float negativeCutoff = photonEnergy * -1.5f;
    const float positiveCutoff = photonEnergy * 50.5f;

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
                    [in_ptr, out_ptr, numPhotonsCount, photonCount, fastBlockSizeDim, slowBlockSizeDim, fastBlockPos, slowBlockPos, fastDim, slowDim, slowBlockNum, fastBlockNum, numBunches, outSlowDim, halfPhoton, negativeCutoff, positiveCutoff, photonEnergy]()
                    {
                        float _halfPhoton = halfPhoton;
                        for (std::size_t slow = 0; slow < slowBlockSizeDim; slow++)
                        {

                            for (std::size_t fast = 0; fast < fastBlockSizeDim; fast++)
                            {
                                // auto binNr = qbin[fastBlockPos + fast];
                                // if (binNr == -1)
                                //{
                                //     continue;
                                // }
                                //  only do this for slow==0:
                                //  set size of this row to 0;
                                auto rowStart = (fastBlockPos + fast) * outSlowDim + 1;
                                auto slowBlockStart = rowStart + slowBlockNum * (numBunches + 1);
                                if (slow == 0)
                                {
                                    out_ptr[slowBlockStart] = 0;
                                }
                                else if (out_ptr[slowBlockStart] == INVALID_ROW)
                                {
                                    continue;
                                }
                                // get the value at the given position
                                const float value = in_ptr[fastBlockPos + slowBlockPos * fastDim + fast + slow * fastDim];

                                // values that get rounded to -2 photons or below are treated as NaNs: we invalidate the entire row
                                // values that are above positive cutoff (50 or more photons) are treated as NaNs: we invalidate the entire row

                                if (!std::isfinite(value))
                                {
                                    // invalidate row for this block
                                    out_ptr[slowBlockStart] = INVALID_ROW;
                                    // photonCount[numPhotonsCount-1] += 1;
                                    continue;
                                }
                                if (value < negativeCutoff)
                                {
                                    //[numPhotonsCount-2] += 1;
                                    // invalidate row for this block
                                    out_ptr[slowBlockStart] = INVALID_ROW;
                                    continue;
                                }
                                if (value > positiveCutoff)
                                {
                                    // std::cout << "INVALID ROW set  " << fastBlockPos + fast << "   above positive cutoff " << positiveCutoff << " : " << value << "\n";
                                    //  invalidate row for this block
                                    out_ptr[slowBlockStart] = INVALID_ROW;
                                    // photonCount[numPhotonsCount-3] += 1;
                                    continue;
                                }

                                _halfPhoton = photonEnergy * 0.5f;

                                // values that get rounded to -1 or 0 count as 0
                                if (value < _halfPhoton)
                                {
                                    // std::cout << "ROW " << fastBlockPos + fast << "  COLUMN  " << slowBlockPos + slow << " value " << value << "\n";
                                    // std::cout << "IS BELOW HALF PHOTON  " << _halfPhoton << "\n";
                                    //  do nothing
                                    // photonCount[0] += 1;
                                    continue;
                                }

                                // std::cout << "ROW " << fastBlockPos + fast << "  COLUMN  " << slowBlockPos + slow << " value " << value << "\n";

                                for (std::uint16_t uintValue = 1; uintValue < 50; uintValue++)
                                {
                                    _halfPhoton += photonEnergy;
                                    if (value < _halfPhoton)
                                    {
                                        // if(uintValue < numPhotonsCount - 4)
                                        //{
                                        //     photonCount[uintValue] += 1;
                                        // }
                                        // else
                                        //{
                                        //     photonCount[numPhotonsCount - 4] += 1;
                                        // }
                                        //  pixel number in the row
                                        const std::uint16_t pos = static_cast<std::uint16_t>(slowBlockPos + slow);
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
    //    t2 = high_resolution_clock::now();
    //   auto us_int_makingtask = static_cast<std::int64_t>(duration_cast<microseconds>(t2 - t1).count());
    //    std::cout << "us_int_makingtask  us:" << us_int_makingtask << "\n";

#if PRINT
    t1 = high_resolution_clock::now();
#endif

    pool.wait_for_tasks();
#if PRINT
    t2 = high_resolution_clock::now();
    auto us_int_transposing = static_cast<std::int64_t>(duration_cast<microseconds>(t2 - t1).count());
    std::cout << "transposing and photonizing us:" << us_int_transposing << "\n";

    t1 = high_resolution_clock::now();
#endif

    // we now have a bit packet array  sparse_after_transpose
    // we now need to run through it row by row and assemble the sparse data from the blocks
    // and then compute the TTC as we know it.
    std::vector<std::uint16_t> rowData{numBunches};
    // std::cout << "row cap" << rowData.capacity() << "\n";

    for (std::size_t rowNr = 0; rowNr < fastDim; rowNr++)
    {
        rowData.clear();

        auto binNr = qbin[rowNr];
        if (binNr < 0)
        {
            continue;
        }

        bool invalidRow = false;
        auto rowStart = rowNr * outSlowDim + 1;
        for (std::size_t slowBlockNr = 0; slowBlockNr < slowBlockNum; slowBlockNr++)
        {
            auto slowBlockStart = rowStart + slowBlockNr * (numBunches + 1);
            // get number of values in this part of the vector:
            auto numElements = out_ptr[slowBlockStart];

            if (numElements == INVALID_ROW)
            {
                invalidRow = true;
                break;
            }
            rowData.insert(rowData.end(), out_ptr + slowBlockStart + 1, out_ptr + slowBlockStart + 1 + numElements);
        }
        if (invalidRow)
        {
            continue;
        }

        count_out[binNr] += 1;

        // do ttc
        for (auto countY = 0; countY < rowData.size(); countY++)
        {
            auto iy = rowData[countY] & 511;              // 0b0000'0001'1111'1111;            // get the index
            auto valueY = (rowData[countY] & 65024) >> 9; // 0b1111'1110'0000'0000) >> 9; // get the value

            // offset due to mem saving:
            auto offset = (iy * (iy + 1)) >> 1;
            // std::cout << "offsets " << iy << " " << offset << "\n";

            // add up photons and bin count
            s_out[binNr * numBunches + iy] += static_cast<unsigned int>(valueY);

            ttc_out[(iy + numBunches * iy - offset) + imageOutDim * binNr] += valueY * valueY;
            // std::cout <<(iy + numBunches * iy - offset) << "\n";
            for (int countX = countY + 1; countX < rowData.size(); countX++)
            {
                auto ix = rowData[countX] & 511;              // 0b0000'0001'1111'1111;            // get the index
                auto valueX = (rowData[countX] & 65024) >> 9; // & 0b1111'1110'0000'0000) >> 9; // get the value

                ttc_out[(ix + numBunches * iy - offset) + imageOutDim * binNr] += valueX * valueY;
            }
        }
    }

#if PRINT
    t2 = high_resolution_clock::now();
    auto us_int_ttc = static_cast<std::int64_t>(duration_cast<microseconds>(t2 - t1).count());
    std::cout << "ttc  us:" << us_int_ttc << "\n";
#endif
}

void computeXPCS_transposed_with_photonization_no_leftover_fastDim_halfttcmem_photonHist(float *panelData, short numBunches, float photonEnergy, std::int8_t *qbin, unsigned int *ttc_out, unsigned int *s_out, unsigned int *count_out, unsigned int *photonCount, short numPhotonsCount)
{

#if PRINT

    using std::chrono::duration;
    using std::chrono::duration_cast;
    using std::chrono::high_resolution_clock;
    using std::chrono::microseconds;

    auto t1 = high_resolution_clock::now();
    auto t2 = high_resolution_clock::now();

    t1 = high_resolution_clock::now();
#endif
    // static tf::Executor executor(32); // can be changed
    static task_thread_pool::task_thread_pool pool{32};
#if PRINT
    t2 = high_resolution_clock::now();
    auto us_int_exec = static_cast<std::int64_t>(duration_cast<microseconds>(t2 - t1).count());
    std::cout << "trheadpool us " << us_int_exec << "\n";
#endif

    constexpr std::uint32_t fastBlockSizeDim = 2048;   // 2048; // 1024; // can be changed
    const std::uint32_t slowBlockSizeDim = numBunches; // can be changed

    constexpr std::size_t fastDim = 128 * 512;
    const std::size_t slowDim = numBunches;

    const std::int32_t imageOutDim = numBunches * (numBunches + 1) >> 1;

    const std::int32_t numSlowBlocks = numBunches / slowBlockSizeDim + 1;

    // std::cout << "numSlowBlocks " << numSlowBlocks << "\n";
    //  [  binNr  numElements numBunches ]
    //  bitpack uint16_t: value (7 bits), index (9 bits)
    //  1 extra for qbin
    //  1 uint16_t for each SlowBlocks that we need to keep track of the number of elements in it.
    //    this uint16_t will be set to 65535 in order to invalidate it
    constexpr uint16_t INVALID_ROW = 65532;
    constexpr uint16_t INVALID_ROW_NAN = 65535;
    constexpr uint16_t INVALID_ROW_MIN = 65534;
    constexpr uint16_t INVALID_ROW_MAX = 65533;

    const std::size_t sparseSize = fastDim * (1 + numBunches + numSlowBlocks);
    // std::vector<std::uint16_t> sparse_after_transpose{sparseSize};
    // auto sparse_after_transpose = std::make_unique_for_overwrite<int[]>(sparseSize);
#if PRINT
    t1 = high_resolution_clock::now();
#endif

    auto sparse_after_transpose = std::unique_ptr<std::uint16_t[]>(new std::uint16_t[sparseSize]);

#if PRINT
    t2 = high_resolution_clock::now();
    auto us_int = static_cast<std::int64_t>(duration_cast<microseconds>(t2 - t1).count());
    std::cout << "allocating mem  us " << us_int << "\n";
#endif
    const std::size_t outSlowDim = 1 + numBunches + numSlowBlocks;
    // # TODO! make this allocation outside! this memory can be initalized once only

    const float *in_ptr = panelData;
    std::uint16_t *out_ptr = sparse_after_transpose.get();

    // for photonization
    float halfPhoton = photonEnergy * 0.5f;
    const float negativeCutoff = photonEnergy * -1.5f;
    const float positiveCutoff = photonEnergy * 50.5f;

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
                    [in_ptr, out_ptr, qbin, numPhotonsCount, photonCount, fastBlockSizeDim, slowBlockSizeDim, fastBlockPos, slowBlockPos, fastDim, slowDim, slowBlockNum, fastBlockNum, numBunches, outSlowDim, halfPhoton, negativeCutoff, positiveCutoff, photonEnergy, INVALID_ROW, INVALID_ROW_MAX, INVALID_ROW_MIN, INVALID_ROW_NAN]()
                    {
                        float _halfPhoton = halfPhoton;
                        for (std::size_t slow = 0; slow < slowBlockSizeDim; slow++)
                        {

                            for (std::size_t fast = 0; fast < fastBlockSizeDim; fast++)
                            {

                                // if the bin Nr is -1 (pixel is masked or not in any q bin, ship)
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
                                    // std::cout << "INVALID ROW found   " << fastBlockPos + fast << " " << slowBlockPos + slow << "   \n";
                                    continue;
                                }
                                // get the value at the given position
                                const float value = in_ptr[fastBlockPos + slowBlockPos * fastDim + fast + slow * fastDim];

                                // values that get rounded to -2 photons or below are treated as NaNs: we invalidate the entire row
                                // values that are above positive cutoff (50 or more photons) are treated as NaNs: we invalidate the entire row

                                if (!std::isfinite(value))
                                {
                                    // invalidate row for this block
                                    // std::cout << "INVALID ROW set  " << fastBlockPos + fast << " " << slowBlockPos + slow << "    nan value \n";
                                    out_ptr[slowBlockStart] = INVALID_ROW_NAN;
                                    continue;
                                }
                                if (value < negativeCutoff)
                                {
                                    // std::cout << "INVALID ROW set  " << fastBlockPos + fast << " " << slowBlockPos + slow << "   below negative cutoff \n";
                                    //  invalidate row for this block
                                    out_ptr[slowBlockStart] = INVALID_ROW_MIN;
                                    continue;
                                }
                                if (value > positiveCutoff)
                                {
                                    // std::cout << "INVALID ROW set  " << fastBlockPos + fast << " " << slowBlockPos + slow << "   above positive cutoff \n";
                                    //   invalidate row for this block
                                    out_ptr[slowBlockStart] = INVALID_ROW_MAX;
                                    continue;
                                }

                                _halfPhoton = photonEnergy * 0.5f;

                                // values that get rounded to -1 or 0 count as 0
                                if (value < _halfPhoton)
                                {
                                    // std::cout << "ROW " << fastBlockPos + fast << "  COLUMN  " << slowBlockPos + slow << " value " << value << "\n";
                                    // std::cout << "IS BELOW HALF PHOTON  " << _halfPhoton << "\n";
                                    //  do nothing
                                    // photonCount[0] += 1;
                                    continue;
                                }

                                // std::cout << "ROW " << fastBlockPos + fast << "  COLUMN  " << slowBlockPos + slow << " value " << value << "\n";

                                for (std::uint16_t uintValue = 1; uintValue < 50; uintValue++)
                                {
                                    _halfPhoton += photonEnergy;
                                    if (value < _halfPhoton)
                                    {

                                        // pixel number in the row
                                        const std::uint16_t pos = static_cast<std::uint16_t>(slowBlockPos + slow);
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
    //    t2 = high_resolution_clock::now();
    //   auto us_int_makingtask = static_cast<std::int64_t>(duration_cast<microseconds>(t2 - t1).count());
    //    std::cout << "us_int_makingtask  us:" << us_int_makingtask << "\n";

#if PRINT
    t1 = high_resolution_clock::now();
#endif

    pool.wait_for_tasks();
#if PRINT
    t2 = high_resolution_clock::now();
    auto us_int_transposing = static_cast<std::int64_t>(duration_cast<microseconds>(t2 - t1).count());
    std::cout << "transposing and photonizing us:" << us_int_transposing << "\n";

    t1 = high_resolution_clock::now();
#endif

    // we now have a bit packet array  sparse_after_transpose
    // we now need to run through it row by row and assemble the sparse data from the blocks
    // and then compute the TTC as we know it.
    std::vector<std::uint16_t> rowData{numBunches};
    // std::cout << "row cap" << rowData.capacity() << "\n";

    for (std::size_t rowNr = 0; rowNr < fastDim; rowNr++)
    {
        // if the pixel is masked or not in any q bin, ignore this pixel
        auto binNr = qbin[rowNr];
        if (binNr < 0)
        {
            continue;
        }

        rowData.clear();

        bool invalidRow = false;
        auto rowStart = rowNr * outSlowDim + 1;
        for (std::size_t slowBlockNr = 0; slowBlockNr < slowBlockNum; slowBlockNr++)
        {
            auto slowBlockStart = rowStart + slowBlockNr * (numBunches + 1);
            // get number of values in this part of the vector:
            auto numElements = out_ptr[slowBlockStart];

            if (numElements > INVALID_ROW)
            {
                invalidRow = true;

                switch (numElements)
                {
                case INVALID_ROW_NAN:
                    // std::cout << "INVALID NAN ROW found  " << rowNr <<  "\n";
                    photonCount[numPhotonsCount - 1] += 1;
                    break;
                case INVALID_ROW_MIN:
                    // std::cout << "INVALID MIN ROW found  " << rowNr <<  "\n";
                    photonCount[numPhotonsCount - 2] += 1;
                    break;
                case INVALID_ROW_MAX:
                    // std::cout << "INVALID MAX ROW found  " << rowNr <<  "\n";
                    photonCount[numPhotonsCount - 3] += 1;
                    break;
                default:
                    // std::cout << "INVALID DEFAULT ROW found  " << rowNr <<  "\n";
                    break;
                }
                break;
            }
            rowData.insert(rowData.end(), out_ptr + slowBlockStart + 1, out_ptr + slowBlockStart + 1 + numElements);
        }
        if (invalidRow)
        {
            continue;
        }

        count_out[binNr] += 1;

        // do ttc and photon count
        for (auto countY = 0; countY < rowData.size(); countY++)
        {
            auto iy = rowData[countY] & 511;              // 0b0000'0001'1111'1111;            // get the index
            auto valueY = (rowData[countY] & 65024) >> 9; // 0b1111'1110'0000'0000) >> 9; // get the value

            if (valueY < numPhotonsCount - 5)
            {
                photonCount[valueY] += 1;
            }
            else
            {
                photonCount[numPhotonsCount - 5] += 1;
            }
            photonCount[numPhotonsCount - 4] += valueY;

            // offset due to mem saving:
            auto offset = (iy * (iy + 1)) >> 1;
            // std::cout << "offsets " << iy << " " << offset << "\n";

            // add up photons and bin count
            s_out[binNr * numBunches + iy] += static_cast<unsigned int>(valueY);

            ttc_out[(iy + numBunches * iy - offset) + imageOutDim * binNr] += valueY * valueY;
            // std::cout <<(iy + numBunches * iy - offset) << "\n";
            for (int countX = countY + 1; countX < rowData.size(); countX++)
            {
                auto ix = rowData[countX] & 511;              // 0b0000'0001'1111'1111;            // get the index
                auto valueX = (rowData[countX] & 65024) >> 9; // & 0b1111'1110'0000'0000) >> 9; // get the value

                ttc_out[(ix + numBunches * iy - offset) + imageOutDim * binNr] += valueX * valueY;
            }
        }
        photonCount[0] += numBunches - rowData.size();
    }

#if PRINT
    t2 = high_resolution_clock::now();
    auto us_int_ttc = static_cast<std::int64_t>(duration_cast<microseconds>(t2 - t1).count());
    std::cout << "ttc  us:" << us_int_ttc << "\n";
#endif
}

std::unique_ptr<float[]> computeCommonModes64x64(task_thread_pool::task_thread_pool &pool, const float *panelData, short numBunches)
{
    const auto numCommonModes = numBunches * 16;
    auto commonModes = std::unique_ptr<float[]>(new float[numCommonModes]);

    return commonModes;
}
/*
struct sparseDataShape
{
    std::size_t fastDim;
    std::size_t outSlowDim;
    std::size_t numSlowBlocks;
};

sparseDataShape tranposePhotonizeSparsify(task_thread_pool::task_thread_pool &pool, const float *panelData, short numBunches, std::uint16_t *memoryForSparse, int size, float photonEnergy, std::int8_t *qbin)
{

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
    constexpr uint16_t INVALID_ROW = 65532;
    constexpr uint16_t INVALID_ROW_NAN = 65535;
    constexpr uint16_t INVALID_ROW_MIN = 65534;
    constexpr uint16_t INVALID_ROW_MAX = 65533;

    if (size != fastDim * (1 + numBunches + numSlowBlocks))
    {
        std::cout << "ERROR: memory for sparse data has size " << size << " but " << fastDim * (1 + numBunches + numSlowBlocks) << " is needed!\n";
        return sparseDataShape{0, 0, 0};
    }

    // const std::size_t sparseSize = fastDim * (1 + numBunches + numSlowBlocks);
    //  this memory comes from outside!!!! ensure that it has the correct size!!
    // auto sparse_after_transpose = std::unique_ptr<std::uint16_t[]>(new std::uint16_t[sparseSize]);

    const float *in_ptr = panelData;
    std::uint16_t *out_ptr = memoryForSparse;

    // for photonization
    float halfPhoton = photonEnergy * 0.5f;
    const float negativeCutoff = photonEnergy * -1.5f;
    const float positiveCutoff = photonEnergy * 50.5f;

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
                    [in_ptr, out_ptr, qbin, fastBlockSizeDim, slowBlockSizeDim, fastBlockPos, slowBlockPos, fastDim, slowDim, slowBlockNum, fastBlockNum, numBunches, outSlowDim, halfPhoton, negativeCutoff, positiveCutoff, photonEnergy, INVALID_ROW, INVALID_ROW_MAX, INVALID_ROW_MIN, INVALID_ROW_NAN]()
                    {
                        float _halfPhoton = halfPhoton;
                        for (std::size_t slow = 0; slow < slowBlockSizeDim; slow++)
                        {

                            for (std::size_t fast = 0; fast < fastBlockSizeDim; fast++)
                            {

                                // if the bin Nr is -1 (pixel is masked or not in any q bin, ship)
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
                                const float value = in_ptr[fastBlockPos + slowBlockPos * fastDim + fast + slow * fastDim];

                                // values that get rounded to -2 photons or below are treated as NaNs: we invalidate the entire row
                                // values that are above positive cutoff (50 or more photons) are treated as NaNs: we invalidate the entire row

                                if (!std::isfinite(value))
                                {
                                    // invalidate row for this block
                                    out_ptr[slowBlockStart] = INVALID_ROW_NAN;
                                    continue;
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

                                        // std::cout << "ROW " << fastBlockPos + fast << "  COLUMN  " << pos << " value " << uintValue << "\n";

                                        // increment the size of the vector and get the size back
                                        std::uint16_t idx = (++out_ptr[slowBlockStart]);
                                        // and store the bt packed value in this position
                                        out_ptr[slowBlockStart + idx] = bitpackedValues;
                                        break;
                                    }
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

    return sparseDataShape{fastDim, outSlowDim, slowBlockNum};
}

*/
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
    unsigned int *s_off_out)
{
    const std::int32_t imageOutDim = numBunches * (numBunches + 1) >> 1;
    const std::int32_t ttc_off_dimension = numBunches * numBunches;

#if PRINT
    using std::chrono::duration;
    using std::chrono::duration_cast;
    using std::chrono::high_resolution_clock;
    using std::chrono::microseconds;

    auto t1 = high_resolution_clock::now();
    auto t2 = high_resolution_clock::now();

    t1 = high_resolution_clock::now();
#endif

    // static tf::Executor executor(32); // can be changed
    static task_thread_pool::task_thread_pool pool{32};
#if PRINT
    t2 = high_resolution_clock::now();
    auto us_int_exec = static_cast<std::int64_t>(duration_cast<microseconds>(t2 - t1).count());
    std::cout << "trheadpool us " << us_int_exec << "\n";
#endif

    // common modes is a container of numBunchesx16 numbers that hold the common mode for each 64x64 block
    // auto commonModes = computeCommonModes64x64(pool, panelData, numBunches)

    auto sparseDataShape = tranposePhotonizeSparsify<float>(pool, panelData, numBunches, memoryForSparse_out, size, photonEnergy, qbin);
    if (sparseDataShape.fastDim == 0)
    {

        return;
    }
    // memoryForSparse now contains the sparsefied data

    constexpr uint16_t INVALID_ROW = 65532;
    constexpr uint16_t INVALID_ROW_NAN = 65535;
    constexpr uint16_t INVALID_ROW_MIN = 65534;
    constexpr uint16_t INVALID_ROW_MAX = 65533;

    // we now have a bit packet array  sparse_after_transpose
    // we now need to run through it row by row and assemble the sparse data from the blocks
    // and then compute the TTC as we know it.
    std::vector<std::uint16_t> rowData{static_cast<std::size_t>(numBunches)};
    std::vector<std::uint16_t> rowDataPastTrain{static_cast<std::size_t>(numBunches)};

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
                case INVALID_ROW_NAN:
                    // std::cout << "INVALID NAN ROW found  " << rowNr <<  "\n";
                    photonCount[numPhotonsCount - 1] += 1;
                    break;
                case INVALID_ROW_MIN:
                    // std::cout << "INVALID MIN ROW found  " << rowNr <<  "\n";
                    photonCount[numPhotonsCount - 2] += 1;
                    break;
                case INVALID_ROW_MAX:
                    // std::cout << "INVALID MAX ROW found  " << rowNr <<  "\n";
                    photonCount[numPhotonsCount - 3] += 1;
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

        // assemble the data for the past train:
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

        // we only compute auto and off correlation if both prev and current row is valid
        // note that this is a nice computational simplication. in theory we dont not this to have this,
        // however, it would increase bookkeeping. For now, this seems OK.

        // we are about to do a correlation! increase the counter for the corresponding bin!
        count_out[binNr] += 1;

        for (auto countY = 0; countY < rowData.size(); countY++)
        {
            // get the index
            auto iy = rowData[countY] & 511; // 0b0000'0001'1111'1111;
            // get the value
            auto valueY = (rowData[countY] & 65024) >> 9; // 0b1111'1110'0000'0000) >> 9;

            // photon statistics
            if (valueY < numPhotonsCount - 5)
            {
                photonCount[valueY] += 1;
            }
            else
            {
                photonCount[numPhotonsCount - 5] += 1;
            }
            photonCount[numPhotonsCount - 4] += valueY;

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
        photonCount[0] += numBunches - rowData.size();
    }

#if PRINT
    t2 = high_resolution_clock::now();
    auto us_int_ttc = static_cast<std::int64_t>(duration_cast<microseconds>(t2 - t1).count());
    std::cout << "ttc  us:" << us_int_ttc << "\n";
#endif
}

void computeXPCS_transposed_with_photonization_no_leftover_fastDim_halfttcmem_photonHist_clean_JoPlot(
    float *panelData,
    short numBunches,
    float photonEnergy,
    std::int8_t *qbin,
    unsigned int *ttc_out,
    unsigned int *s_out,
    unsigned int *count_out,
    unsigned int *photonCount,
    unsigned int *PhotonCountPerBunchPerQbin, // has dimension  numBunches*numBins*4  (we count 1, 2 and 3 photons, and total number of photons)
    short numPhotonsCount,
    std::uint16_t *memoryForSparse_out,
    bool doOffCorrelation,
    std::uint16_t *memoryForSparsePrevTrain,
    int size,
    unsigned int *ttc_off_out,
    unsigned int *s_off_out,
    float *timing)
{
    using std::chrono::duration;
    using std::chrono::duration_cast;
    using std::chrono::high_resolution_clock;
    using std::chrono::microseconds;
    auto t1 = high_resolution_clock::now();
    auto t2 = high_resolution_clock::now();

    t1 = high_resolution_clock::now();

    const std::int32_t imageOutDim = numBunches * (numBunches + 1) >> 1;
    const std::int32_t ttc_off_dimension = numBunches * numBunches;

    // static tf::Executor executor(32); // can be changed
    static task_thread_pool::task_thread_pool pool{32};

    auto sparseDataShape = tranposePhotonizeSparsify<float>(pool, panelData, numBunches, memoryForSparse_out, size, photonEnergy, qbin);
    if (sparseDataShape.fastDim == 0)
    {

        return;
    }

    t2 = high_resolution_clock::now();
    timing[0] = static_cast<float>(duration_cast<microseconds>(t2 - t1).count());

    // memoryForSparse now contains the sparsefied data
    t1 = high_resolution_clock::now();

    constexpr uint16_t INVALID_ROW = 65532;
    constexpr uint16_t INVALID_ROW_NAN = 65535;
    constexpr uint16_t INVALID_ROW_MIN = 65534;
    constexpr uint16_t INVALID_ROW_MAX = 65533;

    std::optional<float> test = 0.0f;
    // we now have a bit packet array  sparse_after_transpose
    // we now need to run through it row by row and assemble the sparse data from the blocks
    // and then compute the TTC as we know it.
    std::vector<std::uint16_t> rowData{static_cast<std::size_t>(numBunches)};
    std::vector<std::uint16_t> rowDataPastTrain{static_cast<std::size_t>(numBunches)};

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
                case INVALID_ROW_NAN:
                    // std::cout << "INVALID NAN ROW found  " << rowNr <<  "\n";
                    photonCount[numPhotonsCount - 1] += 1;
                    break;
                case INVALID_ROW_MIN:
                    // std::cout << "INVALID MIN ROW found  " << rowNr <<  "\n";
                    photonCount[numPhotonsCount - 2] += 1;
                    break;
                case INVALID_ROW_MAX:
                    // std::cout << "INVALID MAX ROW found  " << rowNr <<  "\n";
                    photonCount[numPhotonsCount - 3] += 1;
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
        // note that this is a nice computational simplication. in theory we dont not this to have this,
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
            if (valueY < numPhotonsCount - 5)
            {
                if (valueY < 4)
                {
                    PhotonCountPerBunchPerQbin[joPhotonCountIndex + valueY] += 1;
                }
                photonCount[valueY] += 1;
            }
            else
            {
                photonCount[numPhotonsCount - 5] += 1;
            }
            photonCount[numPhotonsCount - 4] += valueY;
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
}

std::optional<std::vector<std::uint16_t>> get_row(std::size_t rowNr, std::uint16_t *memory, short numBunches, SparseDataShape shape, unsigned int *photonCount, short numPhotonsCount) 
{

    constexpr uint16_t INVALID_ROW = 65532;  
    constexpr uint16_t INVALID_ROW_NAN = 65535;
    constexpr uint16_t INVALID_ROW_MIN = 65534;
    constexpr uint16_t INVALID_ROW_MAX = 65533;
    std::optional<std::vector<std::uint16_t>> rowData{static_cast<std::size_t>(numBunches)};
    bool invalidRow = false;
    auto rowStart = rowNr * shape.outSlowDim + 1;
    for (std::size_t slowBlockNr = 0; slowBlockNr < shape.numSlowBlocks; slowBlockNr++)
    {
        auto slowBlockStart = rowStart + slowBlockNr * (numBunches + 1);
        // get number of values in this part of the vector:
        auto numElements = memory[slowBlockStart];

        if (numElements > INVALID_ROW)
        {
            invalidRow = true;

            if (photonCount != nullptr)
            {
                switch (numElements)
                {
                case INVALID_ROW_NAN:
                    photonCount[numPhotonsCount - 1] += 1;
                    break;
                case INVALID_ROW_MIN:
                    photonCount[numPhotonsCount - 2] += 1;
                    break;
                case INVALID_ROW_MAX:
                    photonCount[numPhotonsCount - 3] += 1;
                    break;
                default:
                    break;
                }
            }

            break;
        }

        rowData.value().insert(rowData.value().end(), memory + slowBlockStart + 1, memory + slowBlockStart + 1 + numElements);
    }
    if (invalidRow)
    {
        rowData = std::nullopt;
    }
    return rowData;
}



void make_mask(
    task_thread_pool::task_thread_pool &pool, 
    const std::uint16_t* data_to_mask_from, // a 512x128 image that is the basis for the mask (e.g. accumulating sum)
    const bool log, 
    std::uint16_t* data_to_mask, // a ptr to memoryForSparse_out
    const std::int8_t* xValues, // x values for the fitting, a 64 x 1024 array that specifies which values to use
    const std::int8_t* yValues, // y values for the fitting, a 64 x 1024 array that specifies which values to use
    short numBunches,
    float single_image_masking_percentile,
    float* visual_mask,
    float* visual_std_diff,
    float* visual_mask_data,
    float* visual_approx)
{
    
    constexpr std::uint16_t DONT_USE_IN_SINGLE_IMAGE_MASK = 32768;
    auto mask_block = [&, DONT_USE_IN_SINGLE_IMAGE_MASK](auto fastBlockNr, auto slowBlockNr)
    {    
        
        auto blockNr = fastBlockNr + 4*slowBlockNr;

        //double likelyRatio = 0.5f;
        //double certainRatio = 0.35f;
        double likelyRatio = 0.9f;
        double certainRatio = 0.7f;
        double MSSE_LAMBDA = 3.0f;
        char stretch2CornersOpt = 4;
        double minimumResidual = 0.0f;
        char optIters = 10;
        
        std::array<double, 4> mP;
        std::array<double, 4> mP_Init;
        
        std::array<double, 1024> x;
        std::array<double, 1024> y;
        std::array<double, 1024> z;
        std::array<double, 1024> x_copy;
        std::array<double, 1024> y_copy;
        std::array<double, 1024> z_copy;

        // fill x and y
        auto blockOffset = blockNr*1024;
        int N = 1024;

        std::size_t blockStartIdx = (fastBlockNr + slowBlockNr*4*32)*32;

        auto block_pos_to_pixelNr = [&](auto fastPos, auto slowPos)
        {
            auto val = static_cast<std::size_t>(blockStartIdx + fastPos + 128*slowPos);
            return val;
        };
        


        std::default_random_engine generator;
        std::normal_distribution<double> dist(0.0, 3.5);


        if (log)
        {
            std::size_t idx_skip = 0;
            for (auto idx = 0; idx < 1024; ++idx)
            {   
                std::cerr << blockNr << " " << idx << "\n";
                auto xVal = xValues[blockOffset+idx];
                auto yVal = yValues[blockOffset+idx];
                auto value = data_to_mask_from[block_pos_to_pixelNr(yVal,xVal)];
                
                if (xVal == -1)
                {
                    N = idx-idx_skip;
                    break;
                }

                if (value == 32768)
                {
                    idx_skip += 1;
                    continue;
                }
                
                x[idx-idx_skip] = static_cast<double>(xVal);
                y[idx-idx_skip] = static_cast<double>(yVal);
                
                double value_ = static_cast<double>(value);
                
                z[idx-idx_skip] = std::log1p( value_);
            }
        }
        else
        {
            std::size_t idx_skip = 0;
            for (auto idx = 0; idx < 1024; ++idx)
            {
                std::cerr << blockNr << " " << idx << "\n";
                auto xVal = xValues[blockOffset+idx];
                auto yVal = yValues[blockOffset+idx];
                auto value = data_to_mask_from[block_pos_to_pixelNr(yVal,xVal)];
                
                if (xVal == -1)
                {
                    N = idx-idx_skip;
                    break;
                }

                if (value == 32768)
                {
                    idx_skip += 1;
                    continue;
                }
                
                x[idx-idx_skip] = static_cast<double>(xVal);
                y[idx-idx_skip] = static_cast<double>(yVal);
                z[idx-idx_skip] = static_cast<double>(dist(generator) + static_cast<double>(value));
             }
        }
        
        
        auto block_idx_to_pixelNr = [&blockStartIdx,&x,&y, N](std::size_t idx)
        {
            auto val = static_cast<std::size_t>(blockStartIdx + y[idx] + 128*x[idx]);
            return val;
        };

        mP.fill(0);
        mP_Init.fill(0);
        

        if (N > 0)
        {
        mP_Init[2] = z[0];    
        

        
        x_copy = x;
        y_copy = y;
        z_copy = z;
        RobustAlgebraicPlaneFitting(
            x_copy.data(), 
            y_copy.data(), 
            z_copy.data(), 
            mP.data(), 
            mP_Init.data(),
            N, likelyRatio,
			certainRatio,
            MSSE_LAMBDA,
			stretch2CornersOpt,
            minimumResidual,
			optIters);
        }

        auto set_pixel_to_masked = [&data_to_mask, numBunches](auto pixelNr)
        {
           data_to_mask[ pixelNr * (3 + numBunches) +1] = 65532;
        };

        std::cout << blockNr << " " << N << " " << fastBlockNr << " " << slowBlockNr << "\n";
        std::cout << mP[0] << " " <<  mP[1] << " " <<  mP[2] << " " <<  mP[3] << "\n";

        if (mP[3] == 0.0f)
        {
            for (auto idx = 0; idx< N; ++idx)
            {
                auto approx = mP[0]*x[idx] + mP[1]*y[idx] + mP[2];
                auto sigma_diff = (approx-z[idx]);

                
                auto pixelNr = block_idx_to_pixelNr(idx);


                
                // pixel is not masked
                visual_mask[pixelNr] = 0.0f;
                visual_mask_data[pixelNr] = data_to_mask_from[pixelNr];
                
                visual_std_diff[pixelNr] = static_cast<float>(sigma_diff);
                visual_approx[pixelNr] = static_cast<float>(approx);
            }

        }
        else
        {
            float sigma_inv = 1/mP[3];
            for (auto idx = 0; idx< N; ++idx)
            {
                auto approx = mP[0]*x[idx] + mP[1]*y[idx] + mP[2];
                auto sigma_diff = (approx-z[idx])*sigma_inv;

                
                auto pixelNr = block_idx_to_pixelNr(idx);


                if (std::abs(sigma_diff) > 2.0f)
                {
                    // this pixel is masked! 
                    set_pixel_to_masked(pixelNr);

                    
                    visual_mask[pixelNr] = -0.9f;
                    visual_mask_data[pixelNr] = 0.0f;
                }
                else
                {
                    // pixel is not masked
                    visual_mask[pixelNr] = 0.0f;
                    visual_mask_data[pixelNr] = static_cast<float>(data_to_mask_from[pixelNr]);
                }
                visual_std_diff[pixelNr] = static_cast<float>(sigma_diff);
                visual_approx[pixelNr] = static_cast<float>(approx);
            }
        }


     
    };

    auto mask_block_home_made = [&](auto fastBlockNr, auto slowBlockNr)
    {    
        
        
        auto blockNr = fastBlockNr + 4*slowBlockNr;
        
        std::array<std::int8_t, 1024> x;
        std::array<std::int8_t, 1024> y;
        std::array<float, 1024> z;
    
        // fill x and y
        auto blockOffset = blockNr*1024;
        int N = 1024;

        std::size_t blockStartIdx = (fastBlockNr + slowBlockNr*4*32)*32;

        auto block_pos_to_pixelNr = [&](auto fastPos, auto slowPos)
        {
            auto val = static_cast<std::size_t>(blockStartIdx + fastPos + 128*slowPos);
            return val;
        };
        
        if (log)
        {
            std::size_t idx_skip = 0;
            for (auto idx = 0; idx < 1024; ++idx)
            {   
                auto xVal = xValues[blockOffset+idx];
                auto yVal = yValues[blockOffset+idx];
                auto value = data_to_mask_from[block_pos_to_pixelNr(yVal,xVal)];
                
                if (xVal == -1)
                {
                    N = idx-idx_skip;
                    break;
                }

                if (value == 32768)
                {
                    idx_skip += 1;
                    continue;
                }
                
                x[idx-idx_skip] = xVal;
                y[idx-idx_skip] = yVal;  
                auto value_ = static_cast<float>(value);
                z[idx-idx_skip] = std::log1p( value_);
            }
        }
        else
        {
            std::size_t idx_skip = 0;
            for (auto idx = 0; idx < 1024; ++idx)
            {   
                auto xVal = xValues[blockOffset+idx];
                auto yVal = yValues[blockOffset+idx];
                auto value = data_to_mask_from[block_pos_to_pixelNr(yVal,xVal)];
                
                if (xVal == -1)
                {
                    N = idx-idx_skip;
                    break;
                }

                if (value == 32768)
                {
                    idx_skip += 1;
                    continue;
                }
                
                x[idx-idx_skip] = xVal;
                y[idx-idx_skip] = yVal;  
                auto value_ = static_cast<float>(value);
                z[idx-idx_skip] = value_;
            }
        }
        
        if (N == 0)
        {
            return;
        }
        
        auto block_idx_to_pixelNr = [&blockStartIdx,&x,&y, N](std::size_t idx)
        {
            auto val = static_cast<std::size_t>(blockStartIdx + y[idx] + 128*x[idx]);
            return val;
        };

      
        auto set_pixel_to_masked = [&](auto pixelNr)
        {
           data_to_mask[ pixelNr * (3 + numBunches) +1] = 65532;
           visual_mask[pixelNr] = -0.9f;
        };
        const std::size_t stat_init_length = N-1;

        if (N>stat_init_length)
        {
        
        
        auto findInitialMaxDiffForOK = [&]()
        {
            const std::size_t numMaxValues = std::max( 1, static_cast<int>(std::round((1.0f-single_image_masking_percentile)*static_cast<float>(N-1))) );
            
            std::vector<float> maxValues(numMaxValues, 0.0f);
            //maxValues.fill(0.0f);
            for (auto idx = 0; idx< stat_init_length; ++idx)
            {
                float value = static_cast<float>(std::abs(z[idx] - z[idx+1]));

                // put value in coresponding place if 
                int place = -1;
                for (auto idx = 0; idx < numMaxValues; ++idx)
                {
                    auto this_value = maxValues[idx];
                    if (value <= this_value)
                    {
                        break;
                    }
                    place = idx;
                }

                // push elements down!
                if (place != -1)
                {
                    for (int i=1; i<=place; ++i)
                    {
                        maxValues[i-1] = maxValues[i];
                    }
                    maxValues[place] = value;
                }
                
            }
        
            return maxValues[0];
        };
        
        
        auto currentMaxDiffForOK = findInitialMaxDiffForOK();
        

        auto process_diff_value = [&](auto diff_value, auto idx)
        {
            if (diff_value < 0)
            {
                // neightbouring pixel values are higher
                // pixel idx is not a peak, 
                // All OK, 
                return;
            }
        
            auto pixelNr = block_idx_to_pixelNr(idx);
            
            visual_std_diff[pixelNr] = diff_value;
            //std::cout << " diff value " << diff_value;
            if (diff_value > currentMaxDiffForOK) //1.0f)
            {
                //std::cout << " above" << currentMaxDiffForOK << "MASKED! \n";
                set_pixel_to_masked(pixelNr);
            }
            else
            {
               // std::cout << " below" << currentMaxDiffForOK << "\n";
               // if (diff_value/currentMaxDiffForOK > 1.0f)
               // {
               ////     std::cout << "MAX DIFF INCREASED TO " << diff_value << " from " << currentMaxDiffForOK << "\n";
               //     currentMaxDiffForOK = diff_value;
               // }
                visual_mask_data[pixelNr] = static_cast<float>(data_to_mask_from[pixelNr]);
            }

        };

        

        float diff_value_backwrd = 0.0f;
        float diff_value_forwrd_ = 0.0f;
        // check first value
        {
            // diff value value to front, this is positive if z[0] is a peak
            float diff_value = static_cast<float>(z[0] - z[1]);
            
            process_diff_value(diff_value, 0);

            diff_value_backwrd = diff_value;

        }
        // check values 1 to N-1 
        for (auto idx = 1; idx< N-1; ++idx)
        {
            // this is positive if z[idx] is a peak
            diff_value_forwrd_ = static_cast<float>(z[idx] - z[idx+1]);
            
            float diff_value = std::min(-diff_value_backwrd, diff_value_forwrd_);
            
            process_diff_value(diff_value, idx); 

            diff_value_backwrd = diff_value_forwrd_;

            
        }
        // check value N-1
        {
            process_diff_value(-diff_value_backwrd, N-1); 
        }
        
        }
        

        
    };



    for (auto slowBlockNr = 0; slowBlockNr < 16; ++slowBlockNr)
    {
        for (auto fastBlockNr = 0; fastBlockNr < 4; ++fastBlockNr)
        {

            mask_block_home_made(fastBlockNr, slowBlockNr);
            //mask_block(fastBlockNr, slowBlockNr);
        }
    }
             
             
  //  """ fit a plane assuming a Gaussian noise to data points with x, y and z.
  //  The plane is supposed to be z = ax + by + Normal(Rmean, RSTD^2)
  //  Input arguments
  //  ~~~~~~~~~~~~~~~
  //      inX: vector of data points x
  //      inY: vector of data points y
  //      inZ: vector of data points z
  //      MSSE_LAMBDA : How far (normalized by STD of the Gaussian) from the 
  //                      mean of the Gaussian, data is considered inlier.
  //                      default: 3.0
  //      likelyRatio: A rough but certain guess of ratio of inliers, between 0 and 1, e.g. 0.5. 
  //                  Choose the likelyRatio to be as high as you are sure the ratio of data is inlier.
  //                  if you are not sure at all, refer to the note above this code.
  //                  default : 0.5
  //      certainRatio: We'd like to make a sample out of worst inliers from data points that are
  //                     between certainRatio and likelyRatio of sorted residuals.
  //                     set it to 0.9*likelyRatio, if N is number of data points, then make sure that
  //                     (likelyRatio - certainRatio)*N>4, 
  //                     it is best if certainRatio*N>12 then MSSE makes sense
  //                     otherwise the code may return non-robust results.        
  //  Output
  //  ~~~~~~
  //      4 parameters, a, b, Rmean, RSTD (your plane would be out[0]x + out[1]y + out[2]) 
  //  """

}

void computeXPCS_accumulating_sum(
    float *panelData, // data of detector in units [keV] of shape < numBunches x slow scan dim x fast scan dim > Note Slow Scan Dim and Fast Scan Dim are hardcoded to be 512 x 128, i.e. for AGIPD
    short numBunches, // specifies the slowest dimenstion size of panelData, see above. 
    float photonEnergy, // photon energy in [keV] 
    std::int8_t *qbin, // bin mask data of shape <slow scan dim x fast scan dim> with value -1 (ignore) and 0... numBins -1  
    // that define in which q bin the corresponding pixel should be
    std::int8_t *qbin_adaptive_mask, // bin mask data of shape <slow scan dim x fast scan dim> with value -1 (ignore) and 0... numBins -1  
    // that define in which q bin the corresponding pixel should be. This includes masked pixel that are masked based on the adaptive masking implemented in this 
    // algortihm 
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
    float *timing, // memory to write timing information in, has shape <3>
    // masking related memory, experimental use only at this point:
    std::uint64_t* accumulating_sum, 
    std::uint64_t* accumulating_nr_lit_bunch,
    std::int8_t* xValues, // x values for the fitting, a 64 x 1024 array that specifies which values to use
    std::int8_t* yValues, // y values for the fitting, a 64 x 1024 array that specifies which values to use
    float* visual_mask,
    float* visual_std_diff,
    float* visual_mask_data,
    float* visual_approx,
    bool single_image_masking,
    float single_image_masking_percentile,
    bool single_image_masking_log)
{

}
//
//    // using namespaces for timing
//    using std::chrono::duration;
//    using std::chrono::duration_cast;
//    using std::chrono::high_resolution_clock;
//    using std::chrono::microseconds;
//
//    // init timing clocks
//    auto t1 = high_resolution_clock::now();
//    auto t2 = high_resolution_clock::now();
//
//    // threadpool
//    
//    // static tf::Executor executor(32); // can be changed
//    static task_thread_pool::task_thread_pool pool{32};
//
//    
//    t1 = high_resolution_clock::now(); // timing of the tranposing, photonize, sparsify function    
//
//    auto sparseDataShape = tranposePhotonizeSparsify<float>(
//        pool, 
//        panelData, 
//        numBunches, 
//        memoryForSparse_out, 
//        size, 
//        photonEnergy, 
//        qbin,
//        accumulating_sum,
//        accumulating_nr_lit_bunch);
//    if (sparseDataShape.fastDim == 0)
//    {
//        return;
//    }
//    t2 = high_resolution_clock::now();
//    timing[0] = static_cast<float>(duration_cast<microseconds>(t2 - t1).count());
//
//    t1 = high_resolution_clock::now();
//    if (single_image_masking)
//    {
//        make_mask(pool, 
//        image_sum, 
//        single_image_masking_log,
//        memoryForSparse_out,
//        xValues,
//        yValues,
//        numBunches,
//        single_image_masking_percentile,
//        visual_mask,
//        visual_std_diff,
//        visual_mask_data,
//        visual_approx);
//    }
//
//    t2 = high_resolution_clock::now();
//    timing[2] = static_cast<float>(duration_cast<microseconds>(t2 - t1).count()); // mask
//
//
//    // memoryForSparse now contains the sparsefied data
//    t1 = high_resolution_clock::now();
//
//
//    // we now have a bit packet array  sparse_after_transpose
//    // we now need to run through it row by row and assemble the sparse data from the blocks
//    // and then compute the TTC as we know it.
//        
//    constexpr uint16_t INVALID_ROW = 65531;
//    constexpr uint16_t INVALID_ROW_NAN = 65535;
//    constexpr uint16_t INVALID_ROW_MIN = 65534;
//    constexpr uint16_t INVALID_ROW_MAX = 65533;
//    constexpr uint16_t INVALID_MASKED = 65532;
//
//    std::vector<std::uint16_t> rowData{static_cast<std::size_t>(numBunches)};
//    std::vector<std::uint16_t> rowDataPastTrain{static_cast<std::size_t>(numBunches)};
//
//    const std::int32_t imageOutDim = (numBunches * (numBunches + 1)) >> 1; // dimension of the TTCF autocorrelation
//    const std::int32_t ttc_off_dimension = numBunches * numBunches; // dimension of the TTCF off correlation
//
//
//    for (std::size_t rowNr = 0; rowNr < sparseDataShape.fastDim; rowNr++)
//    {
//        // if the pixel is masked or not in any q bin, ignore this pixel
//        auto binNr = qbin_adaptive_mask[rowNr];
//        if (binNr < 0)
//        {
//            continue;
//        }
//
//        rowData.clear();
//        rowDataPastTrain.clear();
//
//        // assemble the data for the current train
//        bool invalidRow = false;
//        auto rowStart = rowNr * sparseDataShape.outSlowDim + 1;
//        for (std::size_t slowBlockNr = 0; slowBlockNr < sparseDataShape.numSlowBlocks; slowBlockNr++)
//        {
//            auto slowBlockStart = rowStart + slowBlockNr * (numBunches + 1);
//            // get number of values in this part of the vector:
//            auto numElements = memoryForSparse_out[slowBlockStart];
//
//            if (numElements > INVALID_ROW)
//            {
//                invalidRow = true;
//
//                switch (numElements)
//                {
//                case INVALID_MASKED:
//                    // std::cout << "INVALID MASKED ROW found  " << rowNr <<  "\n";
//                    photonCount[15] += 1;
//                    break;
//                case INVALID_ROW_NAN:
//                    // std::cout << "INVALID NAN ROW found  " << rowNr <<  "\n";
//                    photonCount[14] += 1;
//                    break;
//                case INVALID_ROW_MIN:
//                    // std::cout << "INVALID MIN ROW found  " << rowNr <<  "\n";
//                    photonCount[13] += 1;
//                    break;
//                case INVALID_ROW_MAX:
//                    // std::cout << "INVALID MAX ROW found  " << rowNr <<  "\n";
//                    photonCount[12] += 1;
//                    break;
//                default:
//                    // std::cout << "INVALID DEFAULT ROW found  " << rowNr <<  "\n";
//                    break;
//                }
//                break;
//            }
//            rowData.insert(rowData.end(), memoryForSparse_out + slowBlockStart + 1, memoryForSparse_out + slowBlockStart + 1 + numElements);
//        }
//        if (invalidRow)
//        {
//            continue;
//        }
//
//        if (doOffCorrelation)
//        { // assemble the data for the past train:
//            bool invalidRow_pastTrain = false;
//            auto rowStart_pastTrain = rowNr * sparseDataShape.outSlowDim + 1;
//            for (std::size_t slowBlockNr = 0; slowBlockNr < sparseDataShape.numSlowBlocks; slowBlockNr++)
//            {
//                auto slowBlockStart = rowStart_pastTrain + slowBlockNr * (numBunches + 1);
//                // get number of values in this part of the vector:
//                auto numElements = memoryForSparsePrevTrain[slowBlockStart];
//
//                if (numElements > INVALID_ROW)
//                {
//                    invalidRow_pastTrain = true;
//                    break;
//                }
//
//                rowDataPastTrain.insert(rowDataPastTrain.end(), memoryForSparsePrevTrain + slowBlockStart + 1, memoryForSparsePrevTrain + slowBlockStart + 1 + numElements);
//            }
//            if (invalidRow_pastTrain)
//            {
//                continue;
//            }
//        }
//
//        // we only compute auto and off correlation if both prev and current row is valid
//        // note that this is a nice computational simplication. In theory we do not have to do this,
//        // however, it would increase bookkeeping. For now, this seems OK.
//
//        // we are about to do a correlation! increase the counter for the corresponding bin!
//        count_out[binNr] += 1;
//
//    
//        for (auto countY = 0; countY < rowData.size(); countY++)
//        {
//            // get the index
//            auto iy = rowData[countY] & 511; // 0b0000'0001'1111'1111;
//            // get the value
//            auto valueY = (rowData[countY] & 65024) >> 9; // 0b1111'1110'0000'0000) >> 9;
//
//            auto joPhotonCountIndex = binNr * (numBunches * 4) + iy * 4;
//            // photon statistics
//            if (valueY < 10)
//            {
//                if (valueY < 4)
//                {
//                    PhotonCountPerBunchPerQbin[joPhotonCountIndex + valueY] += 1;
//                }
//                photonCount[valueY] += 1;
//            }
//            else
//            {
//                photonCount[10] += 1;
//            }
//            photonCount[11] += valueY;
//            // add the number of photons
//            PhotonCountPerBunchPerQbin[joPhotonCountIndex + 0] += valueY;
//
//            // offset due to mem saving:
//            auto offset = (iy * (iy + 1)) >> 1;
//
//            // add up photons and bin count
//            s_out[binNr * numBunches + iy] += static_cast<unsigned int>(valueY);
//
//            // why do we compuite the digonal?
//            ttc_out[(iy + numBunches * iy - offset) + imageOutDim * binNr] += valueY * valueY;
//
//            for (int countX = countY + 1; countX < rowData.size(); countX++)
//            {
//                auto ix = rowData[countX] & 511;              // 0b0000'0001'1111'1111;            // get the index
//                auto valueX = (rowData[countX] & 65024) >> 9; // & 0b1111'1110'0000'0000) >> 9; // get the value
//
//                ttc_out[(ix + numBunches * iy - offset) + imageOutDim * binNr] += valueX * valueY;
//            }
//
//            // OFF CORRELATION:
//            if (doOffCorrelation)
//            {
//                for (int countX_off = 0; countX_off < rowDataPastTrain.size(); countX_off++)
//                {
//                    auto ix = rowDataPastTrain[countX_off] & 511;              // 0b0000'0001'1111'1111;            // get the index
//                    auto valueX = (rowDataPastTrain[countX_off] & 65024) >> 9; // & 0b1111'1110'0000'0000) >> 9; // get the value
//
//                    if (countY == 0)
//                    {
//                        // only run though this once: i.e., first iteration of outer loop, maybe move this into the row Data assembly?
//                        // std::cout << "s_off add" << static_cast<unsigned int>(valueX);
//                        s_off_out[binNr * numBunches + ix] += static_cast<unsigned int>(valueX);
//                    }
//                    /////
//                    // std::cout << "ttc off add" << static_cast<unsigned int>(valueX * valueY);
//                    ttc_off_out[(ix + numBunches * iy) + ttc_off_dimension * binNr] += valueX * valueY;
//                }
//            }
//        }
//        photonCount[0] += numBunches - rowData.size();
//    }
//    t2 = high_resolution_clock::now();
//    timing[1] = static_cast<float>(duration_cast<microseconds>(t2 - t1).count());
//}

void compute_ttcf_from_sparsified(
    std::uint8_t numBunches,
    const SparseDataShape& sparseDataShape,
    std::int8_t *qbin,
    std::uint16_t *memoryForSparse_out,
    unsigned int *photonCount,
    bool doOffCorrelation,
    std::uint16_t *memoryForSparsePrevTrain,
    unsigned int *count_out,
    unsigned int *PhotonCountPerBunchPerQbin,
    unsigned int *ttc_out, 
    unsigned int *s_out,
    unsigned int *ttc_off_out,
    unsigned int *s_off_out
)
{
    // we now have a bit packet array  sparse_after_transpose
    // we now need to run through it row by row and assemble the sparse data from the blocks
    // and then compute the TTC as we know it.
        
    constexpr uint16_t INVALID_ROW = 65531;
    constexpr uint16_t INVALID_ROW_NAN = 65535;
    constexpr uint16_t INVALID_ROW_MIN = 65534;
    constexpr uint16_t INVALID_ROW_MAX = 65533;
    constexpr uint16_t INVALID_MASKED = 65532;

    std::vector<std::uint16_t> rowData{static_cast<std::size_t>(numBunches)};
    std::vector<std::uint16_t> rowDataPastTrain{static_cast<std::size_t>(numBunches)};

    const std::int32_t imageOutDim = (numBunches * (numBunches + 1)) >> 1; // dimension of the TTCF autocorrelation
    const std::int32_t ttc_off_dimension = numBunches * numBunches; // dimension of the TTCF off correlation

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
                case INVALID_MASKED:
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
};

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
    static task_thread_pool::task_thread_pool pool{32};

    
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
    
    // sum up photon count
    for (std::size_t binNr = 0; binNr< numBins; binNr++)
    {
        auto this_photon_count = photonCountPerBin.get() + binNr*photonCountSize;
        for (std::size_t idx = 0; idx < photonCountSize; idx++)
        {
            photonCount[idx] += this_photon_count[idx];
        }
    }
    
    
    //compute_ttcf_from_sparsified(
    //    numBunches,
    //    sparseDataShape,
    //    qbin,
    //    memoryForSparse_out,
    //    photonCount,
    //    doOffCorrelation,
    //    memoryForSparsePrevTrain,
    //    count_out,
    //    PhotonCountPerBunchPerQbin,
    //    ttc_out, 
    //    s_out,
    //    ttc_off_out,
    //    s_off_out);

    t2 = high_resolution_clock::now();
    timing[2] = static_cast<float>(duration_cast<microseconds>(t2 - t1).count());
}


void computeXPCS_int16_transposed_with_photonization_no_leftover_fastDim_halfttcmem_photonHist_clean_JoPlot(
    short *panelData,
    short numBunches,
    float photonEnergy,
    std::int8_t *qbin,
    unsigned int *ttc_out,
    unsigned int *s_out,
    unsigned int *count_out,
    unsigned int *photonCount,
    unsigned int *PhotonCountPerBunchPerQbin, // has dimension  numBunches*numBins*4  (we count 1, 2 and 3 photons, and total number of photons)
    short numPhotonsCount,
    std::uint16_t *memoryForSparse_out,
    bool doOffCorrelation,
    std::uint16_t *memoryForSparsePrevTrain,
    int size,
    unsigned int *ttc_off_out,
    unsigned int *s_off_out)
{
    const std::int32_t imageOutDim = numBunches * (numBunches + 1) >> 1;
    const std::int32_t ttc_off_dimension = numBunches * numBunches;

#if PRINT
    using std::chrono::duration;
    using std::chrono::duration_cast;
    using std::chrono::high_resolution_clock;
    using std::chrono::microseconds;

    auto t1 = high_resolution_clock::now();
    auto t2 = high_resolution_clock::now();

    t1 = high_resolution_clock::now();
#endif

    // static tf::Executor executor(32); // can be changed
    static task_thread_pool::task_thread_pool pool{32};
#if PRINT
    t2 = high_resolution_clock::now();
    auto us_int_exec = static_cast<std::int64_t>(duration_cast<microseconds>(t2 - t1).count());
    std::cout << "trheadpool us " << us_int_exec << "\n";
#endif

    auto sparseDataShape = tranposePhotonizeSparsify<std::int16_t>(pool, panelData, numBunches, memoryForSparse_out, size, photonEnergy, qbin);
    if (sparseDataShape.fastDim == 0)
    {

        return;
    }
    // memoryForSparse now contains the sparsefied data

    constexpr uint16_t INVALID_ROW = 65532;
    constexpr uint16_t INVALID_ROW_NAN = 65535;
    constexpr uint16_t INVALID_ROW_MIN = 65534;
    constexpr uint16_t INVALID_ROW_MAX = 65533;

    std::optional<float> test = 0.0f;
    // we now have a bit packet array  sparse_after_transpose
    // we now need to run through it row by row and assemble the sparse data from the blocks
    // and then compute the TTC as we know it.
    std::vector<std::uint16_t> rowData{static_cast<std::size_t>(numBunches)};
    std::vector<std::uint16_t> rowDataPastTrain{static_cast<std::size_t>(numBunches)};

    for (std::size_t rowNr = 0; rowNr < sparseDataShape.fastDim; rowNr++)
    {
        // if the pixel is masked or not in any q bin, ignore this pixel
        auto binNr = qbin[rowNr];
        if (binNr == -1)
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
                case INVALID_ROW_NAN:
                    // std::cout << "INVALID NAN ROW found  " << rowNr <<  "\n";
                    photonCount[numPhotonsCount - 1] += 1;
                    break;
                case INVALID_ROW_MIN:
                    // std::cout << "INVALID MIN ROW found  " << rowNr <<  "\n";
                    photonCount[numPhotonsCount - 2] += 1;
                    break;
                case INVALID_ROW_MAX:
                    // std::cout << "INVALID MAX ROW found  " << rowNr <<  "\n";
                    photonCount[numPhotonsCount - 3] += 1;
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
        // note that this is a nice computational simplication. in theory we dont not this to have this,
        // however, it would increase bookkeeping. For now, this seems OK.

        // we are about to do a correlation! increase the counter for the corresponding bin!
        count_out[binNr] += 1;

        for (auto countY = 0; countY < rowData.size(); countY++)
        {
            // get the index
            auto iy = rowData[countY] & 511; // 0b0000'0001'1111'1111;
            // get the value
            auto valueY = (rowData[countY] & 65024) >> 9; // 0b1111'1110'0000'0000) >> 9;

            auto joPhotonCountIndex = binNr * (numBunches * 11) + iy * 11;
            // photon statistics
            if (valueY < numPhotonsCount - 5)
            {
                PhotonCountPerBunchPerQbin[joPhotonCountIndex + valueY] += 1;
                photonCount[valueY] += 1;
            }
            else
            {
                photonCount[numPhotonsCount - 5] += 1;
            }
            photonCount[numPhotonsCount - 4] += valueY;

            // add the number of photons
            PhotonCountPerBunchPerQbin[joPhotonCountIndex + 10] += valueY;
            // count number of nonzero mem cells
            PhotonCountPerBunchPerQbin[joPhotonCountIndex + 0] += 1;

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

#if PRINT
    t2 = high_resolution_clock::now();
    auto us_int_ttc = static_cast<std::int64_t>(duration_cast<microseconds>(t2 - t1).count());
    std::cout << "ttc  us:" << us_int_ttc << "\n";
#endif
}

/*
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
    unsigned int *PhotonCountPerBunchPerQbin, // has dimension  numBunches*numBins*4  (we count 1, 2 and 3 photons, and total number of photons)
    short numPhotonsCount,
    std::uint16_t *memoryForSparse_out,
    bool doOffCorrelation,
    std::uint16_t *memoryForSparsePrevTrain,
    int size,
    unsigned int *ttc_off_out,
    unsigned int *s_off_out)
{
    const std::int32_t imageOutDim = numBunches * (numBunches + 1) >> 1;
    const std::int32_t ttc_off_dimension = numBunches * numBunches;

#if PRINT
    using std::chrono::duration;
    using std::chrono::duration_cast;
    using std::chrono::high_resolution_clock;
    using std::chrono::microseconds;

    auto t1 = high_resolution_clock::now();
    auto t2 = high_resolution_clock::now();

    t1 = high_resolution_clock::now();
#endif

    // static tf::Executor executor(32); // can be changed
    static task_thread_pool::task_thread_pool pool{32};
#if PRINT
    t2 = high_resolution_clock::now();
    auto us_int_exec = static_cast<std::int64_t>(duration_cast<microseconds>(t2 - t1).count());
    std::cout << "trheadpool us " << us_int_exec << "\n";
#endif

    auto sparseDataShape = tranposePhotonizeSparsify<std::int16_t>(pool, panelData, numBunches, memoryForSparse_out, size, photonEnergy, qbin);
    if (sparseDataShape.fastDim == 0)
    {

        return;
    }
    // memoryForSparse now contains the sparsefied data

    constexpr uint16_t INVALID_ROW = 65532;
    constexpr uint16_t INVALID_ROW_NAN = 65535;
    constexpr uint16_t INVALID_ROW_MIN = 65534;
    constexpr uint16_t INVALID_ROW_MAX = 65533;

    std::optional<float> test = 0.0f;
    // we now have a bit packet array  sparse_after_transpose
    // we now need to run through it row by row and assemble the sparse data from the blocks
    // and then compute the TTC as we know it.
    std::vector<std::uint16_t> rowData{static_cast<std::size_t>(numBunches)};
    std::vector<std::uint16_t> rowDataPastTrain{static_cast<std::size_t>(numBunches)};

    for (std::size_t rowNr = 0; rowNr < sparseDataShape.fastDim; rowNr++)
    {
        // if the pixel is masked or not in any q bin, ignore this pixel
        auto binNr = qbin[rowNr];
        if (binNr == -1)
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
                case INVALID_ROW_NAN:
                    // std::cout << "INVALID NAN ROW found  " << rowNr <<  "\n";
                    photonCount[numPhotonsCount - 1] += 1;
                    break;
                case INVALID_ROW_MIN:
                    // std::cout << "INVALID MIN ROW found  " << rowNr <<  "\n";
                    photonCount[numPhotonsCount - 2] += 1;
                    break;
                case INVALID_ROW_MAX:
                    // std::cout << "INVALID MAX ROW found  " << rowNr <<  "\n";
                    photonCount[numPhotonsCount - 3] += 1;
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
        {// assemble the data for the past train:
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
        // note that this is a nice computational simplication. in theory we dont not this to have this,
        // however, it would increase bookkeeping. For now, this seems OK.

        // we are about to do a correlation! increase the counter for the corresponding bin!
        count_out[binNr] += 1;

        for (auto countY = 0; countY < rowData.size(); countY++)
        {
            // get the index
            auto iy = rowData[countY] & 511; // 0b0000'0001'1111'1111;
            // get the value
            auto valueY = (rowData[countY] & 65024) >> 9; // 0b1111'1110'0000'0000) >> 9;


            auto joPhotonCountIndex = binNr* (numBunches*11) + iy*11;
            // photon statistics
            if (valueY < numPhotonsCount - 5)
            {
                PhotonCountPerBunchPerQbin[joPhotonCountIndex+valueY] += 1;
                photonCount[valueY] += 1;
            }
            else
            {
                photonCount[numPhotonsCount - 5] += 1;
            }
            photonCount[numPhotonsCount - 4] += valueY;


            // add the number of photons
            PhotonCountPerBunchPerQbin[joPhotonCountIndex+10] += valueY;
            // count number of nonzero mem cells
            PhotonCountPerBunchPerQbin[joPhotonCountIndex+0] += 1;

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
                    //std::cout << "s_off add" << static_cast<unsigned int>(valueX);
                    s_off_out[binNr * numBunches + ix] += static_cast<unsigned int>(valueX);
                }
                /////
                //std::cout << "ttc off add" << static_cast<unsigned int>(valueX * valueY);
                ttc_off_out[(ix + numBunches * iy) + ttc_off_dimension * binNr] += valueX * valueY;
            }
            }
        }
        photonCount[0] += numBunches - rowData.size();
    }

#if PRINT
    t2 = high_resolution_clock::now();
    auto us_int_ttc = static_cast<std::int64_t>(duration_cast<microseconds>(t2 - t1).count());
    std::cout << "ttc  us:" << us_int_ttc << "\n";
#endif
}

*/

SparseDataShape tranposePhotonizeSparsifyWithCommonModes(task_thread_pool::task_thread_pool &pool, const float *panelData, short numBunches, const float *commonModes, std::uint16_t *memoryForSparse, int size, float photonEnergy, std::int8_t *qbin)
{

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
    constexpr uint16_t INVALID_ROW = 65532;
    constexpr uint16_t INVALID_ROW_NAN = 65535;
    constexpr uint16_t INVALID_ROW_MIN = 65534;
    constexpr uint16_t INVALID_ROW_MAX = 65533;

    if (size != fastDim * (1 + numBunches + numSlowBlocks))
    {
        std::cout << "ERROR: memory for sparse data has size " << size << " but " << fastDim * (1 + numBunches + numSlowBlocks) << " is needed!\n";
        return SparseDataShape{0, 0, 0};
    }

    // const std::size_t sparseSize = fastDim * (1 + numBunches + numSlowBlocks);
    //  this memory comes from outside!!!! ensure that it has the correct size!!
    // auto sparse_after_transpose = std::unique_ptr<std::uint16_t[]>(new std::uint16_t[sparseSize]);

    const float *in_ptr = panelData;
    std::uint16_t *out_ptr = memoryForSparse;

    // for photonization
    float halfPhoton = photonEnergy * 0.5f;
    const float negativeCutoff = photonEnergy * -1.5f;
    const float positiveCutoff = photonEnergy * 50.5f;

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
                    [in_ptr, out_ptr, qbin, fastBlockSizeDim, slowBlockSizeDim, fastBlockPos, slowBlockPos, fastDim, slowDim, slowBlockNum, fastBlockNum, numBunches, outSlowDim, halfPhoton, negativeCutoff, positiveCutoff, photonEnergy, commonModes, INVALID_ROW, INVALID_ROW_MAX, INVALID_ROW_MIN, INVALID_ROW_NAN]()
                    {
                        float _halfPhoton = halfPhoton;
                        for (std::size_t slow = 0; slow < slowBlockSizeDim; slow++)
                        {

                            for (std::size_t fast = 0; fast < fastBlockSizeDim; fast++)
                            {

                                // if the bin Nr is -1 (pixel is masked or not in any q bin, ship)
                                auto binNr = qbin[fastBlockPos + fast];
                                if (binNr == -1)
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
                                // get the number of common Mode:
                                const auto bunchNumber = slowBlockPos + slow;
                                const auto slowScanNumber = (fastBlockPos + fast) / (64 * 128); // gives a number from 0 and 8
                                // get the remainder
                                const auto fastScanBlockNum = ((fastBlockPos + fast) / 64) % 2; // gives either 0 or 1
                                const auto commonModeIndex = bunchNumber * 16 + fastScanBlockNum + 2 * slowScanNumber;
                                if (commonModeIndex < 0 || commonModeIndex >= numBunches * 16)
                                {
                                    std::cout << "commonModeIndex faulty, value is " << commonModeIndex << " should be between 0 and " << numBunches * 16 << "\n";
                                }
                                float commonMode = commonModes[commonModeIndex];
                                // get the value at the given position
                                const float value = in_ptr[fastBlockPos + slowBlockPos * fastDim + fast + slow * fastDim] - commonMode;

                                // values that get rounded to -2 photons or below are treated as NaNs: we invalidate the entire row
                                // values that are above positive cutoff (50 or more photons) are treated as NaNs: we invalidate the entire row

                                if (!std::isfinite(value))
                                {
                                    // invalidate row for this block
                                    out_ptr[slowBlockStart] = INVALID_ROW_NAN;
                                    continue;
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

                                        // std::cout << "ROW " << fastBlockPos + fast << "  COLUMN  " << pos << " value " << uintValue << "\n";

                                        // increment the size of the vector and get the size back
                                        std::uint16_t idx = (++out_ptr[slowBlockStart]);
                                        // and store the bt packed value in this position
                                        out_ptr[slowBlockStart + idx] = bitpackedValues;
                                        break;
                                    }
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

void computeXPCS_transposed_with_photonization_no_leftover_fastDim_halfttcmem_photonHist_clean_JoPlot_commonMode(
    float *panelData,
    short numBunches,
    float photonEnergy,
    float *commonModes, // size: numBunches x 16  (there are 16  64x64 pixel blocks per panel)
    std::int8_t *qbin,
    unsigned int *ttc_out,
    unsigned int *s_out,
    unsigned int *count_out,
    unsigned int *photonCount,
    unsigned int *PhotonCountPerBunchPerQbin, // has dimension  numBunches*numBins*4  (we count 1, 2 and 3 photons, and total number of photons)
    short numPhotonsCount,
    std::uint16_t *memoryForSparse_out,
    std::uint16_t *memoryForSparsePrevTrain,
    int size, // size of the ttc output memory
    unsigned int *ttc_off_out,
    unsigned int *s_off_out)
{
    const std::int32_t imageOutDim = numBunches * (numBunches + 1) >> 1;
    const std::int32_t ttc_off_dimension = numBunches * numBunches;

#if PRINT
    using std::chrono::duration;
    using std::chrono::duration_cast;
    using std::chrono::high_resolution_clock;
    using std::chrono::microseconds;

    auto t1 = high_resolution_clock::now();
    auto t2 = high_resolution_clock::now();

    t1 = high_resolution_clock::now();
#endif

    // static tf::Executor executor(32); // can be changed
    static task_thread_pool::task_thread_pool pool{32};
#if PRINT
    t2 = high_resolution_clock::now();
    auto us_int_exec = static_cast<std::int64_t>(duration_cast<microseconds>(t2 - t1).count());
    std::cout << "trheadpool us " << us_int_exec << "\n";
#endif

    auto sparseDataShape = tranposePhotonizeSparsifyWithCommonModes(pool, panelData, numBunches, commonModes, memoryForSparse_out, size, photonEnergy, qbin);
    if (sparseDataShape.fastDim == 0)
    {

        return;
    }
    // memoryForSparse now contains the sparsefied data

    constexpr std::uint16_t INVALID_ROW = 65532;
    constexpr std::uint16_t INVALID_ROW_NAN = 65535;
    constexpr std::uint16_t INVALID_ROW_MIN = 65534;
    constexpr std::uint16_t INVALID_ROW_MAX = 65533;

    std::optional<float> test = 0.0f;
    // we now have a bit packet array  sparse_after_transpose
    // we now need to run through it row by row and assemble the sparse data from the blocks
    // and then compute the TTC as we know it.
    std::vector<std::uint16_t> rowData{static_cast<std::size_t>(numBunches)};
    std::vector<std::uint16_t> rowDataPastTrain{static_cast<std::size_t>(numBunches)};

    for (std::size_t rowNr = 0; rowNr < sparseDataShape.fastDim; rowNr++)
    {
        // if the pixel is masked or not in any q bin, ignore this pixel
        auto binNr = qbin[rowNr];
        if (binNr == -1)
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
                case INVALID_ROW_NAN:
                    // std::cout << "INVALID NAN ROW found  " << rowNr <<  "\n";
                    photonCount[numPhotonsCount - 1] += 1;
                    break;
                case INVALID_ROW_MIN:
                    // std::cout << "INVALID MIN ROW found  " << rowNr <<  "\n";
                    photonCount[numPhotonsCount - 2] += 1;
                    break;
                case INVALID_ROW_MAX:
                    // std::cout << "INVALID MAX ROW found  " << rowNr <<  "\n";
                    photonCount[numPhotonsCount - 3] += 1;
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

        // assemble the data for the past train:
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

        // we only compute auto and off correlation if both prev and current row is valid
        // note that this is a nice computational simplication. in theory we dont not this to have this,
        // however, it would increase bookkeeping. For now, this seems OK.

        // we are about to do a correlation! increase the counter for the corresponding bin!
        count_out[binNr] += 1;

        for (auto countY = 0; countY < rowData.size(); countY++)
        {
            // get the index
            auto iy = rowData[countY] & 511; // 0b0000'0001'1111'1111;
            // get the value
            auto valueY = (rowData[countY] & 65024) >> 9; // 0b1111'1110'0000'0000) >> 9;

            auto joPhotonCountIndex = binNr * (numBunches * 11) + iy * 11;
            // photon statistics
            if (valueY < numPhotonsCount - 5)
            {
                PhotonCountPerBunchPerQbin[joPhotonCountIndex + valueY] += 1;
                photonCount[valueY] += 1;
            }
            else
            {
                photonCount[numPhotonsCount - 5] += 1;
            }
            photonCount[numPhotonsCount - 4] += valueY;

            // add the number of photons
            PhotonCountPerBunchPerQbin[joPhotonCountIndex + 10] += valueY;
            // count number of nonzero mem cells
            PhotonCountPerBunchPerQbin[joPhotonCountIndex + 0] += 1;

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
        photonCount[0] += numBunches - rowData.size();
    }

#if PRINT
    t2 = high_resolution_clock::now();
    auto us_int_ttc = static_cast<std::int64_t>(duration_cast<microseconds>(t2 - t1).count());
    std::cout << "ttc  us:" << us_int_ttc << "\n";
#endif
}

/*
void computeXPCS_transposed_with_photonization_no_leftover_fastDim_parallel_ttc(float *panelData, short numBunches, float photonEnergy, std::int8_t *qbin, short numBins, unsigned int *ttc_out, unsigned int *s_out, unsigned int *count_out)
{
#if PRINT

    using std::chrono::duration;
    using std::chrono::duration_cast;
    using std::chrono::high_resolution_clock;
    using std::chrono::microseconds;

    auto t1 = high_resolution_clock::now();
    auto t2 = high_resolution_clock::now();

    t1 = high_resolution_clock::now();
#endif

    static tf::Executor executor(32); // can be changed
#if PRINT

    t2 = high_resolution_clock::now();
    auto us_int_exec = static_cast<std::int64_t>(duration_cast<microseconds>(t2 - t1).count());
    std::cout << "trheadpool us " << us_int_exec << "\n";
#endif

    constexpr std::uint32_t fastBlockSizeDim = 2048; // 1024; // can be changed
    const std::uint32_t slowBlockSizeDim = numBunches;  // can be changed

    constexpr std::size_t fastDim = 128 * 512;
    const std::size_t slowDim = numBunches;

    const std::int32_t imageOutDim = numBunches * numBunches;

    const std::int32_t numSlowBlocks = numBunches / slowBlockSizeDim + 1;

    // std::cout << "numSlowBlocks " << numSlowBlocks << "\n";
    //  [  binNr  numElements numBunches ]
    //  bitpack uint16_t: value (7 bits), index (9 bits)
    //  1 extra for qbin
    //  1 uint16_t for each SlowBlocks that we need to keep track of the number of elements in it.
    //    this uint16_t will be set to 65535 in order to invalidate it
    constexpr uint16_t INVALID_ROW = 65535;
    const std::size_t sparseSize = fastDim * (1 + numBunches + numSlowBlocks);
    // std::vector<std::uint16_t> sparse_after_transpose{sparseSize};
    // auto sparse_after_transpose = std::make_unique_for_overwrite<int[]>(sparseSize);
#if PRINT
    t1 = high_resolution_clock::now();
#endif

    auto sparse_after_transpose = std::unique_ptr<std::uint16_t[]>(new std::uint16_t[sparseSize]);

#if PRINT
    t2 = high_resolution_clock::now();
    auto us_int = static_cast<std::int64_t>(duration_cast<microseconds>(t2 - t1).count());
    std::cout << "allocating mem  us " << us_int << "\n";
#endif
    const std::size_t outSlowDim = 1 + numBunches + numSlowBlocks;
    // # TODO! make this allocation outside! this memory can be initalized once only

    const float *in_ptr = panelData;
    std::uint16_t *out_ptr = sparse_after_transpose.get();

    // for photonization
    float halfPhoton = photonEnergy * 0.5f;
    const float negativeCutoff = photonEnergy * -1.5f;
    const float positiveCutoff = photonEnergy * 50.0f;

    // add regular patches
    std::size_t fastBlockPos = 0;
    std::size_t slowBlockPos = 0;
    std::size_t fastBlockNum = 0;
    std::size_t slowBlockNum = 0;

    // std::cout << "step 1\n";
    tf::Taskflow taskflow;

    // t1 = high_resolution_clock::now();

    if (slowDim >= slowBlockSizeDim && fastDim >= fastBlockSizeDim)
    {
        while (slowBlockPos + slowBlockSizeDim <= slowDim)
        {
            fastBlockPos = 0;
            fastBlockNum = 0;
            while (fastBlockPos + fastBlockSizeDim <= fastDim)
            {
                taskflow.emplace(
                    [in_ptr, out_ptr, fastBlockSizeDim, slowBlockSizeDim, fastBlockPos, slowBlockPos, fastDim, slowDim, slowBlockNum, fastBlockNum, numBunches, outSlowDim, halfPhoton, negativeCutoff, positiveCutoff, photonEnergy]()
                    {
                        float _halfPhoton = halfPhoton;
                        for (std::size_t slow = 0; slow < slowBlockSizeDim; slow++)
                        {

                            for (std::size_t fast = 0; fast < fastBlockSizeDim; fast++)
                            {
                                // auto binNr = qbin[fastBlockPos + fast];
                                // if (binNr == -1)
                                //{
                                //     continue;
                                // }
                                //  only do this for slow==0:
                                //  set size of this row to 0;
                                auto rowStart = (fastBlockPos + fast) * outSlowDim + 1;
                                auto slowBlockStart = rowStart + slowBlockNum * (numBunches + 1);
                                if (slow == 0)
                                {
                                    out_ptr[slowBlockStart] = 0;
                                }
                                else if (out_ptr[slowBlockStart] == INVALID_ROW)
                                {
                                    continue;
                                }
                                // get the value at the given position
                                const float value = in_ptr[fastBlockPos + slowBlockPos * fastDim + fast + slow * fastDim];

                                // values that get rounded to -2 photons or below are treated as NaNs: we invalidate the entire row
                                // values that are above positive cutoff (50 or more photons) are treated as NaNs: we invalidate the entire row

                                if (!std::isfinite(value))
                                {
                                    // invalidate row for this block
                                    out_ptr[slowBlockStart] = INVALID_ROW;
                                    continue;
                                }
                                if (value < negativeCutoff)
                                {

                                    // invalidate row for this block
                                    out_ptr[slowBlockStart] = INVALID_ROW;
                                    continue;
                                }
                                if (value > positiveCutoff)
                                {
                                    // std::cout << "INVALID ROW set  " << fastBlockPos + fast << "   above positive cutoff " << positiveCutoff << " : " << value << "\n";
                                    //  invalidate row for this block
                                    out_ptr[slowBlockStart] = INVALID_ROW;
                                    continue;
                                }

                                _halfPhoton = photonEnergy * 0.5f;

                                // values that get rounded to -1 or 0 count as 0
                                if (value < _halfPhoton)
                                {
                                    // std::cout << "ROW " << fastBlockPos + fast << "  COLUMN  " << slowBlockPos + slow << " value " << value << "\n";
                                    // std::cout << "IS BELOW HALF PHOTON  " << _halfPhoton << "\n";
                                    //  do nothing
                                    continue;
                                }

                                // std::cout << "ROW " << fastBlockPos + fast << "  COLUMN  " << slowBlockPos + slow << " value " << value << "\n";

                                for (std::uint16_t uintValue = 1; uintValue < 50; uintValue++)
                                {
                                    _halfPhoton += photonEnergy;
                                    if (value < _halfPhoton)
                                    {
                                        // pixel number in the row
                                        const std::uint16_t pos = static_cast<std::uint16_t>(slowBlockPos + slow);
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
            taskflow.emplace(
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
            taskflow.emplace(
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
        taskflow.emplace(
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
    //    t2 = high_resolution_clock::now();
    //   auto us_int_makingtask = static_cast<std::int64_t>(duration_cast<microseconds>(t2 - t1).count());
    //    std::cout << "us_int_makingtask  us:" << us_int_makingtask << "\n";
#if PRINT

    t1 = high_resolution_clock::now();
#endif
    executor.run(taskflow).wait();

#if PRINT
    t2 = high_resolution_clock::now();
    auto us_int_transposing = static_cast<std::int64_t>(duration_cast<microseconds>(t2 - t1).count());
    std::cout << "transposing and photonizing us:" << us_int_transposing << "\n";

    t1 = high_resolution_clock::now();
#endif

    tf::Taskflow taskflow_ttc;

    // we now have a bit packet array  sparse_after_transpose
    // we now need to run through it row by row and assemble the sparse data from the blocks
    // and then compute the TTC

    constexpr int numTasks = 32;
    constexpr int rowBunchSize = fastDim / numTasks;

    // memory for output for each task:
    auto ttc_memory =   std::make_unique<std::uint16_t[]>(numTasks*numBins*numBunches*numBunches); //std::unique_ptr<std::uint16_t[]>(new std::uint16_t[numTasks * numBins * numBunches * numBunches]);
    auto s_memory =     std::make_unique<std::uint16_t[]>(numTasks*numBins*numBunches); //std::unique_ptr<std::uint16_t[]>(new std::uint16_t[numTasks * numBins * numBunches]);
    auto count_memory = std::make_unique<std::uint16_t[]>(numTasks*numBins); //std::unique_ptr<std::uint16_t[]>(new std::uint16_t[numTasks * numBins]);



    auto ttc_memory_ptr   = ttc_memory.get();
    auto s_memory_ptr     = s_memory.get();
    auto count_memory_ptr = count_memory.get();


    for (int taskNr = 0; taskNr < numTasks; taskNr++)
    {
        taskflow_ttc.emplace(
            [ttc_memory_ptr, count_memory_ptr, s_memory_ptr, imageOutDim, taskNr, numTasks, rowBunchSize, numBunches, qbin, outSlowDim, slowBlockNum, out_ptr, INVALID_ROW]()
            {
                std::vector<std::uint16_t> rowData{numBunches};
                for (std::size_t rowNr = rowBunchSize * taskNr; rowNr < rowBunchSize * (taskNr + 1); rowNr++)
                {
                    rowData.clear();
                    auto binNr = qbin[rowNr];
                    if (binNr == -1)
                    {
                        continue;
                    }

                    bool invalidRow = false;
                    auto rowStart = rowNr * outSlowDim + 1;
                    for (std::size_t slowBlockNr = 0; slowBlockNr < slowBlockNum; slowBlockNr++)
                    {
                        auto slowBlockStart = rowStart + slowBlockNr * (numBunches + 1);
                        // get number of values in this part of the vector:
                        auto numElements = out_ptr[slowBlockStart];

                        if (numElements == INVALID_ROW)
                        {
                            invalidRow = true;
                            break;
                        }
                        rowData.insert(rowData.end(), out_ptr + slowBlockStart + 1, out_ptr + slowBlockStart + 1 + numElements);
                    }
                    if (invalidRow)
                    {
                        continue;
                    }

                    count_memory_ptr[taskNr + numTasks * binNr] += 1;

                    // do ttc
                    for (auto countY = 0; countY < rowData.size(); countY++)
                    {
                        auto iy = rowData[countY] & 0b0000'0001'1111'1111;            // get the index
                        auto valueY = (rowData[countY] & 0b1111'1110'0000'0000) >> 9; // get the value

                        ////////////////////////////////////////
                        ////////////////////////////////////////
                        ////////////////////////////////////////

                        // add up photons and bin count
                        s_memory_ptr[taskNr + (binNr * numBunches + iy) * numTasks] += static_cast<unsigned int>(valueY);

                        // diagonal entry
                        // ttc_out[(iy + numBunches * iy) + imageOutDim * binNr] += valueY * valueY;
                        ttc_memory_ptr[taskNr + ((iy + numBunches * iy) + imageOutDim * binNr) * numTasks] += valueY * valueY;

                        for (int countX = countY + 1; countX < rowData.size(); countX++)
                        {
                            auto ix = rowData[countX] & 0b0000'0001'1111'1111;            // get the index
                            auto valueX = (rowData[countX] & 0b1111'1110'0000'0000) >> 9; // get the value

                            // ttc_out[(ix + numBunches * iy) + imageOutDim * binNr] += valueX * valueY;
                            ttc_memory_ptr[taskNr + numTasks * ((ix + numBunches * iy) + imageOutDim * binNr)] += valueX * valueY;
                        }
                    }
                }
            });
    }
    executor.run(taskflow_ttc).wait();
#if PRINT

    t2 = high_resolution_clock::now();
    auto us_int_ttc = static_cast<std::int64_t>(duration_cast<microseconds>(t2 - t1).count());
    std::cout << "ttc  us:" << us_int_ttc << "\n";
#endif
    // now we need to sum up the memory and add store the values in the output memoery

#if PRINT
    t1 = high_resolution_clock::now();
#endif
    // ttc
    for (int i = 0; i<numBins * numBunches * numBunches; i++)
    {
        std::size_t memPos = i*numTasks;
        unsigned int sum = 0;
        for( int task = 0; task<numTasks; task++)
        {
            sum += ttc_memory_ptr[memPos+task];
        }
        ttc_out[i] = sum;
    }

    // s
    for (int i = 0; i<numBins * numBunches; i++)
    {
        std::size_t memPos = i*numTasks;
        unsigned int sum = 0;
        for( int task = 0; task<numTasks; task++)
        {
            sum += s_memory_ptr[memPos+task];
        }
        s_out[i] = sum;
    }

    // s
    for (int i = 0; i<numBins; i++)
    {
        std::size_t memPos = i*numTasks;
        unsigned int sum = 0;
        for( int task = 0; task<numTasks; task++)
        {
            sum += count_memory_ptr[memPos+task];
        }
        count_out[i] = sum;
    }


#if PRINT

    t2 = high_resolution_clock::now();
    auto us_int_ttc_sum = static_cast<std::int64_t>(duration_cast<microseconds>(t2 - t1).count());
    std::cout << "ttc sum:" << us_int_ttc_sum << "\n";
#endif

}


void computeXPCS_transposed_with_photonization_no_leftover_fastDim_parallel_ttc_nointerleave(float *panelData, short numBunches, float photonEnergy, std::int8_t *qbin, short numBins, unsigned int *ttc_out, unsigned int *s_out, unsigned int *count_out)
{
    #if PRINT

    using std::chrono::duration;
    using std::chrono::duration_cast;
    using std::chrono::high_resolution_clock;
    using std::chrono::microseconds;

    auto t1 = high_resolution_clock::now();
    auto t2 = high_resolution_clock::now();

    t1 = high_resolution_clock::now();
#endif

    static tf::Executor executor(32); // can be changed
#if PRINT

    t2 = high_resolution_clock::now();
    auto us_int_exec = static_cast<std::int64_t>(duration_cast<microseconds>(t2 - t1).count());
    std::cout << "trheadpool us " << us_int_exec << "\n";
#endif

    constexpr std::uint32_t fastBlockSizeDim = 2048; // 1024; // can be changed
    const std::uint32_t slowBlockSizeDim = numBunches;  // can be changed

    constexpr std::size_t fastDim = 128 * 512;
    const std::size_t slowDim = numBunches;

    const std::int32_t imageOutDim = numBunches * numBunches;

    const std::int32_t numSlowBlocks = numBunches / slowBlockSizeDim + 1;

    // std::cout << "numSlowBlocks " << numSlowBlocks << "\n";
    //  [  binNr  numElements numBunches ]
    //  bitpack uint16_t: value (7 bits), index (9 bits)
    //  1 extra for qbin
    //  1 uint16_t for each SlowBlocks that we need to keep track of the number of elements in it.
    //    this uint16_t will be set to 65535 in order to invalidate it
    constexpr uint16_t INVALID_ROW = 65535;
    const std::size_t sparseSize = fastDim * (1 + numBunches + numSlowBlocks);
    // std::vector<std::uint16_t> sparse_after_transpose{sparseSize};
    // auto sparse_after_transpose = std::make_unique_for_overwrite<int[]>(sparseSize);
#if PRINT
    t1 = high_resolution_clock::now();
#endif

    auto sparse_after_transpose = std::unique_ptr<std::uint16_t[]>(new std::uint16_t[sparseSize]);
#if PRINT

    t2 = high_resolution_clock::now();
    auto us_int = static_cast<std::int64_t>(duration_cast<microseconds>(t2 - t1).count());
    std::cout << "allocating mem  us " << us_int << "\n";
#endif
    const std::size_t outSlowDim = 1 + numBunches + numSlowBlocks;
    // # TODO! make this allocation outside! this memory can be initalized once only

    const float *in_ptr = panelData;
    std::uint16_t *out_ptr = sparse_after_transpose.get();

    // for photonization
    float halfPhoton = photonEnergy * 0.5f;
    const float negativeCutoff = photonEnergy * -1.5f;
    const float positiveCutoff = photonEnergy * 50.0f;

    // add regular patches
    std::size_t fastBlockPos = 0;
    std::size_t slowBlockPos = 0;
    std::size_t fastBlockNum = 0;
    std::size_t slowBlockNum = 0;

    // std::cout << "step 1\n";
    tf::Taskflow taskflow;

    // t1 = high_resolution_clock::now();

    if (slowDim >= slowBlockSizeDim && fastDim >= fastBlockSizeDim)
    {
        while (slowBlockPos + slowBlockSizeDim <= slowDim)
        {
            fastBlockPos = 0;
            fastBlockNum = 0;
            while (fastBlockPos + fastBlockSizeDim <= fastDim)
            {
                taskflow.emplace(
                    [in_ptr, out_ptr, fastBlockSizeDim, slowBlockSizeDim, fastBlockPos, slowBlockPos, fastDim, slowDim, slowBlockNum, fastBlockNum, numBunches, outSlowDim, halfPhoton, negativeCutoff, positiveCutoff, photonEnergy]()
                    {
                        float _halfPhoton = halfPhoton;
                        for (std::size_t slow = 0; slow < slowBlockSizeDim; slow++)
                        {

                            for (std::size_t fast = 0; fast < fastBlockSizeDim; fast++)
                            {
                                // auto binNr = qbin[fastBlockPos + fast];
                                // if (binNr == -1)
                                //{
                                //     continue;
                                // }
                                //  only do this for slow==0:
                                //  set size of this row to 0;
                                auto rowStart = (fastBlockPos + fast) * outSlowDim + 1;
                                auto slowBlockStart = rowStart + slowBlockNum * (numBunches + 1);
                                if (slow == 0)
                                {
                                    out_ptr[slowBlockStart] = 0;
                                }
                                else if (out_ptr[slowBlockStart] == INVALID_ROW)
                                {
                                    continue;
                                }
                                // get the value at the given position
                                const float value = in_ptr[fastBlockPos + slowBlockPos * fastDim + fast + slow * fastDim];

                                // values that get rounded to -2 photons or below are treated as NaNs: we invalidate the entire row
                                // values that are above positive cutoff (50 or more photons) are treated as NaNs: we invalidate the entire row

                                if (!std::isfinite(value))
                                {
                                    // invalidate row for this block
                                    out_ptr[slowBlockStart] = INVALID_ROW;
                                    continue;
                                }
                                if (value < negativeCutoff)
                                {

                                    // invalidate row for this block
                                    out_ptr[slowBlockStart] = INVALID_ROW;
                                    continue;
                                }
                                if (value > positiveCutoff)
                                {
                                    // std::cout << "INVALID ROW set  " << fastBlockPos + fast << "   above positive cutoff " << positiveCutoff << " : " << value << "\n";
                                    //  invalidate row for this block
                                    out_ptr[slowBlockStart] = INVALID_ROW;
                                    continue;
                                }

                                _halfPhoton = photonEnergy * 0.5f;

                                // values that get rounded to -1 or 0 count as 0
                                if (value < _halfPhoton)
                                {
                                    // std::cout << "ROW " << fastBlockPos + fast << "  COLUMN  " << slowBlockPos + slow << " value " << value << "\n";
                                    // std::cout << "IS BELOW HALF PHOTON  " << _halfPhoton << "\n";
                                    //  do nothing
                                    continue;
                                }

                                // std::cout << "ROW " << fastBlockPos + fast << "  COLUMN  " << slowBlockPos + slow << " value " << value << "\n";

                                for (std::uint16_t uintValue = 1; uintValue < 50; uintValue++)
                                {
                                    _halfPhoton += photonEnergy;
                                    if (value < _halfPhoton)
                                    {
                                        // pixel number in the row
                                        const std::uint16_t pos = static_cast<std::uint16_t>(slowBlockPos + slow);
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
            taskflow.emplace(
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
            taskflow.emplace(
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
        taskflow.emplace(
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
    //    t2 = high_resolution_clock::now();
    //   auto us_int_makingtask = static_cast<std::int64_t>(duration_cast<microseconds>(t2 - t1).count());
    //    std::cout << "us_int_makingtask  us:" << us_int_makingtask << "\n";

#if PRINT

    t1 = high_resolution_clock::now();
#endif
    executor.run(taskflow).wait();
#if PRINT

    t2 = high_resolution_clock::now();
    auto us_int_transposing = static_cast<std::int64_t>(duration_cast<microseconds>(t2 - t1).count());
    std::cout << "transposing and photonizing us:" << us_int_transposing << "\n";
#endif
#if PRINT

    t1 = high_resolution_clock::now();
#endif

    tf::Taskflow taskflow_ttc;

    // we now have a bit packet array  sparse_after_transpose
    // we now need to run through it row by row and assemble the sparse data from the blocks
    // and then compute the TTC

    constexpr int numTasks = 32;
    constexpr int rowBunchSize = fastDim / numTasks;

    // memory for output for each task:
    auto ttc_memory =   std::make_unique<std::uint16_t[]>(numTasks*numBins*numBunches*numBunches); //std::unique_ptr<std::uint16_t[]>(new std::uint16_t[numTasks * numBins * numBunches * numBunches]);
    auto s_memory =     std::make_unique<std::uint16_t[]>(numTasks*numBins*numBunches); //std::unique_ptr<std::uint16_t[]>(new std::uint16_t[numTasks * numBins * numBunches]);
    auto count_memory = std::make_unique<std::uint16_t[]>(numTasks*numBins); //std::unique_ptr<std::uint16_t[]>(new std::uint16_t[numTasks * numBins]);



    auto ttc_memory_ptr   = ttc_memory.get();
    auto s_memory_ptr     = s_memory.get();
    auto count_memory_ptr = count_memory.get();


    for (int taskNr = 0; taskNr < numTasks; taskNr++)
    {
        taskflow_ttc.emplace(
            [ttc_memory_ptr, count_memory_ptr, s_memory_ptr, imageOutDim, taskNr, numTasks, numBins, numBunches, qbin, outSlowDim, slowBlockNum, out_ptr, INVALID_ROW]()
            {
                std::vector<std::uint16_t> rowData{numBunches};
                for (std::size_t rowNr = rowBunchSize * taskNr; rowNr < rowBunchSize * (taskNr + 1); rowNr++)
                {
                    rowData.clear();
                    auto binNr = qbin[rowNr];
                    if (binNr == -1)
                    {
                        continue;
                    }

                    bool invalidRow = false;
                    auto rowStart = rowNr * outSlowDim + 1;
                    for (std::size_t slowBlockNr = 0; slowBlockNr < slowBlockNum; slowBlockNr++)
                    {
                        auto slowBlockStart = rowStart + slowBlockNr * (numBunches + 1);
                        // get number of values in this part of the vector:
                        auto numElements = out_ptr[slowBlockStart];

                        if (numElements == INVALID_ROW)
                        {
                            invalidRow = true;
                            break;
                        }
                        rowData.insert(rowData.end(), out_ptr + slowBlockStart + 1, out_ptr + slowBlockStart + 1 + numElements);
                    }
                    if (invalidRow)
                    {
                        continue;
                    }

                    //count_memory_ptr[numBins * taskNr + binNr] += 1;

                    // do ttc
                    for (auto countY = 0; countY < rowData.size(); countY++)
                    {
                        auto iy = rowData[countY] & 0b0000'0001'1111'1111;            // get the index
                        auto valueY = (rowData[countY] & 0b1111'1110'0000'0000) >> 9; // get the value

                        ////////////////////////////////////////
                        ////////////////////////////////////////
                        ////////////////////////////////////////

                        // add up photons and bin count
                        //s_memory_ptr[taskNr * numBins*numBunches+ (binNr * numBunches + iy)] += static_cast<unsigned int>(valueY);

                        // diagonal entry
                        // ttc_out[(iy + numBunches * iy) + imageOutDim * binNr] += valueY * valueY;
                        ttc_memory_ptr[taskNr*numBins*numBunches*numBunches + ((iy + numBunches * iy) + imageOutDim * binNr)] += valueY * valueY;

                        for (int countX = countY + 1; countX < rowData.size(); countX++)
                        {
                            auto ix = rowData[countX] & 0b0000'0001'1111'1111;            // get the index
                            auto valueX = (rowData[countX] & 0b1111'1110'0000'0000) >> 9; // get the value

                            // ttc_out[(ix + numBunches * iy) + imageOutDim * binNr] += valueX * valueY;
                            ttc_memory_ptr[taskNr*numBins*numBunches*numBunches + ((ix + numBunches * iy) + imageOutDim * binNr)] += valueX * valueY;
                        }
                    }
                }
            });
    }
    executor.run(taskflow_ttc).wait();
#if PRINT

    t2 = high_resolution_clock::now();
    auto us_int_ttc = static_cast<std::int64_t>(duration_cast<microseconds>(t2 - t1).count());
    std::cout << "ttc  us:" << us_int_ttc << "\n";
    // now we need to sum up the memory and add store the values in the output memoery
#endif

#if PRINT
    t1 = high_resolution_clock::now();
#endif
    // ttc
    const auto size_ttc = numBins * numBunches * numBunches;
    for (int i = 0; i<numBins * numBunches * numBunches; i++)
    {
        std::size_t memPos = 0;
        unsigned int sum = 0;
        for( int task = 0; task<numTasks; task++)
        {
            sum += ttc_memory_ptr[i+memPos];
            memPos+=size_ttc;
        }
        ttc_out[i] = sum;
    }

    // s
    const auto size_s = numBins * numBunches;
    for (int i = 0; i<numBins * numBunches; i++)
    {
        std::size_t memPos = 0;
        unsigned int sum = 0;
        for( int task = 0; task<numTasks; task++)
        {
            sum += s_memory_ptr[i+memPos];
            memPos+=size_s;
        }
        s_out[i] = sum;
    }

    // s
    const auto size_count = numBins;
    for (int i = 0; i<numBins; i++)
    {
        std::size_t memPos = 0;
        unsigned int sum = 0;
        for( int task = 0; task<numTasks; task++)
        {
            sum += count_memory_ptr[i+memPos];
            memPos+=size_count;
        }
        count_out[i] = sum;
    }

#if PRINT

    t2 = high_resolution_clock::now();
    auto us_int_ttc_sum = static_cast<std::int64_t>(duration_cast<microseconds>(t2 - t1).count());
    std::cout << "ttc sum:" << us_int_ttc_sum << "\n";

#endif

}


void computeXPCS_transposed_with_photonization_no_leftover_fastDim_singleReadVec(float *panelData, short numBunches, float photonEnergy, std::int8_t *qbin, short numBins, unsigned int *ttc_out, unsigned int *s_out, unsigned int *count_out)
{
#if PRINT
    using std::chrono::duration;
    using std::chrono::duration_cast;
    using std::chrono::high_resolution_clock;
    using std::chrono::microseconds;

    auto t1 = high_resolution_clock::now();
    auto t2 = high_resolution_clock::now();

    t1 = high_resolution_clock::now();
#endif

    static tf::Executor executor(32); // can be changed

#if PRINT
    t2 = high_resolution_clock::now();
    auto us_int_exec = static_cast<std::int64_t>(duration_cast<microseconds>(t2 - t1).count());
    std::cout << "trheadpool us " << us_int_exec << "\n";
#endif

    constexpr std::uint32_t fastBlockSizeDim = 2048; // 1024; // can be changed
    const std::uint32_t slowBlockSizeDim = numBunches;  // can be changed

    constexpr std::size_t fastDim = 128 * 512;
    const std::size_t slowDim = numBunches;

    const std::int32_t imageOutDim = numBunches * numBunches;

    const std::int32_t numSlowBlocks = numBunches / slowBlockSizeDim + 1;

    // std::cout << "numSlowBlocks " << numSlowBlocks << "\n";
    //  [  binNr  numElements numBunches ]
    //  bitpack uint16_t: value (7 bits), index (9 bits)
    //  1 extra for qbin
    //  1 uint16_t for each SlowBlocks that we need to keep track of the number of elements in it.
    //    this uint16_t will be set to 65535 in order to invalidate it
    constexpr uint16_t INVALID_ROW = 65535;
    const std::size_t sparseSize = fastDim * (1 + numBunches + numSlowBlocks);
    // std::vector<std::uint16_t> sparse_after_transpose{sparseSize};
    // auto sparse_after_transpose = std::make_unique_for_overwrite<int[]>(sparseSize);
//    t1 = high_resolution_clock::now();

    auto sparse_after_transpose = std::unique_ptr<std::uint16_t[]>(new std::uint16_t[sparseSize]);

//    t2 = high_resolution_clock::now();
//    auto us_int = static_cast<std::int64_t>(duration_cast<microseconds>(t2 - t1).count());
//    std::cout << "allocating mem  us " << us_int << "\n";
    const std::size_t outSlowDim = 1 + numBunches + numSlowBlocks;
    // # TODO! make this allocation outside! this memory can be initalized once only

    const float *in_ptr = panelData;
    std::uint16_t *out_ptr = sparse_after_transpose.get();

    // for photonization
    float halfPhoton = photonEnergy * 0.5f;
    const float negativeCutoff = photonEnergy * -1.5f;
    const float positiveCutoff = photonEnergy * 50.0f;

    // add regular patches
    std::size_t fastBlockPos = 0;
    std::size_t slowBlockPos = 0;
    std::size_t fastBlockNum = 0;
    std::size_t slowBlockNum = 0;

    // std::cout << "step 1\n";
    tf::Taskflow taskflow;

    // t1 = high_resolution_clock::now();

    if (slowDim >= slowBlockSizeDim && fastDim >= fastBlockSizeDim)
    {
        while (slowBlockPos + slowBlockSizeDim <= slowDim)
        {
            fastBlockPos = 0;
            fastBlockNum = 0;
            while (fastBlockPos + fastBlockSizeDim <= fastDim)
            {
                taskflow.emplace(
                    [in_ptr, out_ptr, fastBlockSizeDim, slowBlockSizeDim, fastBlockPos, slowBlockPos, fastDim, slowDim, slowBlockNum, fastBlockNum, numBunches, outSlowDim, halfPhoton, negativeCutoff, positiveCutoff, photonEnergy]()
                    {
                        float _halfPhoton = halfPhoton;
                        for (std::size_t slow = 0; slow < slowBlockSizeDim; slow++)
                        {

                            for (std::size_t fast = 0; fast < fastBlockSizeDim; fast++)
                            {
                                // auto binNr = qbin[fastBlockPos + fast];
                                // if (binNr == -1)
                                //{
                                //     continue;
                                // }
                                //  only do this for slow==0:
                                //  set size of this row to 0;
                                auto rowStart = (fastBlockPos + fast) * outSlowDim + 1;
                                auto slowBlockStart = rowStart + slowBlockNum * (numBunches + 1);
                                if (slow == 0)
                                {
                                    out_ptr[slowBlockStart] = 0;
                                }
                                else if (out_ptr[slowBlockStart] == INVALID_ROW)
                                {
                                    continue;
                                }
                                // get the value at the given position
                                const float value = in_ptr[fastBlockPos + slowBlockPos * fastDim + fast + slow * fastDim];

                                // values that get rounded to -2 photons or below are treated as NaNs: we invalidate the entire row
                                // values that are above positive cutoff (50 or more photons) are treated as NaNs: we invalidate the entire row

                                if (!std::isfinite(value))
                                {
                                    // invalidate row for this block
                                    out_ptr[slowBlockStart] = INVALID_ROW;
                                    continue;
                                }
                                if (value < negativeCutoff)
                                {

                                    // invalidate row for this block
                                    out_ptr[slowBlockStart] = INVALID_ROW;
                                    continue;
                                }
                                if (value > positiveCutoff)
                                {
                                    // std::cout << "INVALID ROW set  " << fastBlockPos + fast << "   above positive cutoff " << positiveCutoff << " : " << value << "\n";
                                    //  invalidate row for this block
                                    out_ptr[slowBlockStart] = INVALID_ROW;
                                    continue;
                                }

                                _halfPhoton = photonEnergy * 0.5f;

                                // values that get rounded to -1 or 0 count as 0
                                if (value < _halfPhoton)
                                {
                                    // std::cout << "ROW " << fastBlockPos + fast << "  COLUMN  " << slowBlockPos + slow << " value " << value << "\n";
                                    // std::cout << "IS BELOW HALF PHOTON  " << _halfPhoton << "\n";
                                    //  do nothing
                                    continue;
                                }

                                // std::cout << "ROW " << fastBlockPos + fast << "  COLUMN  " << slowBlockPos + slow << " value " << value << "\n";

                                for (std::uint16_t uintValue = 1; uintValue < 50; uintValue++)
                                {
                                    _halfPhoton += photonEnergy;
                                    if (value < _halfPhoton)
                                    {
                                        // pixel number in the row
                                        const std::uint16_t pos = static_cast<std::uint16_t>(slowBlockPos + slow);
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
            taskflow.emplace(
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
            taskflow.emplace(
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
        taskflow.emplace(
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
    //    t2 = high_resolution_clock::now();
    //   auto us_int_makingtask = static_cast<std::int64_t>(duration_cast<microseconds>(t2 - t1).count());
    //    std::cout << "us_int_makingtask  us:" << us_int_makingtask << "\n";

//    t1 = high_resolution_clock::now();
    executor.run(taskflow).wait();

//    t2 = high_resolution_clock::now();
//    auto us_int_transposing = static_cast<std::int64_t>(duration_cast<microseconds>(t2 - t1).count());
//    std::cout << "transposing and photonizing us:" << us_int_transposing << "\n";

//    std::int64_t us_int_readingData = 0;
//    std::int64_t us_int_computingTTC = 0;

    // we now have a bit packet array  sparse_after_transpose
    // we now need to run through it row by row and assemble the sparse data from the blocks
    // and then compute the TTC as we know it.
    std::vector<std::uint16_t> rowData{numBunches};
    // std::cout << "row cap" << rowData.capacity() << "\n";

    for (std::size_t rowNr = 0; rowNr < fastDim; rowNr++)
    {
//        t1 = high_resolution_clock::now();
        //std::cout << rowData.size() << "\n";
        rowData.clear();

        auto binNr = qbin[rowNr];
        if (binNr == -1)
        {
            continue;
        }

        bool invalidRow = false;
        auto rowStart = rowNr * outSlowDim + 1;
        for (std::size_t slowBlockNr = 0; slowBlockNr < slowBlockNum; slowBlockNr++)
        {
            auto slowBlockStart = rowStart + slowBlockNr * (numBunches + 1);
            // get number of values in this part of the vector:
            auto numElements = out_ptr[slowBlockStart];

            if (numElements == INVALID_ROW)
            {
                invalidRow = true;
                break;
            }
            // data located at    out_ptr + slowBlockStart + 1
            rowData.insert(rowData.end(), out_ptr + slowBlockStart + 1, out_ptr + slowBlockStart + 1 + numElements);


        }
//        t2 = high_resolution_clock::now();
//        us_int_readingData += static_cast<std::int64_t>(duration_cast<microseconds>(t2 - t1).count());
        if (invalidRow)
        {
            continue;
        }

        count_out[binNr] += 1;

//        t1 = high_resolution_clock::now();
        // do ttc
        for (auto countY = 0; countY < rowData.size(); countY++)
        {
            auto iy = rowData[countY] & 0b0000'0001'1111'1111;            // get the index
            auto valueY = (rowData[countY] & 0b1111'1110'0000'0000) >> 9; // get the value

            // add up photons and bin count
            s_out[binNr * numBunches + iy] += static_cast<unsigned int>(valueY);

            // diagonal
            if (valueY != 1)
            {
                ttc_out[(iy + numBunches * iy) + imageOutDim * binNr] += valueY * valueY;
            }
            else
            {
                ttc_out[(iy + numBunches * iy) + imageOutDim * binNr] += 1;
            }


            // set value below diagonal
            for (int horizontalSet = countY+1; horizontalSet<rowData.size(); horizontalSet++)
            {
                // get index at which to do this
                auto ix = rowData[horizontalSet] & 0b0000'0001'1111'1111;            // get the index
                ttc_out[(iy + numBunches * ix) + imageOutDim * binNr] = valueY;
            }

            // multiply above diagonal
            if (valueY != 1)
            {
                for(int verticalMul = 0; verticalMul < countY; verticalMul++)
                {
                    // get index at which to do this
                    auto ix = rowData[verticalMul] & 0b0000'0001'1111'1111;            // get the index
                    ttc_out[(iy + numBunches * ix) + imageOutDim * binNr] *= valueY;
                }
            }

        }
        //t2 = high_resolution_clock::now();
        //us_int_computingTTC += static_cast<std::int64_t>(duration_cast<microseconds>(t2 - t1).count());

    }

    //std::cout << "ttc reading:" << us_int_readingData << "\n";
    //std::cout << "ttc computing:" << us_int_computingTTC << "\n";
}

*/

void compute_g2(float *ttc, short numBins, short numBunches, float *g2_out)
{
    static task_thread_pool::task_thread_pool pool{32};

    for (short numBin = 0; numBin < numBins; ++numBin)
    {
        pool.submit_detach(
            [ttc, numBin, numBunches, g2_out]()
            {
                float *thisBinData = ttc + numBunches * numBunches * numBin;
                float *thisBinG2 = g2_out + (numBunches - 1) * numBin;
                std::vector<std::int16_t> count(numBunches - 1, 0);
                std::vector<float> sum(numBunches - 1, 0.0f);

                for (auto row = 0; row < numBunches - 1; ++row)
                {
                    for (auto diag = 0; diag < numBunches - 1 - row; ++diag)
                    {
                        auto pos = (numBunches * row) + row + 1 + diag;
                        auto valuePtr = thisBinData + pos;
                        float value = *valuePtr;
                        // std::cout << "value: (r,d)=(" << row << "," << diag << ") value:" << value << "\n";
                        if (!std::isfinite(value))
                        {
                            continue;
                        }
                        count[diag] += 1;
                        sum[diag] += value;
                    }
                }

                for (auto idx = 0; idx < numBunches - 1; ++idx)
                {
                    auto this_count = count[idx];
                    if (this_count == 0)
                    {
                        thisBinG2[idx] = 0.0f;
                        continue;
                    }
                    thisBinG2[idx] = sum[idx] / static_cast<float>(this_count);
                }
            });
    }

    pool.wait_for_tasks();
}


void compute_g2_halves(float* ttc, short numBins, short numBunches, float* g2_out, float* g2_out_first_half,  float* g2_out_second_half)
{
    static task_thread_pool::task_thread_pool pool{32};

    const auto num_rows_to_read = static_cast<int>(std::floor(static_cast<float>(numBunches)*0.5f));

    for (short numBin = 0; numBin < numBins; ++numBin)
    {
        pool.submit_detach(
            [ttc, numBin, numBunches, num_rows_to_read, g2_out, g2_out_first_half, g2_out_second_half]()
            {
                float *thisBinData = ttc + numBunches * numBunches * numBin;
                float *thisBinG2 = g2_out + (numBunches - 1) * numBin;
                float *thisBinG2_first = g2_out_first_half + (numBunches - 1) * numBin;
                float *thisBinG2_second = g2_out_second_half + (numBunches - 1) * numBin;
                
                std::vector<std::int16_t> count(numBunches - 1, 0);
                std::vector<std::int16_t> count_first_half(numBunches - 1, 0);
                std::vector<std::int16_t> count_second_half(numBunches - 1, 0);
                std::vector<float> sum(numBunches - 1, 0.0f);
                std::vector<float> sum_first_half(numBunches - 1, 0.0f);
                std::vector<float> sum_second_half(numBunches - 1, 0.0f);

                for (auto row = 0; row < numBunches - 1; ++row)
                {
                    for (auto diag = 0; diag < numBunches - 1 - row; ++diag)
                    {
                        auto pos = (numBunches * row) + row + 1 + diag;
                        auto valuePtr = thisBinData + pos;
                        float value = *valuePtr;
                        // std::cout << "value: (r,d)=(" << row << "," << diag << ") value:" << value << "\n";
                        if (!std::isfinite(value))
                        {
                            continue;
                        }
                        count[diag] += 1;
                        sum[diag] += value;
                        if ((row < num_rows_to_read) && (diag < numBunches - 1 - 2*row))
                        {
                            count_first_half[diag] += 1;
                            sum_first_half[diag] += value;
                        }
                        else
                        {
                            count_second_half[diag] += 1;
                            sum_second_half[diag] += value;
                        }

                    }
                }

                for (auto idx = 0; idx < numBunches - 1; ++idx)
                {
                    auto this_count = count[idx];
                    if (this_count == 0)
                    {
                        thisBinG2[idx] = 0.0f;
                        continue;
                    }
                    thisBinG2[idx] = sum[idx] / static_cast<float>(this_count);
                }

                for (auto idx = 0; idx < numBunches - 1; ++idx)
                {
                    auto this_count = count_first_half[idx];
                    if (this_count == 0)
                    {
                        thisBinG2_first[idx] = 0.0f;
                        continue;
                    }
                    thisBinG2_first[idx] = sum_first_half[idx] / static_cast<float>(this_count);
                }

                for (auto idx = 0; idx < numBunches - 1; ++idx)
                {
                    auto this_count = count_second_half[idx];
                    if (this_count == 0)
                    {
                        thisBinG2_second[idx] = 0.0f;
                        continue;
                    }
                    thisBinG2_second[idx] = sum_second_half[idx] / static_cast<float>(this_count);
                }
            });
    }


    pool.wait_for_tasks();
}

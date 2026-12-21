#include <curand_kernel.h>
#include <cuda_runtime.h>
#include <cstdlib>
#include <tuple>
#include <type_traits>
#include <iostream>
#include "Gradiant.cu"
#include "Particle.cu"
#include "ParticleSim.cuh"
#include <cub/cub.cuh>

#define CUDA_CHECK(call) \
do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        std::cerr << "CUDA error: " \
                  << cudaGetErrorString(err) << "\n" \
                  << "File: " << __FILE__ << "\n" \
                  << "Line: " << __LINE__ << std::endl; \
        std::exit(EXIT_FAILURE); \
    } \
} while (0)

Gradiant gradiant;

struct DeviceResources{
public:
    static inline unsigned char* gpuImagePtr = nullptr;
    
    static inline Particle gpuParticles;
    static inline gpuGradiant deviceGrad;

    static inline unsigned int*  hashValues = nullptr;
    static inline unsigned int* sortedHashValues = nullptr;
    static inline unsigned int* indices = nullptr;
    static inline unsigned int* sortedIndices = nullptr;
    
    static inline Index* hashBorders = nullptr;
    static inline void* tempStorage = nullptr;
    static inline size_t tempStorageByte = 0;
};

struct SimParams{
public:
    static inline const int particleCount = 50000;
    static inline const int cellSize = 6;
    static inline constexpr float deltaTime = 0.001f;
    static inline const int subframes = 16;
    static inline const int sortingFreq = 8;
    static inline int cellCount = 0;
};

namespace DeviceMem{
    template<typename T>
    void ResetDeviceResource(T*& gpuPtr){
        if (gpuPtr != nullptr){
            cudaFree(gpuPtr);
            gpuPtr = nullptr;
        }
    }
    extern "C" void ClearCudaData(){
        auto gpuResources = std::tie(
            DeviceResources::gpuImagePtr,
            DeviceResources::hashValues,
            DeviceResources::hashBorders,
            DeviceResources::indices,
            DeviceResources::tempStorage,
            DeviceResources::sortedHashValues,
            DeviceResources::sortedIndices
        );
        std::apply([](auto&... resource){
            (ResetDeviceResource(resource), ...);
        }, gpuResources);
        DeviceResources::gpuParticles.Free();
        DeviceResources::deviceGrad.Free();
    }
}

namespace Sim{
    void InitSim(const int width, const int height, const int channels){
        dim3 particleBlock(64);
        dim3 particleGrid(SimParams::particleCount / particleBlock.x + 1);

        size_t imageSize = width * height * channels * sizeof(unsigned char);
        cudaMalloc(&DeviceResources::gpuImagePtr, imageSize);

        DeviceResources::gpuParticles = Particle(SimParams::particleCount);

        curandState* states;
        cudaMalloc(&states, sizeof(curandState) * SimParams::particleCount);

        InitParticles<<<particleGrid, particleBlock>>>(
            DeviceResources::gpuParticles,
            states,
            width,
            height,
            SimParams::particleCount
        );

        dim3 hashBlock(64);
        dim3 hashGrid(SimParams::cellCount / hashBlock.x + 1);

        size_t hashSize = sizeof(unsigned int) * SimParams::particleCount;
        cudaMalloc(&DeviceResources::hashValues, hashSize);

        int cellWidth = (width + SimParams::cellSize - 1) / SimParams::cellSize; 
        int cellHeight = (height + SimParams::cellSize - 1) / SimParams::cellSize; 
        SimParams::cellCount = cellWidth * cellHeight;
        size_t hashBorderSize = sizeof(Index) * SimParams::cellCount;
        cudaMalloc(&DeviceResources::hashBorders, hashBorderSize);

        InitHashIndex<<<hashGrid, hashBlock>>>(
            DeviceResources::hashBorders,
            SimParams::cellCount
        );

        cudaMalloc(&DeviceResources::indices, hashSize);
        InitIndices<<<particleGrid, particleBlock>>>(
            DeviceResources::indices,
            SimParams::particleCount
        );

        cudaMalloc(&DeviceResources::sortedIndices, hashSize);
        cudaMalloc(&DeviceResources::sortedHashValues, hashSize);

        gradiant.AddKey(Color(200, 200, 200), 0.f);
        gradiant.AddKey(Color(200, 200, 200), .05f);
        gradiant.AddKey(Color(35, 120, 200), .15f);
        gradiant.AddKey(Color(0, 50, 120), 1.f);
        DeviceResources::deviceGrad = gradiant.Apply();
    }

    void Hash(const int width, const int height){
        dim3 particleBlock(64);
        dim3 particleGrid(SimParams::particleCount / particleBlock.x + 1);
        CalculateHash<<<particleGrid, particleBlock>>>(
            DeviceResources::gpuParticles,
            width,
            height,
            DeviceResources::hashValues,
            SimParams::cellSize,
            SimParams::particleCount
        );
        InitIndices<<<particleGrid, particleBlock>>>(
            DeviceResources::indices,
            SimParams::particleCount
        );
        if (DeviceResources::tempStorage == nullptr){
            cub::DeviceRadixSort::SortPairs(
                DeviceResources::tempStorage,
                DeviceResources::tempStorageByte,
                DeviceResources::hashValues,
                DeviceResources::sortedHashValues,
                DeviceResources::indices,
                DeviceResources::sortedIndices,
                SimParams::particleCount
            );
            cudaMalloc(&DeviceResources::tempStorage, DeviceResources::tempStorageByte);
        }
        SortHash(
            DeviceResources::hashValues,
            DeviceResources::sortedHashValues,
            DeviceResources::indices,
            DeviceResources::sortedIndices,
            DeviceResources::tempStorage,
            DeviceResources::tempStorageByte,
            SimParams::particleCount
        );
        cudaMemset(DeviceResources::hashBorders, 0, sizeof(Index) * SimParams::cellCount);
        GetHashBorders<<<particleGrid, particleBlock>>>(
            DeviceResources::sortedHashValues,
            SimParams::particleCount,
            DeviceResources::hashBorders,
            SimParams::cellCount
        );
    }

    void SimulateForces(const int width, const int height){
        dim3 particleBlock(64);
        dim3 particleGrid(SimParams::particleCount / particleBlock.x + 1);
        GetDensityPressure<<<particleGrid, particleBlock>>>(
            DeviceResources::gpuParticles,
            SimParams::particleCount,
            DeviceResources::hashBorders,
            DeviceResources::sortedIndices,
            SimParams::cellSize,
            width,
            height
        );
        UpdateDirection<<<particleGrid, particleBlock>>>(
            DeviceResources::gpuParticles,
            SimParams::deltaTime,
            SimParams::cellSize,
            width,
            height,
            SimParams::particleCount,
            DeviceResources::hashBorders,
            DeviceResources::sortedIndices
        );
        UpdatePosition<<<particleGrid, particleBlock>>>(
            DeviceResources::gpuParticles,
            width,
            height,
            SimParams::particleCount,
            SimParams::deltaTime
        );
        
    }

    void Render(const int width, const int height, const int channels){
        dim3 imBlock(8, 8);
        dim3 imGrid(width / imBlock.x + 1, height / imBlock.y + 1);
        RenderMetaballs<<<imGrid, imBlock>>>(
            DeviceResources::gpuImagePtr,
            DeviceResources::gpuParticles,
            SimParams::cellSize,
            width,
            height,
            channels,
            DeviceResources::hashBorders,
            DeviceResources::sortedIndices,
            DeviceResources::deviceGrad
        );
    }
}

extern "C" unsigned char* GenerateImage(int width, int height, int channels, bool reset){ 
    if (reset)
        DeviceMem::ClearCudaData();   
    if (DeviceResources::gpuImagePtr == nullptr || reset)
        Sim::InitSim(width, height, channels);
    for (int i = 0; i < SimParams::subframes; i++){
        if (i % SimParams::sortingFreq == 0)
            Sim::Hash(width, height);
        Sim::SimulateForces(width, height);
    }
    Sim::Render(width, height, channels);
    cudaDeviceSynchronize();
    return DeviceResources::gpuImagePtr;
}

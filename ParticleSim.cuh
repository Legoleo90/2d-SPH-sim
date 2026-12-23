#pragma once

namespace Initialization{
    __global__
    void InitParticles(Particle particles, curandState *states, int width, int height, const int particleCount);
}
namespace Hash{
    __global__
    void InitIndices(unsigned int* indices, int particleCount);
    __global__
    void CalculateHash(Particle particles, const int width, const int height, unsigned int* hash, const int cellSize, const int particleCount);
    __host__
    void SortHash(unsigned int* inHash, unsigned int* outHash, unsigned int* inIndices, unsigned int* outIndices, void* tempStorage, size_t tempStorageSize, const int particleCount);
    __global__ 
    void SortSpace(Particle sourceParticles, Particle destinationParticles, const unsigned int* __restrict__ indices, int particleCount);
    __global__
    void GetHashBorders(unsigned int* sortedHash, const int particleCount, Index* indexBorders, const int hashCount);
}
namespace Forces{
    __global__
    void GetDensityPressure(Particle particles, const int particleCount, const Index* __restrict__ hashBorders, const int cellSize, const int width, const int height);
    __global__
    void UpdateDirection(Particle particles, const int cellSize, const int width, const int height, const int particleCount, const Index* __restrict__ hashBorders);
}
namespace Position{
    __global__ 
    void UpdatePosition(Particle particles, int width, int height, const int particleCount, float dTime);
}
namespace Rendering{
    __global__
    void RenderMetaballs(unsigned char* image, Particle particles, const int cellSize, const int width, const int height, const int channels, Index* hashBorders, gpuGradiant waterColors);
}

#include "Particle.cu"
#include <curand_kernel.h>
#include <thrust/sort.h>
#include <climits>
#include <cub/cub.cuh>
#include "Gradiant.cu"

namespace SimParams{
    __device__ constexpr float h = 3.f; 
    __device__ constexpr float h2 = 9.f;
    __device__ constexpr float h5 = 243.f;
    __device__ constexpr float h8 = 6561.f;

    __device__ constexpr float pi = 3.14159f;

    __device__ constexpr float mass = 2.5f;         
    __device__ constexpr float gamma = 7.0f;
    __device__ constexpr float soundSpeed = 75.0f; 
    __device__ constexpr float restDens = 300.f;
    __device__ constexpr float viscConst = 4.f;

    __device__ constexpr float gravityConst = 9.8f;

    __device__ constexpr float metaBallLen = 2.5f;
    __device__ constexpr float eps = 2.f;
    __device__ constexpr float colorContributionLimit = 0.4f;
    __device__ constexpr float colorRemap = 6.2f;
}

namespace Math{
    template<typename T>
    __device__ __forceinline__
    static T Clamp(T t, T a, T b) {
        return min(max(t, a), b);
    }
    __device__ __forceinline__
    static float Distance(Vector2 a, Vector2 b) {
        float dx = a.x - b.x;
        float dy = a.y - b.y;
        return sqrtf(dx * dx + dy * dy);
    }
    __device__ __forceinline__
    static float DistanceSQ(Vector2 a, Vector2 b){
        float dx = a.x - b.x;
        float dy = a.y - b.y;
        return dx * dx + dy * dy;
    }
    template<typename T>
    __device__ __forceinline__
    static T Smoothstep(T t){
        return t*t*(3-2*t);
    }
};

namespace Initialization{
    __global__ 
    void InitParticles(Particle particles, curandState *states, int width, int height, const int particleCount){
        int id = blockDim.x * blockIdx.x + threadIdx.x;
        if (id >= particleCount)
            return;
        const int verticalParticles = height / SimParams::h;
        const int horizontalParticles = (particleCount + verticalParticles - 1) / verticalParticles;
        curand_init(0, id, 0, &states[id]);
        const float xPos = (id % horizontalParticles) * SimParams::h + width / 2 - (horizontalParticles / 2) * SimParams::h + curand_uniform(&states[id]);
        const float yPos = (id / horizontalParticles + 0.5f) * SimParams::h;
        particles.position[id] = Vector2(xPos, yPos);
    }
}

namespace Hash{
    __device__ 
    static unsigned int GetHash(Vector2 position, int cellSize, int width, const int height, Vector2 Offset) {
        const int cellsPerRow = (width + cellSize - 1) / cellSize;
        const int cellsPerColumn = (height + cellSize - 1) / cellSize;

        int cellX = floorf(position.x) / cellSize + (int)Offset.x;
        int cellY = floorf(position.y) / cellSize + (int)Offset.y;

        if (cellX < 0 || cellX >= cellsPerRow ||
            cellY < 0 || cellY >= cellsPerColumn){
            return UINT_MAX;
        }
        
        return cellX + cellsPerRow * cellY;
    }
    __global__
    void InitIndices(unsigned int* indices, int particleCount){
        int id = blockDim.x * blockIdx.x + threadIdx.x;
        if (id >= particleCount)
            return;
        indices[id] = id;
    }
    __global__
    void CalculateHash(Particle particles, const int width, const int height, unsigned int* hash, const int cellSize, const int particleCount){
        int id = blockDim.x * blockIdx.x + threadIdx.x;
        if (id >= particleCount)
            return;
        unsigned int hashVal = GetHash(particles.position[id], cellSize, width, height, Vector2());
        hash[id] = hashVal;
    }
    __host__
    void SortHash(unsigned int* inHash, unsigned int* outHash, unsigned int* inIndices, unsigned int* outIndices, void* tempStorage, size_t tempStorageSize, const int particleCount){
        cub::DeviceRadixSort::SortPairs(
            tempStorage,
            tempStorageSize,
            inHash,
            outHash,
            inIndices,
            outIndices,
            particleCount
        );
    }
    __global__ 
    void SortSpace(Particle sourceParticles, Particle destinationParticles, const unsigned int* __restrict__ indices, int particleCount){
        int id = blockDim.x * blockIdx.x + threadIdx.x;
        if (id >= particleCount)
            return;
        int oldPos = indices[id];
        destinationParticles.position[id] = sourceParticles.position[oldPos];
        destinationParticles.velocity[id] = sourceParticles.velocity[oldPos];
        destinationParticles.pressure[id] = sourceParticles.pressure[oldPos];
        destinationParticles.density[id] = sourceParticles.density[oldPos];
        destinationParticles.force[id] = sourceParticles.force[oldPos];
        destinationParticles.mass[id] = sourceParticles.mass[oldPos];
    }
    __global__
    void GetHashBorders(unsigned int* sortedHash, const int particleCount, Index* indexBorders, const int hashCount){
        int id = blockDim.x * blockIdx.x + threadIdx.x;
        if (id >= particleCount)
            return;

        unsigned int currentHash = sortedHash[id];
        if (id == 0 || sortedHash[id - 1] != currentHash)
            indexBorders[currentHash].start = id;
        if (id == particleCount - 1 ||
            sortedHash[id + 1] != currentHash)
            indexBorders[currentHash].end = id + 1;
    }
}

namespace Forces{
    __global__
    void GetDensityPressure(Particle particles, const int particleCount, const Index* __restrict__ hashBorders, const int cellSize, const int width, const int height){
        int id = blockDim.x * blockIdx.x + threadIdx.x;
        if (id >= particleCount)
            return;
        const float poly6 = 4.f / (SimParams::pi * SimParams::h8); 
        float density = 0;

        const Vector2 piX = particles.position[id];

        for (int col = -1; col <= 1; col++){
            for (int row = -1; row <= 1; row++){
                const unsigned int hash = Hash::GetHash(
                    piX,
                    cellSize, 
                    width,
                    height,
                    Vector2(col, row)
                );
                if (hash == UINT_MAX)
                    continue;
                for (int i = hashBorders[hash].start; i < hashBorders[hash].end; i++){
                    float r2 = Math::DistanceSQ(piX, particles.position[i]);
                    if (r2 < SimParams::h2){
                        const float dHR2 = SimParams::h2 - r2;
                        density += SimParams::mass * poly6 * dHR2 * dHR2 * dHR2;
                    }
                }
            }
        }
        particles.density[id] = density;
        const float B = SimParams::restDens * SimParams::soundSpeed * SimParams::soundSpeed / SimParams::gamma;
        particles.pressure[id] = B * (__powf(density / SimParams::restDens, SimParams::gamma) - 1.0f);
    }
    __global__
    void UpdateDirection(Particle particles, const int cellSize, const int width, const int height, const int particleCount, const Index* __restrict__ hashBorders){    
        int id = blockDim.x * blockIdx.x + threadIdx.x;
        if (id >= particleCount)
            return;

        const float viscLap  = 40.f / (SimParams::pi * SimParams::h5);
        const float spikyGrad = -10.f / (SimParams::pi * SimParams::h5);

        const Vector2 piX = particles.position[id];
        const float piP = particles.pressure[id];
        const Vector2 piV = particles.velocity[id];
        Vector2 press = Vector2();
        Vector2 visc = Vector2();
        for (int col = -1; col <= 1; col++){
            for (int row = -1; row <= 1; row++){
                unsigned int hashVal = Hash::GetHash(piX, cellSize, width, height, Vector2(col, row));
                if (hashVal == UINT_MAX)
                    continue;
                for (int i = hashBorders[hashVal].start; i < hashBorders[hashVal].end; i++){
                    if (i == id)
                        continue;
                    const Vector2 pjP = particles.position[i];
                    const Vector2 rij = pjP - piX;
                    const float rsq = max(rij.x*rij.x+rij.y*rij.y, 0.001f);
                    if (rsq < SimParams::h2){
                        const float pjRho = particles.density[i];
                        const float r = sqrtf(rsq);
                        const float hrDiff = SimParams::h-r;
                        press = press + (rij/r) * -SimParams::mass * (piP + particles.pressure[i]) / (2.f * pjRho) * spikyGrad * hrDiff * hrDiff * hrDiff;
                        visc = visc + (particles.velocity[i] - piV) * (SimParams::viscConst * SimParams::mass / pjRho * viscLap * (SimParams::h - r));
                    }
                }
            }
        }
        const Vector2 gravForce = Vector2(0, -SimParams::gravityConst) * SimParams::mass;
        particles.force[id] = (press + visc) / particles.density[id] + gravForce;
    }
}

namespace Position{
    __global__ 
    void UpdatePosition(Particle particles, int width, int height, const int particleCount, float dTime){
        const float boundDamping = -0.5f;
        int id = blockDim.x * blockIdx.x + threadIdx.x;
        if (id >= particleCount)
            return;
        particles.velocity[id] = particles.velocity[id] + particles.force[id] * dTime;
        particles.position[id] = particles.position[id] + particles.velocity[id] * dTime;

        if (particles.position[id].x - SimParams::h < 0.f){
            particles.velocity[id].x *= boundDamping;
            particles.position[id].x = SimParams::h;
        }
        if (particles.position[id].x + SimParams::h > static_cast<float>(width)){
            particles.velocity[id].x *= boundDamping;
            particles.position[id].x = width - SimParams::h;
        }
        if (particles.position[id].y - SimParams::h < 0.f){
            particles.velocity[id].y *= boundDamping;
            particles.position[id].y = SimParams::h;
        }
        if (particles.position[id].y + SimParams::h > static_cast<float>(height)){
            particles.velocity[id].y *= boundDamping;
            particles.position[id].y = height - SimParams::h;
        }
    }
}

namespace Rendering{
    __global__
    void RenderMetaballs(unsigned char* image, Particle particles, const int cellSize, const int width, const int height, const int channels, Index* hashBorders, gpuGradiant waterColors){
        int idX = blockDim.x * blockIdx.x + threadIdx.x;
        int idY = blockDim.y * blockIdx.y + threadIdx.y;
        if (idX >= width || idY >= height)
            return;
        Vector2 piX = Vector2(idX, idY);
        const int searchRad = 3;
        float activeColor = 0.f;
        float totalDensityContribution = 0.f;
        for (int col = -searchRad; col <= searchRad; col++){
            for (int row = -searchRad; row <= searchRad; row++){
                unsigned int hashVal = Hash::GetHash(
                    piX,
                    cellSize,
                    width,
                    height,
                    Vector2(col, row)
                );
                if (hashVal == UINT_MAX)
                    continue;
                for (int i = hashBorders[hashVal].start; i < hashBorders[hashVal].end; i++){
                    Vector2 pjX = particles.position[i];
                    float dis = Math::Distance(piX, pjX);
                    activeColor += SimParams::metaBallLen * SimParams::metaBallLen / (dis * dis + SimParams::eps);
                    totalDensityContribution += Math::Clamp((SimParams::metaBallLen * SimParams::metaBallLen / (dis * dis + SimParams::eps)), 0.f, SimParams::colorContributionLimit) * particles.density[i];
                }
            }
        }
        float colInterpolationVal = Math::Clamp(totalDensityContribution / SimParams::colorRemap, 0.f, 1.f);
        unsigned char* pixel = image + (idY * width + idX) * channels;
        float colVal = Math::Clamp(activeColor, 0.f, 1.f);
        Color col = colVal >= 0.8f ? 
            waterColors.Evaluate(colInterpolationVal) : 
            Color(25, 25, 25);
        pixel[0] = col.r;
        pixel[1] = col.g;
        pixel[2] = col.b;
    }
}
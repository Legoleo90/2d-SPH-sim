#pragma once
#include <vector>
#include <algorithm>
#include <iostream>

struct Color{
public:
    int r, g, b;
    __device__ __host__
    Color(int red, int green, int blue) : r(red), g(green), b(blue) {}
    __device__
    Color() : r(0), g(0), b(0) {}
};

struct ColorKey{
public:
    Color col;
    float key;
    __host__
    ColorKey(Color color, float value) : col(color), key(value) {}
};

struct gpuGradiant{
private:
    ColorKey* col;
    unsigned int colorKeyCount;
public:
    __host__
    gpuGradiant() : col(nullptr), colorKeyCount(0) {}
    __host__
    gpuGradiant(std::vector<ColorKey> colors) : col(nullptr), colorKeyCount(0){
        colorKeyCount = colors.size();
        if (colorKeyCount == 0)
            return;
        size_t colorSize = sizeof(ColorKey) * colorKeyCount;
        std::sort(colors.begin(), colors.end(), [](const ColorKey& a , const ColorKey& b){return a.key<b.key;});
        cudaMalloc(&col, colorSize);
        cudaMemcpy(col, colors.data(), colorKeyCount * sizeof(ColorKey), cudaMemcpyHostToDevice);
    }
    __device__
    inline Color LerpCol(float t, Color a, Color b){
        return Color(
            a.r*(1-t)+b.r*t,
            a.g*(1-t)+b.g*t,
            a.b*(1-t)+b.b*t
        );
    }
    template<typename T>
    __device__
    inline float InverseLerp(T a, T b, T t){
        return (t-a)/(b-a);
    }
    __device__
    Color Evaluate(float t){
        if (colorKeyCount == 0)
            return Color();

        t = min(max(0.f, t), 1.f);
        if (t <= col[0].key)
            return col[0].col;

        for (unsigned int i = 1; i < colorKeyCount; i++){
            if (t <= col[i].key){
                float lowerKey = col[i - 1].key;
                float upperKey = col[i].key;

                if (upperKey <= lowerKey)
                    return col[i].col;

                float interpolationVal = InverseLerp(lowerKey, upperKey, t);
                return LerpCol(interpolationVal, col[i - 1].col, col[i].col);
            }
        }

        return col[colorKeyCount - 1].col;
    }
    __host__
    inline void Free(){
        if (col != nullptr)
            cudaFree(col);
        col = nullptr;
        colorKeyCount = 0;
    }
};

class Gradiant{
private:
    std::vector<ColorKey> hostCol;
    unsigned int colorKeyCount, addedKeys = 0;
    float maxKey = 1, minKey = 0;
public:
    __host__
    Gradiant() {}
    __host__
    void AddKey(Color col, float key){
        ColorKey cK = ColorKey(col, key);
        hostCol.push_back(cK);
    }
    __host__
    inline gpuGradiant Apply(){
        return gpuGradiant(hostCol);
    }
};
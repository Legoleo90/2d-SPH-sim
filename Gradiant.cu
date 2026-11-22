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
    gpuGradiant() {}
    __host__
    gpuGradiant(std::vector<ColorKey> colors){
        colorKeyCount = colors.size();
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
    __device__
    Color Evaluate(float t){
        t = min(max(0.f, t), 1.f);
        Color minMatch, maxMatch;
        float maxDiff = 0, diff = 0;
        for (int i = 0; i < colorKeyCount - 1; i++){
            if (t <= col[i+1].key || i == colorKeyCount){
                minMatch = col[i].col;
                maxMatch = col[i+1].col;
                maxDiff = col[i+1].key - col[i].key;
                diff = col[i+1].key - t;
                break;
            }
        }
        return LerpCol(1 - (diff / maxDiff), minMatch, maxMatch);
    }
    __host__
    inline void Free(){
        cudaFree(col);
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
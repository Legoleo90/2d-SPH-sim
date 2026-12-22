#pragma once

struct SimParams{
public:
    static inline constexpr float particleSize = 3.f;
    static inline int particleCount = 50000;
    static inline const int cellSize = 6;
    static inline constexpr float deltaTime = 0.0007f;
    static inline int subframes = 16;
    static inline const int sortingFreq = 8;
    static inline int cellCount = 0;
};
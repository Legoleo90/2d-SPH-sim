#include <GL/glew.h>
#include <GLFW/glfw3.h>
#include <windows.h>
#include <iostream>
#include <cuda_runtime.h>
#include <cuda_gl_interop.h>
#include <device_launch_parameters.h>
#include <chrono>
#include <thread>
#include <atomic>
#include <string>
#include "CpuSimParams.hpp"

std::atomic<bool> reset{false};
std::atomic<int> subframes{SimParams::subframes};
std::atomic<int> particleCount{SimParams::particleCount};

namespace RenderData{
    int width  = 0, height = 0;
    GLFWwindow* window = nullptr;
    cudaGraphicsResource* cudaResource = nullptr;
    const char channels = 4;
    GLuint shaderProgram = 0;
    GLuint texture = 0;
};

extern "C" unsigned char* GenerateImage(int width, int height, int channels, bool reset);
extern "C" void ClearCudaData();

namespace Interface{
    inline int MaxParticles(){
        return static_cast<int>((RenderData::width / SimParams::particleSize) * (RenderData::height / SimParams::particleSize));
    }

    int ParseInt(const std::string startText){
        std::cout << startText << std::endl;
        while (true){
            std::cout << "Enter a whole number: " << std::endl;
            std::string input;
            std::cin >> input;
            try{
                return std::stoi(input);
            }   
            catch (std::invalid_argument){
                std::cout<<"Invalid input\n";
            }
            catch (std::out_of_range){
                std::cout<<"Number to high\n";
            }
        }
    }
    template<typename T>
    inline int ClampToLimits(const T minVal, const T maxVal, T in, const std::string message){
        int clamped = std::min(std::max(in, minVal), maxVal);
        if (clamped != in)
            std::cout<<message<<"\n";
        return clamped;
    }

    void Inputs(){
        std::string input;
        while (true){
            std::cout<<"Enter command: "<<std::endl;
            std::cin>>input;
            if (input == "reset") reset.store(true);
            if (input == "subframes") subframes.store(ParseInt("Enter a new subframe count, the default is 16."));
            if (input == "particles") particleCount.store(
                ClampToLimits(
                    0, 
                    MaxParticles(),
                    ParseInt("Enter a new amount of particles. The simulation will reset."),
                    "The number was clamped to fit in the simulation limits."
                )); 
            else std::cout<<"unkown command"<<std::endl;
        }
    }
    void Render(){
            const double targetFPS = 60.0;
            const auto frameDuration = std::chrono::duration<double>(1.0 / targetFPS);
            auto nextFrame = std::chrono::steady_clock::now();

            while (!glfwWindowShouldClose(RenderData::window)) {
                glClear(GL_COLOR_BUFFER_BIT);

                //Copy cuda image from cuda kernel to openGl
                cudaGraphicsMapResources(1, &RenderData::cudaResource);
                cudaArray_t array;
                cudaGraphicsSubResourceGetMappedArray(&array, RenderData::cudaResource, 0, 0);

                bool resetSim = reset.load();
                int simSubframes = subframes.load();
                int simParticleCount = particleCount.load();

                if (simParticleCount != SimParams::particleCount){
                    SimParams::particleCount = simParticleCount;
                    resetSim = true;
                }                
                SimParams::subframes = simSubframes;
                unsigned char* gpuImage = GenerateImage(RenderData::width, RenderData::height, RenderData::channels, resetSim);
                if (resetSim)
                    reset.store(false);
                    
                cudaMemcpy2DToArray(array, 0, 0, gpuImage, RenderData::width * RenderData::channels, RenderData::width * RenderData::channels, RenderData::height, cudaMemcpyDeviceToDevice);
                cudaGraphicsUnmapResources(1, &RenderData::cudaResource);

                //Render quad with texture
                glUseProgram(RenderData::shaderProgram);
        
                glBindTexture(GL_TEXTURE_2D, RenderData::texture);
                glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_INT, 0);


                glfwSwapBuffers(RenderData::window);
                glfwPollEvents();

                nextFrame += std::chrono::duration_cast<std::chrono::steady_clock::duration>(frameDuration);
                std::this_thread::sleep_until(nextFrame);
            }
            glfwTerminate();
            ClearCudaData();
        }
    }

namespace RenderPrep{
    void InitWindow(){
        glfwInit();

        RenderData::width = Interface::ClampToLimits(800, 10000, Interface::ParseInt("enter a value for the width of the simulation in pixel.\nBetween 800 and 10000."), "The value was clamped");
        RenderData::height = Interface::ClampToLimits(800, 10000, Interface::ParseInt("enter a value for the height of the simulation in pixel.\nBetween 800 and 10000."), "The value was clamped");

        RenderData::window = glfwCreateWindow(RenderData::width, RenderData::height, "OpenGL Triangle", nullptr, nullptr);
        glfwMakeContextCurrent(RenderData::window);
        glfwSwapInterval(0);

        glewInit();
    }
    void CreateWindowData(){
        GLuint vertexArrayObject;
        glGenVertexArrays(1, &vertexArrayObject);
        glBindVertexArray(vertexArrayObject);

        float vertex[] = {
            -1,-1,0,   0,0,
            1,-1,0,    1,0,
            1, 1,0,    1,1,
            -1, 1,0,   0,1
        };
        unsigned int tris[] = {
            0,1,2,
            0,2,3
        };

        GLuint vertexBufferObject;
        glGenBuffers(1, &vertexBufferObject);
        glBindBuffer(GL_ARRAY_BUFFER, vertexBufferObject);
        glBufferData(GL_ARRAY_BUFFER, sizeof(vertex), vertex, GL_STATIC_DRAW);

        GLuint trisBufferObject;
        glGenBuffers(1, &trisBufferObject);
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, trisBufferObject);
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof(tris), tris, GL_STATIC_DRAW);

        glGenTextures(1, &RenderData::texture);
        glBindTexture(GL_TEXTURE_2D, RenderData::texture);

        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);

        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);


        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, RenderData::width, RenderData::height, 0, GL_RGBA,GL_UNSIGNED_BYTE, nullptr);
    }
    void CreateShaders(){
        const char* vertexShaderSource = R"(
            #version 330 core

            layout(location = 0) in vec3 position;
            layout(location = 1) in vec2 texCoord;

            out vec2 uv;

            void main()
            {
                gl_Position = vec4(position, 1.0);
                uv = texCoord;
            }
        )";
        const char* fragmentShaderSource = R"(
            #version 330 core
        
            in vec2 uv;
        
            out vec4 FragColor;
        
            uniform sampler2D screenTexture;
        
            void main()
            {
                FragColor = texture(screenTexture, uv);
            }
        )";
        GLuint vertexShader = glCreateShader(GL_VERTEX_SHADER);
        glShaderSource(vertexShader, 1, &vertexShaderSource, nullptr);
        glCompileShader(vertexShader);

        GLuint fragmentShader = glCreateShader(GL_FRAGMENT_SHADER);
        glShaderSource(fragmentShader, 1, &fragmentShaderSource, nullptr);
        glCompileShader(fragmentShader);

        RenderData::shaderProgram = glCreateProgram();
        glAttachShader(RenderData::shaderProgram, vertexShader);
        glAttachShader(RenderData::shaderProgram, fragmentShader);

        glLinkProgram(RenderData::shaderProgram);

        glDeleteShader(vertexShader);
        glDeleteShader(fragmentShader);
    }
    void CudaLink(){
        cudaGraphicsGLRegisterImage(&RenderData::cudaResource, RenderData::texture, GL_TEXTURE_2D, cudaGraphicsRegisterFlagsWriteDiscard);
        glEnableVertexAttribArray(0);
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 5 * sizeof(float), (void*)0);
        glEnableVertexAttribArray(1);
        glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 5 * sizeof(float), (void*)(3 * sizeof(float)));


        glActiveTexture(GL_TEXTURE0);
        glUniform1i(glGetUniformLocation(RenderData::shaderProgram, "screenTexture"), 0);
    }
}

int main() {
    RenderPrep::InitWindow();
    RenderPrep::CreateWindowData();
    RenderPrep::CreateShaders();
    RenderPrep::CudaLink();

    std::thread input(Interface::Inputs);
    input.detach();
    Interface::Render();
    return 0;
}


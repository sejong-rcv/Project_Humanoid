cmake_minimum_required(VERSION 3.22)

project(UnityOpenCV LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenCV REQUIRED)

add_library(UnityOpenCV SHARED UnityOpenCV.cpp)
target_include_directories(UnityOpenCV PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(UnityOpenCV PRIVATE ${OpenCV_LIBS})

set_target_properties(UnityOpenCV PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/out"
)

cmake_minimum_required(VERSION 3.16)
project(MyProject)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_TOOLCHAIN_FILE "C:/vcpkg/scripts/buildsystems/vcpkg.cmake"
CACHE STRING "Vcpkg toolchain file")
find_package(OpenCV REQUIRED)
find_package(Matplot++ CONFIG REQUIRED)
add_executable(MyProject assignment1.cpp "assignment1.cpp")
target_link_libraries(MyProject PRIVATE
    ${OpenCV_LIBS}
    Matplot++::matplot
    Matplot++::cimg
)
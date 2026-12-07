cmake_minimum_required(VERSION 3.20)
project(CNN_ElYazisi_CPP LANGUAGES CXX)

find_package(Threads REQUIRED)

if(APPLE)
    enable_language(OBJCXX)
endif()

option(HANDWRITING_ENABLE_CUDA "CUDA ile GPU egitim backendini derle" ON)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(handwriting_core
    src/Architecture.cpp
    src/AppConfig.cpp
    src/CNN.cpp
    src/ConvolutionLayer.cpp
    src/DatasetLoader.cpp
    src/FullyConnectedLayer.cpp
    src/FeatureMapExporter.cpp
    src/MaxPoolingLayer.cpp
    src/Preprocessing.cpp
    src/ReLULayer.cpp
    src/Trainer.cpp
    src/TrainingHistory.cpp
)
target_include_directories(handwriting_core PUBLIC include)
target_link_libraries(handwriting_core PUBLIC Threads::Threads)

if(HANDWRITING_ENABLE_CUDA)
    include(CheckLanguage)
    check_language(CUDA)
endif()

if(HANDWRITING_ENABLE_CUDA AND CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    target_sources(handwriting_core PRIVATE src/CudaTrainer.cu)
    target_compile_definitions(handwriting_core PUBLIC HANDWRITING_HAS_CUDA=1)
    set_target_properties(handwriting_core PROPERTIES
        CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED ON
        CUDA_ARCHITECTURES 86
    )
    message(STATUS "CUDA GPU egitim backend'i etkin")
else()
    target_sources(handwriting_core PRIVATE src/CudaTrainerStub.cpp)
    message(STATUS "CUDA Toolkit bulunamadi; CPU backend derlenecek")
endif()

if(APPLE)
    add_executable(handwriting_cnn MACOSX_BUNDLE
        src/main.cpp
        src/DrawingUIMac.mm
    )
    target_link_libraries(handwriting_cnn PRIVATE handwriting_core "-framework Cocoa")
    set_source_files_properties(src/DrawingUIMac.mm PROPERTIES
        COMPILE_FLAGS "-fobjc-arc")
    set_target_properties(handwriting_cnn PROPERTIES
        MACOSX_BUNDLE_BUNDLE_NAME "Handwriting CNN"
        MACOSX_BUNDLE_GUI_IDENTIFIER "com.berk.handwriting-cnn"
        MACOSX_BUNDLE_INFO_PLIST "${CMAKE_SOURCE_DIR}/macos/Info.plist.in"
    )
else()
    add_executable(handwriting_cnn
        src/main.cpp
        src/DrawingUI.cpp
    )
    target_link_libraries(handwriting_cnn PRIVATE handwriting_core)
endif()
if(WIN32)
    target_link_libraries(handwriting_cnn PRIVATE user32 gdi32 comctl32 comdlg32)
endif()

add_executable(handwriting_tests tests/tests.cpp)
target_link_libraries(handwriting_tests PRIVATE handwriting_core)

if(MSVC)
    target_compile_options(handwriting_core PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/W4>
        $<$<COMPILE_LANGUAGE:CXX>:/permissive->
    )
    target_compile_options(handwriting_cnn PRIVATE /W4 /permissive-)
    target_compile_options(handwriting_tests PRIVATE /W4 /permissive-)
else()
    target_compile_options(handwriting_core PRIVATE
        -Wall -Wextra -Wpedantic
        $<$<CONFIG:Release>:-O3;-ffast-math>
    )
endif()

enable_testing()
add_test(NAME handwriting_tests COMMAND handwriting_tests)

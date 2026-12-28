cmake_minimum_required(VERSION 3.20)
project(mini_llama_installed_consumer LANGUAGES CXX)

include(CTest)
find_package(mini_llama 0.1 CONFIG REQUIRED)

add_executable(mini_llama_consumer main.cpp)
target_link_libraries(mini_llama_consumer PRIVATE mini_llama::core)
set_target_properties(mini_llama_consumer PROPERTIES CXX_EXTENSIONS OFF)

if(BUILD_TESTING)
    add_test(NAME installed_consumer COMMAND mini_llama_consumer)
endif()

add_library(rigel-memory STATIC memory.cpp probe.cpp)
target_compile_features(rigel-memory PUBLIC cxx_std_17)
target_include_directories(rigel-memory PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(rigel-memory PUBLIC ggml)

add_executable(rigel-inspect rigel-inspect.cpp)
target_link_libraries(rigel-inspect PRIVATE llama-common rigel-memory)
target_compile_features(rigel-inspect PRIVATE cxx_std_17)

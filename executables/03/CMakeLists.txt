add_executable(milestone03 main.cpp)
target_link_libraries(milestone03 PRIVATE lib)

# Copy visualization script to build directory
configure_file(../visualize.py ../visualize.py COPYONLY)

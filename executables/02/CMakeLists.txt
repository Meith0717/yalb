add_executable(milestone02 main.cpp)
target_link_libraries(milestone02 PRIVATE lib)

# Copy visualization script to build directory
configure_file(../visualize.py ../visualize.py COPYONLY)

#include "lb_streaming.h"
#include <iostream>
#include <mpi.h>

int main(int argc, char* argv[]) {
    MPI_Init(&argc, &argv);
    
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    
    if (rank == 0) {
        std::cout << "Milestone 02: Streaming Operator" << std::endl;
        std::cout << "Running on " << size << " MPI processes" << std::endl;
    }
    
    constexpr int nx = 15;
    constexpr int ny = 10;
    constexpr int steps = 100;

    if (rank == 0) {
        Kokkos::initialize(argc, argv);
        {
            yalb::LBStreaming sim(nx, ny);
            sim.initialize_f();

            for (int step = 0; step < steps; ++step) {
                sim.streaming();

                sim.compute_density();
                sim.compute_velocity();

                char filename[128];
                snprintf(filename, sizeof(filename), "milestone02_step_%04d.txt", step);
                sim.write_fields(filename);
            }
            sim.write_fields("milestone02_output.txt");
            
            std::cout << "\nSimulation complete!" << std::endl;
            std::cout << "Frame files: milestone02_step_*.txt" << std::endl;
            std::cout << "Run: python3 visualize.py" << std::endl;
        } // sim is destroyed here, before Kokkos::finalize
        Kokkos::finalize();
    } else {
        // Other ranks just initialize and finalize Kokkos without doing work
        Kokkos::initialize(argc, argv);
        Kokkos::finalize();
    }
    MPI_Finalize();
    
    return 0;
}

#include "lb_streaming.h"
#include "d2q9.h"
#include <iostream>
#include <fstream>

namespace yalb {

LBStreaming::LBStreaming(int nx_, int ny_)
    : nx(nx_), ny(ny_),
      f("f", nx, ny, Q),
      f_temp("f_temp", nx, ny, Q),
      density("density", nx, ny),
      vx("vx", nx, ny),
      vy("vy", nx, ny) {
}

void LBStreaming::initialize_f() {
    Kokkos::deep_copy(f, 0.0);
    
    // Create a simple pattern: a block of particles moving right
    // This creates a "wave" that will propagate
    const int center_x = nx / 2;
    const int center_y = ny / 2;
    constexpr int block_size = 3;
    
    // Initialize with particles moving in the +x direction (index 1)
    // and also some in diagonal directions for visualization
    Kokkos::parallel_for("initialize_f", Kokkos::MDRangePolicy<Kokkos::Rank<3>>({0, 0, 0}, {nx, ny, Q}),
        KOKKOS_LAMBDA(int x, int y, int i) {
            // Add a density bump in the center
            double bump = 0.0;
            if (x >= center_x - block_size && x < center_x + block_size &&
                y >= center_y - block_size && y < center_y + block_size) {
                bump = 2.0; // Higher density in the center
            }
            
            // For the center region, add more particles in the right direction
            if (i == D2Q9::right) {
                if (x >= center_x - block_size && x < center_x + block_size &&
                    y >= center_y - block_size && y < center_y + block_size) {
                    f(x, y, i) = bump + 1.0;
                } else {
                    f(x, y, i) = 0.1; // Small background
                }
            } else if (i == D2Q9::up_right) {
                if (x >= center_x - 1 && x < center_x + 1 &&
                    y >= center_y - 1 && y < center_y + 1) {
                    f(x, y, i) = bump * 0.5;
                } else {
                    f(x, y, i) = 0.05;
                }
            } else {
                f(x, y, i) = bump * weight(i) * 0.5 + 0.01;
            }
        });
    
    Kokkos::fence();
    std::cout << "Initialized distribution function f(x, y, i) on " 
              << nx << "x" << ny << "x" << Q << " grid" << std::endl;
}

void LBStreaming::compute_density() {
    Kokkos::parallel_for("compute_density", Kokkos::MDRangePolicy<Kokkos::Rank<2>>({0, 0}, {nx, ny}),
        KOKKOS_LAMBDA(int x, int y) {
            double sum = 0.0;
            for (int i = 0; i < Q; ++i) {
                sum += f(x, y, i);
            }
            density(x, y) = sum;
        });
    Kokkos::fence();
}

void LBStreaming::compute_velocity() {
    // First ensure density is up to date
    compute_density();
    
    Kokkos::parallel_for("compute_velocity", Kokkos::MDRangePolicy<Kokkos::Rank<2>>({0, 0}, {nx, ny}),
        KOKKOS_LAMBDA(int x, int y) {
            if (const double rho = density(x, y); rho > 1e-10) {
                double vx_sum = 0.0;
                double vy_sum = 0.0;
                for (int i = 0; i < Q; ++i) {
                    vx_sum += f(x, y, i) * cx(i);
                    vy_sum += f(x, y, i) * cy(i);
                }
                vx(x, y) = vx_sum / rho;
                vy(x, y) = vy_sum / rho;
            } else {
                vx(x, y) = 0.0;
                vy(x, y) = 0.0;
            }
        });
    Kokkos::fence();
}

void LBStreaming::streaming() {
    Kokkos::deep_copy(f_temp, f);
    Kokkos::fence();
    
    Kokkos::parallel_for("streaming", Kokkos::MDRangePolicy<Kokkos::Rank<3>>({0, 0, 0}, {nx, ny, Q}),
        KOKKOS_LAMBDA(int x, int y, int i) {
            int prev_x = x - cx(i);
            int prev_y = y - cy(i);
            
            // Apply periodic boundary conditions
            if (prev_x < 0) prev_x += nx;
            if (prev_x >= nx) prev_x -= nx;
            if (prev_y < 0) prev_y += ny;
            if (prev_y >= ny) prev_y -= ny;
            
            f(x, y, i) = f_temp(prev_x, prev_y, i);
        });
    Kokkos::fence();
}

void LBStreaming::run(int steps) {
    initialize_f();
    
    for (int step = 0; step < steps; ++step) {
        streaming();
        
        compute_density();
        compute_velocity();
        char filename[128];
        snprintf(filename, sizeof(filename), "milestone02_step_%04d.txt", step);
        write_fields(filename);
    }
}

void LBStreaming::write_fields(const std::string& filename) const {
    // Create host copies of the views
    auto density_host = Kokkos::create_mirror_view(density);
    auto vx_host = Kokkos::create_mirror_view(vx);
    auto vy_host = Kokkos::create_mirror_view(vy);
    
    Kokkos::deep_copy(density_host, density);
    Kokkos::deep_copy(vx_host, vx);
    Kokkos::deep_copy(vy_host, vy);
    Kokkos::fence();
    
    // Write to file
    std::ofstream outfile(filename);
    if (!outfile.is_open()) {
        std::cerr << "Error: Could not open file " << filename << " for writing." << std::endl;
        return;
    }
    
    // Write header
    outfile << "# Lattice Boltzmann Milestone 02 output\n";
    outfile << "# nx = " << nx << ", ny = " << ny << "\n";
    outfile << "# x y density vx vy\n";
    
    // Write data
    for (int x = 0; x < nx; ++x) {
        for (int y = 0; y < ny; ++y) {
            outfile << x << " " << y << " " 
                    << density_host(x, y) << " "
                    << vx_host(x, y) << " "
                    << vy_host(x, y) << "\n";
        }
    }
    
    outfile.close();
    std::cout << "Fields written to " << filename << std::endl;
}

} // namespace yalb

#ifndef YALB_LB_STREAMING_H
#define YALB_LB_STREAMING_H

#include "d2q9.h"
#include <Kokkos_Core.hpp>

namespace yalb {

class LBStreaming;

using View3D = Kokkos::View<double***, Kokkos::LayoutRight>;
using View2D = Kokkos::View<double**, Kokkos::LayoutRight>;

class LBStreaming {
public:
    LBStreaming(int nx, int ny, double omega_ = 1.0);
    
    // Initialize distribution function with a simple pattern
    void initialize_f();
    
    // Collision operator
    void collision();
    
    // Initialize with uniform density + center bump (MS3 Test 1)
    void initialize_uniform_with_bump();
    
    // Compute density field from f
    void compute_density();
    
    // Compute velocity field from f and density
    void compute_velocity();
    
    // Streaming step with periodic boundary conditions
    void streaming();
    
    // Accessors for fields (const views for read-only access)
    View3D get_f() const { return f; }
    View2D get_density() const { return density; }
    View2D get_vx() const { return vx; }
    View2D get_vy() const { return vy; }
    
    int get_nx() const { return nx; }
    int get_ny() const { return ny; }
    
    // Write density and velocity to file for visualization
    void write_fields(const std::string& filename) const;
    
private:
    int nx, ny;
    double omega;
    View3D f;       // f(x, y, i) - distribution function
    View3D f_temp;  // Temporary storage for streaming
    View2D density; // density(x, y)
    View2D vx;      // velocity x-component(x, y)
    View2D vy;      // velocity y-component(x, y)
};

}

#endif

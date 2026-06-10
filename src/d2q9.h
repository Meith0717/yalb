#ifndef YALB_D2Q9_H
#define YALB_D2Q9_H

#include <Kokkos_Core.hpp>

namespace yalb {

constexpr int D = 2;
constexpr int Q = 9;

struct D2Q9 {
    static constexpr int rest = 0;     // (0, 0)
    static constexpr int right = 1;    // (1, 0)
    static constexpr int up = 2;       // (0, 1)
    static constexpr int left = 3;     // (-1, 0)
    static constexpr int down = 4;     // (0, -1)
    static constexpr int up_right = 5; // (1, 1)
    static constexpr int up_left = 6;  // (-1, 1)
    static constexpr int down_left = 7;// (-1, -1)
    static constexpr int down_right = 8;// (1, -1)
};


KOKKOS_INLINE_FUNCTION
constexpr int cx(int i) {
    const int cx[Q] = {0, 1, 0, -1, 0, 1, -1, -1, 1};
    return cx[i];
}

KOKKOS_INLINE_FUNCTION
constexpr int cy(int i) {
    const int cy[Q] = {0, 0, 1, 0, -1, 1, 1, -1, -1};
    return cy[i];
}

KOKKOS_INLINE_FUNCTION
constexpr double weight(int i) {
    const double w[Q] = {
        4.0/9.0,   // rest
        1.0/9.0,   // right
        1.0/9.0,   // up
        1.0/9.0,   // left
        1.0/9.0,   // down
        1.0/36.0,  // up_right
        1.0/36.0,  // up_left
        1.0/36.0,  // down_left
        1.0/36.0   // down_right
    };
    return w[i];
}

KOKKOS_INLINE_FUNCTION
constexpr int opposite(int i) {
    const int opp[Q] = {0, 3, 4, 1, 2, 7, 8, 5, 6};
    return opp[i];
}

}

#endif

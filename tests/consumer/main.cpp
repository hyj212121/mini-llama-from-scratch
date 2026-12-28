#include <loader.h>
#include <model.h>
#include <ops.h>
#include <tokenizer.h>

#include <iostream>

int main() {
    // Exercise the exported library through installed headers and CMake target.
    Tensor a(2, 3, {1, 2, 3, 4, 5, 6});
    Tensor b(3, 2, {7, 8, 9, 10, 11, 12});
    Tensor c(2, 2);
    matmul(a, b, c);
    if (c(0, 0) != 58 || c(0, 1) != 64 || c(1, 0) != 139 || c(1, 1) != 154) {
        return 1;
    }

    // A one-row input with K=5 exercises the portable decode kernel and tail.
    Tensor x(1, 5, {1, 2, 3, 4, 5});
    Tensor w(5, 3, {1, 0, 2, 0, 1, 0, 2, 0, 1, 0, 3, 0, 1, 2, 1});
    Tensor y(1, 3);
    matmul(x, w, y);
    if (y(0, 0) != 12 || y(0, 1) != 24 || y(0, 2) != 10) {
        return 1;
    }

    std::cout << "installed mini_llama::core consumer PASS\n";
    return 0;
}

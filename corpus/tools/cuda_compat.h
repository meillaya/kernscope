// Injected into corpus TUs only.
//
// clang lowers `<<< >>>` to a call to cudaConfigureCall unless it can see a
// CUDA >= 9 SDK version marker. nvcc declares this internally; the sources we
// analyse (llama.cpp) do not, so the declaration is supplied here. It is a
// declaration only -- no definition, nothing executed. Same workaround as the
// repo's own tests/verify fixtures.
#include <cuda_runtime.h>

extern "C" cudaError_t cudaConfigureCall(dim3 gridDim, dim3 blockDim,
                                         size_t sharedMem,
                                         cudaStream_t stream);

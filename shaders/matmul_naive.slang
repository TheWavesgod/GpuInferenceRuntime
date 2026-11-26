// Input matrices

[[vk::binding(0, 0)]]
StructuredBuffer<float> A;

[[vk::binding(1, 0)]]
StructuredBuffer<float> B;

// Output matriex
[[vk::binding(2, 0)]]
RWStructuredBuffer<float> C;

struct MatMulParams
{
    uint M;
    uint N;
    uint K;
};

[[vk::push_constant]]
ConstantBuffer<MatMulParams> params;

// 16 * 16 = 256 threads(Invocation) per workgroup
// RTX4070ti == 8 * 32 size of subgroup(warp)
// 

[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint3 tid: SV_DispatchThreadID)
{
    const uint row = tid.y;
    const uint col = tid.x;

    if (row >= params.M || col >= params.N)
        return;

    float sum = 0.0f;

    for (uint k = 0; k < params.K; ++k)
    {
        sum += A[row * params.K + k]
             * B[k * params.N + col];
    }

    C[row * params.N + col] = sum;
}
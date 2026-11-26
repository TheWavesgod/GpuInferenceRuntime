# GPU Inference Runtime — 项目开发计划书

> 版本：v1.0 | 核心周期：8–10 周（初步估计） | 目标：2027 年上半年英国求职前形成可公开展示的工程成果

## 1. 项目定位

使用 C++23、Native Vulkan Compute 和 Slang，从零实现轻量级 GPU Inference Runtime。重点研究静态计算图如何经过执行规划、内存分配、Kernel 选择与同步，最终在 GPU 上完成推理。

项目不追求复现 PyTorch、TensorRT 或 ONNX Runtime 的完整功能，而是深入实现少量典型算子的完整执行路径，并通过自动化测试和可复现 Benchmark 验证正确性及性能。

目标岗位：GPU Driver / Systems Engineer、GPU Compute / AI Inference Runtime Engineer、Graphics & ML Software Engineer、GPU Compiler / Shader Compiler Engineer。与 MesaDriver Internals 项目互补，覆盖 Runtime、Shader Compiler 与 Driver 的不同层次。

## 2. 技术栈与范围

| 项目 | 技术选型 |
|---|---|
| 开发平台 | Windows x64，RTX 4070 Ti |
| Host | C++23、MSVC、CMake、Git |
| GPU API | Native Vulkan 1.3，单 GPU、单 Compute Queue |
| Shader | Slang，slangc 离线编译 SPIR-V |
| 矩阵加速 | VK_KHR_cooperative_matrix；NV 扩展作为可选增强 |
| 同步 | Synchronization2、Fence |
| 内存 | 初期独立分配，后续 Suballocation / Buffer Reuse |
| 测试 | GoogleTest、CPU Reference、Vulkan Validation Layers |
| Profiling | GPU Timestamp Queries、std::chrono、NVIDIA Nsight（视支持情况） |
| 数据 | 初期 FP32、静态 Shape、连续 Row-major；后续 FP16 输入 / FP32 累加 |

初期不引入 VMA、Slang RHI、通用跨 API RHI、JIT、动态 Shape、训练、多 GPU 或完整模型解析。实际扩展、矩阵尺寸和数据类型以设备及驱动查询结果为准。

## 3. 目标架构

```text
Model Definition / C++ API
            |
         Graph IR
            |
     Execution Planner
     ├── Graph Scheduling
     ├── Tensor Memory Planning
     ├── Kernel Selection
     └── Synchronization Planning
            |
      Vulkan Backend  <── Slang Kernel Library (SPIR-V)
            |             ├── Naive / Tiled MatMul
            |             ├── Cooperative Matrix MatMul
            |             └── Add / Bias Add / ReLU
       Driver / GPU
            |
    Profiling / Benchmark
```

职责边界：Graph 表达数学语义和依赖；Planner 决定如何执行；Backend 管理物理资源并记录、提交 GPU 命令。TensorDesc / TensorId 与 Buffer / BufferSlice 解耦，避免逻辑 Tensor 永久独占 GPU 内存。资源采用明确的 RAII 所有权，记录命令与提交命令分离。

## 4. 开发阶段总览

| Phase | 计划周期 | 核心交付 |
|---|---|---|
| 1. Vulkan Compute Foundation | 第 1–2 周 | 正确运行的 GPU MatMul 与基础 Backend |
| 2. Tensor & Graph Execution | 第 3–4 周 | 自动执行静态两层 MLP |
| 3. Memory Planning & Scheduling | 第 5–6 周 | 内存复用、自动同步与命令复用 |
| 4. GPU Kernel & Tensor Core Optimization | 第 7–8 周 | 多种 MatMul Kernel 与硬件感知选择 |
| 5. Profiling & Project Release | 第 9–10 周 | 可复现性能报告、测试与公开发布 |
| 6. Advanced Extensions | 核心项目完成后 | 按岗位方向选择扩展 |

时间为初步估计，不是硬性期限；以每阶段验收标准为准。

## 5. Phase 1 — Vulkan Compute Foundation

**目标：** 建立最小、正确、可验证的 Vulkan Compute Backend，尽快完成第一个 GPU MatMul。

### 开发任务

- [ ] M1：检查工具链、创建 Git Repository、CMake Presets、Slang 离线编译及 SPIR-V 验证。
- [ ] M2：VulkanContext，Instance、Physical Device、Logical Device、Compute Queue、Command Pool；查询设备限制、Synchronization2、Cooperative Matrix 能力。
- [ ] M3：Move-only Buffer RAII，Memory Type Selection、Allocation、Binding、Map / Unmap、Flush / Invalidate。
- [ ] M4：Naive FP32 MatMul，ComputePipeline、Descriptor、Push Constants、Dispatch、Submit / Fence、CPU Reference。
- [ ] M5：Device-local Buffer、Staging / Readback Buffer、Buffer Copy、正确的 Transfer / Compute / Host 依赖。
- [ ] M6：Add、Bias Add、ReLU；手动串联多个 Dispatch，单次 Queue Submission，不逐算子回读。
- [ ] M7：GoogleTest、基础 GPU Timestamp、Warm-up、Baseline Benchmark、README。

### 关键技术要求

- 首个 MatMul 使用 Host-visible Storage Buffer，优先 coherent 内存；随后实现 Device-local 路径。
- 每个 Invocation 计算一个输出元素，初始 Workgroup 为 16×16（需验证设备限制），支持非对齐矩阵和 Bounds Checking。
- 理解 Execution Dependency、Memory Dependency 与 Host Synchronization 的区别。
- 查询 VK_KHR_cooperative_matrix 的扩展、Feature、支持的矩阵配置；暂不要求实现 Tensor Core Kernel。

### 验收标准

- Debug / Release 可通过 CMake 独立构建，Shader 自动编译。
- GPU MatMul 与高精度 CPU Reference 在合理容差内一致；覆盖非方形、奇数尺寸、零值、随机输入等。
- 两种内存路径均正确，Validation / Synchronization Validation 无已知错误。
- MatMul → Bias Add → ReLU 可在一次提交中完成。
- 保存基础性能数据，发布 v0.1.0。

## 6. Phase 2 — Tensor & Graph Execution

**目标：** 从单个 Kernel 执行演进为静态计算图执行。

### 开发任务

- [ ] TensorDesc / TensorId：Shape、Stride、Data Type、Size、逻辑标识。
- [ ] Operator：MatMul、Add、Bias Add、ReLU 的数学语义、输入验证与 Shape Inference。
- [ ] Graph：Node、Tensor Edge、Input、Constant、Output、Dependency Tracking。
- [ ] GraphCompiler：图合法性检查、环检测、Topological Sort。
- [ ] ExecutionPlan：基础 Kernel Selection、Tensor 到物理存储映射、执行顺序。
- [ ] Runtime / Executable：将编译与重复执行分离，自动记录命令与基本依赖同步。

### 目标网络

```text
X → MatMul(W1) → Bias Add(b1) → ReLU → MatMul(W2) → Bias Add(b2) → Y
```

### 验收标准

- 通过 C++ Graph API 定义并运行两层 MLP，不需要用户直接操作 Vulkan。
- 支持静态 DAG、FP32、连续 Row-major、明确的 Bias Broadcasting。
- GPU 输出与 CPU 网络 Reference 一致；非法 Shape、依赖和环能被检测。
- 权重与中间 Tensor 保留在 GPU，避免不必要的 Host/Device Transfer。
- 形成可运行的 Runtime MVP（v0.2.0）。

## 7. Phase 3 — Memory Planning & Scheduling

**目标：** 优化 GPU 资源生命周期、存储复用与执行开销。

### 开发任务

- [ ] Tensor Lifetime Analysis：确定首次写入、最后读取以及持久 Tensor。
- [ ] Memory Planner：BufferSlice、Alignment、Suballocation、Temporary Buffer Reuse。
- [ ] Resource Hazard Tracking：RAW、WAR、WAW，包含物理存储复用造成的依赖。
- [ ] 自动生成必要的 Vulkan Barrier，避免不必要的 CPU/GPU 同步。
- [ ] Pipeline 对象复用、Descriptor Reuse、Command Buffer Reuse；区分 Pipeline 对象缓存与 VkPipelineCache。
- [ ] 对比优化前后的内存占用、提交次数及端到端延迟。

### 关键技术要求

逻辑 Tensor 生命周期结束不代表 GPU 已完成访问。存储复用必须同时满足大小、对齐及 GPU 执行依赖；跨推理复用必须保证前一次使用已经结束。初期保持单个 Inference In-flight，避免过早引入多队列调度。

### 验收标准

- 在具有可复用中间 Tensor 的测试图中展示物理内存峰值下降。
- 分支 DAG、重复推理和内存复用测试正确，无已知同步错误。
- 提供明确的内存规划与 Barrier 生成说明，并记录优化前后数据。

## 8. Phase 4 — GPU Kernel & Tensor Core Optimization

**目标：** 研究通用 ALU 与专用矩阵硬件的性能差异，实现 Hardware-aware Kernel Selection。

### Kernel 路线

| Kernel | 数据类型 | 关键技术 |
|---|---|---|
| Naive MatMul | FP32 | Scalar FMA、正确性基线 |
| Tiled MatMul | FP32 | Shared Memory、Data Reuse、Coalescing |
| Mixed Precision ALU | FP16 输入 / FP32 累加 | 隔离精度与内存带宽收益 |
| Cooperative Matrix | FP16 输入 / FP32 累加（以设备支持为准） | Subgroup MMA、Tensor Core |

### 开发任务

- [ ] Shared Memory Tiling、Workgroup / Tile Size 实验。
- [ ] FP16 存储、转换与 FP32 Accumulation，定义准确的数值测试策略。
- [ ] Slang Cooperative Matrix Kernel，查询并启用 VK_KHR_cooperative_matrix 所需能力。
- [ ] 实现不兼容尺寸的 Padding、尾部处理或正确的 Fallback 策略。
- [ ] 根据 Shape、Data Type、Layout、设备能力与实测性能进行 Kernel Selection。
- [ ] 使用 spirv-dis 确认 Cooperative Matrix 指令；在工具支持时使用 Nsight 验证硬件指令或 Tensor Pipeline 计数器。

### 验收标准

- 四条 Kernel 路径在其支持范围内均通过正确性测试；不支持的配置能安全回退或明确拒绝。
- 比较 Naive / Tiled FP32、Mixed Precision ALU / Cooperative Matrix，避免将精度降低收益全部归因于 Tensor Core。
- 记录多种矩阵尺寸下的性能，解释 Memory-bound、Compute-bound、Occupancy、Register Pressure 等因素。
- Cooperative Matrix 为核心目标，但若实际驱动或工具链不支持，记录限制并保留 ALU 路径，不虚构硬件验证结果。

## 9. Phase 5 — Profiling & Project Release

**目标：** 形成可以公开展示、复现及深入讨论的工程作品。

### 开发任务

- [ ] Operator-level GPU Timestamp Profiling、CPU Recording / Submission Time。
- [ ] End-to-end Inference Latency 与 Throughput Benchmark。
- [ ] Memory Planning、Kernel Selection、Command Reuse 的优化对照。
- [ ] Basic Operator Fusion（例如 Bias Add + ReLU）及独立性能验证。
- [ ] 固定测试输入与随机种子，记录硬件、驱动、SDK、Slang 版本和编译配置。
- [ ] Warm-up、多次测量、Median / Mean / P95；区分初始化、纯 Kernel 与端到端时间。
- [ ] 完善自动测试、README、Architecture、Memory Planning、Scheduling 与 Performance 文档。

### 验收标准

- 新用户能够根据 README 构建、运行 MLP 示例、执行测试及 Benchmark。
- 发布至少一组可复现的 Kernel 性能对比和内存规划对比，解释结果而非仅展示数字。
- 明确记录功能限制与尚未支持的设备配置。
- GitHub 发布核心版本 v1.0.0（项目里程碑，不代表生产级 Runtime）。

## 10. Phase 6 — Advanced Extensions（可选）

核心版本完成后，优先选择一个方向深入，而不是同时铺开。

| 方向 | 研究内容 | 对应岗位 |
|---|---|---|
| A. ONNX Import | 导入少量 ONNX 算子与模型，转换到自定义 Graph IR | AI Inference Runtime |
| B. CUDA / Triton | 对照 Kernel 与执行模型、性能比较 | GPU Compute |
| C. LLVM / MLIR | Graph Optimization、Lowering、Tiling、Code Generation | GPU / ML Compiler |
| D. NVIDIA Matrix2 | VK_NV_cooperative_matrix2、Workgroup Scope 等实际支持的能力 | Graphics & ML |
| E. Advanced Runtime | 多 In-flight、异步执行、多队列 | GPU Systems |
| F. Quantization | INT8 / FP8、权重存储与转换 | ML Systems |

Reduction、Softmax 等新算子可在核心路径稳定后按研究需要加入。

## 11. Day 1 — Project Bootstrap

今天只建立开发环境与最小工程，不实现完整 Runtime。

- [ ] 检查 MSVC、CMake、Git、Vulkan SDK、NVIDIA Driver、Slang、SPIR-V Tools。
- [ ] 查询 Cooperative Matrix 与 FP16 等设备能力。
- [ ] 建立 Git Repository 与最小 CMake Project。
- [ ] 编译并运行最小 C++ 程序。
- [ ] 使用 slangc 编译最小 Compute Shader，并用 spirv-val 验证。
- [ ] 保存环境版本与初始 Git Commit。

环境检查（PowerShell；`cl` 在 VS x64 Native Tools 环境中检查）：

```powershell
cmake --version
git --version
$env:VULKAN_SDK
vulkaninfo --summary
slangc -version
spirv-val --version
nvidia-smi
vulkaninfo | Select-String "cooperative"
vulkaninfo | Select-String "shaderFloat16|storageBuffer16BitAccess|subgroupSize|synchronization2"
```

初始目录：

```text
GPU-Inference-Runtime/
├── CMakeLists.txt
├── CMakePresets.json
├── README.md
├── .gitignore
├── src/
│   └── main.cpp
└── shaders/
    └── matmul.slang
```

Day 1 完成标准：C++ 工程可构建运行，Slang 可生成通过验证的 SPIR-V，设备能力已记录。今天不要求实际完成 GPU Dispatch。

## 12. 开发原则

1. 先讨论问题、设计权衡和接口，再实现代码。
2. 以最小可运行 Vertical Slice 推进，不提前构建复杂抽象。
3. 关注 C++ 所有权、生命周期、错误处理与 GPU 同步正确性。
4. 每项优化都有 CPU Reference、自动测试和可复现性能数据。
5. 每个 Phase 都有独立交付和验收标准。
6. 优先使用 Khronos、Vulkan Specification、Slang、Mesa、NVIDIA 等公开技术资料。
7. 所有实现独立开发，不使用或复现雇主非公开代码、文档或专有实现。

## 13. 参考资料入口

- [Vulkan Specification](https://docs.vulkan.org/spec/latest/)
- [Vulkan Synchronization Examples](https://docs.vulkan.org/guide/latest/synchronization_examples.html)
- [VK_KHR_cooperative_matrix](https://docs.vulkan.org/refpages/latest/refpages/source/VK_KHR_cooperative_matrix.html)
- [Slang Documentation](https://docs.shader-slang.org/)
- [Slang GitHub](https://github.com/shader-slang/slang)
- [Vulkan SDK](https://vulkan.lunarg.com/sdk/home)
- [NVIDIA Nsight Graphics](https://developer.nvidia.com/nsight-graphics)
- [NVIDIA Nsight Systems](https://developer.nvidia.com/nsight-systems)

---

最终目标不是支持最多的模型或算子，而是能够清晰解释一个模型如何从计算图转换为 GPU 工作负载，以及 Runtime 如何保证正确性、管理资源并提升硬件执行效率。

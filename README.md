
# GPU-Accelerated Medical Image Denoising

## CIIC 5019 - High-Performance Computing

## 1. Project Overview

This project evaluates the performance, scalability, and image quality of parallel medical image denoising algorithms using Sequential C++, OpenMP, and NVIDIA CUDA.

Two image denoising algorithms were implemented:

- Bilateral Filter
- Anisotropic Diffusion

An additional CUDA implementation of the Bilateral Filter using shared memory was developed to investigate the impact of memory access optimization.

The main objective is to accelerate medical image processing while maintaining numerical correctness and evaluating image quality.

## 2. Objectives

- Implement sequential reference algorithms.
- Parallelize both algorithms using OpenMP.
- Implement GPU-accelerated versions using CUDA.
- Evaluate runtime, speedup, efficiency, and throughput.
- Analyze strong and weak scaling.
- Compare different CUDA block configurations.
- Measure CPU-GPU memory transfer overhead.
- Investigate shared memory optimization.
- Evaluate denoising quality and edge preservation.
- Provide reproducible experiments and visual results.

## 3. Implementations

| Algorithm | Sequential | OpenMP | CUDA | CUDA Shared Memory |
|---|---|---|---|---|
| Bilateral Filter | Yes | Yes | Yes | Yes |
| Anisotropic Diffusion | Yes | Yes | Yes | No |

A total of seven implementations were developed.

### Bilateral Filter

The Bilateral Filter reduces image noise by weighting neighboring pixels according to spatial distance and intensity similarity.

Parameters:

- Radius: 3
- Neighborhood: 7 x 7
- Spatial sigma: 2.0
- Range sigma: 25.0

### Anisotropic Diffusion

Anisotropic Diffusion iteratively reduces noise while attempting to preserve important image structures.

Parameters:

- Iterations: 15
- Kappa: 30.0
- Lambda: 0.20
- Neighborhood: 4-connected

The CUDA implementation uses double buffering to keep intermediate image data on the GPU between iterations.

### Shared Memory Optimization

The optimized CUDA Bilateral Filter uses cooperative tile loading and halo regions to reduce redundant global memory accesses.

Both global and shared memory implementations use the same filter parameters.

## 4. Hardware Environment

| Component | Specification |
|---|---|
| CPU | Intel Core i5-10400F |
| Physical cores | 6 |
| Logical processors | 12 |
| RAM | 16 GB |
| GPU | NVIDIA GeForce RTX 3060 |
| GPU memory | 12 GB |
| CUDA compute capability | 8.6 |
| Operating system | Windows 11 Pro |

## 5. Software Requirements

- Python 3.13
- GCC / G++ with OpenMP support
- NVIDIA CUDA Toolkit
- NVIDIA GPU driver
- Microsoft Visual Studio 2022 Build Tools
- Visual Studio Code (optional)

Python dependencies:

- NumPy
- Pillow
- Matplotlib
- scikit-image

The required Python packages are listed in `requirements.txt`.

## 6. Project Structure

```text
Proyecto Compu/
|
|-- build/
|
|-- data/
|   |-- original/
|   |-- noisy/
|       |-- benchmarks/
|       |-- weak_scaling/
|
|-- results/
|   |-- benchmarks/
|   |-- images/
|   |-- plots/
|
|-- scripts/
|   |-- prepare_dataset.py
|   |-- validate_results.py
|   |-- prepare_benchmarks.py
|   |-- benchmark_sequential.py
|   |-- benchmark_openmp.py
|   |-- benchmark_cuda.py
|   |-- benchmark_weak_scaling.py
|   |-- benchmark_shared_memory.py
|   |-- consolidate_results.py
|   |-- generate_plots.py
|
|-- src/
|   |-- common/
|   |   |-- pgm.hpp
|   |
|   |-- sequential/
|   |   |-- bilateral.cpp
|   |   |-- anisotropic.cpp
|   |
|   |-- openmp/
|   |   |-- bilateral.cpp
|   |   |-- anisotropic.cpp
|   |
|   |-- cuda/
|       |-- bilateral.cu
|       |-- anisotropic.cu
|       |-- bilateral_shared.cu
|
|-- tests/
|   |-- test_cuda.cu
|
|-- .gitignore
|-- requirements.txt
|-- README.md
```

Some directories and files are generated automatically during dataset preparation and experimentation.

## 7. Dataset

The project uses simulated T1-weighted brain MRI data from the BrainWeb Simulated Brain Database.

Dataset source:

https://www.bic.mni.mcgill.ca/ServicesBrainWeb/HomePage

Original dataset configuration:

- Modality: T1
- Anatomical model: Normal brain
- Slice thickness: 1 mm
- Original noise level: 0%
- Intensity non-uniformity: 0%
- Format: Unsigned raw byte
- Volume dimensions: 181 x 217 x 181

Download the corresponding gzip-compressed dataset and place it at:

```text
data/original/t1_icbm_normal_1mm_pn0_rf0.rawb.gz
```

Three MRI slices are extracted:

- Slice 70
- Slice 90
- Slice 110

Synthetic Gaussian noise is added using the following standard deviations:

- Sigma = 10
- Sigma = 20
- Sigma = 30

A fixed random seed is used for reproducibility.

The dataset preparation process generates three reference images and nine noisy images in PGM format.

Larger benchmark images are generated through reflection padding. These images are synthetic workloads intended for performance evaluation, not independent medical samples.

## 8. Environment Setup

The following commands are intended for Windows Command Prompt (CMD).

Run all commands from the project root.

Create the Python virtual environment:

```cmd
py -3.13 -m venv .venv
```

Activate the environment:

```cmd
.venv\Scripts\activate.bat
```

Install Python dependencies:

```cmd
python -m pip install -r requirements.txt
```

Verify the development tools:

```cmd
g++ --version
nvcc --version
nvidia-smi
```

Create the required directories if they do not exist:

```cmd
if not exist build mkdir build
if not exist data\original mkdir data\original
if not exist data\noisy mkdir data\noisy
if not exist results\images mkdir results\images
if not exist results\benchmarks mkdir results\benchmarks
if not exist results\plots mkdir results\plots
```

Initialize the Microsoft Visual Studio compiler environment:

```cmd
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
```

The path may need to be adjusted depending on the local Visual Studio installation.

## 9. Compilation

### Sequential Implementations

```cmd
g++ -O3 -std=c++17 -Wall -Wextra src\sequential\bilateral.cpp -o build\bilateral_seq.exe

g++ -O3 -std=c++17 -Wall -Wextra src\sequential\anisotropic.cpp -o build\anisotropic_seq.exe
```

### OpenMP Implementations

```cmd
g++ -O3 -std=c++17 -Wall -Wextra -fopenmp src\openmp\bilateral.cpp -o build\bilateral_omp.exe

g++ -O3 -std=c++17 -Wall -Wextra -fopenmp src\openmp\anisotropic.cpp -o build\anisotropic_omp.exe
```

### CUDA Implementations

```cmd
nvcc -O3 -std=c++17 -arch=sm_86 --fmad=false src\cuda\bilateral.cu -o build\bilateral_cuda.exe

nvcc -O3 -std=c++17 -arch=sm_86 --fmad=false src\cuda\anisotropic.cu -o build\anisotropic_cuda.exe
```

### CUDA Shared Memory Implementation

```cmd
nvcc -O3 -std=c++17 -arch=sm_86 --fmad=false src\cuda\bilateral_shared.cu -o build\bilateral_shared.exe
```

The `sm_86` architecture corresponds to the RTX 3060 used in this project. Adjust this option when targeting a different GPU architecture.

## 10. Dataset Preparation

After downloading the BrainWeb dataset, execute:

```cmd
python scripts\prepare_dataset.py
```

Generate the larger performance benchmark workloads:

```cmd
python scripts\prepare_benchmarks.py
```

Benchmark image resolutions:

| Resolution | Total pixels |
|---|---:|
| 181 x 217 | 39,277 |
| 512 x 512 | 262,144 |
| 1024 x 1024 | 1,048,576 |
| 2048 x 2048 | 4,194,304 |

## 11. Running Individual Implementations

### Sequential Bilateral Filter

```cmd
build\bilateral_seq.exe data\noisy\slice_90_sigma20.pgm results\images\bilateral_seq_90_sigma20.pgm
```

### Sequential Anisotropic Diffusion

```cmd
build\anisotropic_seq.exe data\noisy\slice_90_sigma20.pgm results\images\anisotropic_seq_90_sigma20.pgm
```

### Configure OpenMP

```cmd
set OMP_DYNAMIC=FALSE
set OMP_NUM_THREADS=6
```

### OpenMP Bilateral Filter

```cmd
build\bilateral_omp.exe data\noisy\slice_90_sigma20.pgm results\images\bilateral_omp_90_sigma20.pgm
```

### OpenMP Anisotropic Diffusion

```cmd
build\anisotropic_omp.exe data\noisy\slice_90_sigma20.pgm results\images\anisotropic_omp_90_sigma20.pgm
```

### CUDA Bilateral Filter

```cmd
build\bilateral_cuda.exe data\noisy\slice_90_sigma20.pgm results\images\bilateral_cuda_90_sigma20.pgm 16
```

### CUDA Anisotropic Diffusion

```cmd
build\anisotropic_cuda.exe data\noisy\slice_90_sigma20.pgm results\images\anisotropic_cuda_90_sigma20.pgm 16
```

### CUDA Shared Memory Bilateral Filter

```cmd
build\bilateral_shared.exe data\noisy\slice_90_sigma20.pgm results\images\bilateral_shared_90_sigma20.pgm 16
```

Supported CUDA block configurations:

- 8 x 8
- 16 x 16
- 32 x 32

The last argument specifies the width and height of the CUDA thread block.

## 12. Reproducing All Experiments

Execute the following scripts in order after compiling all seven implementations and preparing the dataset:

```cmd
python scripts\validate_results.py

python scripts\benchmark_sequential.py

python scripts\benchmark_openmp.py

python scripts\benchmark_cuda.py

python scripts\benchmark_weak_scaling.py

python scripts\benchmark_shared_memory.py

python scripts\consolidate_results.py

python scripts\generate_plots.py
```

The scripts automatically execute the implementations, validate their outputs, calculate statistics, export CSV files, and generate experimental plots.

Avoid running computationally demanding applications during benchmarking.

## 13. Experimental Methodology

### Performance Experiments

| Experiment | Measured executions |
|---|---:|
| Sequential | 24 |
| OpenMP Strong Scaling | 144 |
| CUDA Global Memory | 72 |
| OpenMP Weak Scaling | 36 |
| CUDA Shared Memory comparison | 144 |
| Total | 420 |

An additional 54 executions were performed during image quality validation, and 12 sequential references were generated for the weak scaling experiment.

Most configurations were measured three times.

The shared memory comparison used six repetitions per version, with alternating execution order.

The median runtime was used for performance comparisons.

### OpenMP Configurations

Thread counts:

- 1
- 2
- 4
- 6
- 8
- 12

Strong scaling keeps the problem size constant while increasing the number of threads.

Weak scaling maintains 39,277 pixels per configured thread while increasing the total workload.

### Performance Metrics

- Internal runtime
- End-to-end wall time
- Speedup
- OpenMP parallel efficiency
- Weak scaling efficiency
- Throughput
- CUDA kernel timing
- CPU-GPU memory transfer timing
- Shared memory performance improvement

### Timing Considerations

The internal CUDA runtime excludes CUDA initialization, device memory allocation, and file input/output.

The measured kernel interval includes kernel launch and synchronization overhead.

End-to-end wall time includes executable startup, initialization, memory allocation, processing, file operations, and process termination.

Both internal runtime and end-to-end wall time are reported to provide a more complete performance comparison.

### Image Quality Metrics

- Peak Signal-to-Noise Ratio (PSNR)
- Structural Similarity Index (SSIM)
- Mean Squared Error (MSE)
- Edge Detection F1 Score

Canny edge detection is applied to evaluate how denoising affects downstream edge preservation.

### Numerical Correctness

The sequential implementations are used as numerical references.

Validation criteria:

- OpenMP: exact pixel equality.
- CUDA: maximum absolute pixel difference of 1.

Small CUDA differences are permitted because of potential floating-point arithmetic differences between CPU and GPU implementations.

All automated numerical comparisons passed.

## 14. Performance Results

### Largest Benchmark Image (2048 x 2048)

| Algorithm | Sequential | OpenMP | CUDA Global Memory |
|---|---:|---:|---:|
| Bilateral Filter | 18194.000 ms | 2133.450 ms | 4.5092 ms |
| Anisotropic Diffusion | 13464.200 ms | 1692.060 ms | 31.5506 ms |

### Maximum Observed Speedup

| Algorithm | OpenMP | CUDA Internal | CUDA End-to-End |
|---|---:|---:|---:|
| Bilateral Filter | 8.63x | 4034.86x | 114.70x |
| Anisotropic Diffusion | 7.96x | 426.75x | 78.09x |

Maximum values may correspond to different workload sizes.

The large difference between internal and end-to-end CUDA speedup demonstrates the importance of initialization and application overhead.

### Weak Scaling Efficiency

| Threads | Bilateral | Anisotropic |
|---|---:|---:|
| 1 | 100.00% | 100.00% |
| 2 | 88.89% | 98.10% |
| 4 | 88.65% | 96.02% |
| 6 | 85.03% | 88.84% |
| 8 | 84.31% | 84.88% |
| 12 | 69.12% | 67.91% |

### Shared Memory Results

- Configurations compared: 12
- Shared memory runtime wins: 6
- Global memory runtime wins: 6
- Maximum kernel time reduction: 11.39%
- Maximum internal runtime reduction: 9.97%

Shared memory did not consistently improve performance across all configurations.

## 15. Image Quality Results

Average PSNR across three MRI slices:

| Noise Sigma | Noisy | Bilateral | Anisotropic |
|---|---:|---:|---:|
| 10 | 28.8399 | 32.1176 | 27.3040 |
| 20 | 22.9336 | 26.7332 | 26.5796 |
| 30 | 19.4869 | 22.1814 | 23.8824 |

Bilateral filtering achieved better PSNR at low noise levels, while anisotropic diffusion performed better at high noise levels.

The edge detection results demonstrate that stronger noise reduction does not necessarily guarantee better edge preservation.

These conclusions apply to the selected dataset and algorithm parameters.

## 16. Generated Results

All experimental data is stored in:

```text
results/benchmarks/
```

The project generates 14 CSV files, including raw measurements, statistical summaries, validation results, and consolidated data.

Main consolidated files:

- final_performance.csv
- final_quality.csv
- final_shared_memory.csv

Processed images are stored in:

```text
results/images/
```

Experimental figures are stored in:

```text
results/plots/
```

A total of 17 final experimental plots are generated.

### Example Results

#### Runtime Comparison

![Bilateral Runtime](results/plots/runtime_bilateral.png)

#### CUDA Speedup

![Bilateral Speedup](results/plots/speedup_bilateral.png)

#### Weak Scaling

![Weak Scaling](results/plots/weak_scaling.png)

#### Medical Image Comparison

![Medical Image Comparison](results/plots/medical_image_comparison.png)

## 17. Limitations

- Experiments were conducted on one CPU and GPU configuration.
- The quality evaluation uses three slices from a simulated MRI volume.
- Larger benchmark images are synthetic workloads.
- Only Gaussian noise was evaluated.
- Algorithm parameters were fixed during the experiments.
- Shared memory optimization was implemented only for the Bilateral Filter.
- CUDA kernel timing includes host-side launch and synchronization overhead.
- The results are not intended to establish clinical effectiveness.

## 18. Conclusions

GPU acceleration significantly reduced image processing time compared with the sequential and OpenMP implementations.

OpenMP achieved substantial speedup, although efficiency generally decreased as the number of threads increased.

CUDA demonstrated greater end-to-end acceleration for larger workloads, where the benefits of GPU computation outweigh initialization and execution overhead.

Shared memory optimization provided improvements in selected configurations but was not universally faster.

The image quality experiments also demonstrated trade-offs between noise reduction, structural similarity, and edge preservation.

Overall, the project demonstrates how parallel programming and GPU computing can improve medical image processing performance while preserving numerical correctness.

## 19. References

- BrainWeb: Simulated Brain Database.
  https://www.bic.mni.mcgill.ca/ServicesBrainWeb/HomePage

- NVIDIA CUDA C++ Programming Guide.
  https://docs.nvidia.com/cuda/cuda-c-programming-guide/

- OpenMP Architecture Review Board.
  https://www.openmp.org/

- scikit-image documentation.
  https://scikit-image.org/docs/stable/

## 20. Academic Purpose

This project was developed for CIIC 5019 - High-Performance Computing as an academic investigation of parallel computing, GPU acceleration, performance optimization, and medical image processing.

@echo off
setlocal
rem Run in an x64 Visual Studio developer shell with CUDA 13, Ninja and CMake on PATH.
if "%~1"=="" exit /b 2
if not defined CUDA_PATH exit /b 2
if not defined DS1214_JOBS set "DS1214_JOBS=4"
if not defined DS1214_ARCH set "DS1214_ARCH=75-virtual;89-real;120-real"
cmake -S "%~dp0." -B "%~f1" -G Ninja -DCMAKE_BUILD_TYPE=Release ^
  -DCMAKE_C_COMPILER=cl.exe -DCMAKE_CXX_COMPILER=cl.exe ^
  "-DCMAKE_CUDA_COMPILER=%CUDA_PATH%\bin\nvcc.exe" "-DCUDAToolkit_ROOT=%CUDA_PATH%" ^
  "-DCMAKE_CUDA_ARCHITECTURES=%DS1214_ARCH%" "-DCMAKE_CUDA_FLAGS=--use-local-env --compress-mode=size" ^
  -DSTRATA_PORTABLE=ON -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_POLY=ON ^
  -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_OWN_CPU_QUANT=ON -DSTRATA_BUILD_TESTS=OFF ^
  -DSTRATA_DS41_RUNTIME=ON || exit /b 1
cmake --build "%~f1" --target strata-poly --parallel %DS1214_JOBS% || exit /b 1
"%~f1\atomic-1214.exe" --ds1214-info || exit /b 1

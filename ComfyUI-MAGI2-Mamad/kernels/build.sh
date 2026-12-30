#!/bin/sh
# Builds the compiled parts again: kernels/build.sh [path of nvcc]. Only needed after a change of the sources here.
# Needs Linux, gcc, mingw-w64 for the Windows library, PyTorch with Triton, and the CUDA toolkit 12.8 or newer (it must know the RTX 50 cards, sm_120).
set -e
cd "$(dirname "$0")"
NVCC=${1:-nvcc}
gcc -O2 -shared -fPIC -pthread reader.c -o ../engine/reader.so
x86_64-w64-mingw32-gcc -O2 -shared -static-libgcc -s reader.c -o ../engine/reader.dll
"$NVCC" -cubin -O3 -std=c++20 -arch=sm_120 -use_fast_math attn.cu -o ../engine/attn.cubin
"$NVCC" -cubin -O3 -std=c++17 -arch=sm_120 mix.cu -o ../engine/mix.cubin
"$NVCC" -cubin -O3 -std=c++20 -arch=sm_120 -use_fast_math part.cu -o ../engine/part.cubin
"$NVCC" -cubin -O3 -std=c++17 -arch=sm_120 -use_fast_math -DVEC -DTMA -DSHARES experts7.cu -o ../engine/shares.cubin
# Mamad-Attn, RTX 50
for n in pick table; do "$NVCC" -cubin -O3 -std=c++20 -arch=sm_120 -use_fast_math mamad_$n.cu -o ../engine/mamad_$n.cubin; done
"$NVCC" -cubin -O3 -std=c++17 -arch=sm_120 -use_fast_math mamad_sort.cu -o ../engine/mamad_sort.cubin
# near for RTX 50 goes through the code for RTX 40: about 10% faster than built directly, with the same results
"$NVCC" -ptx -O3 -std=c++20 -arch=sm_89 -use_fast_math mamad_near.cu -o mamad_near.ptx
"$(dirname "$(command -v "$NVCC")")/ptxas" -m64 --gpu-name sm_120 -O3 mamad_near.ptx -o ../engine/mamad_near.cubin
rm mamad_near.ptx
# RTX 30 and 40
"$NVCC" -cubin -O3 -std=c++17 -arch=sm_86 -use_fast_math -DOLDER part.cu -o ../engine/part.sm86.cubin
"$NVCC" -cubin -O3 -std=c++17 -arch=sm_86 -use_fast_math attn_older.cu -o ../engine/attn.sm86.cubin
"$NVCC" -cubin -O3 -std=c++17 -arch=sm_86 mix.cu -o ../engine/mix.sm86.cubin
"$NVCC" -cubin -O3 -std=c++17 -arch=sm_120 -use_fast_math qtip.cu -o ../engine/qtip.cubin
"$NVCC" -cubin -O3 -std=c++17 -arch=sm_86 -use_fast_math qtip.cu -o ../engine/qtip.sm86.cubin
"$NVCC" -cubin -O3 -std=c++17 -arch=sm_86 -use_fast_math -DCP16 -DSHARES experts7.cu -o ../engine/shares.sm86.cubin
# Mamad-Attn, RTX 40 and 30
"$NVCC" -cubin -O3 -std=c++20 -arch=sm_89 -use_fast_math mamad_table.cu -o ../engine/mamad_table.sm89.cubin
"$NVCC" -cubin -O3 -std=c++20 -arch=sm_89 -use_fast_math mamad_near.cu -o ../engine/mamad_near.sm89.cubin
"$NVCC" -cubin -O3 -std=c++20 -arch=sm_89 -use_fast_math mamad_pick89.cu -o ../engine/mamad_pick.sm89.cubin
"$NVCC" -cubin -O3 -std=c++20 -arch=sm_86 -use_fast_math mamad_sort.cu -o ../engine/mamad_sort.sm86.cubin
"$NVCC" -cubin -O3 -std=c++20 -arch=sm_86 -use_fast_math mamad_older.cu -o ../engine/mamad.sm86.cubin
python3 build_experts.py "$NVCC"
python3 build_triton.py "" 120
python3 build_triton.py "" 86
echo done

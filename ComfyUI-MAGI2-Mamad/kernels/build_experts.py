"""Compiles experts7.cu (machine code for RTX 50 and for RTX 30 and 40, PTX for Hopper) and writes engine/experts.py, one file that needs no compiler. Called by build.sh."""
import base64, os, subprocess, sys, tempfile, zlib
here = os.path.dirname(os.path.abspath(__file__))
nvcc, out = sys.argv[1], os.path.join(here, "..", "engine", "experts.py")
text = open(os.path.join(here, "experts_template.py")).read()
for key, flags in (("PTX120", ["-cubin", "-arch=sm_120", "-DVEC", "-DTMA"]), ("PTX80", ["-ptx", "-arch=sm_90", "-DVEC"]), ("BIN86", ["-cubin", "-arch=sm_86", "-DCP16"])):
    with tempfile.TemporaryDirectory() as d:
        subprocess.run([nvcc, "-O3", "-use_fast_math", "-std=c++17", *flags, "experts7.cu", "-o", d + "/experts.ptx"], cwd=here, check=True)
        with open(d + "/experts.ptx", "rb") as f:
            code = f.read()
    b = base64.b85encode(zlib.compress(code, 9)).decode()
    text = text.replace(f'"@{key}@"', "(\n" + "\n".join(f'    "{b[i:i + 120]}"' for i in range(0, len(b), 120)) + ")")
open(out + ".new", "w").write(text)
os.replace(out + ".new", out)

"""Host replay of the exact device prefix decision. Lasse (Maxrio9) and Niklas Lenz (Nipale-ai)."""
from pathlib import Path
import tempfile
import subprocess
import unittest


class Gate(unittest.TestCase):
    def test_prefix(self):
        src = (Path(__file__).resolve().parents[1] / "zig/kernels/cuda/flashnext_dfly2.cu").read_text()
        start = src.index("if (gate && b == 0)")
        end = src.index("\n        }", start) + len("\n        }")
        code = """
#include <cmath>
#include <cassert>
#include <bit>
unsigned __float_as_uint(float p) { return std::bit_cast<unsigned>(p); }
void run(int *gate, float prob, bool first, float threshold, int b=0) {
""" + src[start:end] + """
}
int main() {
    int g[6]={-1,-1,-1,-1,-1,-1};
    for(float t : {0.20f,0.28f}) {
        for(int mask=0;mask<128;mask++){
            bool alive=true;
            int n=0;
            for(int j=0;j<7;j++){
                bool fail=(mask>>j)&1;
                run(g,fail?std::nextafter(t,0.0f):t,j==0,t);
                alive=alive&&!fail;
                n+=alive;
                assert(g[0]==alive && g[1]==0 && g[2]==0 && g[3]==1 && g[4]==0 && g[5]==n);
            }
        }
        for(float p : {NAN, INFINITY, -INFINITY, -0.0f}) {
            run(g,p,true,t);
            assert(!g[0] && !g[5]);
            run(g,1,false,t);
            assert(!g[0] && !g[5]);
        }
        run(g,1,true,t);
        assert(g[0]==1 && g[5]==1);
        run(nullptr,0,true,t);
    }
}
"""
        with tempfile.TemporaryDirectory() as d:
            exe = Path(d) / "prefix"
            subprocess.run(["c++", "-std=c++20", "-include", "initializer_list", "-O3",
                            "-x", "c++", "-", "-o", str(exe)], input=code, text=True, check=True)
            subprocess.run([exe], check=True)

if __name__ == "__main__":
    unittest.main()

// For clips that are computed in pieces (engine/parts.py): attention with the queries of one piece and the keys and values of all, and the energies of the experts.
#define PART
#ifdef OLDER
#include "attn_older.cu"
#else
#include "attn.cu"
#endif
// The energies of the calls (8 floats each, from `down` in shares.cubin) -> sums per expert for video, sound and text, [3][256], in the whole numbers that `down` and `sums` make of them
// for a whole clip. Big: the largest bound of all pieces. Ends: number of calls up to and with each expert. V, VA: first sound and first text token, counted in this piece.
extern "C" __global__ void tally(const float* __restrict__ En, const long long* __restrict__ Tok, const int* __restrict__ Ends, const float* __restrict__ Big,
                                 unsigned long long* __restrict__ Out, int rows, int V, int VA) {
  const float ROOM = 33554432.f, b = Big[0] * ROOM, es = b > 0 ? 2199023255552.f / (b * b * 64.f) : 0;
  const int first = blockIdx.x * 65536, last = min(first + 65536, rows);
  unsigned long long sum[3] = {0, 0, 0}; int now = -1;
  auto flush = [&]() { if (now >= 0) U_ for (int k = 0; k < 3; k++) if (sum[k]) { atomicAdd(Out + k * 256 + now, sum[k]); sum[k] = 0; } };
  for (int i = first + threadIdx.x; i < last; i += blockDim.x) {
    int lo = max(now, 0), hi = 255;                       // calls stand in the order of the experts
    if (Ends[lo] > i) hi = lo;
    while (lo < hi) { const int m = (lo + hi) / 2; if (Ends[m] > i) hi = m; else lo = m + 1; }
    if (lo != now) { flush(); now = lo; }
    const int t = (int)Tok[i]; U_ for (int z = 0; z < 8; z++) sum[t < V ? 0 : t < VA ? 1 : 2] += (unsigned long long)(En[(i64)i * 8 + z] * es);
  }
  flush();
}

/* Native (PC) harness for arm_chain.c, used by scripts/live/arm_chain.py ctest to prove the C chain
 * equals the Python reference bit for bit. stdin: u32 n_total, u32 n_avg, n_avg x u8 avg, 3 x u8
 * pick, u32 n_frames, then n_frames x n_total x i32 samples (little endian). stdout: the 3 x i32
 * outputs per frame, then u32 hash.  Build: gcc -O2 -o test_chain_host test_chain_host.c arm_chain.c */
#include <stdio.h>
#include <stdlib.h>
#include "arm_chain.h"

static int rd(void *p, size_t n) { return fread(p, 1, n, stdin) == n; }

int main(void)
{
    chain_t c;
    u32 n_total, n_avg, n_frames, t;
    u8 avg[CHAIN_MAX_CH], pick[3];
    i32 *frame, out[3];
    if (!rd(&n_total, 4) || !rd(&n_avg, 4) || n_avg > CHAIN_MAX_CH || n_total > CHAIN_MAX_CH) return 1;
    if (!rd(avg, n_avg) || !rd(pick, 3) || !rd(&n_frames, 4)) return 1;
    frame = malloc(n_total * sizeof(i32));
    chain_init(&c, n_total, n_avg, avg, pick);
    for (t = 0; t < n_frames; t++) {
        if (!rd(frame, n_total * sizeof(i32))) return 1;
        chain_step(&c, frame, out);
        fwrite(out, sizeof(i32), 3, stdout);
    }
    fwrite(&c.hash, 4, 1, stdout);
    free(frame);
    return 0;
}

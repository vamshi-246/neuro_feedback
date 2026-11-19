/* Live preprocessing chain run by the PS (ARM) on each raw amplifier frame.
 * Bit-exact transcription of scripts/live/arm_chain.py ArmChain.step(); constants come from the
 * generated arm_chain_coef.h. Integer only (no FPU, no libc); needs libgcc for 64-bit division.
 *
 * Per frame: R_c = N*x_c - sum(avg channels) for Cz/C3/C4; X = R << FRAC; D += (X - D) >> HP_SHIFT
 * (1st-order high-pass); clamp to +-CLAMP_UV; 50 Hz notch (DF1, Q28); out = round(V*2^5/(N*2^FRAC)),
 * saturated to signed 20 bit (LSB 2^-10 uV), ready for pain_axi's sample registers.
 */
#ifndef ARM_CHAIN_H
#define ARM_CHAIN_H

typedef long long i64;
typedef int i32;
typedef unsigned int u32;
typedef unsigned char u8;

#define CHAIN_MAX_CH 128

typedef struct {
    u32 n_total;                   /* channels per frame */
    u32 n_avg;                     /* channels in the average reference */
    u8  avg[CHAIN_MAX_CH];         /* indices of the averaged channels */
    u8  pick[3];                   /* indices of Cz, C3, C4 */
    int first;
    i64 d[3], u1[3], u2[3], v1[3], v2[3];
    u32 hash;                      /* FNV-1a over every output sample, frame order */
    u32 frames;
} chain_t;

void chain_init(chain_t *c, u32 n_total, u32 n_avg, const u8 *avg, const u8 *pick);
void chain_step(chain_t *c, const i32 *frame, i32 out[3]);

#endif

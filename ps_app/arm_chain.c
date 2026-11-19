/* See arm_chain.h. Relies on arithmetic right shift of negative values (GCC on ARM and x86). */
#include "arm_chain.h"
#include "arm_chain_coef.h"

static i64 div_round(i64 v, i64 d)          /* floor((v + d/2) / d), d > 0: round-half-up */
{
    i64 a = v + d / 2;
    i64 q = a / d;                          /* C truncates toward zero ... */
    if ((a % d) != 0 && a < 0) q -= 1;     /* ... so step down for negative non-exact quotients */
    return q;
}

static u32 fnv1a32(u32 h, u32 w)
{
    int s;
    for (s = 0; s < 32; s += 8) {
        h ^= (w >> s) & 0xFFu;
        h *= 16777619u;
    }
    return h;
}

void chain_init(chain_t *c, u32 n_total, u32 n_avg, const u8 *avg, const u8 *pick)
{
    u32 i;
    c->n_total = n_total;
    c->n_avg = n_avg;
    for (i = 0; i < n_avg && i < CHAIN_MAX_CH; i++) c->avg[i] = avg[i];
    for (i = 0; i < 3; i++) {
        c->pick[i] = pick[i];
        c->d[i] = c->u1[i] = c->u2[i] = c->v1[i] = c->v2[i] = 0;
    }
    c->first = 1;
    c->hash = 2166136261u;
    c->frames = 0;
}

void chain_step(chain_t *c, const i32 *frame, i32 out[3])
{
    const i64 n = (i64)c->n_avg;
    const i64 clamp = (((i64)CLAMP_UV << IN_LSB_EXP) * n) << FRAC;
    const i64 den = n << FRAC;
    i64 s = 0;
    u32 i;
    int k;
    for (i = 0; i < c->n_avg; i++) s += frame[c->avg[i]];
    for (k = 0; k < 3; k++) {
        i64 X = (n * (i64)frame[c->pick[k]] - s) << FRAC;
        i64 h, acc, v0, o;
        if (c->first) c->d[k] = X;
        c->d[k] += (X - c->d[k]) >> HP_SHIFT;
        h = X - c->d[k];
        if (h > clamp) h = clamp;
        if (h < -clamp) h = -clamp;
        acc = NB0 * h + NB1 * c->u1[k] + NB2 * c->u2[k] - NA1 * c->v1[k] - NA2 * c->v2[k];
        v0 = (acc + ((i64)1 << (COEF_Q - 1))) >> COEF_Q;
        c->u2[k] = c->u1[k]; c->u1[k] = h;
        c->v2[k] = c->v1[k]; c->v1[k] = v0;
        o = div_round(v0 << (OUT_LSB_EXP - IN_LSB_EXP), den);
        if (o > (1 << 19) - 1) o = (1 << 19) - 1;
        if (o < -(1 << 19)) o = -(1 << 19);
        out[k] = (i32)o;
        c->hash = fnv1a32(c->hash, (u32)out[k]);
    }
    c->first = 0;
    c->frames++;
}

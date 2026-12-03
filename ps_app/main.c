/* Bare-metal PS app for the pain classifier HIL path (Phase 2, Route P) and the live ARM
 * preprocessing chain (Phase 4). No BSP/libc.
 *
 *   host --USB-UART (PS UART1)--> this app --AXI-Lite--> pain_axi (PL)
 *
 * Wire protocol (host -> board), all multi-byte values little-endian:
 *   'P'                        ping; replies "PAIN"
 *   'W' reg:u8 data:u32        write register at byte offset reg*4 of pain_axi
 *   'R' reg:u8                 read register, replies data:u32
 *   'S' cz:i24 c3:i24 c4:i24 t:u8
 *                              push one preprocessed sample (20-bit signed values sign-extended to
 *                              24 bit), t bit0 = stimulus trigger. No reply (hil_host.py, hil_live.py).
 * Live chain (scripts/live/arm_stream.py; the laptop only forwards raw amplifier frames):
 *   'B' baud:u32               reply "OK" at the current rate, then switch the UART to `baud`
 *   'C' n_total:u8 n_avg:u8 avg[n_avg]:u8 cz:u8 c3:u8 c4:u8
 *                              configure the chain (arm_chain.c) and clear its state, the reject
 *                              tracker and the result queue
 *   'F' t:u8 x[n_total]:i24    one raw frame (LSB 2^-5 uV), t bit0 = stimulus trigger. The ARM runs
 *                              the chain and pushes Cz/C3/C4 to the PL. No reply.
 *   'Q'                        reply n:u8 queued results; if n > 0 the oldest is popped and sent:
 *                              class:u8 reject:u8 logit[3]:5 bytes each (40-bit) codes[16]:u8
 *                              latency:u32 trigger_frame:u32   (41 bytes)
 *   'H'                        reply hash:u32 frames:u32 uart_overruns:u32 junk_bytes:u32
 *                              (FNV-1a over every Cz/C3/C4 sample sent to the PL)
 * Register offsets are in pain_axi.v. Built with ps_app/Makefile (needs arm-none-eabi-gcc).
 */
#include "arm_chain.h"

#define PAIN_BASE    0x40000000u   /* from the block design address editor (vivado/build_bd.tcl) */
#define UART1_BASE   0xE0001000u
#define SLCR_BASE    0xF8000000u

#define REG(a)       (*(volatile u32 *)(a))

/* Cadence UART registers */
#define UART_CR      0x00
#define UART_MR      0x04
#define UART_ISR     0x14
#define UART_BAUDGEN 0x18
#define UART_SR      0x2C
#define UART_FIFO    0x30
#define UART_BDIV    0x34
#define SR_RXEMPTY   (1u << 1)
#define SR_TXEMPTY   (1u << 3)
#define SR_TXFULL    (1u << 4)
#define ISR_ROVR     (1u << 5)

/* pain_axi */
#define P_CTRL   0x00
#define P_CZ     0x08
#define P_C3     0x0C
#define P_C4     0x10
#define P_PUSH   0x14
#define P_STATUS 0x20
#define P_CLASS  0x24
#define P_LOGIT  0x28
#define P_CODES  0x40
#define P_LAT    0x54

#ifndef BAUD
#define BAUD 921600u
#endif
#ifndef PS_CLK_HZ
#define PS_CLK_HZ 33333333u   /* Zybo Z7; the original Zybo has a 50 MHz PS clock (make PS_CLK_HZ=50000000) */
#endif

static u32 uart_clk_hz(void)
{
    /* PS_CLK * IO PLL feedback / UART divisor (source bits [5:4]: 0/1 = IO PLL) */
    u32 pll = REG(SLCR_BASE + 0x108);              /* IO_PLL_CTRL */
    u32 fdiv = (pll >> 12) & 0x7F;
    u32 ctrl = REG(SLCR_BASE + 0x154);             /* UART_CLK_CTRL */
    u32 div  = (ctrl >> 8) & 0x3F;
    u32 src  = (ctrl >> 4) & 3;
    u32 pll_hz = PS_CLK_HZ * fdiv;
    if (src >= 2) pll_hz = PS_CLK_HZ * ((REG(SLCR_BASE + 0x100) >> 12) & 0x7F); /* ARM PLL */
    return pll_hz / (div ? div : 1);
}

static void uart_set_baud(u32 baud)
{
    /* baud = clk / (cd * (bdiv + 1)); pick the bdiv (4..255) with the smallest rate error,
     * so e.g. 4 Mbaud from a 100 MHz reference is exact (cd 5, bdiv 4). */
    u32 clk = uart_clk_hz();
    u32 best_bdiv = 5, best_cd = 1, best_err = 0xFFFFFFFFu, bdiv;
    for (bdiv = 4; bdiv < 256; bdiv++) {
        u32 step = baud * (bdiv + 1);
        u32 cd = (clk + step / 2) / step, rate, err;
        if (cd < 1 || cd > 65535) continue;
        rate = clk / (cd * (bdiv + 1));
        err = rate > baud ? rate - baud : baud - rate;
        if (err < best_err) { best_err = err; best_bdiv = bdiv; best_cd = cd; }
    }
    REG(UART1_BASE + UART_CR) = 0x28;              /* disable TX/RX */
    REG(UART1_BASE + UART_BAUDGEN) = best_cd;
    REG(UART1_BASE + UART_BDIV) = best_bdiv;
    REG(UART1_BASE + UART_MR) = 0x20;              /* 8 data bits, no parity, 1 stop */
    REG(UART1_BASE + UART_CR) = 0x03;              /* reset TX and RX */
    REG(UART1_BASE + UART_CR) = 0x14;              /* enable TX and RX */
}

static u32 overruns, junk;

static u8 rx(void)
{
    while (REG(UART1_BASE + UART_SR) & SR_RXEMPTY) { }
    return (u8)REG(UART1_BASE + UART_FIFO);
}

static void tx(u8 c)
{
    while (REG(UART1_BASE + UART_SR) & SR_TXFULL) { }
    REG(UART1_BASE + UART_FIFO) = c;
}

static u32 rx32(void) { u32 v = rx(); v |= (u32)rx() << 8; v |= (u32)rx() << 16; v |= (u32)rx() << 24; return v; }
static u32 rx24(void) { u32 v = rx(); v |= (u32)rx() << 8; v |= (u32)rx() << 16; return v; }
static void tx32(u32 v) { tx(v & 0xFF); tx((v >> 8) & 0xFF); tx((v >> 16) & 0xFF); tx((v >> 24) & 0xFF); }

/* ------------------------------------------------------------------ live chain state */

#define REJ_PRE  500                /* reject window: 500 samples before ... */
#define REJ_POST 1000               /* ... to 1000 after the trigger (incl. the trigger sample) */
#define REJ_LIM  (100 << 10)        /* 100 uV in PL units (2^-10 uV); reject if any |x| > this */
#define QLEN     16

typedef struct {
    u8 cls, reject;
    u32 logit_lo[3], logit_hi[3];
    u8 codes[16];
    u32 latency, trig_frame;
} result_t;

static chain_t chain;
static int configured;
static i32 frame[CHAIN_MAX_CH];
static i32 ring[REJ_PRE];
static u32 ring_pos;
static i32 rej_max;
static u32 post_left;
static u8 pending_reject;
static u32 last_trig_frame;
static int latched = 1;             /* no result expected before the first trigger */
static result_t queue[QLEN];
static u32 q_head, q_count;

static void live_reset(void)
{
    u32 i;
    for (i = 0; i < REJ_PRE; i++) ring[i] = 0;
    ring_pos = 0; rej_max = 0; post_left = 0; pending_reject = 0;
    latched = 1; q_head = 0; q_count = 0;
}

static void latch_result(void)
{
    result_t *r;
    u32 k;
    if (q_count == QLEN) { q_head = (q_head + 1) % QLEN; q_count--; }   /* drop oldest */
    r = &queue[(q_head + q_count) % QLEN];
    r->cls = (u8)(REG(PAIN_BASE + P_CLASS) & 3);
    for (k = 0; k < 3; k++) {
        r->logit_lo[k] = REG(PAIN_BASE + P_LOGIT + 8 * k);
        r->logit_hi[k] = REG(PAIN_BASE + P_LOGIT + 8 * k + 4);
    }
    for (k = 0; k < 4; k++) {
        u32 w = REG(PAIN_BASE + P_CODES + 4 * k);
        r->codes[4 * k] = w & 0xFF; r->codes[4 * k + 1] = (w >> 8) & 0xFF;
        r->codes[4 * k + 2] = (w >> 16) & 0xFF; r->codes[4 * k + 3] = (w >> 24) & 0xFF;
    }
    r->latency = REG(PAIN_BASE + P_LAT);
    r->trig_frame = last_trig_frame;
    r->reject = pending_reject;
    q_count++;
}

static void live_frame(void)
{
    u32 trig = rx() & 1u, i;
    i32 out[3], m = 0;
    for (i = 0; i < chain.n_total; i++) {
        u32 v = rx24();
        frame[i] = (i32)(v << 8) >> 8;              /* sign-extend int24 */
    }
    if (REG(UART1_BASE + UART_ISR) & ISR_ROVR) {    /* a lost byte would corrupt the stream */
        overruns++;
        REG(UART1_BASE + UART_ISR) = ISR_ROVR;
    }
    if (!configured) return;
    chain_step(&chain, frame, out);
    REG(PAIN_BASE + P_CZ) = (u32)out[0] & 0xFFFFFu;
    REG(PAIN_BASE + P_C3) = (u32)out[1] & 0xFFFFFu;
    REG(PAIN_BASE + P_C4) = (u32)out[2] & 0xFFFFFu;
    REG(PAIN_BASE + P_PUSH) = trig;
    /* reject tracker */
    for (i = 0; i < 3; i++) {
        i32 a = out[i] < 0 ? -out[i] : out[i];
        if (a > m) m = a;
    }
    if (trig) {
        rej_max = 0;
        for (i = 0; i < REJ_PRE; i++) if (ring[i] > rej_max) rej_max = ring[i];
        post_left = REJ_POST;
        last_trig_frame = chain.frames - 1;
        latched = 0;
    }
    if (post_left) {
        if (m > rej_max) rej_max = m;
        if (--post_left == 0) pending_reject = rej_max > REJ_LIM;
    }
    ring[ring_pos] = m;
    ring_pos = (ring_pos + 1) % REJ_PRE;
    /* result: DONE is sticky until the next trigger push */
    if (!latched && !post_left && (REG(PAIN_BASE + P_STATUS) & 2u)) {
        latch_result();
        latched = 1;
    }
}

static void send_result(void)
{
    result_t *r;
    u32 k;
    tx((u8)q_count);
    if (!q_count) return;
    r = &queue[q_head];
    tx(r->cls); tx(r->reject);
    for (k = 0; k < 3; k++) { tx32(r->logit_lo[k]); tx((u8)(r->logit_hi[k] & 0xFF)); }
    for (k = 0; k < 16; k++) tx(r->codes[k]);
    tx32(r->latency); tx32(r->trig_frame);
    q_head = (q_head + 1) % QLEN;
    q_count--;
}

static void configure(void)
{
    u8 avg[CHAIN_MAX_CH], pick[3];
    u32 n_total = rx(), n_avg = rx(), i;
    for (i = 0; i < n_avg; i++) avg[i] = rx();
    for (i = 0; i < 3; i++) pick[i] = rx();
    if (n_total > CHAIN_MAX_CH || n_avg > n_total) { configured = 0; return; }
    chain_init(&chain, n_total, n_avg, avg, pick);
    live_reset();
    configured = 1;
}

int main(void)
{
    uart_set_baud(BAUD);
    for (;;) {
        u8 c = rx();
        if (c == 'F') {
            live_frame();
        } else if (c == 'P') {
            tx('P'); tx('A'); tx('I'); tx('N');
        } else if (c == 'W') {
            u32 r = rx();
            u32 d = rx32();
            REG(PAIN_BASE + r * 4u) = d;
        } else if (c == 'R') {
            u32 r = rx();
            tx32(REG(PAIN_BASE + r * 4u));
        } else if (c == 'S') {
            u32 cz = rx24() & 0xFFFFF;
            u32 c3 = rx24() & 0xFFFFF;
            u32 c4 = rx24() & 0xFFFFF;
            u32 t  = rx() & 1u;
            REG(PAIN_BASE + P_CZ) = cz;
            REG(PAIN_BASE + P_C3) = c3;
            REG(PAIN_BASE + P_C4) = c4;
            REG(PAIN_BASE + P_PUSH) = t;
        } else if (c == 'C') {
            configure();
        } else if (c == 'Q') {
            send_result();
        } else if (c == 'H') {
            tx32(chain.hash); tx32(chain.frames); tx32(overruns); tx32(junk);
        } else if (c == 'B') {
            u32 baud = rx32();
            tx('O'); tx('K');
            while (!(REG(UART1_BASE + UART_SR) & SR_TXEMPTY)) { }
            uart_set_baud(baud);
        } else {
            junk++;
        }
    }
    return 0;
}

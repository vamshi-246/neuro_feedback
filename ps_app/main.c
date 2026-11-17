/* Bare-metal PS app for the pain classifier HIL path (Phase 2, Route P). No BSP/libc.
 *
 *   host (scripts/hardware/hil_host.py) --USB-UART (PS UART1)--> this app --AXI-Lite--> pain_axi (PL)
 *
 * Wire protocol (host -> board), all multi-byte values little-endian:
 *   'P'                        ping; replies "PAIN"
 *   'W' reg:u8 data:u32        write register at byte offset reg*4 of pain_axi
 *   'R' reg:u8                 read register, replies data:u32
 *   'S' cz:i24 c3:i24 c4:i24 t:u8
 *                              push one sample (20-bit signed values sign-extended to 24 bit),
 *                              t bit0 = stimulus trigger. No reply, so a whole epoch can be
 *                              streamed back to back (UART byte time >> AXI write time).
 * Register offsets are in pain_axi.v. Built with ps_app/Makefile (needs arm-none-eabi-gcc).
 */
typedef unsigned int u32;
typedef unsigned char u8;

#define PAIN_BASE    0x40000000u   /* from the block design address editor (vivado/build_bd.tcl) */
#define UART1_BASE   0xE0001000u
#define SLCR_BASE    0xF8000000u

#define REG(a)       (*(volatile u32 *)(a))

/* Cadence UART registers */
#define UART_CR      0x00
#define UART_MR      0x04
#define UART_BAUDGEN 0x18
#define UART_SR      0x2C
#define UART_FIFO    0x30
#define UART_BDIV    0x34
#define SR_RXEMPTY   (1u << 1)
#define SR_TXFULL    (1u << 4)

#ifndef BAUD
#define BAUD 921600u
#endif

static u32 uart_clk_hz(void)
{
    /* PS_CLK 33.333 MHz * IO PLL feedback / UART divisor (source bits [5:4]: 0/1 = IO PLL) */
    u32 pll = REG(SLCR_BASE + 0x108);              /* IO_PLL_CTRL */
    u32 fdiv = (pll >> 12) & 0x7F;
    u32 ctrl = REG(SLCR_BASE + 0x154);             /* UART_CLK_CTRL */
    u32 div  = (ctrl >> 8) & 0x3F;
    u32 src  = (ctrl >> 4) & 3;
    u32 pll_hz = 33333333u * fdiv;
    if (src >= 2) pll_hz = 33333333u * ((REG(SLCR_BASE + 0x100) >> 12) & 0x7F); /* ARM PLL */
    return pll_hz / (div ? div : 1);
}

static void uart_init(void)
{
    u32 clk = uart_clk_hz();
    u32 bdiv = 5, cd;                              /* baud = clk / (cd * (bdiv + 1)) */
    cd = (clk + (BAUD * (bdiv + 1)) / 2) / (BAUD * (bdiv + 1));
    if (cd < 1) cd = 1;
    REG(UART1_BASE + UART_CR) = 0x28;              /* disable TX/RX */
    REG(UART1_BASE + UART_BAUDGEN) = cd;
    REG(UART1_BASE + UART_BDIV) = bdiv;
    REG(UART1_BASE + UART_MR) = 0x20;              /* 8 data bits, no parity, 1 stop */
    REG(UART1_BASE + UART_CR) = 0x03;              /* reset TX and RX */
    REG(UART1_BASE + UART_CR) = 0x14;              /* enable TX and RX */
}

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

int main(void)
{
    uart_init();
    for (;;) {
        u8 c = rx();
        if (c == 'P') {
            tx('P'); tx('A'); tx('I'); tx('N');
        } else if (c == 'W') {
            u32 r = rx();
            u32 d = rx32();
            REG(PAIN_BASE + r * 4u) = d;
        } else if (c == 'R') {
            u32 r = rx();
            u32 d = REG(PAIN_BASE + r * 4u);
            tx(d & 0xFF); tx((d >> 8) & 0xFF); tx((d >> 16) & 0xFF); tx((d >> 24) & 0xFF);
        } else if (c == 'S') {
            u32 cz = rx24() & 0xFFFFF;
            u32 c3 = rx24() & 0xFFFFF;
            u32 c4 = rx24() & 0xFFFFF;
            u32 t  = rx() & 1u;
            REG(PAIN_BASE + 0x08) = cz;
            REG(PAIN_BASE + 0x0C) = c3;
            REG(PAIN_BASE + 0x10) = c4;
            REG(PAIN_BASE + 0x14) = t;             /* push */
        }
    }
    return 0;
}

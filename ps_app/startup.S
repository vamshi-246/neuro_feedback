@ Minimal Cortex-A9 start: runs from OCM after ps7_init, no interrupts, MMU and caches off.
@ The first instruction jumps past the vector area: hw_server arms the reset vector catch (DBGVCR
@ bit 0) on every JTAG connection, and on the Zybo the core then halted repeatedly while the BSS
@ loop ran at 0x14-0x1C (same fetch block as the reset vector). Nothing runs below 0x40 now.
    .section .text.start, "ax"
    .global _start
    .arm
_start:
    b       real_start
    .balign 64
real_start:
    cpsid   if
    ldr     sp, =_stack_top
    ldr     r0, =__bss_start
    ldr     r1, =__bss_end
    mov     r2, #0
1:  cmp     r0, r1
    strlo   r2, [r0], #4
    blo     1b
    bl      main
2:  b       2b

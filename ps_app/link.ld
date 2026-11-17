/* OCM low 192 KB at 0x0 (valid after ps7_init). */
ENTRY(_start)
MEMORY { OCM (rwx) : ORIGIN = 0x00000000, LENGTH = 0x00030000 }
SECTIONS {
    .text : { *(.text.start) *(.text*) *(.rodata*) } > OCM
    .data : { *(.data*) } > OCM
    .bss  : { __bss_start = .; *(.bss*) *(COMMON) __bss_end = .; } > OCM
    _stack_top = ORIGIN(OCM) + LENGTH(OCM);
}

# Needs an ARM bare-metal compiler:  sudo apt install gcc-arm-none-eabi
# -lgcc supplies __aeabi_uidiv (the one-time baud-rate division in uart_init).
CROSS ?= arm-none-eabi-
CFLAGS = -mcpu=cortex-a9 -marm -O2 -ffreestanding -nostdlib -Wall -Wextra
pain_ps.elf: main.c startup.S link.ld
	$(CROSS)gcc $(CFLAGS) -T link.ld -o $@ startup.S main.c -lgcc
	$(CROSS)size $@
clean:
	rm -f pain_ps.elf

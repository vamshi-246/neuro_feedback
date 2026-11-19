# Needs an ARM bare-metal compiler:  sudo apt install gcc-arm-none-eabi
# -lgcc supplies __aeabi_uidiv / __aeabi_ldivmod (baud-rate setup, 64-bit division in arm_chain.c).
# arm_chain_coef.h is generated: .venv/bin/python scripts/live/arm_chain.py header
CROSS ?= arm-none-eabi-
CFLAGS = -mcpu=cortex-a9 -marm -O2 -ffreestanding -nostdlib -Wall -Wextra
pain_ps.elf: main.c arm_chain.c arm_chain.h arm_chain_coef.h startup.S link.ld
	$(CROSS)gcc $(CFLAGS) -T link.ld -o $@ startup.S main.c arm_chain.c -lgcc
	$(CROSS)size $@
clean:
	rm -f pain_ps.elf

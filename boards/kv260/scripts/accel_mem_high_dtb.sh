#!/bin/sh
# Builds a DTB with a second accelerator pool in the high DDR (docs/ddr_addressing_d0.md,
# D0-A) from the installed one (/boot/firmware/user-override.dtb, else the running
# tree /sys/firmware/fdt, which U-Boot's fixups change: bootargs, the initrd), with the
# low pool of accel_mem_dtb.sh already in it. Installs nothing: it writes accel_hi.dtb,
# accel_hi.dts and the diff against the running tree.
#
#   on the board: sh accel_mem_high_dtb.sh [BASE [SIZE]]      (needs dtc)
#     BASE  the pool's physical base, hex; default 0x800000000 (the high DDR's start)
#     SIZE  hex bytes, a multiple of 1 MiB; default 0x10000000 (256 MiB)
#   KV260 (board_mem_inspect / d0a_inspect, 2027-01-02): System RAM 0x8_0000_0000-
#   0x8_7FFF_FFFF, the kernel's early reservations at its top (0x8_7B00_0000 and up).
#
# The pool is a reusable shared-dma-pool, as the low one. Its u-dma-buf node makes
# /dev/udmabuf1 of SIZE bytes when the module loads (at boot), with a 40-bit DMA mask
# (the PL's AXI addresses; the node has no iommus, so the bus address is the
# physical one) and sync-mode 2, the low pool's.
# Install as the low pool's: accel_hi.dtb -> /boot/firmware/user-override.dtb (keep the
# previous one); roll back by copying that back, or from a PC on the boot partition.
set -eu
BASE=$(printf '0x%x' "${1:-0x800000000}"); SIZE=$(printf '0x%x' "${2:-0x10000000}")
command -v dtc >/dev/null || { echo "dtc missing: sudo apt install device-tree-compiler"; exit 1; }
end=$((BASE + SIZE))
[ $((SIZE % 0x100000)) -eq 0 ] || { echo "SIZE is not a multiple of 1 MiB"; exit 1; }
[ $((BASE % 0x100000)) -eq 0 ] || { echo "BASE is not 1 MiB aligned"; exit 1; }
[ $((BASE >= 0x800000000 && end <= 0x87B000000)) -eq 1 ] ||
    { echo "pool $(printf 0x%x "$BASE")-$(printf 0x%x $end) is not in 0x800000000-0x87B000000"; exit 1; }

src=${DTB_SRC:-/boot/firmware/user-override.dtb}     # DTB_SRC: another base (the one before a high pool)
[ -r "$src" ] || src=/sys/firmware/fdt
dtc -q -I dtb -O dts -o base.dts "$src"
grep -q "reserved-memory {" base.dts || { echo "the running tree has no /reserved-memory node"; exit 1; }
grep -q "udmabuf-accel {" base.dts || { echo "the running tree has no low pool (udmabuf-accel): accel_mem_dtb.sh first"; exit 1; }
grep -q "udmabuf-accel-hi {" base.dts && { echo "the running tree has a high pool already"; exit 1; }
hi() { printf '0x%x' $(($1 >> 32)); }
lo() { printf '0x%08x' $(($1 & 0xFFFFFFFF)); }
node=accel_hi@$(printf '%x' "$BASE")
{
    cat base.dts
    cat <<EOF

/* D0-A: the high DDR pool (accel_mem_high_dtb.sh $BASE $SIZE) */
/ {
	reserved-memory {
		$node {
			compatible = "shared-dma-pool";
			reusable;
			reg = <$(hi "$BASE") $(lo "$BASE") $(hi "$SIZE") $(lo "$SIZE")>;
		};
	};
	udmabuf-accel-hi {
		compatible = "ikwzm,u-dma-buf";
		device-name = "udmabuf1";
		size = <$(hi "$SIZE") $(lo "$SIZE")>;
		memory-region = <&{/reserved-memory/$node}>;
		sync-mode = <2>;
		dma-mask = <40>;
	};
};
EOF
} > accel_hi.dts
dtc -q -I dts -O dtb -o accel_hi.dtb accel_hi.dts
dtc -q -I dtb -O dts -o accel_hi_check.dts accel_hi.dtb
diff -u base.dts accel_hi_check.dts > accel_hi.diff || true
echo "accel_hi.dtb: $node, $((SIZE >> 20)) MiB, /dev/udmabuf1 (diff: accel_hi.diff)"

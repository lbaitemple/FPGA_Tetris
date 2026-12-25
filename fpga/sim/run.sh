#!/bin/sh
# Needs Icarus Verilog and Node. ModelSim: compile ../rtl/*.v and a testbench, with weights.hex copied into the working folder.
set -e; cd "$(dirname "$0")"; W=$(mktemp -d); trap 'rm -rf "$W"' EXIT
check(){ (cd "$W/fpga/sim"; cp ../rtl/weights.hex .; for t in $1; do iverilog -g2012 -Wall -Wno-timescale -I ../rtl -o $t.vvp $t.v ../rtl/*.v; vvp -n $t.vvp | grep -v finish; done); }
cp -r .. "$W/fpga"; cp -r ../../src "$W/src"; cp ../../package.json "$W/"; mkdir "$W/models"
echo "Exported network:"; check "tb_mlp tb_top"
echo "Stress network (saturation and ties):"; node "$W/fpga/sim/make_stress.mjs" "$W/s.json"; node "$W/fpga/export.mjs" "$W/s.json" 300; check tb_mlp

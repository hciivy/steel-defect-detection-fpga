# DE10-Standard demo

The system contains a 50 MHz clock, a JTAG-to-Avalon master bridge and `defect_avmm` at address 0. The PC controls it through the USB-Blaster cable.

## Use the prebuilt bitstream

Run from the `de10/` folder with the board connected. Commands are for PowerShell. Set `$Q` to your Quartus folder.

```
$Q = "C:\intelFPGA_lite\quartus"
& "$Q\bin64\jtagconfig.exe"
& "$Q\bin64\quartus_pgm.exe" -m jtag -o "p;de10_demo.sof@2"
```

`jtagconfig` must list two devices, the HPS and the FPGA. After programming, the display shows `dA2` and LEDR0 blinks. KEY0 is reset and LEDR9 is on while it is pressed.

The bitstream is stored in SRAM, so program it again after every power cycle.

Then start the PC software from the `python/` folder:

```
python defect_pc.py --board jtag --gui --outline --sysconsole "$Q\sopc_builder\bin\system-console.exe"
```

## Rebuild from source

From the `de10/` folder:

```
& "$Q\sopc_builder\bin\qsys-script.exe" --script=demo_sys.tcl '--search-path=./,$'
& "$Q\sopc_builder\bin\qsys-generate.exe" demo_sys.qsys --synthesis=VERILOG --output-directory=demo_sys --family="Cyclone V" --part=5CSXFC6D6F31C6
& "$Q\bin64\quartus_sh.exe" -t de10_build.tcl
```

The new bitstream is `output_files/de10_demo.sof`. Weights are read from `mem/` during synthesis.

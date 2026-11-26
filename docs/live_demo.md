# Live demo with the lab's ANT Neuro eego: options and runbook (2026-11-26)

The lab amplifier is an **ANT Neuro (eemagine) eego amplifier, REF EE-225, Rev. 1.2** ("eego mylab" on the case;
two 32-way cap connectors visible). Facts below are from pages actually read (URLs at the end); "not verified" marks
anything not confirmed.

## What the amplifier and its software offer

- **eego mylab** (ANT product page): 32-256 EEG channels plus 24 bipolar; up to **16,384 Hz**; up to 24 bit;
  **USB-C 3.0, electrically separated**; **8-bit TTL trigger input**; ANT states "Lab Streaming Layer (LSL) support,
  and real-time access through the eego Data Interface (EDI)". How LSL is switched on in the eego software: not
  verified (ANT's software pages returned 404).
- **Community LSL app** (github.com/labstreaminglayer/App-eegoSports): Windows only, written for the older eego
  sports, needs `eego-SDK.dll` and a licence file in `My Documents/eego/`. Rates 500-16384 Hz (incl. 1000).
  Streams `cf_float32` EEG labelled `Ch0, Ch1, ...` in microvolts, plus a string marker stream from the trigger
  channel. Whether it works with mylab: not verified.
- **OpenViBE** (the software the lab mentioned): its Acquisition Server lists an **"EEGO" driver** (Windows and
  Linux, "Stable", supported by ANT; page from OpenViBE 2.2) and an **"LSL Output"** option; the Designer has
  "LSL Export" and a "TCP Writer" box (raw doubles, 32-byte header). Current version 3.7.0 (Windows installer;
  Linux from source). OpenViBE pushes data in chunks (typically 32 samples).
- **LSL itself**: liblsl is published for Ubuntu x86_64, arm64 and armhf; `pylsl` 1.19 installs with a bundled
  liblsl on this laptop (Ubuntu 24.04) and works. LSL stamps samples with the sender's clock and corrects clock
  offsets between computers (NTP-like); the official docs give local latency "typically under 0.1 ms" and chunking
  latency of a few to ~15 ms.

## Where to put the bridge

| option | path | effort | verdict |
|---|---|---|---|
| **A. Laptop bridge (built, tested)** | eego -> USB -> lab PC (eego or OpenViBE, LSL out) -> LAN -> **this laptop** (`lsl_bridge.py`) -> UART 4 Mbaud -> Zybo (ARM chain) -> PL | none left | **Use for the demo.** The laptop only forwards raw samples; preprocessing stays on the ARM, as in a product. |
| B. Jetson Orin Nano bridge | same, Jetson instead of the laptop | small: install pylsl + liblsl arm64 (published for Ubuntu jammy arm64; JetPack's Ubuntu version not verified), USB-UART to the Zybo | Works in principle; a self-contained box, and its GPU could run the full-cap continuous model alongside. No accuracy gain. Optional. |
| C. Microcontroller bridge | LSL -> MCU -> Zybo | high | No: liblsl uses sockets and threads (UDP/TCP servers); no bare-metal support stated. An MCU would still need a PC to receive LSL. |
| D. Zybo receives LSL itself | lab PC -> Ethernet -> Zynq (PetaLinux + liblsl armhf) -> PL | high (Linux on the PS, Ethernet, new app) | Removes the laptop; the right product direction, not for this demo. |
| E. Amplifier straight into the FPGA | - | - | No: the eego talks USB to its own software/SDK; and a direct human-facing link needs the isolation/safety work this project rules out. |

Safety: the amplifier is a CE-marked medical device with an electrically separated USB port; the Zybo and laptop
only receive data over the network, with no electrical path to the participant. Recording stays within the lab's
ethics approval; **the stimulus (if any) must be one the approval covers**: ask the supervisor.

## What the demo can honestly show

- The real signal from a person, through the board, with the ARM doing the preprocessing and the PL classifying,
  in real time, and an **exact verification** at the end (the ARM's hash over every sample = Python reference; every
  result = golden model on that signal). That is the engineering claim, on real-world EEG.
- The class shown is the shipped laser-pain model. Without a laser stimulus its output is not a calibrated pain
  grade; say so. Triggers come from the amplifier's TTL markers or a key press.
- Measured offline and worth showing as slides: within-person continuous tracking is detectable but weak
  (`RESULTS.md`, ds008349), and per-user calibration is the main accuracy lever.

## Runbook

Before lab day (done 2026-11-26): `lsl_bridge.py --fake-amp ds005284/sub-015 --selftest` PASS: a simulated
amplifier (64 ch, 1024 Hz, LSL, with a marker stream) -> bridge (resampled to 1 kHz) -> fake board; 3/3 results
bit-exact, ARM hash = Python, 0 overruns; trigger placement within -4..+2 ms. **Still to run on the real Zybo**
(it was not connected): `--fake-amp ds005284/sub-015 --port /dev/ttyUSB1 --seconds 120`.

In the lab:
1. Ask which PC runs the eego software and whether it has an LSL output setting (eego software, OpenViBE
   Acquisition Server "EEGO" driver + "LSL Output", or App-eegoSports). Set **1000 Hz** if offered (else 1024: the
   bridge resamples). Note the cap layout (channel order) if labels are generic.
2. Network: laptop and lab PC on the same network or a direct Ethernet cable; allow LSL through the lab PC's
   firewall (not verified which ports; LSL discovery uses UDP, data TCP).
3. On the laptop, check the stream is visible:
   `.venv/bin/python -c "import pylsl; print([(s.name(), s.type(), s.channel_count(), s.nominal_srate()) for s in pylsl.resolve_streams(5)])"`
4. Board: `make -C ps_app`, `bash scripts/hardware/load_board.sh` (uses `release/pain_ps.elf`).
5. Run (labels file only if the stream says Ch0, Ch1, ...; one label per line, in stream order):
   `.venv/bin/python scripts/live/lsl_bridge.py --stream-type EEG --port /dev/ttyUSB1 --keyboard --record outputs/live/run1.npz [--labels cap64.txt]`
   Press Enter at each stimulus (or rely on TTL markers). Ctrl-C ends the run and prints the verification.
6. Keep the `.npz`: it is the real-signal evidence for the report.

## Sources read (2026-11-26)

ant-neuro.com/products/eego_mylab; ant-neuro.com/third-party-integrations; github.com/labstreaminglayer/App-eegoSports
(readme, reader.cpp, mainwindow.ui, eemagine/sdk); labstreaminglayer.readthedocs.io (supported devices, FAQ, time
synchronization, getting liblsl, clock accuracy); github.com/labstreaminglayer/pylsl; github.com/sccn/liblsl/releases;
openvibe.inria.fr (supported hardware, drivers-eego, supported architectures, how to use LSL, 3.7.0 box docs LSL Export
and TCP Writer).

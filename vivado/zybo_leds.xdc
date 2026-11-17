# Zybo Z7-10 LEDs (pins from Digilent's Zybo-Z7-Master.xdc, Sch=led[0..3]).
# led[0] = busy, led[1] = result DONE, led[3:2] = class (0 Low, 1 Moderate, 2 High)
set_property -dict { PACKAGE_PIN M14 IOSTANDARD LVCMOS33 } [get_ports { led[0] }]
set_property -dict { PACKAGE_PIN M15 IOSTANDARD LVCMOS33 } [get_ports { led[1] }]
set_property -dict { PACKAGE_PIN G14 IOSTANDARD LVCMOS33 } [get_ports { led[2] }]
set_property -dict { PACKAGE_PIN D18 IOSTANDARD LVCMOS33 } [get_ports { led[3] }]

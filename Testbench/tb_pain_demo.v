// Route F demo test (simulation clock bypass: `define SIM). Presses btn[0] with sw[1:0] = SW, waits for the
// replay to finish, then checks the one-hot class LED against the expected class and the match LED
// against EXPECT_MATCH (1 normally; 0 when the expected ROM was deliberately corrupted).
`timescale 1ns/1ps
module tb_pain_demo;
    parameter EXPF = "../RTL/mem/demo_expect.mem";
    parameter EXPECT_MATCH = 1;
    reg clk = 0;  always #10 clk = ~clk;
    reg [1:0] btn = 0;  reg [3:0] sw = 0;  wire [3:0] led;
    integer SW, t;
    pain_demo_top #(.SAMPLES_FILE("../RTL/mem/demo_samples.mem"), .EXPECT_FILE(EXPF), .DEBOUNCE(20'd4), .REALTIME_DIV(16'd20)) dut (
        .clk(clk), .btn(btn), .sw(sw), .led(led));
    reg [3:0] want;
    initial begin
        if (!$value$plusargs("SW=%d", SW)) SW = 0;
        sw = SW;
        want = ((SW & 3) == 0) ? 4'b0100 : ((SW & 3) == 1) ? 4'b0010 : 4'b0001;   // High, Moderate, Low
        repeat (50) @(posedge clk);
        if (led !== 4'b0000) $display("FAIL: LEDs not dark after reset: %b", led);
        btn[0] = 1; repeat (20) @(posedge clk); btn[0] = 0;
        t = 0;
        while (dut.st !== 3'd5 && t < 3000000) begin @(posedge clk); t = t + 1; end
        repeat (5) @(posedge clk);
        $display("sw=%0d: done after %0d cycles, led=%b (class bits %b, match %b)", SW, t, led, led[2:0], led[3]);
        if (t >= 3000000) $display("FAIL demo sw=%0d: timeout", SW);
        else if (led[2:0] !== want[2:0]) $display("FAIL demo sw=%0d: class LED %b expected %b", SW, led[2:0], want[2:0]);
        else if (led[3] !== EXPECT_MATCH[0]) $display("FAIL demo sw=%0d: match LED %b expected %0d", SW, led[3], EXPECT_MATCH);
        else $display("PASS demo sw=%0d: class LED %b, match LED %b", SW, led[2:0], led[3]);
        $finish;
    end
endmodule

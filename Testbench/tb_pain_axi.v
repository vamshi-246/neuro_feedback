// AXI-Lite wrapper test: drives pain_axi exactly like the PS will (register writes only) and
// checks class, logits, 16 codes against the golden vectors in sim/. Also checks the ID,
// the DONE flag, a stray trigger during processing (must be counted as dropped), the
// latency counter, and the soft reset.
//   +E0=<first epoch> +NEP=<count>      (run from sim/, see sim/run_axi_sim.sh)
`timescale 1ns/1ps
module tb_pain_axi;
    localparam MAX_EP = 64;
    reg aclk = 0, aresetn = 0;
    always #10 aclk = ~aclk;                 // 50 MHz

    reg  [6:0]  awaddr = 0;  reg awvalid = 0;  wire awready;
    reg  [31:0] wdata = 0;   reg wvalid = 0;   wire wready;
    wire [1:0]  bresp;       wire bvalid;      reg bready = 1;
    reg  [6:0]  araddr = 0;  reg arvalid = 0;  wire arready;
    wire [31:0] rdata;       wire [1:0] rresp; wire rvalid; reg rready = 1;
    wire busy_o, done_o; wire [1:0] class_o;

    pain_axi dut (.aclk(aclk), .aresetn(aresetn),
        .s_axi_awaddr(awaddr), .s_axi_awvalid(awvalid), .s_axi_awready(awready),
        .s_axi_wdata(wdata), .s_axi_wstrb(4'hF), .s_axi_wvalid(wvalid), .s_axi_wready(wready),
        .s_axi_bresp(bresp), .s_axi_bvalid(bvalid), .s_axi_bready(bready),
        .s_axi_araddr(araddr), .s_axi_arvalid(arvalid), .s_axi_arready(arready),
        .s_axi_rdata(rdata), .s_axi_rresp(rresp), .s_axi_rvalid(rvalid), .s_axi_rready(rready),
        .busy_o(busy_o), .done_o(done_o), .class_o(class_o));

    task axi_write(input [6:0] a, input [31:0] d);
        begin
            @(posedge aclk); awaddr <= a; wdata <= d; awvalid <= 1; wvalid <= 1;
            @(posedge aclk); while (!(awready && wready)) @(posedge aclk);
            awvalid <= 0; wvalid <= 0;
            while (!bvalid) @(posedge aclk);
        end
    endtask
    task axi_read(input [6:0] a, output [31:0] d);
        begin
            @(posedge aclk); araddr <= a; arvalid <= 1;
            @(posedge aclk); while (!arready) @(posedge aclk);
            arvalid <= 0;
            while (!rvalid) @(posedge aclk);
            d = rdata;
        end
    endtask

    reg [59:0] raw  [0:MAX_EP*3000-1];
    reg [7:0]  eq   [0:MAX_EP*16-1];
    reg [39:0] elog [0:MAX_EP*3-1];
    reg [3:0]  ecls [0:MAX_EP-1];
    integer nep, e0, e, n, i, errs, ep_errs, guard;
    reg [31:0] r, lo, hi, w0, w1, w2, w3;
    reg [127:0] codes;
    reg [39:0] l0, l1, l2;
    reg [59:0] w;

    task check(input cond, input [255:0] what);
        begin if (!cond) begin $display("  FAIL: %0s (epoch %0d)", what, e); ep_errs = ep_errs + 1; end end
    endtask

    initial begin
        if (!$value$plusargs("NEP=%d", nep)) nep = 2;
        if (!$value$plusargs("E0=%d", e0)) e0 = 0;
        $readmemh("ep_raw.mem", raw);  $readmemh("exp_q.mem", eq);
        $readmemh("exp_logit.mem", elog); $readmemh("exp_cls.mem", ecls);
        errs = 0;
        repeat (10) @(posedge aclk); aresetn = 1; repeat (5) @(posedge aclk);

        e = e0; ep_errs = 0;
        axi_read(7'h04, r);  check(r == 32'h50414E01, "ID register");
        axi_read(7'h20, r);  check(r[1:0] == 2'b00 && r[31:16] == 0, "idle status after reset");

        for (e = e0; e < e0 + nep; e = e + 1) begin
            ep_errs = 0;
            for (n = 0; n < 3000; n = n + 1) begin
                w = raw[e * 3000 + n];
                axi_write(7'h08, {12'd0, w[19:0]});
                axi_write(7'h0C, {12'd0, w[39:20]});
                axi_write(7'h10, {12'd0, w[59:40]});
                axi_write(7'h14, (n == 1000) ? 32'd1 : 32'd0);
            end
            axi_read(7'h20, r);  check(r[0] == 1'b1 && r[1] == 1'b0, "busy, not done after epoch pushed");
            // stray trigger while busy: must be dropped
            axi_write(7'h08, 0); axi_write(7'h0C, 0); axi_write(7'h10, 0); axi_write(7'h14, 32'd1);
            guard = 0;
            r = 0;
            while (!r[1] && guard < 5000) begin
                repeat (1000) @(posedge aclk);
                axi_read(7'h20, r); guard = guard + 1;
            end
            check(r[1] == 1'b1, "done flag raised");
            check(r[31:16] == (e - e0 + 1), "stray triggers counted (triggers_dropped cumulative)");
            axi_read(7'h24, r); check(r[1:0] == ecls[e][1:0], "class");
            axi_read(7'h28, lo); axi_read(7'h2C, hi); l0 = {hi[7:0], lo};
            axi_read(7'h30, lo); axi_read(7'h34, hi); l1 = {hi[7:0], lo};
            axi_read(7'h38, lo); axi_read(7'h3C, hi); l2 = {hi[7:0], lo};
            check(l0 === elog[e*3] && l1 === elog[e*3+1] && l2 === elog[e*3+2], "logits");
            axi_read(7'h40, w0); axi_read(7'h44, w1); axi_read(7'h48, w2); axi_read(7'h4C, w3);
            codes = {w3, w2, w1, w0};
            for (i = 0; i < 16; i = i + 1)
                if (codes[8*i +: 8] !== eq[e*16+i]) begin
                    $display("  FAIL: code[%0d] axi %0d gold %0d (epoch %0d)", i, codes[8*i +: 8], eq[e*16+i], e);
                    ep_errs = ep_errs + 1;
                end
            axi_read(7'h54, r);
            $display("epoch %0d: class %0d, %0d mismatches, latency %0d cycles (%0d us @50 MHz)",
                     e, class_o, ep_errs, r, r * 20 / 1000);
            check(r > 2200000 && r < 2400000, "latency in expected range");
            axi_read(7'h58, r); check(r == 3001 * (e - e0 + 1), "sample counter (3000 + 1 stray per epoch)");
            errs = errs + ep_errs;
            // trigger a new epoch next iteration: DONE clears on trigger push
        end

        // soft reset returns to idle with counters cleared
        axi_write(7'h00, 32'd1);
        repeat (5) @(posedge aclk);
        axi_read(7'h20, r);  if (r[1:0] !== 2'b00 || r[31:16] !== 0) begin $display("  FAIL: soft reset status %h", r); errs = errs + 1; end
        axi_read(7'h58, r);  if (r !== 0) begin $display("  FAIL: soft reset npush %0d", r); errs = errs + 1; end

        if (errs == 0) $display("PASS pain_axi: epochs %0d..%0d bit-exact through AXI-Lite", e0, e0 + nep - 1);
        else           $display("FAIL pain_axi: %0d mismatches", errs);
        $finish;
    end
endmodule

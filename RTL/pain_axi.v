// AXI4-Lite slave wrapper around pain_classifier_top (Phase 2, Route P).
//
// The Zynq PS (bare-metal app fed over UART by scripts/hardware/hil_host.py) streams EEG
// samples into the core one AXI write at a time and reads the result back. The core only
// counts s_valid pulses, never wall time, so replay runs faster than real time.
//
// Register map (32-bit words, byte offsets; unlisted offsets read 0):
//   0x00 CTRL        W   bit0 = soft reset of the core (self-clearing)
//                        bit1 = clear the sticky DONE flag
//   0x04 ID          R   0x50414E01 ("PAN" + version 1)
//   0x08 SAMPLE_CZ   W   signed 20 bit, LSB 2^-10 uV (low 20 bits used)
//   0x0C SAMPLE_C3   W   same
//   0x10 SAMPLE_C4   W   same
//   0x14 PUSH        W   one write = one s_valid pulse with the latched CZ/C3/C4;
//                        bit0 = stimulus trigger (asserted on the onset sample)
//   0x20 STATUS      R   bit0 busy, bit1 DONE (sticky: set by a result, cleared by CTRL
//                        bit1 or by a trigger push), [31:16] triggers_dropped
//   0x24 CLASS       R   [1:0]: 0 Low, 1 Moderate, 2 High
//   0x28 LOGIT0_LO   R   logit_low  [31:0]      0x2C LOGIT0_HI  sign-extended [39:32]
//   0x30 LOGIT1_LO   R   logit_mod  [31:0]      0x34 LOGIT1_HI
//   0x38 LOGIT2_LO   R   logit_high [31:0]      0x3C LOGIT2_HI
//   0x40..0x4C CODES R   feature_codes[127:0], q[i] = byte i of the 16-byte block
//   0x50 CYCLES      R   free-running cycle counter
//   0x54 LATENCY     R   cycles from the last pushed sample to the result (processing time)
//   0x58 NPUSH       R   samples pushed since reset
//
// Result registers are valid when DONE = 1 (they hold the last result).
module pain_axi #(
    parameter PRE       = 1000,
    parameter COEF_FILE = "coef.mem",
    parameter TH_FILE   = "thresh.mem",
    parameter W_FILE    = "weights.mem",
    parameter B_FILE    = "bias.mem"
) (
    (* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 aclk CLK" *)
    (* X_INTERFACE_PARAMETER = "ASSOCIATED_BUSIF s_axi, ASSOCIATED_RESET aresetn" *)
    input  wire        aclk,
    (* X_INTERFACE_INFO = "xilinx.com:signal:reset:1.0 aresetn RST" *)
    (* X_INTERFACE_PARAMETER = "POLARITY ACTIVE_LOW" *)
    input  wire        aresetn,
    // AXI4-Lite slave
    input  wire [6:0]  s_axi_awaddr,
    input  wire        s_axi_awvalid,
    output reg         s_axi_awready,
    input  wire [31:0] s_axi_wdata,
    input  wire [3:0]  s_axi_wstrb,
    input  wire        s_axi_wvalid,
    output reg         s_axi_wready,
    output reg  [1:0]  s_axi_bresp,
    output reg         s_axi_bvalid,
    input  wire        s_axi_bready,
    input  wire [6:0]  s_axi_araddr,
    input  wire        s_axi_arvalid,
    output reg         s_axi_arready,
    output reg  [31:0] s_axi_rdata,
    output reg  [1:0]  s_axi_rresp,
    output reg         s_axi_rvalid,
    input  wire        s_axi_rready,
    // debug / LEDs
    output wire        busy_o,
    output wire        done_o,
    output wire [1:0]  class_o
);
    // ---------------------------------------------------------------- write channel
    reg  [19:0] cz, c3, c4;
    reg         soft_rst;
    reg         clr_done;
    reg         push_valid, push_trig;
    wire        wr_fire = s_axi_awvalid && s_axi_wvalid && !s_axi_bvalid;

    always @(posedge aclk) begin
        s_axi_awready <= 1'b0;
        s_axi_wready  <= 1'b0;
        push_valid    <= 1'b0;
        push_trig     <= 1'b0;
        soft_rst      <= 1'b0;
        clr_done      <= 1'b0;
        if (!aresetn) begin
            s_axi_bvalid <= 1'b0;
            s_axi_bresp  <= 2'b00;
            cz <= 20'd0; c3 <= 20'd0; c4 <= 20'd0;
        end else begin
            if (wr_fire) begin
                s_axi_awready <= 1'b1;
                s_axi_wready  <= 1'b1;
                s_axi_bvalid  <= 1'b1;
                s_axi_bresp   <= 2'b00;
                case (s_axi_awaddr[6:2])
                5'h00: begin soft_rst <= s_axi_wdata[0]; clr_done <= s_axi_wdata[1]; end
                5'h02: cz <= s_axi_wdata[19:0];
                5'h03: c3 <= s_axi_wdata[19:0];
                5'h04: c4 <= s_axi_wdata[19:0];
                5'h05: begin push_valid <= 1'b1; push_trig <= s_axi_wdata[0]; end
                default: ;
                endcase
            end else if (s_axi_bvalid && s_axi_bready) begin
                s_axi_bvalid <= 1'b0;
            end
        end
    end

    // ---------------------------------------------------------------- core
    wire        core_rst = ~aresetn | soft_rst;
    wire        result_valid, busy;
    wire [1:0]  result_class;
    wire signed [39:0] logit_low, logit_mod, logit_high;
    wire [127:0] feature_codes;
    wire [15:0]  triggers_dropped;

    pain_classifier_top #(.PRE(PRE), .COEF_FILE(COEF_FILE), .TH_FILE(TH_FILE),
                          .W_FILE(W_FILE), .B_FILE(B_FILE)) u_core (
        .clk(aclk), .rst(core_rst),
        .s_valid(push_valid), .s_cz($signed(cz)), .s_c3($signed(c3)), .s_c4($signed(c4)),
        .s_trigger(push_trig),
        .result_valid(result_valid), .result_class(result_class),
        .logit_low(logit_low), .logit_mod(logit_mod), .logit_high(logit_high),
        .feature_codes(feature_codes), .busy(busy), .triggers_dropped(triggers_dropped));

    // ---------------------------------------------------------------- status / counters
    reg         done;
    reg  [31:0] cycles, last_push, latency, npush;
    always @(posedge aclk) begin
        cycles <= cycles + 32'd1;
        if (core_rst) begin
            done <= 1'b0; last_push <= 32'd0; latency <= 32'd0; npush <= 32'd0;
        end else begin
            if (push_valid) begin
                last_push <= cycles;
                npush     <= npush + 32'd1;
                if (push_trig) done <= 1'b0;
            end
            if (result_valid) begin
                done    <= 1'b1;
                latency <= cycles - last_push;
            end else if (clr_done) begin
                done <= 1'b0;
            end
        end
        if (!aresetn) cycles <= 32'd0;
    end

    assign busy_o  = busy;
    assign done_o  = done;
    assign class_o = result_class;

    // ---------------------------------------------------------------- read channel
    reg [31:0] rd;
    always @(*) begin
        case (s_axi_araddr[6:2])
        5'h01: rd = 32'h50414E01;
        5'h08: rd = {triggers_dropped, 14'd0, done, busy};
        5'h09: rd = {30'd0, result_class};
        5'h0A: rd = logit_low[31:0];
        5'h0B: rd = {{24{logit_low[39]}}, logit_low[39:32]};
        5'h0C: rd = logit_mod[31:0];
        5'h0D: rd = {{24{logit_mod[39]}}, logit_mod[39:32]};
        5'h0E: rd = logit_high[31:0];
        5'h0F: rd = {{24{logit_high[39]}}, logit_high[39:32]};
        5'h10: rd = feature_codes[31:0];
        5'h11: rd = feature_codes[63:32];
        5'h12: rd = feature_codes[95:64];
        5'h13: rd = feature_codes[127:96];
        5'h14: rd = cycles;
        5'h15: rd = latency;
        5'h16: rd = npush;
        default: rd = 32'd0;
        endcase
    end

    always @(posedge aclk) begin
        s_axi_arready <= 1'b0;
        if (!aresetn) begin
            s_axi_rvalid <= 1'b0;
            s_axi_rresp  <= 2'b00;
            s_axi_rdata  <= 32'd0;
        end else if (s_axi_arvalid && !s_axi_rvalid && !s_axi_arready) begin
            s_axi_arready <= 1'b1;
            s_axi_rdata   <= rd;
            s_axi_rvalid  <= 1'b1;
            s_axi_rresp   <= 2'b00;
        end else if (s_axi_rvalid && s_axi_rready) begin
            s_axi_rvalid <= 1'b0;
        end
    end
endmodule

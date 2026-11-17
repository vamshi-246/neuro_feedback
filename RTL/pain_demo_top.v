// Route F: PL-only board demo, no PS, no PC. Three committed EEG epochs (one per class) live in
// BRAM; a button replays one through the real classifier core and the LEDs show the class and
// whether class + 3 logits + 16 feature codes all equal the golden model.
//
//   sw[1:0]  epoch: 0 = High, 1 = Moderate, 2 = Low (RTL/mem/demo_samples.mem)
//   sw[3]    0 = replay as fast as the core accepts samples (about 50 ms total)
//            1 = real-time pace, 1 kHz (about 3 s of streaming + 46 ms processing)
//   btn[0]   start the replay          btn[1]  reset
//   led[0]   Low   led[1] Moderate   led[2] High   (one-hot, valid after the replay)
//   led[3]   blinks while running; afterwards lit = matches golden, dark = MISMATCH
//
// Clock: 125 MHz sysclk -> MMCM -> 50 MHz core clock (the core's Fmax is about 78 MHz).
module pain_demo_top #(
    parameter SAMPLES_FILE = "mem/demo_samples.mem",
    parameter EXPECT_FILE  = "mem/demo_expect.mem",
    parameter COEF_FILE = "coef.mem", parameter TH_FILE = "thresh.mem",
    parameter W_FILE = "weights.mem", parameter B_FILE = "bias.mem",
    parameter DEBOUNCE = 20'd500000,          // 10 ms at 50 MHz
    parameter REALTIME_DIV = 16'd50000        // 1 kHz at 50 MHz
) (
    input  wire       clk,                    // 125 MHz sysclk (K17); in simulation: the 50 MHz core clock
    input  wire [1:0] btn,
    input  wire [3:0] sw,
    output reg  [3:0] led
);
    // ------------------------------------------------------------ clock and reset
    wire clk50, locked;
`ifdef SIM
    assign clk50 = clk;
    assign locked = 1'b1;
`else
    wire fb, clk50_u;
    MMCME2_BASE #(.CLKIN1_PERIOD(8.0), .CLKFBOUT_MULT_F(8.0), .DIVCLK_DIVIDE(1),
                  .CLKOUT0_DIVIDE_F(20.0)) u_mmcm (
        .CLKIN1(clk), .CLKFBIN(fb), .CLKFBOUT(fb), .CLKOUT0(clk50_u), .LOCKED(locked),
        .PWRDWN(1'b0), .RST(1'b0));
    BUFG u_bufg (.I(clk50_u), .O(clk50));
`endif

    reg [3:0] rst_cnt = 4'd0;
    reg       btn1_s0 = 0, btn1_s1 = 0;
    always @(posedge clk50) begin
        btn1_s0 <= btn[1]; btn1_s1 <= btn1_s0;
        if (!locked || btn1_s1) rst_cnt <= 4'd0;
        else if (rst_cnt != 4'hF) rst_cnt <= rst_cnt + 4'd1;
    end
    wire rst = (rst_cnt != 4'hF);

    // ------------------------------------------------------------ start button (debounced edge)
    reg        b0_s0 = 0, b0_s1 = 0, b0_state = 0, start = 0;
    reg [19:0] db = 0;
    always @(posedge clk50) begin
        b0_s0 <= btn[0]; b0_s1 <= b0_s0;
        start <= 1'b0;
        if (b0_s1 == b0_state) db <= 20'd0;
        else if (db >= DEBOUNCE) begin
            db <= 20'd0; b0_state <= b0_s1;
            if (b0_s1) start <= 1'b1;
        end else db <= db + 20'd1;
    end

    // ------------------------------------------------------------ sample ROM and expected ROM
    (* ram_style = "block" *) reg [59:0] samples [0:8999];
    reg [255:0] expect_rom [0:2];
    initial begin
        $readmemh(SAMPLES_FILE, samples);
        $readmemh(EXPECT_FILE, expect_rom);
    end
    reg  [13:0] s_addr;
    reg  [59:0] s_data;
    always @(posedge clk50) s_data <= samples[s_addr];

    // ------------------------------------------------------------ core
    reg                s_valid, s_trigger;
    wire signed [19:0] cz = s_data[19:0], c3 = s_data[39:20], c4 = s_data[59:40];
    wire               result_valid, busy;
    wire [1:0]         result_class;
    wire signed [39:0] lg0, lg1, lg2;
    wire [127:0]       codes;
    wire [15:0]        dropped;
    pain_classifier_top #(.COEF_FILE(COEF_FILE), .TH_FILE(TH_FILE), .W_FILE(W_FILE), .B_FILE(B_FILE)) u_core (
        .clk(clk50), .rst(rst), .s_valid(s_valid), .s_cz(cz), .s_c3(c3), .s_c4(c4),
        .s_trigger(s_trigger), .result_valid(result_valid), .result_class(result_class),
        .logit_low(lg0), .logit_mod(lg1), .logit_high(lg2), .feature_codes(codes),
        .busy(busy), .triggers_dropped(dropped));

    // ------------------------------------------------------------ player
    localparam IDLE = 3'd0, TICK = 3'd1, FETCH = 3'd2, PUSH = 3'd3, WAIT = 3'd4, DONE = 3'd5;
    reg [2:0]  st;
    reg [11:0] idx;
    reg [1:0]  ep;
    reg [15:0] pace;
    reg        rt_mode;
    reg [25:0] blink;
    reg        match;
    reg [255:0] exp_w;
    reg [1:0]  cls_r;

    wire [255:0] exp_now = expect_rom[ep];
    wire [127:0] exp_codes = exp_now[127:0];
    wire [119:0] exp_logits = exp_now[247:128];
    wire [1:0]   exp_class = exp_now[249:248];

    always @(posedge clk50) begin
        blink <= blink + 26'd1;
        s_valid <= 1'b0; s_trigger <= 1'b0;
        if (rst) begin
            st <= IDLE; led <= 4'b0000; idx <= 12'd0; pace <= 16'd0;
        end else begin
            case (st)
            IDLE: begin
                led <= 4'b0000;
                if (start) begin
                    ep <= (sw[1:0] == 2'd3) ? 2'd2 : sw[1:0];
                    rt_mode <= sw[3];
                    idx <= 12'd0; pace <= 16'd0;
                    st <= TICK;
                end
            end
            TICK: begin                                    // pace the sample stream
                led <= {blink[24], 3'b000};
                if (pace == 16'd0) begin
                    s_addr <= (ep * 14'd3000) + idx;
                    pace <= rt_mode ? REALTIME_DIV - 16'd1 : 16'd3;
                    st <= FETCH;
                end else pace <= pace - 16'd1;
            end
            FETCH: st <= PUSH;                             // BRAM read latency
            PUSH: begin
                s_valid   <= 1'b1;
                s_trigger <= (idx == 12'd1000);
                idx <= idx + 12'd1;
                if (idx == 12'd2999) st <= WAIT; else st <= TICK;
            end
            WAIT: begin
                led <= {blink[24], 3'b000};
                if (result_valid) begin
                    cls_r <= result_class;
                    match <= (result_class == exp_class) && ({lg2, lg1, lg0} == exp_logits)
                             && (codes == exp_codes);
                    st <= DONE;
                end
            end
            DONE: begin
                led[0] <= (cls_r == 2'd0);
                led[1] <= (cls_r == 2'd1);
                led[2] <= (cls_r == 2'd2);
                led[3] <= match;
                if (start) st <= IDLE;                     // press again to run another epoch
            end
            default: st <= IDLE;
            endcase
        end
    end
endmodule

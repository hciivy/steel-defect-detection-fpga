module defect_avmm #(
  parameter string MEM_DIR = "../mem/",
  parameter int    MAX_W   = 640,
  parameter int    MAX_H   = 480,
  parameter int    NP      = 1
)(
  input  logic        clk,
  input  logic        rst_n,
  input  logic [17:0] avs_address,  //word address
  input  logic        avs_write,
  input  logic [31:0] avs_writedata,
  input  logic [3:0]  avs_byteenable,
  input  logic        avs_read,
  output logic [31:0] avs_readdata,
  output logic        avs_readdatavalid,
  output logic        irq
);
  import mlp_q_pkg::*;

  localparam int BLKW      = $clog2(((MAX_W + 49) / 50) * ((MAX_H + 49) / 50));
  localparam int ADDRW     = $clog2(MAX_W * MAX_H);
  localparam int DIMW      = $clog2(((MAX_W > MAX_H) ? MAX_W : MAX_H) + 1);
  localparam int IMG_WORDS = (MAX_W * MAX_H + 3) / 4;
  localparam int IWW       = $clog2(IMG_WORDS);
  localparam int NRES      = 1 << BLKW;
  localparam logic [31:0] ID_V     = 32'h44463241;
  localparam logic [31:0] CONFIG_V = {MAX_H[11:0], MAX_W[11:0], NP[7:0]};

  logic sel_img, sel_reg, sel_res;
  assign sel_img = (avs_address[17] == 1'b0);  //0x00000: image RAM
  assign sel_reg = (avs_address[17:11] == 7'b1000000);  //0x20000: registers
  assign sel_res = (avs_address[17:11] == 7'b1000001);  //0x20800: results, 8 words per block

  //image RAM, 4 byte banks, pixel 0 in the low byte
  logic [7:0] bank0 [IMG_WORDS], bank1 [IMG_WORDS], bank2 [IMG_WORDS], bank3 [IMG_WORDS];
  logic [ADDRW-1:0] rd_addr;
  logic [7:0]       rd_data;
  logic [7:0]       q0, q1, q2, q3;
  logic [1:0]       lane_q;
  logic [IWW-1:0]   wr_word, rd_word;
  assign wr_word = avs_address[IWW-1:0];
  assign rd_word = rd_addr[ADDRW-1:2];

  always_ff @(posedge clk) begin
    if (avs_write && sel_img) begin
      if (avs_byteenable[0]) bank0[wr_word] <= avs_writedata[7:0];
      if (avs_byteenable[1]) bank1[wr_word] <= avs_writedata[15:8];
      if (avs_byteenable[2]) bank2[wr_word] <= avs_writedata[23:16];
      if (avs_byteenable[3]) bank3[wr_word] <= avs_writedata[31:24];
    end
    q0 <= bank0[rd_word];
    q1 <= bank1[rd_word];
    q2 <= bank2[rd_word];
    q3 <= bank3[rd_word];
    lane_q <= rd_addr[1:0];
  end
  always_comb
    case (lane_q)
      2'd0: rd_data = q0;
      2'd1: rd_data = q1;
      2'd2: rd_data = q2;
      default: rd_data = q3;
    endcase

  logic [DIMW-1:0]    img_w_r, img_h_r;
  logic signed [31:0] t1_r;
  logic               irq_en, done_flag, start_p;
  logic [31:0]        cycles, n_def;

  logic               busy, done;
  logic [BLKW:0]      n_blk;
  logic               res_valid;
  logic [BLKW-1:0]    res_blk;
  logic               res_defect, res_o2_valid;
  logic [2:0]         res_class;
  logic signed [P1_ACC2_W-1:0] res_o1;
  logic signed [P2_ACC2_W-1:0] res_o2 [P2_N_OUT];

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      img_w_r <= 200; img_h_r <= 200; t1_r <= 32'sd1;
      irq_en <= 1'b0; done_flag <= 1'b0; start_p <= 1'b0;
      cycles <= '0; n_def <= '0;
    end else begin
      start_p <= 1'b0;
      if (avs_write && sel_reg) begin
        case (avs_address[3:0])
          4'd0: begin  //CTRL: bit0 start, bit1 irq_en, bit2 clear done
            irq_en <= avs_writedata[1];
            if (avs_writedata[2]) done_flag <= 1'b0;
            if (avs_writedata[0] && !busy) begin
              start_p   <= 1'b1;
              done_flag <= 1'b0;
              cycles    <= '0;
              n_def     <= '0;
            end
          end
          4'd2: img_w_r <= avs_writedata[DIMW-1:0];  //IMG_W
          4'd3: img_h_r <= avs_writedata[DIMW-1:0];  //IMG_H
          4'd4: t1_r    <= avs_writedata;  //T1
          default: ;
        endcase
      end
      if (busy) cycles <= cycles + 1'b1;
      if (res_valid && res_defect) n_def <= n_def + 1'b1;
      if (done) done_flag <= 1'b1;
    end
  end
  assign irq = done_flag & irq_en;

  defect_top #(.MEM_DIR(MEM_DIR), .MAX_W(MAX_W), .MAX_H(MAX_H), .BLKW(BLKW), .ADDRW(ADDRW), .DIMW(DIMW), .NP(NP))
  u_core (
    .clk(clk), .rst_n(rst_n), .start(start_p), .img_w(img_w_r), .img_h(img_h_r), .t1(t1_r), .n_blk(n_blk),
    .busy(busy), .done(done), .rd_addr(rd_addr), .rd_data(rd_data),
    .res_valid(res_valid), .res_ready(1'b1), .res_blk(res_blk), .res_defect(res_defect), .res_class(res_class),
    .res_o1(res_o1), .res_o2(res_o2), .res_o2_valid(res_o2_valid));

  localparam int RW = 5 + P1_ACC2_W + P2_N_OUT * P2_ACC2_W;
  //result RAM, 1 row per block
  logic [RW-1:0] res_mem [NRES];
  logic [RW-1:0] res_wr, res_q;
  always_comb begin
    res_wr = '0;
    res_wr[4:0] = {res_o2_valid, res_class, res_defect};
    res_wr[5 +: P1_ACC2_W] = res_o1;
    for (int k = 0; k < P2_N_OUT; k++) res_wr[5 + P1_ACC2_W + k*P2_ACC2_W +: P2_ACC2_W] = res_o2[k];
  end
  always_ff @(posedge clk) begin
    if (res_valid) res_mem[res_blk] <= res_wr;
    res_q <= res_mem[avs_address[BLKW+2:3]];
  end

  //read path, 2 cycle latency
  logic        rd1, rd2;
  logic [1:0]  kind1;  //0 = image, 1 = registers, 2 = results
  logic [2:0]  word1;
  logic [31:0] reg_q1;
  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      rd1 <= 1'b0; rd2 <= 1'b0; kind1 <= '0; word1 <= '0; reg_q1 <= '0; avs_readdata <= '0;
    end else begin
      rd1   <= avs_read;
      kind1 <= sel_reg ? 2'd1 : (sel_res ? 2'd2 : 2'd0);
      word1 <= avs_address[2:0];
      case (avs_address[3:0])
        4'd0: reg_q1 <= {30'b0, irq_en, 1'b0};
        4'd1: reg_q1 <= {30'b0, done_flag, busy};  //STATUS
        4'd2: reg_q1 <= img_w_r;
        4'd3: reg_q1 <= img_h_r;
        4'd4: reg_q1 <= t1_r;
        4'd5: reg_q1 <= n_blk;  //N_BLK
        4'd6: reg_q1 <= cycles;  //CYCLES
        4'd7: reg_q1 <= n_def;  //N_DEF
        4'd8: reg_q1 <= ID_V;  //ID
        4'd9: reg_q1 <= CONFIG_V;  //CONFIG
        default: reg_q1 <= '0;
      endcase
      rd2 <= rd1;
      case (kind1)
        2'd1: avs_readdata <= reg_q1;
        2'd2: begin : rd_res
          logic signed [31:0] v;
          v = '0;
          if (word1 == 3'd0) v = {27'b0, res_q[4:0]};
          else if (word1 == 3'd1) v = $signed(res_q[5 +: P1_ACC2_W]);
          else
            //constant mux, avoids an inferred multiplier
            for (int k = 0; k < P2_N_OUT; k++)
              if (word1 == k + 2) v = $signed(res_q[5 + P1_ACC2_W + k*P2_ACC2_W +: P2_ACC2_W]);
          avs_readdata <= v;
        end
        default: avs_readdata <= '0;
      endcase
    end
  end
  assign avs_readdatavalid = rd2;

endmodule

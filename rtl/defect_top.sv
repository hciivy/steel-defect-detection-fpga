module defect_top #(
  parameter string MEM_DIR = "../mem/",
  parameter int    MAX_W   = 640,
  parameter int    MAX_H   = 480,
  parameter int    BLKW    = $clog2(((MAX_W + 49) / 50) * ((MAX_H + 49) / 50)),
  parameter int    ADDRW   = $clog2(MAX_W * MAX_H),
  parameter int    DIMW    = $clog2(((MAX_W > MAX_H) ? MAX_W : MAX_H) + 1),
  parameter int    NP      = 1
)(
  input  logic        clk,
  input  logic        rst_n,
  input  logic        start,
  input  logic [DIMW-1:0] img_w,  //50..MAX_W, latched on start
  input  logic [DIMW-1:0] img_h,  //50..MAX_H, latched on start
  input  logic signed [31:0] t1,  //block is defective when o1 >= t1
  output logic [BLKW:0]   n_blk,  //number of blocks in the image
  output logic        busy,
  output logic        done,
  //image memory read, 1 cycle latency
  output logic [ADDRW-1:0] rd_addr,
  input  logic [7:0]  rd_data,
  //per block result
  output logic                                     res_valid,
  input  logic                                     res_ready,
  output logic [BLKW-1:0]                          res_blk,
  output logic                                     res_defect,
  output logic [2:0]                               res_class,
  output logic signed [mlp_q_pkg::P1_ACC2_W-1:0]   res_o1,
  output logic signed [mlp_q_pkg::P2_ACC2_W-1:0]   res_o2 [mlp_q_pkg::P2_N_OUT],
  output logic                                     res_o2_valid  //0 when Pass 2 did not run
);
  import mlp_q_pkg::*;

  logic        f_valid, f_ready, f_busy, f_done;
  logic [BLKW-1:0] f_blk;
  logic        [19:0] s1, gx, gy;
  logic        [25:0] a2;
  logic signed [32:0] a3;
  logic        [39:0] a4;
  logic        [11:0] lbp [10];

  hw16q_feat #(.MAX_W(MAX_W), .MAX_H(MAX_H), .BLK(50), .BLKW(BLKW), .ADDRW(ADDRW), .DIMW(DIMW)) u_feat (
    .clk(clk), .rst_n(rst_n), .start(start), .img_w(img_w), .img_h(img_h), .n_blk(n_blk),
    .busy(f_busy), .done(f_done),
    .rd_addr(rd_addr), .rd_data(rd_data),
    .out_valid(f_valid), .out_ready(f_ready), .out_blk(f_blk),
    .s1(s1), .a2(a2), .a3(a3), .a4(a4), .gx(gx), .gy(gy), .lbp(lbp));

  logic signed [X_TV_W-1:0] x [N_IN];
  hw16q_pack u_pack (.s1(s1), .a2(a2), .a3(a3), .a4(a4), .lbp(lbp), .gx(gx), .gy(gy), .x(x));

  logic                dbg_valid, dbg_pass;
  logic [3:0]          dbg_j;
  logic signed [47:0]  dbg_acc1;
  logic [ABITS-1:0]    dbg_h;

  classifier_seq #(.MEM_DIR(MEM_DIR), .DEBUG(1'b0), .BLKW(BLKW), .NP(NP)) u_cls (
    .clk(clk), .rst_n(rst_n), .t1(t1),
    .in_valid(f_valid), .in_ready(f_ready), .in_x(x), .in_blk(f_blk),
    .out_valid(res_valid), .out_ready(res_ready), .out_blk(res_blk),
    .out_defect(res_defect), .out_class(res_class), .out_o1(res_o1), .out_o2(res_o2), .out_o2_valid(res_o2_valid),
    .dbg_valid(dbg_valid), .dbg_pass(dbg_pass), .dbg_j(dbg_j), .dbg_acc1(dbg_acc1), .dbg_h(dbg_h));

  logic run;
  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      run  <= 1'b0;
      done <= 1'b0;
    end else begin
      done <= 1'b0;
      if (start && !run) run <= 1'b1;
      else if (res_valid && res_ready && {1'b0, res_blk} == n_blk - 1'b1) begin
        run  <= 1'b0;
        done <= 1'b1;
      end
    end
  end
  assign busy = run;

endmodule

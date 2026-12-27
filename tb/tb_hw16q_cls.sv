module tb_hw16q_cls;
  import mlp_q_pkg::*;

  parameter string DIR     = "../mem/";
  parameter int    TIMEOUT = 2000;
  parameter int    NP      = 1;
  localparam int   RAW_W   = 41;

  logic signed [RAW_W-1:0]      tv_raw   [N_TV*16];
  logic signed [X_TV_W-1:0]     tv_x     [N_TV*N_IN];
  logic signed [P1_ACC2_W-1:0]  tv_p1_o  [N_TV];
  logic signed [3:0]            tv_final [N_TV];

  logic        [19:0] s1, gx, gy;
  logic        [25:0] a2;
  logic signed [32:0] a3;
  logic        [39:0] a4;
  logic        [11:0] lbp [10];
  logic signed [X_TV_W-1:0] x [N_IN];

  hw16q_pack u_pack (.s1(s1), .a2(a2), .a3(a3), .a4(a4), .lbp(lbp), .gx(gx), .gy(gy), .x(x));

  logic clk = 1'b0, rst_n = 1'b0;
  always #5 clk = ~clk;
  logic                         in_valid = 1'b0, in_ready, out_valid, out_ready = 1'b0;
  logic [3:0]                   out_blk;
  logic                         out_defect;
  logic [2:0]                   out_class;
  logic signed [P1_ACC2_W-1:0]  out_o1;
  logic signed [P2_ACC2_W-1:0]  out_o2 [P2_N_OUT];
  logic                         out_o2_valid;
  logic                         dbg_valid, dbg_pass;
  logic [3:0]                   dbg_j;
  logic signed [47:0]           dbg_acc1;
  logic [ABITS-1:0]             dbg_h;

  classifier_seq #(.MEM_DIR(DIR), .DEBUG(1'b0), .NP(NP)) u_cls (
    .clk(clk), .rst_n(rst_n), .t1(32'sd1), .in_valid(in_valid), .in_ready(in_ready), .in_x(x), .in_blk(4'd0),
    .out_valid(out_valid), .out_ready(out_ready), .out_blk(out_blk), .out_defect(out_defect),
    .out_class(out_class), .out_o1(out_o1), .out_o2(out_o2), .out_o2_valid(out_o2_valid),
    .dbg_valid(dbg_valid), .dbg_pass(dbg_pass), .dbg_j(dbg_j), .dbg_acc1(dbg_acc1), .dbg_h(dbg_h));

  int n_err = 0, n_pos = 0;
  task automatic fail(input int b, input string what, input longint e, input longint g);
    n_err++;
    $display("ERROR vector %0d: %s | expected %0d, got %0d", b, what, e, g);
    $display("STOP. Look up vector %0d in tv_info.txt.", b);
    $finish;
  endtask

  initial begin
    int t;
    logic exp_def;
    $readmemh({DIR, "tv_raw.mem"},   tv_raw);
    $readmemh({DIR, "tv_x.mem"},     tv_x);
    $readmemh({DIR, "tv_p1_o.mem"},  tv_p1_o);
    $readmemh({DIR, "tv_final.mem"}, tv_final);
    $display("tb_hw16q_cls: %0d vectors, folder %s", N_TV, DIR);
    repeat (3) @(posedge clk);
    rst_n = 1'b1;

    for (int b = 0; b < N_TV; b++) begin
      @(negedge clk);
      s1 = tv_raw[b*16 + 0];
      a2 = tv_raw[b*16 + 1];
      a3 = tv_raw[b*16 + 2];
      a4 = tv_raw[b*16 + 3];
      for (int i = 0; i < 10; i++) lbp[i] = tv_raw[b*16 + 4 + i];
      gx = tv_raw[b*16 + 14];
      gy = tv_raw[b*16 + 15];
      #1;
      //check the 16 lanes of x
      for (int i = 0; i < N_IN; i++)
        if (x[i] != tv_x[b*N_IN + i]) fail(b, $sformatf("hw16q_pack lane %0d", i), tv_x[b*N_IN + i], x[i]);

      in_valid = 1'b1;
      t = 0;
      do begin @(posedge clk); t++; end while (!in_ready && t < TIMEOUT);
      @(negedge clk);
      in_valid  = 1'b0;
      out_ready = 1'b1;
      t = 0;
      do begin @(posedge clk); t++; end while (!out_valid && t < TIMEOUT);
      if (t >= TIMEOUT) fail(b, "out_valid timeout", 1, 0);

      //check the final result
      exp_def = (tv_final[b] != -1);
      if (out_o1 != tv_p1_o[b])  fail(b, "Pass 1 o1", tv_p1_o[b], out_o1);
      if (out_defect != exp_def) fail(b, "Pass 1 defect", exp_def, out_defect);
      if (exp_def) begin
        n_pos++;
        if (out_class != 3'(tv_final[b])) fail(b, "Pass 2 class", tv_final[b], out_class);
      end
      @(negedge clk);
      out_ready = 1'b0;
    end
    $display("PASS %0d/%0d vectors: hw16q_pack matches tv_x, pack -> classifier_seq matches tv_final (%0d positive blocks)",
             N_TV, N_TV, n_pos);
    $finish;
  end
endmodule

module tb_classifier_seq;
  import mlp_q_pkg::*;

  parameter string DIR      = "../mem/";
  parameter int    MAX_ERR  = 1;
  parameter int    TIMEOUT  = 2000;  //max cycles per vector
  parameter int    NP       = 1;
  localparam int   K2       = P2_N_OUT;

  logic signed [X_TV_W-1:0]     tv_x     [N_TV*N_IN];
  logic signed [P1_ACC1_W-1:0]  tv_p1_a  [N_TV*N_HID];
  logic signed [P2_ACC1_W-1:0]  tv_p2_a  [N_TV*N_HID];
  logic signed [ABITS:0]        tv_p1_h  [N_TV*N_HID];
  logic signed [ABITS:0]        tv_p2_h  [N_TV*N_HID];
  logic signed [P1_ACC2_W-1:0]  tv_p1_o  [N_TV*P1_N_OUT];
  logic signed [P2_ACC2_W-1:0]  tv_p2_o  [N_TV*K2];
  logic signed [3:0]            tv_final [N_TV];

  logic clk = 1'b0, rst_n = 1'b0;
  always #5 clk = ~clk;

  logic signed [31:0]           t1 = 32'sd1;
  logic                         in_valid = 1'b0, in_ready;
  logic signed [X_TV_W-1:0]     in_x [N_IN];
  logic [3:0]                   in_blk = '0;
  logic                         out_valid, out_ready = 1'b0;
  logic [3:0]                   out_blk;
  logic                         out_defect;
  logic [2:0]                   out_class;
  logic signed [P1_ACC2_W-1:0]  out_o1;
  logic signed [P2_ACC2_W-1:0]  out_o2 [K2];
  logic                         out_o2_valid;
  logic                         dbg_valid, dbg_pass;
  logic [3:0]                   dbg_j;
  logic signed [47:0]           dbg_acc1;
  logic [ABITS-1:0]             dbg_h;

  classifier_seq #(.MEM_DIR(DIR), .DEBUG(1'b1), .NP(NP)) dut (.*);

  int cur_b = -1;
  int n_err = 0, n_dbg [2], n_pos = 0;

  task automatic fail(input string what, input longint exp_v, input longint got_v);
    if (n_err >= MAX_ERR) return;
    n_err++;
    $display("ERROR vector %0d (block %0d): %s | expected %0d, got %0d", cur_b, cur_b % 16, what, exp_v, got_v);
    if (n_err >= MAX_ERR) begin
      $display("STOP after %0d errors. Look up vector %0d in tv_info.txt.", n_err, cur_b);
      $finish;
    end
  endtask

  //check acc1 and h of every hidden neuron
  always @(posedge clk) if (rst_n && dbg_valid) begin
    int idx;
    longint ea, eh;
    idx = cur_b * N_HID + dbg_j;
    if (dbg_j != n_dbg[dbg_pass])
      fail($sformatf("Pass %0d: wrong neuron order", dbg_pass + 1), n_dbg[dbg_pass], dbg_j);
    ea = dbg_pass ? longint'(tv_p2_a[idx]) : longint'(tv_p1_a[idx]);
    eh = dbg_pass ? longint'(tv_p2_h[idx]) : longint'(tv_p1_h[idx]);
    if (longint'(dbg_acc1) != ea) fail($sformatf("Pass %0d layer 1 acc1[%0d]", dbg_pass + 1, dbg_j), ea, dbg_acc1);
    if (longint'({1'b0, dbg_h}) != eh) fail($sformatf("Pass %0d hidden h[%0d]", dbg_pass + 1, dbg_j), eh, dbg_h);
    n_dbg[dbg_pass]++;
  end

  initial begin
    int t;
    logic exp_def;
    $readmemh({DIR, "tv_x.mem"},       tv_x);
    $readmemh({DIR, "tv_p1_acc1.mem"}, tv_p1_a);
    $readmemh({DIR, "tv_p2_acc1.mem"}, tv_p2_a);
    $readmemh({DIR, "tv_p1_h.mem"},    tv_p1_h);
    $readmemh({DIR, "tv_p2_h.mem"},    tv_p2_h);
    $readmemh({DIR, "tv_p1_o.mem"},    tv_p1_o);
    $readmemh({DIR, "tv_p2_o.mem"},    tv_p2_o);
    $readmemh({DIR, "tv_final.mem"},   tv_final);
    $display("tb_classifier_seq: %0d vectors, folder %s", N_TV, DIR);

    repeat (3) @(posedge clk);
    rst_n = 1'b1;

    for (int b = 0; b < N_TV; b++) begin
      @(negedge clk);
      for (int i = 0; i < N_IN; i++) in_x[i] = tv_x[b * N_IN + i];
      in_blk   = 4'(b % 16);
      in_valid = 1'b1;
      t = 0;
      do begin @(posedge clk); t++; end while (!in_ready && t < TIMEOUT);
      if (t >= TIMEOUT) fail("in_ready never rose (timeout)", 1, 0);
      cur_b    = b;
      n_dbg[0] = 0;
      n_dbg[1] = 0;
      @(negedge clk);
      in_valid = 1'b0;

      out_ready = 1'b1;
      t = 0;
      do begin @(posedge clk); t++; end while (!out_valid && t < TIMEOUT);
      if (t >= TIMEOUT) fail("out_valid never rose (timeout)", 1, 0);

      //check the final result
      exp_def = (tv_final[b] != -1);
      if (out_blk != 4'(b % 16))             fail("out_blk", b % 16, out_blk);
      if (out_o1 != tv_p1_o[b])              fail("Pass 1 o1", tv_p1_o[b], out_o1);
      if (out_defect != exp_def)             fail("Pass 1 defect", exp_def, out_defect);
      if (out_o2_valid != exp_def)           fail("out_o2_valid", exp_def, out_o2_valid);
      if (n_dbg[0] != N_HID)                 fail("Pass 1 debug beat count", N_HID, n_dbg[0]);
      if (exp_def) begin
        n_pos++;
        for (int k = 0; k < K2; k++)
          if (out_o2[k] != tv_p2_o[b * K2 + k]) fail($sformatf("Pass 2 o2[%0d]", k), tv_p2_o[b * K2 + k], out_o2[k]);
        if (out_class != 3'(tv_final[b]))     fail("Pass 2 class", tv_final[b], out_class);
        if (n_dbg[1] != N_HID)               fail("Pass 2 debug beat count", N_HID, n_dbg[1]);
      end else if (n_dbg[1] != 0)            fail("Pass 2 ran while Pass 1 was negative", 0, n_dbg[1]);
      @(negedge clk);
      out_ready = 1'b0;
    end

    if (n_err == 0) $display("PASS %0d/%0d vectors (%0d positive blocks, Pass 2 checked)", N_TV, N_TV, n_pos);
    else            $display("FAIL: %0d errors", n_err);
    $finish;
  end

endmodule

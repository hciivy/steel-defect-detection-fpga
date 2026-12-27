module tb_defect_top;
  import mlp_q_pkg::*;

  parameter string DIR   = "../mem/";
  parameter int    MAX_W = 640;
  parameter int    MAX_H = 480;
  //set A: 200x200 images, set B: 520x310 mosaics, run back to back on one DUT
  parameter string PFX_A = "tv_img";
  parameter int    N_A   = 20;
  parameter int    W_A   = 200;
  parameter int    H_A   = 200;
  parameter string PFX_B = "tv_any";
  parameter int    N_B   = 3;
  parameter int    W_B   = 520;
  parameter int    H_B   = 310;

  localparam int BLKW  = $clog2(((MAX_W + 49) / 50) * ((MAX_H + 49) / 50));
  localparam int ADDRW = $clog2(MAX_W * MAX_H);
  localparam int DIMW  = $clog2(((MAX_W > MAX_H) ? MAX_W : MAX_H) + 1);
  localparam int NPIX_A = W_A * H_A, NBLK_A = ((W_A + 49) / 50) * ((H_A + 49) / 50);
  localparam int NPIX_B = W_B * H_B, NBLK_B = ((W_B + 49) / 50) * ((H_B + 49) / 50);
  localparam int NA1 = (N_A > 0) ? N_A : 1, NB1 = (N_B > 0) ? N_B : 1;
  localparam int RAW_W = 41;

  function automatic string fname(input int f);
    case (f)
      0: return "S1";   1: return "A2";   2: return "A3";   3: return "A4";
      14: return "GX";  15: return "GY";
      default: return $sformatf("LBP%0d", f - 4);
    endcase
  endfunction

  logic [7:0]              mem_a   [NA1*NPIX_A];
  logic signed [RAW_W-1:0] feat_a  [NA1*NBLK_A*16];
  logic signed [3:0]       final_a [NA1*NBLK_A];
  logic [7:0]              mem_b   [NB1*NPIX_B];
  logic signed [RAW_W-1:0] feat_b  [NB1*NBLK_B*16];
  logic signed [3:0]       final_b [NB1*NBLK_B];

  logic clk = 1'b0, rst_n = 1'b0;
  always #5 clk = ~clk;

  logic        start = 1'b0, busy, done;
  logic [DIMW-1:0] img_w = W_A, img_h = H_A;
  logic [BLKW:0]   n_blk;
  logic [ADDRW-1:0] rd_addr;
  logic [7:0]  rd_data;
  logic signed [31:0] t1 = 32'sd1;
  logic        res_valid, res_ready = 1'b1;
  logic [BLKW-1:0] res_blk;
  logic        res_defect;
  logic [2:0]  res_class;
  logic signed [P1_ACC2_W-1:0] res_o1;
  logic signed [P2_ACC2_W-1:0] res_o2 [P2_N_OUT];
  logic        res_o2_valid;

  defect_top #(.MEM_DIR(DIR), .MAX_W(MAX_W), .MAX_H(MAX_H)) dut (.*);

  int set = 0;
  int img = 0;
  int nblk_cur = NBLK_A;
  //image memory, 1 cycle latency
  always @(posedge clk)
    rd_data <= (set == 0) ? mem_a[img * NPIX_A + rd_addr] : mem_b[img * NPIX_B + rd_addr];

  int n_err = 0, n_blk_seen = 0, n_feat = 0, n_def = 0, blk_in_img = 0;
  task automatic fail(input string what, input longint e, input longint g);
    if (n_err > 0) return;
    n_err++;
    $display("ERROR set %s image %0d: %s | expected %0d, got %0d", (set == 0) ? PFX_A : PFX_B, img, what, e, g);
    $finish;
  endtask

  function automatic longint feat_tv(input int b, input int f);
    return (set == 0) ? longint'(feat_a[(img * NBLK_A + b) * 16 + f]) : longint'(feat_b[(img * NBLK_B + b) * 16 + f]);
  endfunction
  function automatic int final_tv(input int b);
    return (set == 0) ? int'(final_a[img * NBLK_A + b]) : int'(final_b[img * NBLK_B + b]);
  endfunction

  //check the 16 integer sums of every block
  always @(posedge clk) if (rst_n && dut.u_feat.out_valid && dut.u_feat.out_ready) begin
    longint got [16];
    got[0] = dut.u_feat.s1;  got[1] = dut.u_feat.a2;  got[2] = dut.u_feat.a3;  got[3] = dut.u_feat.a4;
    for (int i = 0; i < 10; i++) got[4 + i] = dut.u_feat.lbp[i];
    got[14] = dut.u_feat.gx; got[15] = dut.u_feat.gy;
    for (int f = 0; f < 16; f++)
      if (got[f] != feat_tv(dut.u_feat.out_blk, f))
        fail($sformatf("block %0d feature %s", dut.u_feat.out_blk, fname(f)), feat_tv(dut.u_feat.out_blk, f), got[f]);
    n_feat++;
  end

  //check the final result and block order
  always @(posedge clk) if (rst_n && res_valid && res_ready) begin
    int e;
    e = final_tv(res_blk);
    if (n_blk != nblk_cur)          fail("n_blk", nblk_cur, n_blk);
    if (res_blk != blk_in_img)      fail("block order", blk_in_img, res_blk);
    if (res_defect != (e != -1))    fail($sformatf("block %0d defect", res_blk), e != -1, res_defect);
    if (res_o2_valid != (e != -1))  fail($sformatf("block %0d res_o2_valid", res_blk), e != -1, res_o2_valid);
    if (e != -1 && res_class != 3'(e)) fail($sformatf("block %0d class", res_blk), e, res_class);
    n_def += res_defect;
    n_blk_seen++;
    blk_in_img++;
  end

  task automatic run_set(input int s, input int n, input int w, input int h, input int nb);
    set = s; nblk_cur = nb;
    for (img = 0; img < n; img++) begin
      blk_in_img = 0;
      @(negedge clk) begin img_w = w; img_h = h; start = 1'b1; end
      @(negedge clk) begin start = 1'b0; img_w = '0; img_h = '0; end  //clear the ports after start, the DUT must have latched them
      @(posedge done);
      @(negedge clk);
      if (blk_in_img != nb) fail("blocks in image", nb, blk_in_img);
      $display("  %s image %0d (%0dx%0d, %0d blocks) done, t = %0t", (s == 0) ? PFX_A : PFX_B, img, w, h, nb, $time);
    end
  endtask

  initial begin
    if (N_A > 0) begin
      $readmemh({DIR, PFX_A, ".mem"}, mem_a);
      $readmemh({DIR, PFX_A, "_feat.mem"}, feat_a);
      $readmemh({DIR, PFX_A, "_final.mem"}, final_a);
      if ($isunknown(mem_a[0]) || $isunknown(feat_a[0]) || $isunknown(final_a[0])) begin
        $display("ERROR: missing file %s%s*.mem", DIR, PFX_A); $finish;
      end
    end
    if (N_B > 0) begin
      $readmemh({DIR, PFX_B, ".mem"}, mem_b);
      $readmemh({DIR, PFX_B, "_feat.mem"}, feat_b);
      $readmemh({DIR, PFX_B, "_final.mem"}, final_b);
      if ($isunknown(mem_b[0]) || $isunknown(feat_b[0]) || $isunknown(final_b[0])) begin
        $display("ERROR: missing file %s%s*.mem", DIR, PFX_B); $finish;
      end
    end
    $display("tb_defect_top: DUT up to %0dx%0d, runtime size, set A %0d images %0dx%0d, set B %0d images %0dx%0d",
             MAX_W, MAX_H, N_A, W_A, H_A, N_B, W_B, H_B);
    repeat (3) @(posedge clk);
    rst_n = 1'b1;
    if (N_A > 0) run_set(0, N_A, W_A, H_A, NBLK_A);
    if (N_B > 0) run_set(1, N_B, W_B, H_B, NBLK_B);
    if (n_feat != n_blk_seen || n_blk_seen != N_A * NBLK_A + N_B * NBLK_B)
      fail("total blocks", N_A * NBLK_A + N_B * NBLK_B, n_blk_seen);
    $display("PASS %0d images %0dx%0d + %0d images %0dx%0d (%0d blocks) on one DUT: features and results match golden (%0d defective blocks)",
             N_A, W_A, H_A, N_B, W_B, H_B, n_blk_seen, n_def);
    $finish;
  end
endmodule

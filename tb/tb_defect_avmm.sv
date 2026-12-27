module tb_defect_avmm;
  import mlp_q_pkg::*;

  parameter string DIR    = "../mem/";
  parameter int    MAX_W  = 640;
  parameter int    MAX_H  = 480;
  parameter int    NP     = 1;
  parameter int    T1_ALT = -1495;  //threshold of the economic layer
  parameter string PFX_A  = "tv_img";
  parameter int    N_A    = 4;  //images to run
  parameter int    F_A    = 20;  //images in the file
  parameter int    W_A    = 200;
  parameter int    H_A    = 200;
  parameter string PFX_B  = "tv_any";
  parameter int    N_B    = 1;
  parameter int    F_B    = 3;
  parameter int    W_B    = 520;
  parameter int    H_B    = 310;

  localparam int NPIX_A = W_A * H_A, NBLK_A = ((W_A + 49) / 50) * ((H_A + 49) / 50);
  localparam int NPIX_B = W_B * H_B, NBLK_B = ((W_B + 49) / 50) * ((H_B + 49) / 50);
  localparam logic [17:0] REG = 18'h20000, RES = 18'h20800;

  logic [7:0]        mem_a   [F_A*NPIX_A];
  logic signed [3:0] final_a [F_A*NBLK_A];
  logic [7:0]        mem_b   [F_B*NPIX_B];
  logic signed [3:0] final_b [F_B*NBLK_B];

  logic clk = 1'b0, rst_n = 1'b0;
  always #5 clk = ~clk;

  logic [17:0] avs_address = '0;
  logic        avs_write = 1'b0, avs_read = 1'b0;
  logic [31:0] avs_writedata = '0;
  logic [3:0]  avs_byteenable = 4'hF;
  logic [31:0] avs_readdata;
  logic        avs_readdatavalid, irq;

  defect_avmm #(.MEM_DIR(DIR), .MAX_W(MAX_W), .MAX_H(MAX_H), .NP(NP)) dut (.*);

  //Avalon-MM write / read
  task automatic wr(input logic [17:0] a, input logic [31:0] d);
    @(negedge clk); avs_address = a; avs_writedata = d; avs_write = 1'b1;
    @(negedge clk); avs_write = 1'b0;
  endtask
  task automatic rd(input logic [17:0] a, output logic [31:0] d);
    @(negedge clk); avs_address = a; avs_read = 1'b1;
    @(negedge clk); avs_read = 1'b0;
    while (!avs_readdatavalid) @(posedge clk);
    #1 d = avs_readdata;
  endtask

  int n_err = 0;
  task automatic fail(input string what, input longint e, input longint g);
    n_err++;
    $display("ERROR %s | expected %0d, got %0d", what, e, g);
    $finish;
  endtask

  logic signed [31:0] o1_ref [256];
  logic [2:0]         cls_ref [256];
  logic               def_ref [256];

  task automatic run_img(input int s, input int im, input int w, input int h, input int nb);
    logic [31:0] d, st, nblk, cyc, ndef, ndef1;
    int base, npix;
    string nm;
    nm = (s == 0) ? PFX_A : PFX_B;
    npix = w * h;
    //write the image, 4 pixels per word
    for (int wd = 0; wd < (npix + 3) / 4; wd++) begin
      logic [31:0] v;
      v = '0;
      for (int b = 0; b < 4; b++)
        if (wd * 4 + b < npix)
          v[8*b +: 8] = (s == 0) ? mem_a[im * NPIX_A + wd * 4 + b] : mem_b[im * NPIX_B + wd * 4 + b];
      wr(wd, v);
    end
    wr(REG + 2, w);
    wr(REG + 3, h);
    //run 1: T1 = 1 against golden, run 2: T1_ALT against run 1
    for (int pass = 0; pass < 2; pass++) begin
      int t1v;
      t1v = (pass == 0) ? 1 : T1_ALT;
      wr(REG + 4, t1v);
      wr(REG + 0, 32'h3);  //start and irq_en
      do rd(REG + 1, st); while (!st[1]);
      if (!irq) fail("irq on done", 1, irq);
      rd(REG + 5, nblk); rd(REG + 6, cyc); rd(REG + 7, ndef);
      if (nblk != nb) fail($sformatf("%s image %0d N_BLK", nm, im), nb, nblk);
      for (int b = 0; b < nb; b++) begin
        logic [31:0] w0, o1;
        int e;
        rd(RES + 8*b, w0);
        rd(RES + 8*b + 1, o1);
        e = (s == 0) ? int'(final_a[im * NBLK_A + b]) : int'(final_b[im * NBLK_B + b]);
        if (pass == 0) begin
          if (w0[0] != (e != -1)) fail($sformatf("%s image %0d block %0d defect (T1=1)", nm, im, b), e != -1, w0[0]);
          if (w0[4] != (e != -1)) fail($sformatf("%s image %0d block %0d o2_valid (T1=1)", nm, im, b), e != -1, w0[4]);
          if (e != -1 && w0[3:1] != e) fail($sformatf("%s image %0d block %0d class", nm, im, b), e, w0[3:1]);
          o1_ref[b] = o1; cls_ref[b] = w0[3:1]; def_ref[b] = w0[0];
        end else begin
          if ($signed(o1) != o1_ref[b]) fail($sformatf("%s image %0d block %0d o1 changed with T1", nm, im, b), o1_ref[b], o1);
          if (w0[0] != ($signed(o1) >= T1_ALT)) fail($sformatf("%s image %0d block %0d defect != (o1 >= T1)", nm, im, b),
                                                     $signed(o1) >= T1_ALT, w0[0]);
          if (def_ref[b] && (!w0[0] || w0[3:1] != cls_ref[b])) fail($sformatf("%s image %0d block %0d class changed", nm, im, b),
                                                                    cls_ref[b], w0[3:1]);
        end
      end
      if (pass == 0) ndef1 = ndef;
      else if (ndef < ndef1) fail("N_DEF at the lower T1 must be >= N_DEF at T1 = 1", ndef1, ndef);
      $display("  %s image %0d (%0dx%0d): T1 = %0d -> N_BLK %0d, N_DEF %0d, CYCLES %0d", nm, im, w, h, t1v, nblk, ndef, cyc);
    end
  endtask

  initial begin
    logic [31:0] id, cfg;
    $readmemh({DIR, PFX_A, ".mem"}, mem_a);
    $readmemh({DIR, PFX_A, "_final.mem"}, final_a);
    $readmemh({DIR, PFX_B, ".mem"}, mem_b);
    $readmemh({DIR, PFX_B, "_final.mem"}, final_b);
    if ($isunknown(mem_a[0]) || $isunknown(final_a[0]) || $isunknown(mem_b[0]) || $isunknown(final_b[0])) begin
      $display("ERROR: missing vector files in %s", DIR); $finish;
    end
    repeat (3) @(posedge clk);
    rst_n = 1'b1;
    rd(REG + 8, id); rd(REG + 9, cfg);
    if (id != 32'h44463241) fail("ID", 32'h44463241, id);
    $display("tb_defect_avmm: ID %h, NP %0d, MAX %0dx%0d", id, cfg[7:0], cfg[19:8], cfg[31:20]);
    for (int i = 0; i < N_A; i++) run_img(0, i, W_A, H_A, NBLK_A);
    for (int i = 0; i < N_B; i++) run_img(1, i, W_B, H_B, NBLK_B);
    $display("PASS defect_avmm: %0d images %0dx%0d + %0d images %0dx%0d over Avalon-MM, T1 = 1 matches golden, T1 = %0d consistent",
             N_A, W_A, H_A, N_B, W_B, H_B, T1_ALT);
    $finish;
  end
endmodule

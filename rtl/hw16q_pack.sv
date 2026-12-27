module hw16q_pack (
  input  logic        [19:0]  s1,
  input  logic        [25:0]  a2,
  input  logic signed [32:0]  a3,
  input  logic        [39:0]  a4,
  input  logic        [11:0]  lbp [10],
  input  logic        [19:0]  gx,
  input  logic        [19:0]  gy,
  output logic signed [mlp_q_pkg::X_TV_W-1:0] x [mlp_q_pkg::N_IN]
);
  import mlp_q_pkg::*;

  localparam int VW = 40;  //widest input (A4)

  //log2 approximation: leading one position plus the next LOD_FB bits, lod(0) = 0
  function automatic int lod(input logic [VW-1:0] v);
    int e;
    logic [VW-1:0] t;
    e = 0;
    for (int b = 0; b < VW; b++) if (v[b]) e = b;
    if (v == '0) return 0;
    if (e >= LOD_FB) t = v >> (e - LOD_FB);
    else             t = v << (LOD_FB - e);
    return (e << LOD_FB) | (t & ((1 << LOD_FB) - 1));
  endfunction

  logic [32:0] a3_abs;
  always_comb begin
    a3_abs = a3[32] ? -a3 : a3;
    x[0]  = s1;
    x[1]  = lod(a2);
    x[2]  = a3[32] ? -lod(a3_abs) : lod(a3_abs);
    x[3]  = lod(a4);
    for (int i = 0; i < 10; i++) x[4 + i] = lbp[i];
    x[14] = lod(gx);
    x[15] = lod(gy);
  end
endmodule

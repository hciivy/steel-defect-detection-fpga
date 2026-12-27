module hw16q_feat #(
  parameter int MAX_W = 640,
  parameter int MAX_H = 480,
  parameter int BLK   = 50,  //keep 50, the weights assume 2500 pixels
  parameter int MAX_NBX = (MAX_W + BLK - 1) / BLK,
  parameter int MAX_NBY = (MAX_H + BLK - 1) / BLK,
  parameter int BLKW  = $clog2(MAX_NBX * MAX_NBY),
  parameter int ADDRW = $clog2(MAX_W * MAX_H),
  parameter int DIMW  = $clog2(((MAX_W > MAX_H) ? MAX_W : MAX_H) + 1)
)(
  input  logic               clk,
  input  logic               rst_n,
  input  logic               start,
  input  logic [DIMW-1:0]    img_w,  //latched on start, BLK..MAX_W
  input  logic [DIMW-1:0]    img_h,  //latched on start, BLK..MAX_H
  output logic [BLKW:0]      n_blk,  //number of blocks in the image
  output logic               busy,
  output logic               done,
  //image memory read, 1 cycle latency
  output logic [ADDRW-1:0]   rd_addr,
  input  logic [7:0]         rd_data,
  //16 integer sums per block
  output logic               out_valid,
  input  logic               out_ready,
  output logic [BLKW-1:0]   out_blk,
  output logic        [19:0] s1,
  output logic        [25:0] a2,
  output logic signed [32:0] a3,
  output logic        [39:0] a4,
  output logic        [19:0] gx,
  output logic        [19:0] gy,
  output logic        [11:0] lbp [10]
);
  localparam int MU_M  = 429497;
  localparam logic [DIMW-1:0] BLK_V = BLK;
  localparam int MU_SH = 30;

  //8 LBP neighbors (dy, dx)
  localparam int NDY [8] = '{ 0, -1, -1, -1,  0,  1,  1,  1};
  localparam int NDX [8] = '{ 1,  1,  0, -1, -1, -1,  0,  1};

  typedef enum logic [2:0] {S_IDLE, S_INIT, S_P1, S_MU, S_P2_RD, S_P2_ACC, S_OUT} state_t;
  state_t st;

  logic [BLKW-1:0] blk;
  logic [BLKW-1:0] bx, by;  //block position in the grid
  logic [DIMW-1:0] ox, oy;  //bx*BLK, by*BLK
  logic [DIMW-1:0] br, bc;  //top left corner of the block
  logic [DIMW-1:0] w_r, h_r;
  logic [BLKW-1:0] nbx, nby;
  logic [DIMW-1:0] rem_w, rem_h;
  logic [5:0]  pr, pc;  //pixel position inside the block
  logic [3:0]  rd_cnt;
  logic        p1_cap;
  logic [7:0]  pix [9];  //0 = center, 1+k = neighbor k
  logic [7:0]  mu;

  logic        [19:0] s1_acc, gx_acc, gy_acc;
  logic        [25:0] a2_acc;
  logic signed [32:0] a3_acc;
  logic        [39:0] a4_acc;
  logic        [11:0] lbp_acc [10];

  logic [DIMW-1:0]  wm1, hm2;
  //addresses of the 3 rows and 3 columns around the pixel, updated by adders only
  logic [DIMW-1:0]  cur_r, cur_c, cm1, cp1;
  logic [ADDRW-1:0] b0, bm1, bp1;
  logic [ADDRW-1:0] blk_b0, blk_bm1, blk_bp1;
  //next block corner, precomputed by a 3 stage pipeline
  logic [DIMW-1:0]  nxt_br, nxt_bc;
  logic [ADDRW-1:0] nxt_b0, nxt_b0_q, nxt_bm1, nxt_bp1;
  logic             nxt_r0;
  logic [ADDRW-1:0] w_ext, col_ext;
  logic [ADDRW-1:0] row_sel;
  logic [DIMW-1:0]  col_sel;
  logic [2*DIMW-1:0] nxt_mul_f;
  logic [ADDRW-1:0] nxt_mul;
  assign w_ext     = w_r;
  assign col_ext   = col_sel;
  assign nxt_mul_f = nxt_br * w_r;
  assign nxt_mul   = nxt_mul_f[ADDRW-1:0];

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      nxt_br <= '0; nxt_bc <= '0; nxt_b0 <= '0; nxt_b0_q <= '0; nxt_bm1 <= '0; nxt_bp1 <= '0;
      nxt_r0 <= 1'b1;
    end else begin
      //last block of a row or column is shifted back inside the image
      if (bx == nbx - 1) begin
        nxt_bc <= '0;
        nxt_br <= (oy + BLK_V > h_r - BLK_V) ? h_r - BLK_V : oy + BLK_V;
      end else begin
        nxt_bc <= (ox + BLK_V > w_r - BLK_V) ? w_r - BLK_V : ox + BLK_V;
        nxt_br <= (oy > h_r - BLK_V) ? h_r - BLK_V : oy;
      end
      nxt_b0 <= nxt_mul;
      nxt_r0 <= (nxt_br == 0);
      nxt_b0_q <= nxt_b0;
      nxt_bm1  <= nxt_r0 ? nxt_b0 : nxt_b0 - w_ext;
      nxt_bp1  <= nxt_b0 + w_ext;
    end
  end

  int k_n;
  always_comb begin
    row_sel = b0; col_sel = cur_c; k_n = 0;
    if (st == S_P2_RD && rd_cnt != 0) begin
      k_n = int'(rd_cnt) - 1;
      for (int k = 0; k < 8; k++) if (k_n == k) begin
        row_sel = (NDY[k] < 0) ? bm1 : (NDY[k] > 0) ? bp1 : b0;
        col_sel = (NDX[k] < 0) ? cm1 : (NDX[k] > 0) ? cp1 : cur_c;
      end
    end
  end

  always_comb begin
    rd_addr = '0;
    if (st == S_P1 || (st == S_P2_RD && rd_cnt < 9))
      rd_addr = row_sel + col_ext;
  end

  assign n_blk = nbx * nby;

  //uniform LBP: up to 2 transitions gives bin = number of ones, otherwise bin 9
  function automatic logic [3:0] lbp_bin(input logic [7:0] code);
    int ones, trans;
    ones = 0; trans = 0;
    for (int i = 0; i < 8; i++) begin
      ones  += code[i];
      trans += (code[i] != code[(i + 1) % 8]);
    end
    return (trans <= 2) ? 4'(ones) : 4'd9;
  endfunction

  logic signed [8:0]  d;  //d = x - mu
  logic signed [17:0] d2;  //d^2
  logic signed [26:0] d3;  //d^3
  logic        [33:0] d4;  //d^4
  logic        [7:0]  code;
  logic        [8:0]  adx, ady;
  always_comb begin
    for (int k = 0; k < 8; k++) code[k] = (pix[1 + k] >= pix[0]);
    adx = (pix[1] >= pix[0]) ? pix[1] - pix[0] : pix[0] - pix[1];
    ady = (pix[7] >= pix[0]) ? pix[7] - pix[0] : pix[0] - pix[7];
  end

  //mu = round(S1 / 2500), multiply and shift instead of a divider
  logic [MU_SH+8:0] mu_calc;
  assign mu_calc = s1_acc * 19'd429497 + (1 << (MU_SH - 1));

  logic last_pix;
  assign last_pix = (pr == BLK - 1) && (pc == BLK - 1);

  assign busy = (st != S_IDLE);

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      st <= S_IDLE; done <= 1'b0; out_valid <= 1'b0;
      blk <= '0; bx <= '0; by <= '0; pr <= '0; pc <= '0; rd_cnt <= '0; p1_cap <= 1'b0; mu <= '0;
      ox <= '0; oy <= '0; w_r <= BLK_V; h_r <= BLK_V; nbx <= '0; nby <= '0; rem_w <= '0; rem_h <= '0;
      wm1 <= '0; hm2 <= '0; br <= '0; bc <= '0; cur_r <= '0; cur_c <= '0; cm1 <= '0; cp1 <= '0;
      b0 <= '0; bm1 <= '0; bp1 <= '0; blk_b0 <= '0; blk_bm1 <= '0; blk_bp1 <= '0;
      s1_acc <= '0; a2_acc <= '0; a3_acc <= '0; a4_acc <= '0; gx_acc <= '0; gy_acc <= '0;
      for (int i = 0; i < 10; i++) lbp_acc[i] <= '0;
      for (int i = 0; i < 9; i++) pix[i] <= '0;
      d <= '0; d2 <= '0; d3 <= '0; d4 <= '0;
    end else begin
      done <= 1'b0;
      case (st)
        S_IDLE: if (start) begin
          w_r <= img_w; h_r <= img_h; wm1 <= img_w - 1'b1; hm2 <= img_h - 2'd2;
          rem_w <= img_w; rem_h <= img_h; nbx <= '0; nby <= '0;
          st <= S_INIT;
        end

        //count blocks per axis by repeated subtraction
        S_INIT: begin
          if (rem_w != 0) begin nbx <= nbx + 1'b1; rem_w <= (rem_w > BLK) ? rem_w - BLK : '0; end
          if (rem_h != 0) begin nby <= nby + 1'b1; rem_h <= (rem_h > BLK) ? rem_h - BLK : '0; end
          if (rem_w == 0 && rem_h == 0) begin
            blk <= '0; bx <= '0; by <= '0; ox <= '0; oy <= '0; pr <= '0; pc <= '0;
            br <= '0; bc <= '0;
            blk_b0 <= '0; blk_bm1 <= '0; blk_bp1 <= w_ext;
            cur_r <= '0; b0 <= '0; bm1 <= '0; bp1 <= w_ext;
            cur_c <= '0; cm1 <= '0; cp1 <= 1;
            s1_acc <= '0; p1_cap <= 1'b0;
            st <= S_P1;
          end
        end

        //scan 1: accumulate S1
        S_P1: begin
          if (p1_cap) s1_acc <= s1_acc + rd_data;
          p1_cap <= 1'b1;
          if (last_pix) st <= S_MU;
          else if (pc == BLK - 1) begin
            pc <= '0; pr <= pr + 1'b1;
            cur_c <= bc; cm1 <= (bc == 0) ? '0 : bc - 1'b1; cp1 <= bc + 1'b1;
            cur_r <= cur_r + 1'b1; bm1 <= b0; b0 <= bp1;
            bp1 <= (cur_r == hm2) ? bp1 : bp1 + w_ext;  //hold at the bottom edge
          end else begin
            pc <= pc + 1'b1;
            cm1 <= cur_c; cur_c <= cp1; cp1 <= (cp1 == wm1) ? cp1 : cp1 + 1'b1;
          end
        end

        //add the last pixel, then compute mu
        S_MU: begin
          if (p1_cap) begin
            s1_acc <= s1_acc + rd_data;
            p1_cap <= 1'b0;
          end else begin
            mu <= mu_calc[MU_SH +: 8];
            pr <= '0; pc <= '0; rd_cnt <= '0;
            cur_r <= br; b0 <= blk_b0; bm1 <= blk_bm1; bp1 <= blk_bp1;
            cur_c <= bc; cm1 <= (bc == 0) ? '0 : bc - 1'b1; cp1 <= bc + 1'b1;
            a2_acc <= '0; a3_acc <= '0; a4_acc <= '0; gx_acc <= '0; gy_acc <= '0;
            for (int i = 0; i < 10; i++) lbp_acc[i] <= '0;
            st <= S_P2_RD;
          end
        end

        //scan 2: read the center and 8 neighbors
        S_P2_RD: begin
          if (rd_cnt >= 1) pix[rd_cnt - 1] <= rd_data;
          if (rd_cnt == 2) d  <= $signed({1'b0, pix[0]}) - $signed({1'b0, mu});
          if (rd_cnt == 3) d2 <= d * d;
          if (rd_cnt == 4) begin
            d3 <= d2 * d;
            d4 <= d2 * d2;
          end
          if (rd_cnt == 9) st <= S_P2_ACC;
          else rd_cnt <= rd_cnt + 1'b1;
        end

        //accumulate moments, gradients and LBP
        S_P2_ACC: begin
          a2_acc <= a2_acc + d2;
          a3_acc <= a3_acc + d3;
          a4_acc <= a4_acc + d4;
          if (pc != BLK - 1) gx_acc <= gx_acc + adx;
          if (pr != BLK - 1) gy_acc <= gy_acc + ady;
          lbp_acc[lbp_bin(code)] <= lbp_acc[lbp_bin(code)] + 1'b1;
          rd_cnt <= '0;
          if (last_pix) st <= S_OUT;
          else begin
            st <= S_P2_RD;
            if (pc == BLK - 1) begin
              pc <= '0; pr <= pr + 1'b1;
              cur_c <= bc; cm1 <= (bc == 0) ? '0 : bc - 1'b1; cp1 <= bc + 1'b1;
              cur_r <= cur_r + 1'b1; bm1 <= b0; b0 <= bp1;
              bp1 <= (cur_r == hm2) ? bp1 : bp1 + w_ext;
            end else begin
              pc <= pc + 1'b1;
              cm1 <= cur_c; cur_c <= cp1; cp1 <= (cp1 == wm1) ? cp1 : cp1 + 1'b1;
            end
          end
          if (last_pix) out_valid <= 1'b1;
        end

        //hand over the result, then load the next block corner
        S_OUT: if (out_ready) begin
          out_valid <= 1'b0;
          if (bx == nbx - 1 && by == nby - 1) begin
            done <= 1'b1;
            st   <= S_IDLE;
          end else begin
            blk <= blk + 1'b1;
            if (bx == nbx - 1) begin bx <= '0; ox <= '0; by <= by + 1'b1; oy <= oy + BLK_V; end
            else begin bx <= bx + 1'b1; ox <= ox + BLK_V; end
            br <= nxt_br; bc <= nxt_bc;
            blk_b0 <= nxt_b0_q; blk_bm1 <= nxt_bm1; blk_bp1 <= nxt_bp1;
            cur_r <= nxt_br; b0 <= nxt_b0_q; bm1 <= nxt_bm1; bp1 <= nxt_bp1;
            cur_c <= nxt_bc; cm1 <= (nxt_bc == 0) ? '0 : nxt_bc - 1'b1; cp1 <= nxt_bc + 1'b1;
            pr <= '0; pc <= '0; s1_acc <= '0; p1_cap <= 1'b0;
            st <= S_P1;
          end
        end

        default: st <= S_IDLE;
      endcase
    end
  end

  assign out_blk = blk;
  assign s1 = s1_acc;
  assign a2 = a2_acc;
  assign a3 = a3_acc;
  assign a4 = a4_acc;
  assign gx = gx_acc;
  assign gy = gy_acc;
  always_comb for (int i = 0; i < 10; i++) lbp[i] = lbp_acc[i];

endmodule

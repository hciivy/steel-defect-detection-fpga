module classifier_seq #(
  parameter string MEM_DIR = "../mem/",
  parameter bit    DEBUG   = 1'b1,
  parameter int    BLKW    = 4,
  parameter int    NP      = 1  //parallel MAC lanes: 1, 2, 4, 8, 16
)(
  input  logic clk,
  input  logic rst_n,
  input  logic signed [31:0]                           t1,  //block is defective when o1 >= t1
  input  logic                                         in_valid,
  output logic                                         in_ready,
  input  logic signed [mlp_q_pkg::X_TV_W-1:0]          in_x [mlp_q_pkg::N_IN],
  input  logic [BLKW-1:0]                              in_blk,
  output logic                                         out_valid,
  input  logic                                         out_ready,
  output logic [BLKW-1:0]                              out_blk,
  output logic                                         out_defect,
  output logic [2:0]                                   out_class,
  output logic signed [mlp_q_pkg::P1_ACC2_W-1:0]       out_o1,
  output logic signed [mlp_q_pkg::P2_ACC2_W-1:0]       out_o2 [mlp_q_pkg::P2_N_OUT],
  output logic                                         out_o2_valid,  //1 when Pass 2 has run
  //per hidden neuron debug
  output logic                                         dbg_valid,
  output logic                                         dbg_pass,
  output logic [3:0]                                   dbg_j,
  output logic signed [47:0]                           dbg_acc1,
  output logic [mlp_q_pkg::ABITS-1:0]                  dbg_h
);
  import mlp_q_pkg::*;

  localparam int ACCW = 48;
  localparam int K2   = P2_N_OUT;
  localparam int HMAX = (1 << ABITS) - 1;
  localparam logic [ABITS-1:0] HMAX_V = '1;
  localparam int G1   = N_HID / NP;
  localparam int GW   = (G1 > 1) ? $clog2(G1) + 1 : 1;
  localparam int LW   = (NP > 1) ? $clog2(NP) : 1;

  initial begin
    if (!(NP == 1 || NP == 2 || NP == 4 || NP == 8 || NP == 16))
      $fatal(1, "classifier_seq: invalid NP = %0d (1, 2, 4, 8, 16)", NP);
  end

  //weights and biases of both passes
  logic signed [WBITS-1:0]    p1_w1 [N_IN*N_HID];
  logic signed [WBITS-1:0]    p2_w1 [N_IN*N_HID];
  logic signed [WBITS-1:0]    p1_w2 [N_HID*P1_N_OUT];
  logic signed [WBITS-1:0]    p2_w2 [N_HID*K2];
  logic signed [P1_B1_W-1:0]  p1_b1 [N_HID];
  logic signed [P2_B1_W-1:0]  p2_b1 [N_HID];
  logic signed [P1_B2_W-1:0]  p1_b2 [P1_N_OUT];
  logic signed [P2_B2_W-1:0]  p2_b2 [K2];
  initial begin
    $readmemh({MEM_DIR, "p1_w1.mem"}, p1_w1);
    $readmemh({MEM_DIR, "p2_w1.mem"}, p2_w1);
    $readmemh({MEM_DIR, "p1_w2.mem"}, p1_w2);
    $readmemh({MEM_DIR, "p2_w2.mem"}, p2_w2);
    $readmemh({MEM_DIR, "p1_b1.mem"}, p1_b1);
    $readmemh({MEM_DIR, "p2_b1.mem"}, p2_b1);
    $readmemh({MEM_DIR, "p1_b2.mem"}, p1_b2);
    $readmemh({MEM_DIR, "p2_b2.mem"}, p2_b2);
  end

  typedef enum logic [2:0] {S_IDLE, S_L1, S_H, S_L2, S_O, S_DONE, S_OUT} state_t;
  state_t st;

  logic signed [X_TV_W-1:0] x_r [N_IN];
  logic [BLKW-1:0]          blk_r;
  logic                     pass;  //0 = Pass 1, 1 = Pass 2
  logic [4:0]               i_cnt;  //0..15 issue, 16..17 drain
  logic [GW-1:0]            g_cnt;  //neuron / output group
  logic [LW-1:0]            l_cnt;  //lane being written
  logic signed [ACCW-1:0]   acc [NP];
  logic [ABITS-1:0]         h_r [N_HID];
  logic signed [ACCW-1:0]   o_r [K2];
  logic signed [ACCW-1:0]   t1_x;

  assign t1_x = t1;

  function automatic int c_of(input logic p, input int i);
    return p ? P2_C[i] : P1_C[i];
  endfunction
  function automatic int lsh_of(input logic p, input int i);
    return p ? P2_LSH[i] : P1_LSH[i];
  endfunction

  int sh, kmax;
  always_comb begin
    sh   = pass ? P2_SH : P1_SH;
    kmax = pass ? K2 : P1_N_OUT;
  end

  int j_lane [NP];
  int j_cur;
  always_comb begin
    for (int l = 0; l < NP; l++) j_lane[l] = int'(g_cnt) * NP + l;
    j_cur = int'(g_cnt) * NP + int'(l_cnt);
  end

  localparam int XCW = 22;
  //stage 1: operand select
  logic signed [XCW-1:0]          xc;
  logic signed [WBITS-1:0]        w1v [NP], w2v [NP];
  logic signed [ACCW-1:0]         b1v [NP], b2v [NP];
  always_comb begin
    xc = x_r[i_cnt[3:0]] - c_of(pass, i_cnt[3:0]);
    for (int l = 0; l < NP; l++) begin : lane
      int jj, kk;
      jj = j_lane[l] % N_HID;
      kk = (j_lane[l] < kmax) ? j_lane[l] : 0;  //unused lanes read index 0
      w1v[l] = pass ? p2_w1[i_cnt[3:0]*N_HID + jj] : p1_w1[i_cnt[3:0]*N_HID + jj];
      w2v[l] = pass ? p2_w2[i_cnt[3:0]*K2 + kk]    : p1_w2[i_cnt[3:0]*P1_N_OUT + (pass ? kk : 0)];
      b1v[l] = pass ? p2_b1[jj] : p1_b1[jj];
      b2v[l] = pass ? p2_b2[kk] : p1_b2[0];
    end
  end

  localparam int OPW = XCW;
  logic signed [OPW-1:0]          op_a;
  logic signed [WBITS-1:0]        op_w [NP];
  logic [5:0]                     op_sh;
  logic                           v1, f1;
  logic signed [ACCW-1:0]         term_r [NP];
  logic                           v2, f2;
  logic signed [OPW+WBITS-1:0]    prod_s2 [NP];
  logic signed [ACCW-1:0]         term_s2 [NP];
  logic                           issue_l1, issue_l2;
  assign issue_l1 = (st == S_L1) && (i_cnt < N_IN);
  assign issue_l2 = (st == S_L2) && (i_cnt < N_HID);
  //stage 2: multiply and shift
  always_comb
    for (int l = 0; l < NP; l++) begin
      prod_s2[l] = op_a * op_w[l];
      term_s2[l] = prod_s2[l];
      term_s2[l] = term_s2[l] <<< op_sh;
    end

  //xc overflow check, simulation only
  `ifndef SYNTHESIS
  // synthesis translate_off
  always @(posedge clk) if (rst_n && issue_l1) begin
    longint xf;
    xf = longint'(x_r[i_cnt[3:0]]) - c_of(pass, i_cnt[3:0]);
    if (xf != longint'(xc)) $error("classifier_seq: xc overflows %0d bits (lane %0d, value %0d)", XCW, i_cnt, xf);
  end
  // synthesis translate_on
  `endif

  //ReLU, rounding, saturation
  function automatic logic [ABITS-1:0] relu_q(input logic signed [ACCW-1:0] a, input int s);
    logic signed [ACCW-1:0] r;
    r = (a < 0) ? '0 : a;
    if (s > 0) r = (r + (48'sd1 <<< (s - 1))) >>> s;
    return (r > HMAX) ? HMAX_V : r[ABITS-1:0];
  endfunction

  //running argmax in S_O, ties keep the lowest index
  logic [2:0]             best_k;
  logic signed [ACCW-1:0] best_v;
  logic signed [ACCW-1:0] acc_cur;
  assign acc_cur = acc[l_cnt];

  logic last_lane1, last_lane2;
  assign last_lane1 = (int'(l_cnt) == NP - 1);
  assign last_lane2 = (int'(l_cnt) == NP - 1) || (j_cur == kmax - 1);

  assign in_ready  = (st == S_IDLE);
  assign out_valid = (st == S_OUT);

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      st        <= S_IDLE;
      pass      <= 1'b0;
      i_cnt     <= '0;
      g_cnt     <= '0;
      l_cnt     <= '0;
      blk_r     <= '0;
      dbg_valid <= 1'b0;
      dbg_pass  <= 1'b0;
      dbg_j     <= '0;
      dbg_acc1  <= '0;
      dbg_h     <= '0;
      out_blk   <= '0;
      out_defect<= 1'b0;
      out_class <= '0;
      out_o1    <= '0;
      out_o2_valid <= 1'b0;
      best_k    <= '0;
      best_v    <= '0;
      op_a <= '0; op_sh <= '0; v1 <= 1'b0; f1 <= 1'b0; v2 <= 1'b0; f2 <= 1'b0;
      for (int l = 0; l < NP; l++) begin acc[l] <= '0; op_w[l] <= '0; term_r[l] <= '0; end
      for (int k = 0; k < K2; k++) begin o_r[k] <= '0; out_o2[k] <= '0; end
    end else begin
      dbg_valid <= 1'b0;

      v1 <= issue_l1 | issue_l2;
      f1 <= (i_cnt == 0);
      if (issue_l1) begin
        op_a  <= xc;
        op_sh <= lsh_of(pass, i_cnt[3:0]);
        for (int l = 0; l < NP; l++) op_w[l] <= w1v[l];
      end else if (issue_l2) begin
        op_a  <= $signed({1'b0, h_r[i_cnt[3:0]]});
        op_sh <= '0;
        for (int l = 0; l < NP; l++) op_w[l] <= w2v[l];
      end
      v2 <= v1;
      f2 <= f1;
      for (int l = 0; l < NP; l++) term_r[l] <= term_s2[l];
      //stage 3: accumulate, the first term also adds the bias
      if (v2)
        for (int l = 0; l < NP; l++)
          acc[l] <= (f2 ? ((st == S_L1) ? b1v[l] : b2v[l]) : acc[l]) + term_r[l];

      case (st)
        S_IDLE: if (in_valid) begin
          x_r   <= in_x;
          blk_r <= in_blk;
          pass  <= 1'b0;
          g_cnt <= '0;
          i_cnt <= '0;
          st    <= S_L1;
        end

        //layer 1
        S_L1: begin
          if (i_cnt == N_IN + 1) begin st <= S_H; l_cnt <= '0; end
          else i_cnt <= i_cnt + 1'b1;
        end

        //write h, 1 neuron per cycle
        S_H: begin
          h_r[j_cur] <= relu_q(acc_cur, sh);
          if (DEBUG) begin
            dbg_valid <= 1'b1;
            dbg_pass  <= pass;
            dbg_j     <= j_cur;
            dbg_acc1  <= acc_cur;
            dbg_h     <= relu_q(acc_cur, sh);
          end
          if (last_lane1) begin
            i_cnt <= '0;
            if (int'(g_cnt) == G1 - 1) begin g_cnt <= '0; st <= S_L2; end
            else begin g_cnt <= g_cnt + 1'b1; st <= S_L1; end
          end else l_cnt <= l_cnt + 1'b1;
        end

        //layer 2
        S_L2: begin
          if (i_cnt == N_HID + 1) begin st <= S_O; l_cnt <= '0; end
          else i_cnt <= i_cnt + 1'b1;
        end

        //write o and update the argmax
        S_O: begin
          o_r[j_cur] <= acc_cur;
          if (j_cur == 0 || acc_cur > best_v) begin
            best_k <= j_cur;
            best_v <= acc_cur;
          end
          if (last_lane2) begin
            i_cnt <= '0;
            if (j_cur == kmax - 1) st <= S_DONE;
            else begin g_cnt <= g_cnt + 1'b1; st <= S_L2; end
          end else l_cnt <= l_cnt + 1'b1;
        end

        S_DONE: begin
          if (!pass) begin
            out_o1 <= o_r[0][P1_ACC2_W-1:0];
            if (o_r[0] >= t1_x) begin  //gating: run Pass 2 only above the threshold
              pass  <= 1'b1;
              g_cnt <= '0;
              i_cnt <= '0;
              st    <= S_L1;
            end else begin
              out_defect   <= 1'b0;
              out_class    <= '0;
              out_o2_valid <= 1'b0;
              for (int k = 0; k < K2; k++) out_o2[k] <= '0;
              out_blk      <= blk_r;
              st           <= S_OUT;
            end
          end else begin
            out_defect   <= 1'b1;
            out_class    <= best_k;
            out_o2_valid <= 1'b1;
            for (int k = 0; k < K2; k++) out_o2[k] <= o_r[k][P2_ACC2_W-1:0];
            out_blk      <= blk_r;
            st           <= S_OUT;
          end
        end

        S_OUT: if (out_ready) st <= S_IDLE;

        default: st <= S_IDLE;
      endcase
    end
  end

endmodule

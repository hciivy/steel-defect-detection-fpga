package mlp_q_pkg;
  //lane order: S1, L_A2, L_A3, L_A4, LBP0, LBP1, LBP2, LBP3, LBP4, LBP5, LBP6, LBP7, LBP8, LBP9, L_GX, L_GY
  localparam int N_IN    = 16;
  localparam int N_HID   = 16;
  localparam int WBITS   = 8;
  localparam int ABITS   = 8;
  localparam int LOD_FB  = 4;
  localparam int X_W      [N_IN] = '{20, 9, 10, 10, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 9, 9};
  localparam bit X_SIGNED [N_IN] = '{0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  localparam int X_TV_W   = 21;  //width of one lane of x
  localparam int N_TV     = 5760;
  localparam int P1_N_OUT   = 1;
  localparam int P1_E       = 24;
  localparam int P1_SH      = 20;  //right shift after ReLU
  localparam int P1_E2      = 6;
  localparam int P1_B1_W    = 25;
  localparam int P1_B2_W    = 6;
  localparam int P1_ACC1_W  = 33;
  localparam int P1_ACC2_W  = 19;
  localparam int P1_LSH  [N_IN] = '{0, 12, 9, 11, 11, 10, 12, 11, 10, 10, 11, 11, 11, 9, 14, 13};  //left shift of the lane i product
  localparam int P1_C    [N_IN] = '{319114, 298, 37, 444, 121, 186, 144, 184, 235, 243, 228, 263, 242, 655, 217, 215};  //constant subtracted per lane
  localparam int P1_XC_W [N_IN] = '{20, 10, 11, 10, 13, 13, 13, 13, 13, 13, 13, 13, 13, 12, 9, 9};
  localparam int P2_N_OUT   = 6;
  localparam int P2_E       = 23;
  localparam int P2_SH      = 19;  //right shift after ReLU
  localparam int P2_E2      = 5;
  localparam int P2_B1_W    = 25;
  localparam int P2_B2_W    = 10;
  localparam int P2_ACC1_W  = 32;
  localparam int P2_ACC2_W  = 19;
  localparam int P2_LSH  [N_IN] = '{0, 12, 9, 11, 11, 10, 11, 10, 9, 10, 10, 11, 11, 9, 14, 13};  //left shift of the lane i product
  localparam int P2_C    [N_IN] = '{331804, 308, 5, 465, 120, 185, 149, 194, 260, 259, 226, 249, 219, 639, 220, 218};  //constant subtracted per lane
  localparam int P2_XC_W [N_IN] = '{20, 10, 11, 10, 13, 13, 13, 13, 13, 13, 13, 13, 13, 12, 9, 9};
endpackage

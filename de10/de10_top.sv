module de10_top (
  input  logic       CLOCK_50,
  input  logic [3:0] KEY,
  output logic [9:0] LEDR,
  output logic [6:0] HEX0, HEX1, HEX2, HEX3, HEX4, HEX5
);
  demo_sys u_sys (
    .clk_clk       (CLOCK_50),
    .reset_reset_n (KEY[0])  //press KEY0 to reset
  );

  logic [24:0] hb;
  always_ff @(posedge CLOCK_50) hb <= hb + 1'b1;

  assign LEDR[0]   = hb[24];  //blinks at about 1.5 Hz
  assign LEDR[8:1] = '0;
  assign LEDR[9]   = ~KEY[0];

  //shows "dA2", 0 = on
  assign HEX5 = 7'b0100001;
  assign HEX4 = 7'b0001000;
  assign HEX3 = 7'b0100100;
  assign HEX2 = 7'b1111111;
  assign HEX1 = 7'b1111111;
  assign HEX0 = 7'b1111111;
endmodule

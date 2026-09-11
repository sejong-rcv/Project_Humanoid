// 3D-ViTac: Learning Fine-Grained Manipulation with Visuo-Tactile Sensing
// Code by Binghao Huang
// Website: https://binghao-huang.github.io/3D-ViTac/
// Copyright (c) 2024 Binghao Huang
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.
//
// ---------------------------------------------------------------------------
// Modified: shunt-crosstalk correction support.
//
// Circuit model (per mux-selected sense line r, one drive line c at 5V, the
// other 31 drive lines actively 0V by the 74HC595s, 20k pull-down on A0):
//
//     V_rc  = 5 * G_rc / (G_pd + S_r)        S_r = sum of all 32 taxel
//     V_all = 5 * S_r  / (G_pd + S_r)              conductances on line r
//
// so   G_rc  = G_pd * V_rc / (5 - V_all)
//
// For every sense line we therefore read the 32 one-hot values as before AND
// one extra reading with ALL drive lines HIGH (oversampled). Everything is sent
// as 10-bit binary so the (5 - V_all) denominator keeps enough resolution.
//
// Frame format (little-endian uint16):
//   0xAA 0x55                                   header (never occurs in data:
//                                                high byte of any value <= 0x3F)
//   for each of ROW_COUNT sense lines:
//     COLUMN_COUNT x uint16  one-hot ADC (0..1023)
//     1            x uint16  SUM of ALL_HIGH_OVERSAMPLE readings (0..16368)
// ---------------------------------------------------------------------------
#define BAUD_RATE                 2000000
#define ROW_COUNT                 12 // 16   (mux sense lines, SR1..SR12)
#define COLUMN_COUNT              32 // 16   (shift-register drive lines, SC1..SC32)
#define PIN_ADC_INPUT             A0
#define PIN_SHIFT_REGISTER_DATA   2
#define PIN_SHIFT_REGISTER_CLOCK  3
#define PIN_MUX_CHANNEL_0         4
#define PIN_MUX_CHANNEL_1         5
#define PIN_MUX_CHANNEL_2         6
#define PIN_MUX_CHANNEL_3         7
#define PIN_MUX_INHIBIT_0         8
// #define PIN_MUX_INHIBIT_1         9
#define SET_SR_DATA_HIGH()        PORTD|=B00000100
#define SET_SR_DATA_LOW()         PORTD&=~B00000100
#define SET_SR_CLK_HIGH()         PORTD|=B00001000
#define SET_SR_CLK_LOW()          PORTD&=~B00001000
#define ROWS_PER_MUX              12 // 12
#define MUX_COUNT                 1
#define CHANNEL_PINS_PER_MUX      4

#define ALL_HIGH_OVERSAMPLE       16     // readings averaged for V_all (sum <= 16*1023 = 16368)
#define SETTLE_US                 5      // settle after mux / pattern change
#define FRAME_HEADER_0            0xAA
#define FRAME_HEADER_1            0x55

#ifndef cbi
#define cbi(sfr, bit) (_SFR_BYTE(sfr) &= ~_BV(bit))
#endif
#ifndef sbi
#define sbi(sfr, bit) (_SFR_BYTE(sfr) |= _BV(bit))
#endif
int current_enabled_mux = MUX_COUNT - 1;  //init to number of last mux so enabled mux increments to first mux on first scan.
void setup()
{
  Serial.begin(BAUD_RATE);
  pinMode(PIN_ADC_INPUT, INPUT);
  pinMode(PIN_SHIFT_REGISTER_DATA, OUTPUT);
  pinMode(PIN_SHIFT_REGISTER_CLOCK, OUTPUT);
  pinMode(PIN_MUX_CHANNEL_0, OUTPUT);
  pinMode(PIN_MUX_CHANNEL_1, OUTPUT);
  pinMode(PIN_MUX_CHANNEL_2, OUTPUT);
  pinMode(PIN_MUX_CHANNEL_3, OUTPUT);
  pinMode(PIN_MUX_INHIBIT_0, OUTPUT);
  // pinMode(PIN_MUX_INHIBIT_1, OUTPUT);
  // ADC prescaler. 32 (500 kHz) trades a little speed for accuracy.
  // Original was 16: sbi(ADPS2); cbi(ADPS1); cbi(ADPS0);
  sbi(ADCSRA,ADPS2);
  cbi(ADCSRA,ADPS1);
  sbi(ADCSRA,ADPS0);
  // Make sure the shift registers start all-LOW (storage register is one clock
  // behind the shift register because SRCLK and RCLK are tied together).
  shiftPattern(false, COLUMN_COUNT + 1);
}
void loop()
{
  Serial.write((byte) FRAME_HEADER_0);
  Serial.write((byte) FRAME_HEADER_1);
  for(int i = 0; i < ROW_COUNT; i ++)
  {
    setRow(i);
    delayMicroseconds(SETTLE_US);
    // --- one-hot scan: exactly one drive line HIGH, the rest LOW ---
    shiftColumn(true);
    shiftColumn(false);
    for(int j = 0; j < COLUMN_COUNT; j ++)
    {
      int raw_reading = analogRead(PIN_ADC_INPUT);
      shiftColumn(false);
      writeU16((unsigned int) raw_reading);
    }
    // Outputs are now all LOW again (the single 1 was shifted out).
    // --- reference read: ALL drive lines HIGH -> measures S_r loading ---
    shiftPattern(true, COLUMN_COUNT + 1);
    delayMicroseconds(SETTLE_US);
    unsigned int all_sum = 0;
    for(int k = 0; k < ALL_HIGH_OVERSAMPLE; k ++)
    {
      all_sum += analogRead(PIN_ADC_INPUT);
    }
    writeU16(all_sum);
    // back to all LOW for the next sense line
    shiftPattern(false, COLUMN_COUNT + 1);
  }
}
void writeU16(unsigned int v)
{
  Serial.write(lowByte(v));
  Serial.write(highByte(v));
}
void setRow(int row_number)
{
  if((row_number % ROWS_PER_MUX) == 0)
  {
    digitalWrite(PIN_MUX_INHIBIT_0 + current_enabled_mux, HIGH);
    current_enabled_mux ++;
    if(current_enabled_mux >= MUX_COUNT)
    {
      current_enabled_mux = 0;
    }
    digitalWrite(PIN_MUX_INHIBIT_0 + current_enabled_mux, LOW);
  }
  for(int i = 0; i < CHANNEL_PINS_PER_MUX; i ++)
  {
    if(bitRead(row_number, i))
    {
      digitalWrite(PIN_MUX_CHANNEL_0 + i, HIGH);
    }
    else
    {
      digitalWrite(PIN_MUX_CHANNEL_0 + i, LOW);
    }
  }
}
void shiftColumn(boolean is_first)
{
  if(is_first)
  {
    SET_SR_DATA_HIGH();
  }
  SET_SR_CLK_HIGH();
  SET_SR_CLK_LOW();
  if(is_first)
  {
    SET_SR_DATA_LOW();
  }
}
// Clock `count` bits of the same level into the chain. With SRCLK/RCLK tied,
// COLUMN_COUNT + 1 clocks are needed for all outputs to show the new level.
void shiftPattern(boolean level, int count)
{
  if(level)
  {
    SET_SR_DATA_HIGH();
  }
  else
  {
    SET_SR_DATA_LOW();
  }
  for(int k = 0; k < count; k ++)
  {
    SET_SR_CLK_HIGH();
    SET_SR_CLK_LOW();
  }
  SET_SR_DATA_LOW();
}

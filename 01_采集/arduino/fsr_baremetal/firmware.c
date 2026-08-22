/*
 * ForceBand FSR 裸机固件 (ATmega328P / Arduino Nano) — v2
 * ------------------------------------------------------------------
 * 纯寄存器操作，不依赖 Arduino core。用途：读 8 路模拟输入（A0-A7），
 * 通过串口输出 CSV。适配 FSR 力敏电阻 + 蓝色调理板（模拟输出）。
 *
 * v2 改动（2026-08-19）：
 *   1. Timer1 CTC 中断精确 10.000ms 节拍 → 稳定 100Hz
 *      （v1 用 _delay_ms(10)+ADC+打印 ≈13.3ms/行，实测仅 75Hz）
 *   2. ADC 切换通道后先 dummy 读一次 → 消除保持电容残留伪影
 *      （v1 中按住 A4 时 A5-A7 逐级复制 A4 的值）
 *
 * 串口: 250000 baud, 8N1  (16MHz 时钟下 UBRR=3 零误差)
 * 输出: t_ms,v0,v1,v2,v3,v4,v5,v6,v7  (100Hz, 每 10ms 一行)
 * ADC:  AVcc(5V) 参考, 10bit (0-1023), 128 分频
 */
#define F_CPU 16000000UL
#define BAUD  250000UL

#include <avr/io.h>
#include <avr/interrupt.h>

/* ---------- Timer1 节拍 ---------- */
static volatile uint8_t tick_flag = 0;

ISR(TIMER1_COMPA_vect) {
    tick_flag = 1;
}

/* ---------- UART ---------- */
static void uart_init(void) {
    uint16_t ubrr = (uint16_t)((F_CPU / 16UL / BAUD) - 1UL);
    UBRR0H = (uint8_t)(ubrr >> 8);
    UBRR0L = (uint8_t)(ubrr & 0xFF);
    UCSR0B = (1 << TXEN0);                    /* 只开发送 */
    UCSR0C = (1 << UCSZ01) | (1 << UCSZ00);   /* 8N1 */
}

static void uart_putc(char c) {
    while (!(UCSR0A & (1 << UDRE0))) { ; }
    UDR0 = c;
}

static void uart_puts(const char *s) {
    while (*s) uart_putc(*s++);
}

/* 无符号 16 位整数 → 十进制打印 */
static void uart_put_u16(uint16_t v) {
    char buf[6];
    char *p = buf + 5;
    *p = '\0';
    do {
        *--p = (char)('0' + (v % 10));
        v /= 10;
    } while (v);
    uart_puts(p);
}

/* 无符号 32 位整数 → 十进制打印 */
static void uart_put_u32(uint32_t v) {
    char buf[11];
    char *p = buf + 10;
    *p = '\0';
    do {
        *--p = (char)('0' + (v % 10));
        v /= 10;
    } while (v);
    uart_puts(p);
}

/* ---------- ADC ---------- */
/* 切换通道后 dummy 读一次（丢弃），让保持电容充分建立，再读真实值 */
static uint16_t adc_read(uint8_t ch) {
    ADMUX = (1 << REFS0) | (ch & 0x07);       /* AVcc 参考, 选通道 0-7 */

    /* dummy 转换（丢弃）：消除上一通道残留 */
    ADCSRA = (1 << ADEN) | (1 << ADSC)
           | (1 << ADPS2) | (1 << ADPS1) | (1 << ADPS0);
    while (ADCSRA & (1 << ADSC)) { ; }

    /* 真实转换 */
    ADCSRA |= (1 << ADSC);
    while (ADCSRA & (1 << ADSC)) { ; }
    return ADC;
}

/* ---------- main ---------- */
int main(void) {
    uint32_t tick = 0;
    uint16_t v[8];
    uint8_t i;

    uart_init();

    /* Timer1: CTC 模式, 64 分频, OCR1A=2499
     * 16MHz/64 = 250kHz, 2500 计数 = 10.000ms 精确中断 */
    TCCR1A = 0;
    TCCR1B = (1 << WGM12) | (1 << CS11) | (1 << CS10);
    OCR1A = 2499;
    TIMSK1 = (1 << OCIE1A);
    sei();

    /* 预热 ADC */
    (void)adc_read(0);

    uart_puts("# FSR 8ch v2 Timer1-100Hz A0-A7 @250000\r\n");

    for (;;) {
        while (!tick_flag) { ; }              /* 等 10ms 节拍 */
        tick_flag = 0;

        for (i = 0; i < 8; i++) {
            v[i] = adc_read(i);
        }
        uart_put_u32(tick * 10UL);            /* 毫秒 (每 10ms 一行) */
        for (i = 0; i < 8; i++) {
            uart_putc(',');
            uart_put_u16(v[i]);
        }
        uart_puts("\r\n");
        tick++;
    }
}

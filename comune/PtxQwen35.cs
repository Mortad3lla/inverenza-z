// PtxQwen35.cs — kernel PTX della GPU NVIDIA per GgufChat35GPU e GgufChatQwen4GPU (erano due copie identiche).
// GgufChatGPU e GgufChatQGPU hanno ancora la loro versione (kernel att e somma diversi): si uniscono dopo una prova sulla scheda vera.
using System.Text;

/// I due kernel in PTX.
///  mv_bf16: un warp (32 thread) per riga; ogni thread legge 2 pesi BF16 alla volta; somma finale con shfl.
///  mv_z:    un thread per riga; decodifica gli esponenti Huffman della SUA riga (tabella 65536 voci)
///           e moltiplica subito, senza mai scrivere i pesi decompressi.
///  Tutti e due calcolano 4 token per volta (blockIdx.y = gruppo di 4 token).
static class Ptx
{
    public static string Testo()
    {
        var s = new StringBuilder();
        s.Append(@"
.version 6.4
.target sm_61
.address_size 64

.shared .align 4 .b8 tabSh[8192];
.shared .align 16 .b8 attSh[4160];

.visible .entry mv_bf16(
	.param .u64 pW,
	.param .u64 pX,
	.param .u64 pY,
	.param .u32 pRighe,
	.param .u32 pCol
)
{
	.reg .pred %p<4>;
	.reg .b32 %r<32>;
	.reg .b64 %rd<16>;
	.reg .f32 %f<16>;

	ld.param.u64 %rd1, [pW];
	ld.param.u64 %rd2, [pX];
	ld.param.u64 %rd3, [pY];
	ld.param.u32 %r1, [pRighe];
	ld.param.u32 %r2, [pCol];
	cvta.to.global.u64 %rd1, %rd1;
	cvta.to.global.u64 %rd2, %rd2;
	cvta.to.global.u64 %rd3, %rd3;
	mov.u32 %r3, %tid.x;
	mov.u32 %r4, %ctaid.x;
	mov.u32 %r5, %ctaid.y;
	shr.u32 %r6, %r3, 5;
	and.b32 %r7, %r3, 31;
	shl.b32 %r8, %r4, 3;
	add.u32 %r8, %r8, %r6;
	setp.ge.u32 %p1, %r8, %r1;
	@%p1 bra BF_FINE;
	shr.u32 %r9, %r2, 1;
	mul.wide.u32 %rd4, %r8, %r2;
	shl.b64 %rd4, %rd4, 1;
	add.s64 %rd4, %rd1, %rd4;
	mul.wide.u32 %rd5, %r5, %r2;
	shl.b64 %rd5, %rd5, 4;
	add.s64 %rd5, %rd2, %rd5;
	mul.wide.u32 %rd6, %r2, 4;
	mov.f32 %f1, 0f00000000;
	mov.f32 %f2, 0f00000000;
	mov.f32 %f3, 0f00000000;
	mov.f32 %f4, 0f00000000;
	mov.u32 %r10, %r7;
BF_CICLO:
	setp.ge.u32 %p2, %r10, %r9;
	@%p2 bra BF_SOMMA;
	mul.wide.u32 %rd7, %r10, 4;
	add.s64 %rd7, %rd4, %rd7;
	ld.global.nc.u32 %r11, [%rd7];
	shl.b32 %r12, %r11, 16;
	and.b32 %r13, %r11, -65536;
	mov.b32 %f5, %r12;
	mov.b32 %f6, %r13;
	mul.wide.u32 %rd8, %r10, 8;
	add.s64 %rd8, %rd5, %rd8;
");
        for (int b = 0; b < 4; b++)
        {
            if (b > 0) s.Append("\tadd.s64 %rd8, %rd8, %rd6;\n");
            s.Append("\tld.global.nc.v2.f32 {%f7, %f8}, [%rd8];\n");
            s.Append($"\tfma.rn.f32 %f{b + 1}, %f5, %f7, %f{b + 1};\n");
            s.Append($"\tfma.rn.f32 %f{b + 1}, %f6, %f8, %f{b + 1};\n");
        }
        s.Append(@"	add.u32 %r10, %r10, 32;
	bra BF_CICLO;
BF_SOMMA:
");
        for (int b = 1; b <= 4; b++)
            foreach (int o in new[] { 16, 8, 4, 2, 1 })
                s.Append($"\tmov.b32 %r20, %f{b};\n\tshfl.sync.bfly.b32 %r21, %r20, {o}, 31, -1;\n\tmov.b32 %f9, %r21;\n\tadd.f32 %f{b}, %f{b}, %f9;\n");
        s.Append(@"	setp.ne.u32 %p3, %r7, 0;
	@%p3 bra BF_FINE;
	shl.b32 %r22, %r5, 2;
	mad.lo.u32 %r23, %r22, %r1, %r8;
	mul.wide.u32 %rd9, %r23, 4;
	add.s64 %rd9, %rd3, %rd9;
	mul.wide.u32 %rd10, %r1, 4;
	st.global.f32 [%rd9], %f1;
	add.s64 %rd9, %rd9, %rd10;
	st.global.f32 [%rd9], %f2;
	add.s64 %rd9, %rd9, %rd10;
	st.global.f32 [%rd9], %f3;
	add.s64 %rd9, %rd9, %rd10;
	st.global.f32 [%rd9], %f4;
BF_FINE:
	ret;
}

.visible .entry mv_z(
	.param .u64 zTab,
	.param .u64 zEx,
	.param .u64 zSm,
	.param .u64 zStart,
	.param .u64 zSplit,
	.param .u64 zAfter,
	.param .u64 zX,
	.param .u64 zY,
	.param .u32 zRighe,
	.param .u32 zCol
)
{
	.reg .pred %p<8>;
	.reg .b16 %h<4>;
	.reg .b32 %r<64>;
	.reg .b64 %rd<40>;
	.reg .f32 %f<40>;

	ld.param.u64 %rd1, [zTab];
	ld.param.u64 %rd2, [zEx];
	ld.param.u64 %rd3, [zSm];
	ld.param.u64 %rd4, [zStart];
	ld.param.u64 %rd5, [zSplit];
	ld.param.u64 %rd6, [zAfter];
	ld.param.u64 %rd7, [zX];
	ld.param.u64 %rd8, [zY];
	ld.param.u32 %r1, [zRighe];
	ld.param.u32 %r2, [zCol];
	cvta.to.global.u64 %rd1, %rd1;
	cvta.to.global.u64 %rd2, %rd2;
	cvta.to.global.u64 %rd3, %rd3;
	cvta.to.global.u64 %rd4, %rd4;
	cvta.to.global.u64 %rd5, %rd5;
	cvta.to.global.u64 %rd6, %rd6;
	cvta.to.global.u64 %rd7, %rd7;
	cvta.to.global.u64 %rd8, %rd8;
	mov.u32 %r3, %tid.x;
	mov.u32 %r4, %ctaid.x;
	mov.u32 %r5, %ctaid.y;
	mov.u32 %r6, %ntid.x;
	mad.lo.u32 %r7, %r4, %r6, %r3;
	setp.ge.u32 %p1, %r7, %r1;
	@%p1 bra Z_FINE;
	mul.wide.u32 %rd9, %r7, 8;
	add.s64 %rd10, %rd4, %rd9;
	ld.global.nc.u64 %rd11, [%rd10];
	add.s64 %rd10, %rd6, %rd9;
	ld.global.nc.u64 %rd12, [%rd10];
	mul.wide.u32 %rd9, %r7, 4;
	add.s64 %rd10, %rd5, %rd9;
	ld.global.nc.u32 %r8, [%rd10];
	mul.wide.u32 %rd13, %r7, %r2;
	add.s64 %rd13, %rd3, %rd13;
	mul.wide.u32 %rd14, %r5, %r2;
	shl.b64 %rd14, %rd14, 4;
	add.s64 %rd14, %rd7, %rd14;
	mul.wide.u32 %rd15, %r2, 4;
	mov.f32 %f1, 0f00000000;
	mov.f32 %f2, 0f00000000;
	mov.f32 %f3, 0f00000000;
	mov.f32 %f4, 0f00000000;
	mov.u32 %r9, 0;
Z_CICLO:
	setp.ge.u32 %p2, %r9, %r2;
	@%p2 bra Z_SCRIVI;
	setp.eq.u32 %p3, %r9, %r8;
	selp.b64 %rd11, %rd12, %rd11, %p3;
	cvt.u64.u32 %rd16, %r9;
	add.s64 %rd17, %rd13, %rd16;
	ld.global.nc.u32 %r10, [%rd17];
	shl.b64 %rd18, %rd16, 2;
	add.s64 %rd19, %rd14, %rd18;
	ld.global.nc.v4.f32 {%f10, %f11, %f12, %f13}, [%rd19];
	add.s64 %rd19, %rd19, %rd15;
	ld.global.nc.v4.f32 {%f14, %f15, %f16, %f17}, [%rd19];
	add.s64 %rd19, %rd19, %rd15;
	ld.global.nc.v4.f32 {%f18, %f19, %f20, %f21}, [%rd19];
	add.s64 %rd19, %rd19, %rd15;
	ld.global.nc.v4.f32 {%f22, %f23, %f24, %f25}, [%rd19];
");
        for (int j = 0; j < 4; j++)
        {
            s.Append($@"	shr.u64 %rd20, %rd11, 5;
	shl.b64 %rd20, %rd20, 2;
	add.s64 %rd20, %rd2, %rd20;
	ld.global.nc.u32 %r11, [%rd20];
	ld.global.nc.u32 %r12, [%rd20+4];
	prmt.b32 %r13, %r11, 0, 0x0123;
	prmt.b32 %r14, %r12, 0, 0x0123;
	cvt.u32.u64 %r15, %rd11;
	and.b32 %r15, %r15, 31;
	shf.l.clamp.b32 %r16, %r14, %r13, %r15;
	shr.u32 %r17, %r16, 16;
	mul.wide.u32 %rd21, %r17, 2;
	add.s64 %rd21, %rd1, %rd21;
	ld.global.nc.u16 %h1, [%rd21];
	cvt.u32.u16 %r18, %h1;
	and.b32 %r19, %r18, 255;
	shr.u32 %r20, %r18, 8;
	cvt.u64.u32 %rd22, %r19;
	add.s64 %rd11, %rd11, %rd22;
	bfe.u32 %r21, %r10, {8 * j}, 8;
	and.b32 %r22, %r21, 128;
	shl.b32 %r22, %r22, 24;
	shl.b32 %r23, %r20, 23;
	and.b32 %r24, %r21, 127;
	shl.b32 %r24, %r24, 16;
	or.b32 %r22, %r22, %r23;
	or.b32 %r22, %r22, %r24;
	mov.b32 %f5, %r22;
	fma.rn.f32 %f1, %f5, %f{10 + j}, %f1;
	fma.rn.f32 %f2, %f5, %f{14 + j}, %f2;
	fma.rn.f32 %f3, %f5, %f{18 + j}, %f3;
	fma.rn.f32 %f4, %f5, %f{22 + j}, %f4;
");
        }
        s.Append(@"	add.u32 %r9, %r9, 4;
	bra Z_CICLO;
Z_SCRIVI:
	shl.b32 %r30, %r5, 2;
	mad.lo.u32 %r31, %r30, %r1, %r7;
	mul.wide.u32 %rd23, %r31, 4;
	add.s64 %rd24, %rd8, %rd23;
	mul.wide.u32 %rd25, %r1, 4;
	st.global.f32 [%rd24], %f1;
	add.s64 %rd24, %rd24, %rd25;
	st.global.f32 [%rd24], %f2;
	add.s64 %rd24, %rd24, %rd25;
	st.global.f32 [%rd24], %f3;
	add.s64 %rd24, %rd24, %rd25;
	st.global.f32 [%rd24], %f4;
Z_FINE:
	ret;
}

.visible .entry mv_zw(
	.param .u64 wTab,
	.param .u64 wT12,
	.param .u64 wEw,
	.param .u64 wRowW,
	.param .u64 wSm,
	.param .u64 wX,
	.param .u64 wY,
	.param .u32 wRighe,
	.param .u32 wCol
)
{
	.reg .pred %p<16>;
	.reg .b16 %h<4>;
	.reg .b32 %r<80>;
	.reg .b64 %rd<48>;
	.reg .f32 %f<40>;

	ld.param.u64 %rd1, [wTab];
	ld.param.u64 %rd2, [wT12];
	ld.param.u64 %rd3, [wEw];
	ld.param.u64 %rd4, [wRowW];
	ld.param.u64 %rd5, [wSm];
	ld.param.u64 %rd6, [wX];
	ld.param.u64 %rd7, [wY];
	ld.param.u32 %r1, [wRighe];
	ld.param.u32 %r2, [wCol];
	cvta.to.global.u64 %rd1, %rd1;
	cvta.to.global.u64 %rd2, %rd2;
	cvta.to.global.u64 %rd3, %rd3;
	cvta.to.global.u64 %rd4, %rd4;
	cvta.to.global.u64 %rd5, %rd5;
	cvta.to.global.u64 %rd6, %rd6;
	cvta.to.global.u64 %rd7, %rd7;
	mov.u32 %r3, %tid.x;
	mov.u32 %r4, %ctaid.x;
	mov.u32 %r5, %ctaid.y;
	mov.u32 %r6, %ntid.x;
	mov.u32 %r7, %nctaid.x;
	mov.u32 %r8, tabSh;
	mov.u32 %r9, %r3;
W_TAB:
	setp.ge.u32 %p1, %r9, 4096;
	@%p1 bra W_TAB_FINE;
	mul.wide.u32 %rd8, %r9, 2;
	add.s64 %rd8, %rd2, %rd8;
	ld.global.nc.u16 %h1, [%rd8];
	shl.b32 %r10, %r9, 1;
	add.u32 %r10, %r8, %r10;
	st.shared.u16 [%r10], %h1;
	add.u32 %r9, %r9, %r6;
	bra W_TAB;
W_TAB_FINE:
	bar.sync 0;
	shr.u32 %r11, %r3, 5;
	and.b32 %r12, %r3, 31;
	shr.u32 %r13, %r6, 5;
	mad.lo.u32 %r14, %r4, %r13, %r11;
	mul.lo.u32 %r15, %r7, %r13;
	shr.u32 %r16, %r2, 2;
	mul.wide.u32 %rd9, %r5, %r2;
	shl.b64 %rd9, %rd9, 4;
	add.s64 %rd9, %rd6, %rd9;
	mul.wide.u32 %rd10, %r2, 4;
	mov.u32 %r60, 32;
W_RIGA:
	setp.ge.u32 %p2, %r14, %r1;
	@%p2 bra W_FINE;
	mul.wide.u32 %rd11, %r14, 4;
	add.s64 %rd11, %rd4, %rd11;
	ld.global.nc.u32 %r17, [%rd11];
	add.u32 %r17, %r17, %r12;
	mul.wide.u32 %rd12, %r17, 4;
	add.s64 %rd12, %rd3, %rd12;
	mul.wide.u32 %rd13, %r14, %r2;
	add.s64 %rd13, %rd5, %rd13;
	mov.u64 %rd14, 0;
	mov.u32 %r18, 0;
	mov.f32 %f1, 0f00000000;
	mov.f32 %f2, 0f00000000;
	mov.f32 %f3, 0f00000000;
	mov.f32 %f4, 0f00000000;
	mov.u32 %r19, %r12;
W_PAROLA:
	setp.ge.u32 %p3, %r19, %r16;
	@%p3 bra W_SOMMA;
	mul.wide.u32 %rd15, %r19, 4;
	add.s64 %rd16, %rd13, %rd15;
	ld.global.nc.u32 %r20, [%rd16];
	mul.wide.u32 %rd17, %r19, 16;
	add.s64 %rd18, %rd9, %rd17;
	ld.global.nc.v4.f32 {%f10, %f11, %f12, %f13}, [%rd18];
	add.s64 %rd18, %rd18, %rd10;
	ld.global.nc.v4.f32 {%f14, %f15, %f16, %f17}, [%rd18];
	add.s64 %rd18, %rd18, %rd10;
	ld.global.nc.v4.f32 {%f18, %f19, %f20, %f21}, [%rd18];
	add.s64 %rd18, %rd18, %rd10;
	ld.global.nc.v4.f32 {%f22, %f23, %f24, %f25}, [%rd18];
	setp.lt.u32 %p4, %r18, 16;
	@!%p4 bra W_P0;
	ld.global.nc.u32 %r21, [%rd12];
	add.s64 %rd12, %rd12, 128;
	cvt.u64.u32 %rd19, %r21;
	sub.u32 %r22, %r60, %r18;
	shl.b64 %rd19, %rd19, %r22;
	or.b64 %rd14, %rd14, %rd19;
	add.u32 %r18, %r18, 32;
W_P0:
	shr.b64 %rd20, %rd14, 52;
	cvt.u32.u64 %r23, %rd20;
	shl.b32 %r23, %r23, 1;
	add.u32 %r23, %r8, %r23;
	ld.shared.u16 %h2, [%r23];
	cvt.u32.u16 %r24, %h2;
	setp.ne.u32 %p5, %r24, 0;
	@%p5 bra W_Q0;
	shr.b64 %rd21, %rd14, 48;
	shl.b64 %rd21, %rd21, 1;
	add.s64 %rd21, %rd1, %rd21;
	ld.global.nc.u16 %h3, [%rd21];
	cvt.u32.u16 %r24, %h3;
W_Q0:
	and.b32 %r25, %r24, 255;
	shr.u32 %r26, %r24, 8;
	shl.b64 %rd14, %rd14, %r25;
	sub.u32 %r18, %r18, %r25;
	bfe.u32 %r27, %r20, 0, 8;
	and.b32 %r28, %r27, 128;
	shl.b32 %r28, %r28, 24;
	shl.b32 %r29, %r26, 23;
	and.b32 %r30, %r27, 127;
	shl.b32 %r30, %r30, 16;
	or.b32 %r28, %r28, %r29;
	or.b32 %r28, %r28, %r30;
	mov.b32 %f5, %r28;
	fma.rn.f32 %f1, %f5, %f10, %f1;
	fma.rn.f32 %f2, %f5, %f14, %f2;
	fma.rn.f32 %f3, %f5, %f18, %f3;
	fma.rn.f32 %f4, %f5, %f22, %f4;
	setp.lt.u32 %p4, %r18, 16;
	@!%p4 bra W_P1;
	ld.global.nc.u32 %r21, [%rd12];
	add.s64 %rd12, %rd12, 128;
	cvt.u64.u32 %rd19, %r21;
	sub.u32 %r22, %r60, %r18;
	shl.b64 %rd19, %rd19, %r22;
	or.b64 %rd14, %rd14, %rd19;
	add.u32 %r18, %r18, 32;
W_P1:
	shr.b64 %rd20, %rd14, 52;
	cvt.u32.u64 %r23, %rd20;
	shl.b32 %r23, %r23, 1;
	add.u32 %r23, %r8, %r23;
	ld.shared.u16 %h2, [%r23];
	cvt.u32.u16 %r24, %h2;
	setp.ne.u32 %p5, %r24, 0;
	@%p5 bra W_Q1;
	shr.b64 %rd21, %rd14, 48;
	shl.b64 %rd21, %rd21, 1;
	add.s64 %rd21, %rd1, %rd21;
	ld.global.nc.u16 %h3, [%rd21];
	cvt.u32.u16 %r24, %h3;
W_Q1:
	and.b32 %r25, %r24, 255;
	shr.u32 %r26, %r24, 8;
	shl.b64 %rd14, %rd14, %r25;
	sub.u32 %r18, %r18, %r25;
	bfe.u32 %r27, %r20, 8, 8;
	and.b32 %r28, %r27, 128;
	shl.b32 %r28, %r28, 24;
	shl.b32 %r29, %r26, 23;
	and.b32 %r30, %r27, 127;
	shl.b32 %r30, %r30, 16;
	or.b32 %r28, %r28, %r29;
	or.b32 %r28, %r28, %r30;
	mov.b32 %f5, %r28;
	fma.rn.f32 %f1, %f5, %f11, %f1;
	fma.rn.f32 %f2, %f5, %f15, %f2;
	fma.rn.f32 %f3, %f5, %f19, %f3;
	fma.rn.f32 %f4, %f5, %f23, %f4;
	setp.lt.u32 %p4, %r18, 16;
	@!%p4 bra W_P2;
	ld.global.nc.u32 %r21, [%rd12];
	add.s64 %rd12, %rd12, 128;
	cvt.u64.u32 %rd19, %r21;
	sub.u32 %r22, %r60, %r18;
	shl.b64 %rd19, %rd19, %r22;
	or.b64 %rd14, %rd14, %rd19;
	add.u32 %r18, %r18, 32;
W_P2:
	shr.b64 %rd20, %rd14, 52;
	cvt.u32.u64 %r23, %rd20;
	shl.b32 %r23, %r23, 1;
	add.u32 %r23, %r8, %r23;
	ld.shared.u16 %h2, [%r23];
	cvt.u32.u16 %r24, %h2;
	setp.ne.u32 %p5, %r24, 0;
	@%p5 bra W_Q2;
	shr.b64 %rd21, %rd14, 48;
	shl.b64 %rd21, %rd21, 1;
	add.s64 %rd21, %rd1, %rd21;
	ld.global.nc.u16 %h3, [%rd21];
	cvt.u32.u16 %r24, %h3;
W_Q2:
	and.b32 %r25, %r24, 255;
	shr.u32 %r26, %r24, 8;
	shl.b64 %rd14, %rd14, %r25;
	sub.u32 %r18, %r18, %r25;
	bfe.u32 %r27, %r20, 16, 8;
	and.b32 %r28, %r27, 128;
	shl.b32 %r28, %r28, 24;
	shl.b32 %r29, %r26, 23;
	and.b32 %r30, %r27, 127;
	shl.b32 %r30, %r30, 16;
	or.b32 %r28, %r28, %r29;
	or.b32 %r28, %r28, %r30;
	mov.b32 %f5, %r28;
	fma.rn.f32 %f1, %f5, %f12, %f1;
	fma.rn.f32 %f2, %f5, %f16, %f2;
	fma.rn.f32 %f3, %f5, %f20, %f3;
	fma.rn.f32 %f4, %f5, %f24, %f4;
	setp.lt.u32 %p4, %r18, 16;
	@!%p4 bra W_P3;
	ld.global.nc.u32 %r21, [%rd12];
	add.s64 %rd12, %rd12, 128;
	cvt.u64.u32 %rd19, %r21;
	sub.u32 %r22, %r60, %r18;
	shl.b64 %rd19, %rd19, %r22;
	or.b64 %rd14, %rd14, %rd19;
	add.u32 %r18, %r18, 32;
W_P3:
	shr.b64 %rd20, %rd14, 52;
	cvt.u32.u64 %r23, %rd20;
	shl.b32 %r23, %r23, 1;
	add.u32 %r23, %r8, %r23;
	ld.shared.u16 %h2, [%r23];
	cvt.u32.u16 %r24, %h2;
	setp.ne.u32 %p5, %r24, 0;
	@%p5 bra W_Q3;
	shr.b64 %rd21, %rd14, 48;
	shl.b64 %rd21, %rd21, 1;
	add.s64 %rd21, %rd1, %rd21;
	ld.global.nc.u16 %h3, [%rd21];
	cvt.u32.u16 %r24, %h3;
W_Q3:
	and.b32 %r25, %r24, 255;
	shr.u32 %r26, %r24, 8;
	shl.b64 %rd14, %rd14, %r25;
	sub.u32 %r18, %r18, %r25;
	bfe.u32 %r27, %r20, 24, 8;
	and.b32 %r28, %r27, 128;
	shl.b32 %r28, %r28, 24;
	shl.b32 %r29, %r26, 23;
	and.b32 %r30, %r27, 127;
	shl.b32 %r30, %r30, 16;
	or.b32 %r28, %r28, %r29;
	or.b32 %r28, %r28, %r30;
	mov.b32 %f5, %r28;
	fma.rn.f32 %f1, %f5, %f13, %f1;
	fma.rn.f32 %f2, %f5, %f17, %f2;
	fma.rn.f32 %f3, %f5, %f21, %f3;
	fma.rn.f32 %f4, %f5, %f25, %f4;
	add.u32 %r19, %r19, 32;
	bra W_PAROLA;
W_SOMMA:
	mov.b32 %r40, %f1;
	shfl.sync.bfly.b32 %r41, %r40, 16, 31, -1;
	mov.b32 %f9, %r41;
	add.f32 %f1, %f1, %f9;
	mov.b32 %r40, %f1;
	shfl.sync.bfly.b32 %r41, %r40, 8, 31, -1;
	mov.b32 %f9, %r41;
	add.f32 %f1, %f1, %f9;
	mov.b32 %r40, %f1;
	shfl.sync.bfly.b32 %r41, %r40, 4, 31, -1;
	mov.b32 %f9, %r41;
	add.f32 %f1, %f1, %f9;
	mov.b32 %r40, %f1;
	shfl.sync.bfly.b32 %r41, %r40, 2, 31, -1;
	mov.b32 %f9, %r41;
	add.f32 %f1, %f1, %f9;
	mov.b32 %r40, %f1;
	shfl.sync.bfly.b32 %r41, %r40, 1, 31, -1;
	mov.b32 %f9, %r41;
	add.f32 %f1, %f1, %f9;
	mov.b32 %r40, %f2;
	shfl.sync.bfly.b32 %r41, %r40, 16, 31, -1;
	mov.b32 %f9, %r41;
	add.f32 %f2, %f2, %f9;
	mov.b32 %r40, %f2;
	shfl.sync.bfly.b32 %r41, %r40, 8, 31, -1;
	mov.b32 %f9, %r41;
	add.f32 %f2, %f2, %f9;
	mov.b32 %r40, %f2;
	shfl.sync.bfly.b32 %r41, %r40, 4, 31, -1;
	mov.b32 %f9, %r41;
	add.f32 %f2, %f2, %f9;
	mov.b32 %r40, %f2;
	shfl.sync.bfly.b32 %r41, %r40, 2, 31, -1;
	mov.b32 %f9, %r41;
	add.f32 %f2, %f2, %f9;
	mov.b32 %r40, %f2;
	shfl.sync.bfly.b32 %r41, %r40, 1, 31, -1;
	mov.b32 %f9, %r41;
	add.f32 %f2, %f2, %f9;
	mov.b32 %r40, %f3;
	shfl.sync.bfly.b32 %r41, %r40, 16, 31, -1;
	mov.b32 %f9, %r41;
	add.f32 %f3, %f3, %f9;
	mov.b32 %r40, %f3;
	shfl.sync.bfly.b32 %r41, %r40, 8, 31, -1;
	mov.b32 %f9, %r41;
	add.f32 %f3, %f3, %f9;
	mov.b32 %r40, %f3;
	shfl.sync.bfly.b32 %r41, %r40, 4, 31, -1;
	mov.b32 %f9, %r41;
	add.f32 %f3, %f3, %f9;
	mov.b32 %r40, %f3;
	shfl.sync.bfly.b32 %r41, %r40, 2, 31, -1;
	mov.b32 %f9, %r41;
	add.f32 %f3, %f3, %f9;
	mov.b32 %r40, %f3;
	shfl.sync.bfly.b32 %r41, %r40, 1, 31, -1;
	mov.b32 %f9, %r41;
	add.f32 %f3, %f3, %f9;
	mov.b32 %r40, %f4;
	shfl.sync.bfly.b32 %r41, %r40, 16, 31, -1;
	mov.b32 %f9, %r41;
	add.f32 %f4, %f4, %f9;
	mov.b32 %r40, %f4;
	shfl.sync.bfly.b32 %r41, %r40, 8, 31, -1;
	mov.b32 %f9, %r41;
	add.f32 %f4, %f4, %f9;
	mov.b32 %r40, %f4;
	shfl.sync.bfly.b32 %r41, %r40, 4, 31, -1;
	mov.b32 %f9, %r41;
	add.f32 %f4, %f4, %f9;
	mov.b32 %r40, %f4;
	shfl.sync.bfly.b32 %r41, %r40, 2, 31, -1;
	mov.b32 %f9, %r41;
	add.f32 %f4, %f4, %f9;
	mov.b32 %r40, %f4;
	shfl.sync.bfly.b32 %r41, %r40, 1, 31, -1;
	mov.b32 %f9, %r41;
	add.f32 %f4, %f4, %f9;
	setp.ne.u32 %p6, %r12, 0;
	@%p6 bra W_AVANTI;
	shl.b32 %r42, %r5, 2;
	mad.lo.u32 %r43, %r42, %r1, %r14;
	mul.wide.u32 %rd22, %r43, 4;
	add.s64 %rd22, %rd7, %rd22;
	mul.wide.u32 %rd23, %r1, 4;
	st.global.f32 [%rd22], %f1;
	add.s64 %rd22, %rd22, %rd23;
	st.global.f32 [%rd22], %f2;
	add.s64 %rd22, %rd22, %rd23;
	st.global.f32 [%rd22], %f3;
	add.s64 %rd22, %rd22, %rd23;
	st.global.f32 [%rd22], %f4;
W_AVANTI:
	add.u32 %r14, %r14, %r15;
	bra W_RIGA;
W_FINE:
	ret;
}

.visible .entry att(
	.param .u64 aQ,
	.param .u64 aK,
	.param .u64 aV,
	.param .u64 aS,
	.param .u64 aO,
	.param .u32 aPos0,
	.param .u32 aTeste,
	.param .u32 aGrp,
	.param .u32 aKvDim,
	.param .u32 aCtx,
	.param .f32 aScala
)
{
	.reg .pred %p<16>;
	.reg .b16 %h<12>;
	.reg .b32 %r<80>;
	.reg .b64 %rd<32>;
	.reg .f32 %f<64>;

	ld.param.u64 %rd1, [aQ];
	ld.param.u64 %rd2, [aK];
	ld.param.u64 %rd3, [aV];
	ld.param.u64 %rd4, [aS];
	ld.param.u64 %rd5, [aO];
	ld.param.u32 %r1, [aPos0];
	ld.param.u32 %r2, [aTeste];
	ld.param.u32 %r3, [aGrp];
	ld.param.u32 %r4, [aKvDim];
	ld.param.u32 %r5, [aCtx];
	ld.param.f32 %f1, [aScala];
	cvta.to.global.u64 %rd1, %rd1;
	cvta.to.global.u64 %rd2, %rd2;
	cvta.to.global.u64 %rd3, %rd3;
	cvta.to.global.u64 %rd4, %rd4;
	cvta.to.global.u64 %rd5, %rd5;
	mov.u32 %r6, %tid.x;
	mov.u32 %r7, %ctaid.x;
	mov.u32 %r8, %ctaid.y;
	shr.u32 %r9, %r6, 5;
	and.b32 %r10, %r6, 31;
	add.u32 %r11, %r1, %r8;
	add.u32 %r12, %r11, 1;
	div.u32 %r13, %r7, %r3;
	mov.u32 %r14, attSh;
	shl.b32 %r15, %r2, 7;
	mul.lo.u32 %r16, %r8, %r15;
	shl.b32 %r17, %r7, 7;
	add.u32 %r16, %r16, %r17;
	shl.b32 %r18, %r10, 2;
	add.u32 %r19, %r16, %r18;
	mul.wide.u32 %rd6, %r19, 4;
	add.s64 %rd6, %rd1, %rd6;
	ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd6];
	mul.f32 %f2, %f2, %f1;
	mul.f32 %f3, %f3, %f1;
	mul.f32 %f4, %f4, %f1;
	mul.f32 %f5, %f5, %f1;
	shl.b32 %r20, %r13, 7;
	add.u32 %r20, %r20, %r18;
	mad.lo.u32 %r21, %r8, %r2, %r7;
	mul.wide.u32 %rd7, %r21, %r5;
	shl.b64 %rd7, %rd7, 2;
	add.s64 %rd7, %rd4, %rd7;
	mov.f32 %f6, 0fFF800000;
	mov.u32 %r22, %r9;
A_P1:
	setp.ge.u32 %p1, %r22, %r12;
	@%p1 bra A_P1F;
	mad.lo.u32 %r23, %r22, %r4, %r20;
	mul.wide.u32 %rd8, %r23, 2;
	add.s64 %rd8, %rd2, %rd8;
	ld.global.nc.v4.u16 {%h1, %h2, %h3, %h4}, [%rd8];
	cvt.f32.f16 %f7, %h1;
	cvt.f32.f16 %f8, %h2;
	cvt.f32.f16 %f9, %h3;
	cvt.f32.f16 %f10, %h4;
	mul.f32 %f11, %f2, %f7;
	fma.rn.f32 %f11, %f3, %f8, %f11;
	fma.rn.f32 %f11, %f4, %f9, %f11;
	fma.rn.f32 %f11, %f5, %f10, %f11;
	mov.b32 %r40, %f11;
	shfl.sync.bfly.b32 %r41, %r40, 16, 31, -1;
	mov.b32 %f19, %r41;
	add.f32 %f11, %f11, %f19;
	mov.b32 %r40, %f11;
	shfl.sync.bfly.b32 %r41, %r40, 8, 31, -1;
	mov.b32 %f19, %r41;
	add.f32 %f11, %f11, %f19;
	mov.b32 %r40, %f11;
	shfl.sync.bfly.b32 %r41, %r40, 4, 31, -1;
	mov.b32 %f19, %r41;
	add.f32 %f11, %f11, %f19;
	mov.b32 %r40, %f11;
	shfl.sync.bfly.b32 %r41, %r40, 2, 31, -1;
	mov.b32 %f19, %r41;
	add.f32 %f11, %f11, %f19;
	mov.b32 %r40, %f11;
	shfl.sync.bfly.b32 %r41, %r40, 1, 31, -1;
	mov.b32 %f19, %r41;
	add.f32 %f11, %f11, %f19;
	max.f32 %f6, %f6, %f11;
	setp.ne.u32 %p2, %r10, 0;
	@%p2 bra A_P1N;
	mul.wide.u32 %rd9, %r22, 4;
	add.s64 %rd9, %rd7, %rd9;
	st.global.f32 [%rd9], %f11;
A_P1N:
	add.u32 %r22, %r22, 8;
	bra A_P1;
A_P1F:
	setp.ne.u32 %p3, %r10, 0;
	@%p3 bra A_M1;
	shl.b32 %r24, %r9, 2;
	add.u32 %r24, %r24, %r14;
	st.shared.f32 [%r24+4096], %f6;
A_M1:
	bar.sync 0;
	ld.shared.f32 %f12, [%r14+4096];
	ld.shared.f32 %f13, [%r14+4100];
	max.f32 %f12, %f12, %f13;
	ld.shared.f32 %f13, [%r14+4104];
	max.f32 %f12, %f12, %f13;
	ld.shared.f32 %f13, [%r14+4108];
	max.f32 %f12, %f12, %f13;
	ld.shared.f32 %f13, [%r14+4112];
	max.f32 %f12, %f12, %f13;
	ld.shared.f32 %f13, [%r14+4116];
	max.f32 %f12, %f12, %f13;
	ld.shared.f32 %f13, [%r14+4120];
	max.f32 %f12, %f12, %f13;
	ld.shared.f32 %f13, [%r14+4124];
	max.f32 %f12, %f12, %f13;
	mov.f32 %f20, 0f00000000;
	mov.u32 %r26, %r6;
A_P2:
	setp.ge.u32 %p4, %r26, %r12;
	@%p4 bra A_P2F;
	mul.wide.u32 %rd10, %r26, 4;
	add.s64 %rd10, %rd7, %rd10;
	ld.global.f32 %f21, [%rd10];
	sub.f32 %f21, %f21, %f12;
	mul.f32 %f21, %f21, 0f3FB8AA3B;
	ex2.approx.f32 %f21, %f21;
	st.global.f32 [%rd10], %f21;
	add.f32 %f20, %f20, %f21;
	add.u32 %r26, %r26, 256;
	bra A_P2;
A_P2F:
	mov.b32 %r40, %f20;
	shfl.sync.bfly.b32 %r41, %r40, 16, 31, -1;
	mov.b32 %f19, %r41;
	add.f32 %f20, %f20, %f19;
	mov.b32 %r40, %f20;
	shfl.sync.bfly.b32 %r41, %r40, 8, 31, -1;
	mov.b32 %f19, %r41;
	add.f32 %f20, %f20, %f19;
	mov.b32 %r40, %f20;
	shfl.sync.bfly.b32 %r41, %r40, 4, 31, -1;
	mov.b32 %f19, %r41;
	add.f32 %f20, %f20, %f19;
	mov.b32 %r40, %f20;
	shfl.sync.bfly.b32 %r41, %r40, 2, 31, -1;
	mov.b32 %f19, %r41;
	add.f32 %f20, %f20, %f19;
	mov.b32 %r40, %f20;
	shfl.sync.bfly.b32 %r41, %r40, 1, 31, -1;
	mov.b32 %f19, %r41;
	add.f32 %f20, %f20, %f19;
	setp.ne.u32 %p5, %r10, 0;
	@%p5 bra A_M2;
	shl.b32 %r27, %r9, 2;
	add.u32 %r27, %r27, %r14;
	st.shared.f32 [%r27+4128], %f20;
A_M2:
	bar.sync 0;
	ld.shared.f32 %f22, [%r14+4128];
	ld.shared.f32 %f13, [%r14+4132];
	add.f32 %f22, %f22, %f13;
	ld.shared.f32 %f13, [%r14+4136];
	add.f32 %f22, %f22, %f13;
	ld.shared.f32 %f13, [%r14+4140];
	add.f32 %f22, %f22, %f13;
	ld.shared.f32 %f13, [%r14+4144];
	add.f32 %f22, %f22, %f13;
	ld.shared.f32 %f13, [%r14+4148];
	add.f32 %f22, %f22, %f13;
	ld.shared.f32 %f13, [%r14+4152];
	add.f32 %f22, %f22, %f13;
	ld.shared.f32 %f13, [%r14+4156];
	add.f32 %f22, %f22, %f13;
	rcp.rn.f32 %f23, %f22;
	mov.f32 %f30, 0f00000000;
	mov.f32 %f31, 0f00000000;
	mov.f32 %f32, 0f00000000;
	mov.f32 %f33, 0f00000000;
	mov.u32 %r28, %r9;
A_P3:
	setp.ge.u32 %p6, %r28, %r12;
	@%p6 bra A_P3F;
	mul.wide.u32 %rd11, %r28, 4;
	add.s64 %rd11, %rd7, %rd11;
	ld.global.f32 %f24, [%rd11];
	mad.lo.u32 %r29, %r28, %r4, %r20;
	mul.wide.u32 %rd12, %r29, 2;
	add.s64 %rd12, %rd3, %rd12;
	ld.global.nc.v4.u16 {%h5, %h6, %h7, %h8}, [%rd12];
	cvt.f32.f16 %f25, %h5;
	cvt.f32.f16 %f26, %h6;
	cvt.f32.f16 %f27, %h7;
	cvt.f32.f16 %f28, %h8;
	fma.rn.f32 %f30, %f24, %f25, %f30;
	fma.rn.f32 %f31, %f24, %f26, %f31;
	fma.rn.f32 %f32, %f24, %f27, %f32;
	fma.rn.f32 %f33, %f24, %f28, %f33;
	add.u32 %r28, %r28, 8;
	bra A_P3;
A_P3F:
	shl.b32 %r30, %r9, 7;
	add.u32 %r30, %r30, %r18;
	shl.b32 %r30, %r30, 2;
	add.u32 %r30, %r30, %r14;
	st.shared.v4.f32 [%r30], {%f30, %f31, %f32, %f33};
	bar.sync 0;
	setp.ge.u32 %p7, %r6, 128;
	@%p7 bra A_FINE;
	shl.b32 %r31, %r6, 2;
	add.u32 %r31, %r31, %r14;
	ld.shared.f32 %f40, [%r31];
	ld.shared.f32 %f41, [%r31+512];
	add.f32 %f40, %f40, %f41;
	ld.shared.f32 %f41, [%r31+1024];
	add.f32 %f40, %f40, %f41;
	ld.shared.f32 %f41, [%r31+1536];
	add.f32 %f40, %f40, %f41;
	ld.shared.f32 %f41, [%r31+2048];
	add.f32 %f40, %f40, %f41;
	ld.shared.f32 %f41, [%r31+2560];
	add.f32 %f40, %f40, %f41;
	ld.shared.f32 %f41, [%r31+3072];
	add.f32 %f40, %f40, %f41;
	ld.shared.f32 %f41, [%r31+3584];
	add.f32 %f40, %f40, %f41;
	mul.f32 %f40, %f40, %f23;
	add.u32 %r32, %r16, %r6;
	mul.wide.u32 %rd13, %r32, 4;
	add.s64 %rd13, %rd5, %rd13;
	st.global.f32 [%rd13], %f40;
A_FINE:
	ret;
}
");
        string tutto = s.ToString().Replace("\r\n", "\n");
        return tutto + UnToken(tutto, "mv_bf16", "mv_bf16_1", "BF_", "B1_") + UnToken(tutto, "mv_zw", "mv_zw1", "W_", "V1_");
    }

    /// Versione da 1 token di un kernel a 4 token (in chat la risposta va a 1 token per volta): stesso testo senza
    /// le letture di X e le moltiplicazioni dei token 1-3. I loro accumulatori restano a zero (e finiscono in righe di Y
    /// che nessuno legge), tutto il resto, decodifica compresa, è identico.
    static string UnToken(string tutto, string nome, string nuovo, string et, string etNuova)
    {
        int i = tutto.IndexOf(".visible .entry " + nome + "(");
        int j = tutto.IndexOf("\n}\n", i) + 3;
        var o = new StringBuilder("\n");
        bool unaX = false;
        foreach (var riga in tutto[i..j].Split('\n'))
        {
            string r = riga.Trim();
            if (r.StartsWith("fma.rn.f32 %f2,") || r.StartsWith("fma.rn.f32 %f3,") || r.StartsWith("fma.rn.f32 %f4,")) continue;
            if (r == "add.s64 %rd8, %rd8, %rd6;" || r == "add.s64 %rd18, %rd18, %rd10;") continue;      // passo al token dopo
            if (r.StartsWith("ld.global.nc.v4.f32 {%f14") || r.StartsWith("ld.global.nc.v4.f32 {%f18") || r.StartsWith("ld.global.nc.v4.f32 {%f22")) continue;
            if (r == "ld.global.nc.v2.f32 {%f7, %f8}, [%rd8];") { if (unaX) continue; unaX = true; }
            o.Append(riga.Replace(".entry " + nome + "(", ".entry " + nuovo + "(").Replace(et, etNuova)).Append('\n');
        }
        return o.ToString();
    }
}

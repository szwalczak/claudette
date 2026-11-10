//go:build !purego

#include "textflag.h"

// The NEON kernel of matmulNEON (D18 and derivation 10 of
// tasks/08-tinystories.md): the project's one file of assembly. Its contract
// is neonBlocks' comment in matmul_arm64.go.
//
// Go's assembler writes an instruction's operands sources first, destination
// last: VFMLA Vm, Vn, Vd is Vd += Vn·Vm, lane by lane, each lane one fused
// multiply-add, rounded once.
//
// Registers:
//
//	R0   c[i, 0], the panel's first row in C     R1   a[i, 0], in A
//	R2   b[0, 0]                                  R3   panels left
//	R4   blocks                                   R5   k
//	R6   4n, the bytes of a row of B and of C     R7   4k, of a row of A
//	R8–R11  a[i+r, p], for r = 0 … 3              R12  b[p, j]
//	R13  groups of four steps left                R14  blocks left in the panel
//	R15  c[i, j]                                  R19  b[0, j]
//	R20  c[i+r, j], while the sums are stored     R21  single steps left
//	V0–V15   the sums: V(4r+q) holds c[i+r, j+4q … j+4q+3]
//	V16–V19  b[p, j … j+15]
//	V20–V23  a[i+r, p … p+3] in a group of four steps, a[i+r, p] in lane 0
//	         in a single step

// FMLA(d, n, m, lane) is the instruction FMLA Vd.4S, Vn.4S, Vm.S[lane]:
// Vd += Vn·Vm[lane], lane by lane, each lane one fused multiply-add. Go's
// assembler has FMLA only with two whole vectors (VFMLA), so this writes its
// 32 bits by hand (derivation 10), from the Arm manual's encoding of FMLA (by
// element) for vectors of four float32 (Q = 1, sz = 0), bits 31 to 0:
//
//	0 Q 0 01111 1 sz L M Rm 0001 H 0 Rn Rd  =  0x4F801000 | L<<21 | M:Rm<<16 | H<<11 | Rn<<5 | Rd
//
// The lane is the two bits H:L, and M:Rm the five bits of m, so Vm may be any
// of V0 to V31. go tool objdump decodes it as VFMLA Vm.S[lane], Vn.S4, Vd.S4.
#define FMLA(d, n, m, lane) WORD $(0x4F801000 | (((lane)&1)<<21) | ((m)<<16) | (((lane)>>1)<<11) | ((n)<<5) | (d))

// STEP(lane) adds step p+lane of a group of four to the 16 sums: the row
// b[p+lane, j … j+15], in V16 … V19, times a[i+r, p+lane], lane `lane` of
// V(20+r):
//
//	V(4r+q) += V(16+q)·V(20+r)[lane]   for r, q = 0 … 3
#define STEP(lane) \
	FMLA(0, 16, 20, lane); FMLA(1, 17, 20, lane); FMLA(2, 18, 20, lane); FMLA(3, 19, 20, lane); \
	FMLA(4, 16, 21, lane); FMLA(5, 17, 21, lane); FMLA(6, 18, 21, lane); FMLA(7, 19, 21, lane); \
	FMLA(8, 16, 22, lane); FMLA(9, 17, 22, lane); FMLA(10, 18, 22, lane); FMLA(11, 19, 22, lane); \
	FMLA(12, 16, 23, lane); FMLA(13, 17, 23, lane); FMLA(14, 18, 23, lane); FMLA(15, 19, 23, lane)

// func neonBlocks(c, a, b []float32, panels, blocks, k, n int)
TEXT ·neonBlocks(SB), NOSPLIT, $0-104
	MOVD	c_base+0(FP), R0
	MOVD	a_base+24(FP), R1
	MOVD	b_base+48(FP), R2
	MOVD	panels+72(FP), R3
	MOVD	blocks+80(FP), R4
	MOVD	k+88(FP), R5
	MOVD	n+96(FP), R6
	LSL	$2, R6, R6
	LSL	$2, R5, R7
	CBZ	R3, done
	CBZ	R4, done

panel: // rows i … i+3, from j = 0
	MOVD	R0, R15
	MOVD	R2, R19
	MOVD	R4, R14

block: // the 4×16 block at (i, j): its 16 sums start from 0
	VEOR	V0.B16, V0.B16, V0.B16
	VEOR	V1.B16, V1.B16, V1.B16
	VEOR	V2.B16, V2.B16, V2.B16
	VEOR	V3.B16, V3.B16, V3.B16
	VEOR	V4.B16, V4.B16, V4.B16
	VEOR	V5.B16, V5.B16, V5.B16
	VEOR	V6.B16, V6.B16, V6.B16
	VEOR	V7.B16, V7.B16, V7.B16
	VEOR	V8.B16, V8.B16, V8.B16
	VEOR	V9.B16, V9.B16, V9.B16
	VEOR	V10.B16, V10.B16, V10.B16
	VEOR	V11.B16, V11.B16, V11.B16
	VEOR	V12.B16, V12.B16, V12.B16
	VEOR	V13.B16, V13.B16, V13.B16
	VEOR	V14.B16, V14.B16, V14.B16
	VEOR	V15.B16, V15.B16, V15.B16
	MOVD	R1, R8
	ADD	R7, R8, R9
	ADD	R7, R9, R10
	ADD	R7, R10, R11
	MOVD	R19, R12
	LSR	$2, R5, R13 // k/4 groups of four steps
	AND	$3, R5, R21 // then k%4 single steps
	CBZ	R13, single

group: // p … p+3: one load of each row of A for four steps
	VLD1.P	16(R8), [V20.S4] // a[i, p … p+3], then R8 → a[i, p+4]
	VLD1.P	16(R9), [V21.S4]
	VLD1.P	16(R10), [V22.S4]
	VLD1.P	16(R11), [V23.S4]
	VLD1.P	(R12)(R6), [V16.S4, V17.S4, V18.S4, V19.S4] // b[p, j … j+15], then R12 → b[p+1, j]
	STEP(0)
	VLD1.P	(R12)(R6), [V16.S4, V17.S4, V18.S4, V19.S4] // b[p+1, j … j+15]
	STEP(1)
	VLD1.P	(R12)(R6), [V16.S4, V17.S4, V18.S4, V19.S4]
	STEP(2)
	VLD1.P	(R12)(R6), [V16.S4, V17.S4, V18.S4, V19.S4]
	STEP(3)
	SUBS	$1, R13, R13
	BNE	group

single:
	CBZ	R21, store // with k = 0 the sums stay 0

step: // p: one step, as the first of a group, with a[i+r, p] in lane 0
	FMOVS.P	4(R8), F20 // a[i, p], then R8 → a[i, p+1]
	FMOVS.P	4(R9), F21
	FMOVS.P	4(R10), F22
	FMOVS.P	4(R11), F23
	VLD1.P	(R12)(R6), [V16.S4, V17.S4, V18.S4, V19.S4] // b[p, j … j+15], then R12 → b[p+1, j]
	STEP(0)
	SUBS	$1, R21, R21
	BNE	step

store: // the block's four rows of 16 sums into C
	MOVD	R15, R20
	VST1.P	[V0.S4, V1.S4, V2.S4, V3.S4], (R20)(R6)
	VST1.P	[V4.S4, V5.S4, V6.S4, V7.S4], (R20)(R6)
	VST1.P	[V8.S4, V9.S4, V10.S4, V11.S4], (R20)(R6)
	VST1	[V12.S4, V13.S4, V14.S4, V15.S4], (R20)
	ADD	$64, R15 // the next block: 16 columns on
	ADD	$64, R19
	SUBS	$1, R14, R14
	BNE	block

	ADD	R6<<2, R0, R0 // the next panel: 4 rows down, in C and in A
	ADD	R7<<2, R1, R1
	SUBS	$1, R3, R3
	BNE	panel

done:
	RET

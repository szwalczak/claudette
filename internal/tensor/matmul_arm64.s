//go:build !purego

#include "textflag.h"

// The NEON kernel of matmulNEON (D18 and derivation 10 of
// tasks/08-tinystories.md): the project's one file of assembly. neonBlocks
// computes the 4×16 blocks of C, and neonRows the 1×16 blocks of the rows left
// over (step 7 of tasks/09-inference.md). Their contracts are their comments in
// matmul_arm64.go.
//
// Go's assembler writes an instruction's operands sources first, destination
// last: VFMLA Vm, Vn, Vd is Vd += Vn·Vm, lane by lane, each lane one fused
// multiply-add, rounded once.
//
// Registers of neonBlocks:
//
//	R0   c[i, 0], the panel's first row in C     R1   a[i, 0], in A
//	R2   b[0, 0]                                  R3   panels left
//	R4   blocks                                   R5   k
//	R6   4n, the bytes of a row of C              R7   4k, of a row of A
//	R8–R11  a[i+r, p], for r = 0 … 3              R12  b[p, j]
//	R13  groups of four steps left                R14  blocks left in the panel
//	R15  c[i, j]                                  R19  b[0, j]
//	R20  c[i+r, j], while the sums are stored     R21  single steps left
//	R22  4·ldb, the bytes from a row of B to the next
//	V0–V15   the sums: V(4r+q) holds c[i+r, j+4q … j+4q+3]
//	V16–V19  b[p, j … j+15]
//	V20–V23  a[i+r, p … p+3] in a group of four steps, a[i+r, p] in lane 0
//	         in a single step
//
// neonRows keeps them for r = 0 alone: R0 and R1 are row i of C and of A, R3
// counts rows, and the sums are V0–V3.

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

// ROW(r, lane) adds step p+lane of a group of four to the four sums of row
// i+r: the row b[p+lane, j … j+15], in V16 … V19, times a[i+r, p+lane], lane
// `lane` of V(20+r):
//
//	V(4r+q) += V(16+q)·V(20+r)[lane]   for q = 0 … 3
#define ROW(r, lane) \
	FMLA(4*(r), 16, 20+(r), lane); FMLA(4*(r)+1, 17, 20+(r), lane); \
	FMLA(4*(r)+2, 18, 20+(r), lane); FMLA(4*(r)+3, 19, 20+(r), lane)

// STEP(lane) is ROW for the four rows of a panel: step p+lane added to the 16
// sums of neonBlocks.
#define STEP(lane) ROW(0, lane); ROW(1, lane); ROW(2, lane); ROW(3, lane)

// func neonBlocks(c, a, b []float32, panels, blocks, k, n, ldb int)
TEXT ·neonBlocks(SB), NOSPLIT, $0-112
	MOVD	c_base+0(FP), R0
	MOVD	a_base+24(FP), R1
	MOVD	b_base+48(FP), R2
	MOVD	panels+72(FP), R3
	MOVD	blocks+80(FP), R4
	MOVD	k+88(FP), R5
	MOVD	n+96(FP), R6
	MOVD	ldb+104(FP), R22
	LSL	$2, R6, R6
	LSL	$2, R5, R7
	LSL	$2, R22, R22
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
	VLD1.P	(R12)(R22), [V16.S4, V17.S4, V18.S4, V19.S4] // b[p, j … j+15], then R12 → b[p+1, j]
	STEP(0)
	VLD1.P	(R12)(R22), [V16.S4, V17.S4, V18.S4, V19.S4] // b[p+1, j … j+15]
	STEP(1)
	VLD1.P	(R12)(R22), [V16.S4, V17.S4, V18.S4, V19.S4]
	STEP(2)
	VLD1.P	(R12)(R22), [V16.S4, V17.S4, V18.S4, V19.S4]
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
	VLD1.P	(R12)(R22), [V16.S4, V17.S4, V18.S4, V19.S4] // b[p, j … j+15], then R12 → b[p+1, j]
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

// func neonRows(c, a, b []float32, rows, blocks, k, n, ldb int)
TEXT ·neonRows(SB), NOSPLIT, $0-112
	MOVD	c_base+0(FP), R0
	MOVD	a_base+24(FP), R1
	MOVD	b_base+48(FP), R2
	MOVD	rows+72(FP), R3
	MOVD	blocks+80(FP), R4
	MOVD	k+88(FP), R5
	MOVD	n+96(FP), R6
	MOVD	ldb+104(FP), R22
	LSL	$2, R6, R6
	LSL	$2, R5, R7
	LSL	$2, R22, R22
	CBZ	R3, done
	CBZ	R4, done

row: // row i, from j = 0
	MOVD	R0, R15
	MOVD	R2, R19
	MOVD	R4, R14

block: // the 1×16 block at (i, j): its 4 sums start from 0
	VEOR	V0.B16, V0.B16, V0.B16
	VEOR	V1.B16, V1.B16, V1.B16
	VEOR	V2.B16, V2.B16, V2.B16
	VEOR	V3.B16, V3.B16, V3.B16
	MOVD	R1, R8
	MOVD	R19, R12
	LSR	$2, R5, R13 // k/4 groups of four steps
	AND	$3, R5, R21 // then k%4 single steps
	CBZ	R13, single

group: // p … p+3: one load of the row of A for four steps
	VLD1.P	16(R8), [V20.S4] // a[i, p … p+3], then R8 → a[i, p+4]
	VLD1.P	(R12)(R22), [V16.S4, V17.S4, V18.S4, V19.S4] // b[p, j … j+15], then R12 → b[p+1, j]
	ROW(0, 0)
	VLD1.P	(R12)(R22), [V16.S4, V17.S4, V18.S4, V19.S4] // b[p+1, j … j+15]
	ROW(0, 1)
	VLD1.P	(R12)(R22), [V16.S4, V17.S4, V18.S4, V19.S4]
	ROW(0, 2)
	VLD1.P	(R12)(R22), [V16.S4, V17.S4, V18.S4, V19.S4]
	ROW(0, 3)
	SUBS	$1, R13, R13
	BNE	group

single:
	CBZ	R21, store // with k = 0 the sums stay 0

step: // p: one step, with a[i, p] in lane 0
	FMOVS.P	4(R8), F20 // a[i, p], then R8 → a[i, p+1]
	VLD1.P	(R12)(R22), [V16.S4, V17.S4, V18.S4, V19.S4] // b[p, j … j+15], then R12 → b[p+1, j]
	ROW(0, 0)
	SUBS	$1, R21, R21
	BNE	step

store: // the block's 16 sums into row i of C
	VST1	[V0.S4, V1.S4, V2.S4, V3.S4], (R15)
	ADD	$64, R15 // the next block: 16 columns on
	ADD	$64, R19
	SUBS	$1, R14, R14
	BNE	block

	ADD	R6, R0, R0 // the next row, in C and in A
	ADD	R7, R1, R1
	SUBS	$1, R3, R3
	BNE	row

done:
	RET

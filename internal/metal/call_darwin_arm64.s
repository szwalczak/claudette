//go:build !purego

#include "textflag.h"

// The trampolines of call_darwin_arm64.go (derivation 1). Each symbol of the
// binding has one: a jump to the symbol, which the dynamic linker binds when
// the program loads, and a read-only variable that holds the trampoline's
// address, set at link time. Go reads the variable as a uintptr and passes it
// to syscall9 as fn. A jump keeps every register, so the arguments that the
// runtime put in x0–x7 reach the symbol as they are.

TEXT msgSend_tramp<>(SB),NOSPLIT,$0-0
	JMP	metal_objc_msgSend(SB)
GLOBL	·msgSendAddr(SB), RODATA, $8
DATA	·msgSendAddr(SB)/8, $msgSend_tramp<>(SB)

TEXT getClass_tramp<>(SB),NOSPLIT,$0-0
	JMP	metal_objc_getClass(SB)
GLOBL	·getClassAddr(SB), RODATA, $8
DATA	·getClassAddr(SB)/8, $getClass_tramp<>(SB)

TEXT registerName_tramp<>(SB),NOSPLIT,$0-0
	JMP	metal_sel_registerName(SB)
GLOBL	·registerNameAddr(SB), RODATA, $8
DATA	·registerNameAddr(SB)/8, $registerName_tramp<>(SB)

TEXT poolPush_tramp<>(SB),NOSPLIT,$0-0
	JMP	metal_objc_autoreleasePoolPush(SB)
GLOBL	·poolPushAddr(SB), RODATA, $8
DATA	·poolPushAddr(SB)/8, $poolPush_tramp<>(SB)

TEXT poolPop_tramp<>(SB),NOSPLIT,$0-0
	JMP	metal_objc_autoreleasePoolPop(SB)
GLOBL	·poolPopAddr(SB), RODATA, $8
DATA	·poolPopAddr(SB)/8, $poolPop_tramp<>(SB)

TEXT createDevice_tramp<>(SB),NOSPLIT,$0-0
	JMP	metal_MTLCreateSystemDefaultDevice(SB)
GLOBL	·createDeviceAddr(SB), RODATA, $8
DATA	·createDeviceAddr(SB)/8, $createDevice_tramp<>(SB)

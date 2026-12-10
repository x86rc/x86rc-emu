#ifndef X86RC_EMU_H
#define X86RC_EMU_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct x86rc_engine x86rc_engine;
typedef struct x86rc_context x86rc_context;

typedef struct x86rc_region {
    uint64_t begin;
    uint64_t end;
    uint32_t permission;
} x86rc_region;

enum {
    X86RC_MODE_32 = 32,
    X86RC_MODE_64 = 64,
};

enum {
    X86RC_PERMISSION_NONE = 0,
    X86RC_PERMISSION_READ = 1,
    X86RC_PERMISSION_WRITE = 2,
    X86RC_PERMISSION_EXEC = 4,
    X86RC_PERMISSION_ALL = 7,
};

enum {
    X86RC_OK = 0,
    X86RC_ERROR_INVALID_ARGUMENT = 1,
    X86RC_ERROR_ALREADY_MAPPED = 2,
    X86RC_ERROR_NOT_MAPPED = 3,
    X86RC_ERROR_READ_UNMAPPED = 4,
    X86RC_ERROR_WRITE_UNMAPPED = 5,
    X86RC_ERROR_FETCH_UNMAPPED = 6,
    X86RC_ERROR_READ_PROTECTED = 7,
    X86RC_ERROR_WRITE_PROTECTED = 8,
    X86RC_ERROR_FETCH_PROTECTED = 9,
    X86RC_ERROR_INVALID_INSTRUCTION = 10,
    X86RC_ERROR_UNSUPPORTED = 11,
    X86RC_ERROR_EXCEPTION = 12,
    X86RC_ERROR_BUSY = 13,
    X86RC_ERROR_OTHER = 14,
};

enum {
    X86RC_STOP_EXIT = 0,
    X86RC_STOP_REQUESTED = 1,
    X86RC_STOP_HALTED = 2,
    X86RC_STOP_TIMEOUT = 3,
    X86RC_STOP_LIMIT = 4,
    X86RC_STOP_OTHER = 5,
};

enum {
    X86RC_ACCESS_READ = 16,
    X86RC_ACCESS_WRITE = 17,
    X86RC_ACCESS_READ_UNMAPPED = 19,
    X86RC_ACCESS_WRITE_UNMAPPED = 20,
    X86RC_ACCESS_FETCH_UNMAPPED = 21,
    X86RC_ACCESS_WRITE_PROTECTED = 22,
    X86RC_ACCESS_READ_PROTECTED = 23,
    X86RC_ACCESS_FETCH_PROTECTED = 24,
};

enum {
    X86RC_MEM_READ = 0,
    X86RC_MEM_WRITE = 1,
    X86RC_MEM_INVALID = 2,
};

enum {
    X86RC_INSTRUCTION_CPUID = 0,
    X86RC_INSTRUCTION_RDTSC = 1,
    X86RC_INSTRUCTION_RDTSCP = 2,
    X86RC_INSTRUCTION_SYSCALL = 3,
    X86RC_INSTRUCTION_SYSENTER = 4,
};

enum {
    X86RC_REG_RAX = 0,
    X86RC_REG_RCX = 1,
    X86RC_REG_RDX = 2,
    X86RC_REG_RBX = 3,
    X86RC_REG_RSP = 4,
    X86RC_REG_RBP = 5,
    X86RC_REG_RSI = 6,
    X86RC_REG_RDI = 7,
    X86RC_REG_R8 = 8,
    X86RC_REG_R9 = 9,
    X86RC_REG_R10 = 10,
    X86RC_REG_R11 = 11,
    X86RC_REG_R12 = 12,
    X86RC_REG_R13 = 13,
    X86RC_REG_R14 = 14,
    X86RC_REG_R15 = 15,
    X86RC_REG_EAX = 16,
    X86RC_REG_ECX = 17,
    X86RC_REG_EDX = 18,
    X86RC_REG_EBX = 19,
    X86RC_REG_ESP = 20,
    X86RC_REG_EBP = 21,
    X86RC_REG_ESI = 22,
    X86RC_REG_EDI = 23,
    X86RC_REG_R8D = 24,
    X86RC_REG_R9D = 25,
    X86RC_REG_R10D = 26,
    X86RC_REG_R11D = 27,
    X86RC_REG_R12D = 28,
    X86RC_REG_R13D = 29,
    X86RC_REG_R14D = 30,
    X86RC_REG_R15D = 31,
    X86RC_REG_AX = 32,
    X86RC_REG_CX = 33,
    X86RC_REG_DX = 34,
    X86RC_REG_BX = 35,
    X86RC_REG_SP = 36,
    X86RC_REG_BP = 37,
    X86RC_REG_SI = 38,
    X86RC_REG_DI = 39,
    X86RC_REG_R8W = 40,
    X86RC_REG_R9W = 41,
    X86RC_REG_R10W = 42,
    X86RC_REG_R11W = 43,
    X86RC_REG_R12W = 44,
    X86RC_REG_R13W = 45,
    X86RC_REG_R14W = 46,
    X86RC_REG_R15W = 47,
    X86RC_REG_AL = 48,
    X86RC_REG_CL = 49,
    X86RC_REG_DL = 50,
    X86RC_REG_BL = 51,
    X86RC_REG_SPL = 52,
    X86RC_REG_BPL = 53,
    X86RC_REG_SIL = 54,
    X86RC_REG_DIL = 55,
    X86RC_REG_R8B = 56,
    X86RC_REG_R9B = 57,
    X86RC_REG_R10B = 58,
    X86RC_REG_R11B = 59,
    X86RC_REG_R12B = 60,
    X86RC_REG_R13B = 61,
    X86RC_REG_R14B = 62,
    X86RC_REG_R15B = 63,
    X86RC_REG_AH = 64,
    X86RC_REG_CH = 65,
    X86RC_REG_DH = 66,
    X86RC_REG_BH = 67,
    X86RC_REG_RIP = 68,
    X86RC_REG_EIP = 69,
    X86RC_REG_EFLAGS = 70,
    X86RC_REG_ES = 71,
    X86RC_REG_CS = 72,
    X86RC_REG_SS = 73,
    X86RC_REG_DS = 74,
    X86RC_REG_FS = 75,
    X86RC_REG_GS = 76,
    X86RC_REG_FS_BASE = 77,
    X86RC_REG_GS_BASE = 78,
    X86RC_REG_CR0 = 79,
    X86RC_REG_CR2 = 80,
    X86RC_REG_CR3 = 81,
    X86RC_REG_CR4 = 82,
    X86RC_REG_DR0 = 83,
    X86RC_REG_DR1 = 84,
    X86RC_REG_DR2 = 85,
    X86RC_REG_DR3 = 86,
    X86RC_REG_DR6 = 87,
    X86RC_REG_DR7 = 88,
    X86RC_REG_MXCSR = 89,
    X86RC_REG_GDTR = 90,
    X86RC_REG_XMM0 = 91,
    X86RC_REG_XMM1 = 92,
    X86RC_REG_XMM2 = 93,
    X86RC_REG_XMM3 = 94,
    X86RC_REG_XMM4 = 95,
    X86RC_REG_XMM5 = 96,
    X86RC_REG_XMM6 = 97,
    X86RC_REG_XMM7 = 98,
    X86RC_REG_XMM8 = 99,
    X86RC_REG_XMM9 = 100,
    X86RC_REG_XMM10 = 101,
    X86RC_REG_XMM11 = 102,
    X86RC_REG_XMM12 = 103,
    X86RC_REG_XMM13 = 104,
    X86RC_REG_XMM14 = 105,
    X86RC_REG_XMM15 = 106,
    X86RC_REG_YMM0 = 107,
    X86RC_REG_YMM1 = 108,
    X86RC_REG_YMM2 = 109,
    X86RC_REG_YMM3 = 110,
    X86RC_REG_YMM4 = 111,
    X86RC_REG_YMM5 = 112,
    X86RC_REG_YMM6 = 113,
    X86RC_REG_YMM7 = 114,
    X86RC_REG_YMM8 = 115,
    X86RC_REG_YMM9 = 116,
    X86RC_REG_YMM10 = 117,
    X86RC_REG_YMM11 = 118,
    X86RC_REG_YMM12 = 119,
    X86RC_REG_YMM13 = 120,
    X86RC_REG_YMM14 = 121,
    X86RC_REG_YMM15 = 122,
    X86RC_REG_ST0 = 123,
    X86RC_REG_ST1 = 124,
    X86RC_REG_ST2 = 125,
    X86RC_REG_ST3 = 126,
    X86RC_REG_ST4 = 127,
    X86RC_REG_ST5 = 128,
    X86RC_REG_ST6 = 129,
    X86RC_REG_ST7 = 130,
    X86RC_REG_MM0 = 131,
    X86RC_REG_MM1 = 132,
    X86RC_REG_MM2 = 133,
    X86RC_REG_MM3 = 134,
    X86RC_REG_MM4 = 135,
    X86RC_REG_MM5 = 136,
    X86RC_REG_MM6 = 137,
    X86RC_REG_MM7 = 138,
    X86RC_REG_FCW = 139,
    X86RC_REG_FSW = 140,
    X86RC_REG_FTW = 141,
    X86RC_REG_XCR0 = 142,
    X86RC_REG_XMM16 = 143,
    X86RC_REG_XMM17 = 144,
    X86RC_REG_XMM18 = 145,
    X86RC_REG_XMM19 = 146,
    X86RC_REG_XMM20 = 147,
    X86RC_REG_XMM21 = 148,
    X86RC_REG_XMM22 = 149,
    X86RC_REG_XMM23 = 150,
    X86RC_REG_XMM24 = 151,
    X86RC_REG_XMM25 = 152,
    X86RC_REG_XMM26 = 153,
    X86RC_REG_XMM27 = 154,
    X86RC_REG_XMM28 = 155,
    X86RC_REG_XMM29 = 156,
    X86RC_REG_XMM30 = 157,
    X86RC_REG_XMM31 = 158,
    X86RC_REG_YMM16 = 159,
    X86RC_REG_YMM17 = 160,
    X86RC_REG_YMM18 = 161,
    X86RC_REG_YMM19 = 162,
    X86RC_REG_YMM20 = 163,
    X86RC_REG_YMM21 = 164,
    X86RC_REG_YMM22 = 165,
    X86RC_REG_YMM23 = 166,
    X86RC_REG_YMM24 = 167,
    X86RC_REG_YMM25 = 168,
    X86RC_REG_YMM26 = 169,
    X86RC_REG_YMM27 = 170,
    X86RC_REG_YMM28 = 171,
    X86RC_REG_YMM29 = 172,
    X86RC_REG_YMM30 = 173,
    X86RC_REG_YMM31 = 174,
    X86RC_REG_ZMM0 = 175,
    X86RC_REG_ZMM1 = 176,
    X86RC_REG_ZMM2 = 177,
    X86RC_REG_ZMM3 = 178,
    X86RC_REG_ZMM4 = 179,
    X86RC_REG_ZMM5 = 180,
    X86RC_REG_ZMM6 = 181,
    X86RC_REG_ZMM7 = 182,
    X86RC_REG_ZMM8 = 183,
    X86RC_REG_ZMM9 = 184,
    X86RC_REG_ZMM10 = 185,
    X86RC_REG_ZMM11 = 186,
    X86RC_REG_ZMM12 = 187,
    X86RC_REG_ZMM13 = 188,
    X86RC_REG_ZMM14 = 189,
    X86RC_REG_ZMM15 = 190,
    X86RC_REG_ZMM16 = 191,
    X86RC_REG_ZMM17 = 192,
    X86RC_REG_ZMM18 = 193,
    X86RC_REG_ZMM19 = 194,
    X86RC_REG_ZMM20 = 195,
    X86RC_REG_ZMM21 = 196,
    X86RC_REG_ZMM22 = 197,
    X86RC_REG_ZMM23 = 198,
    X86RC_REG_ZMM24 = 199,
    X86RC_REG_ZMM25 = 200,
    X86RC_REG_ZMM26 = 201,
    X86RC_REG_ZMM27 = 202,
    X86RC_REG_ZMM28 = 203,
    X86RC_REG_ZMM29 = 204,
    X86RC_REG_ZMM30 = 205,
    X86RC_REG_ZMM31 = 206,
    X86RC_REG_K0 = 207,
    X86RC_REG_K1 = 208,
    X86RC_REG_K2 = 209,
    X86RC_REG_K3 = 210,
    X86RC_REG_K4 = 211,
    X86RC_REG_K5 = 212,
    X86RC_REG_K6 = 213,
    X86RC_REG_K7 = 214,
};

typedef void (*x86rc_code_callback)(x86rc_engine *engine, uint64_t address, uint32_t size, void *user);
typedef bool (*x86rc_memory_callback)(x86rc_engine *engine, int32_t access, uint64_t address, size_t size, int64_t value, void *user);
typedef bool (*x86rc_interrupt_callback)(x86rc_engine *engine, uint32_t vector, void *user);
typedef bool (*x86rc_instruction_callback)(x86rc_engine *engine, void *user);
typedef bool (*x86rc_unsupported_callback)(x86rc_engine *engine, uint64_t address, uint32_t size, void *user);

x86rc_engine *x86rc_open(uint32_t mode);
void x86rc_close(x86rc_engine *engine);

uint64_t x86rc_error_detail(const x86rc_engine *engine);
size_t x86rc_error_message(const x86rc_engine *engine, char *buffer, size_t size);

uint32_t x86rc_emu_start(x86rc_engine *engine, uint64_t begin, const uint64_t *until, uint64_t timeout_microseconds, size_t count, uint32_t *reason);
void x86rc_emu_stop(x86rc_engine *engine);
void x86rc_set_exits(x86rc_engine *engine, const uint64_t *exits, size_t count);
void x86rc_cpuid(const x86rc_engine *engine, uint32_t leaf, uint32_t subleaf, uint32_t values[4]);

uint32_t x86rc_mem_map(x86rc_engine *engine, uint64_t address, uint64_t size, uint32_t permission);
size_t x86rc_shared_memory(x86rc_engine *engine, uint64_t size);
uint32_t x86rc_mem_map_shared(x86rc_engine *engine, uint64_t address, uint64_t size, uint32_t permission, size_t shared, uint64_t offset);
uint32_t x86rc_mem_unmap(x86rc_engine *engine, uint64_t address, uint64_t size);
uint32_t x86rc_mem_protect(x86rc_engine *engine, uint64_t address, uint64_t size, uint32_t permission);
uint32_t x86rc_mem_read(x86rc_engine *engine, uint64_t address, void *buffer, size_t size);
uint32_t x86rc_mem_write(x86rc_engine *engine, uint64_t address, const void *data, size_t size);
size_t x86rc_mem_regions(const x86rc_engine *engine, x86rc_region *regions, size_t capacity);

uint32_t x86rc_reg_read(x86rc_engine *engine, uint32_t number, uint64_t *value);
uint32_t x86rc_reg_write(x86rc_engine *engine, uint32_t number, uint64_t value);
uint32_t x86rc_reg_read_long(x86rc_engine *engine, uint32_t number, void *buffer, size_t size);
uint32_t x86rc_reg_write_long(x86rc_engine *engine, uint32_t number, const void *data, size_t size);

x86rc_context *x86rc_context_save(const x86rc_engine *engine);
void x86rc_context_restore(x86rc_engine *engine, const x86rc_context *context);
void x86rc_context_free(x86rc_context *context);

size_t x86rc_hook_code(x86rc_engine *engine, uint64_t begin, uint64_t end, x86rc_code_callback callback, void *user);
size_t x86rc_hook_block(x86rc_engine *engine, uint64_t begin, uint64_t end, x86rc_code_callback callback, void *user);
uint32_t x86rc_hook_mem(x86rc_engine *engine, uint32_t kind, uint64_t begin, uint64_t end, x86rc_memory_callback callback, void *user, size_t *hook);
size_t x86rc_hook_interrupt(x86rc_engine *engine, x86rc_interrupt_callback callback, void *user);
uint32_t x86rc_hook_instruction(x86rc_engine *engine, uint32_t kind, x86rc_instruction_callback callback, void *user, size_t *hook);
size_t x86rc_hook_unsupported(x86rc_engine *engine, x86rc_unsupported_callback callback, void *user);
uint32_t x86rc_hook_remove(x86rc_engine *engine, size_t hook);

#ifdef __cplusplus
}
#endif

#endif

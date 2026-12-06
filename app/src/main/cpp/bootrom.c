/* Trilith: extracts AVPBooter.vmapple2.bin from the block of Apple's macOS 14.6.1 restore image that holds it
 * (see tools/unpack_boot_rom.c). The LZFSE block is decoded with the vendored lzfse library. */
#include <jni.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "third_party/lzfse/lzfse.h"

enum { BLOCK_UNPACKED = 1048576, FORK_OFFSET = 876544, FORK_LENGTH = 116335, ROM_LENGTH = 214904 };

static long lzvn(const uint8_t *s, long n, uint8_t *out, long expected) {
    long i = 0, o = 0, distance = 0;
    while (i < n) {
        int op = s[i];
        long literal = 0, match = 0, length = 1;
#define BYTE(at) ((at) < n ? (long)s[at] : -1)
        if (op == 0x06) return o == expected ? o : -1;
        if (op == 0x0e || op == 0x16) { i++; continue; }
        if (op == 0x1e || op == 0x26 || op == 0x2e || op == 0x36 || op == 0x3e || (op >= 0x70 && op <= 0x7f) ||
            (op >= 0xd0 && op <= 0xdf))
            return -1;
        if (op == 0xe0) {
            long b = BYTE(i + 1);
            if (b < 0) return -1;
            literal = b + 16, length = 2;
        } else if (op >= 0xe1 && op <= 0xef) {
            literal = op & 15;
        } else if (op == 0xf0) {
            long b = BYTE(i + 1);
            if (b < 0) return -1;
            match = b + 16, length = 2;
        } else if (op >= 0xf1) {
            match = op & 15;
        } else if (op >= 0xa0 && op <= 0xbf) {
            long a = BYTE(i + 1), b = BYTE(i + 2);
            if (a < 0 || b < 0) return -1;
            long word = a | b << 8;
            literal = (op >> 3) & 3;
            match = (((op & 7) << 2) | (word & 3)) + 3;
            distance = word >> 2;
            length = 3;
        } else {
            literal = (op >> 6) & 3;
            match = ((op >> 3) & 7) + 3;
            if ((op & 7) == 7) {
                long a = BYTE(i + 1), b = BYTE(i + 2);
                if (a < 0 || b < 0) return -1;
                distance = a | b << 8, length = 3;
            } else if ((op & 7) != 6) {
                long a = BYTE(i + 1);
                if (a < 0) return -1;
                distance = (op & 7) << 8 | a, length = 2;
            }
        }
        i += length;
        if (i + literal > n || o + literal + match > expected) return -1;
        memcpy(out + o, s + i, (size_t)literal);
        o += literal, i += literal;
        if (match) {
            if (distance <= 0 || distance > o) return -1;
            for (long k = 0; k < match; k++, o++) out[o] = out[o - distance]; /* may overlap */
        }
    }
    return o == expected ? o : -1;
}


static int extract_rom(const char *block_path, const char *rom_path) {
    FILE *f = fopen(block_path, "rb");
    if (!f) return 1;
    uint8_t *block = malloc(BLOCK_UNPACKED), *whole = malloc(BLOCK_UNPACKED), *rom = malloc(ROM_LENGTH);
    int rc = 1;
    if (!block || !whole || !rom) goto done;
    size_t got = fread(block, 1, BLOCK_UNPACKED, f);
    if (lzfse_decode_buffer(whole, BLOCK_UNPACKED, block, got, NULL) != BLOCK_UNPACKED) goto done;
    const uint8_t *fork = whole + FORK_OFFSET;
#define WORD(at) ((long)fork[at] | (long)fork[(at) + 1] << 8 | (long)fork[(at) + 2] << 16 | (long)fork[(at) + 3] << 24)
    long table = WORD(0), out = 0;
    if (table < 8 || table % 4 || table > FORK_LENGTH) goto done;
    for (long piece = 0; piece < table / 4 - 1; piece++) {
        long start = WORD(piece * 4), end = WORD((piece + 1) * 4);
        long want = ROM_LENGTH - piece * 65536 < 65536 ? ROM_LENGTH - piece * 65536 : 65536;
        if (start >= end || end > FORK_LENGTH || want <= 0 || out + want > ROM_LENGTH) goto done;
        if (fork[start] == 0x06) {
            if (out + end - start - 1 > ROM_LENGTH) goto done;
            memcpy(rom + out, fork + start + 1, (size_t)(end - start - 1));
            out += end - start - 1;
        } else {
            if (lzvn(fork + start, end - start, rom + out, want) != want) goto done;
            out += want;
        }
    }
    if (out != ROM_LENGTH) goto done;
    FILE *w = fopen(rom_path, "wb");
    if (!w) goto done;
    rc = fwrite(rom, 1, ROM_LENGTH, w) == ROM_LENGTH ? 0 : 1;
    fclose(w);
done:
    fclose(f);
    free(block); free(whole); free(rom);
    return rc;
}

/* True when the ROM was written. */
JNIEXPORT jboolean JNICALL Java_dev_kryvanta_trilith_TrilithCore_extractBootRom(JNIEnv *env, jclass cls, jstring jblock,
                                                                               jstring jrom) {
    (void)cls;
    const char *b = jblock ? (*env)->GetStringUTFChars(env, jblock, NULL) : NULL;
    const char *r = jrom ? (*env)->GetStringUTFChars(env, jrom, NULL) : NULL;
    int rc = (b && r) ? extract_rom(b, r) : 1;
    if (b) (*env)->ReleaseStringUTFChars(env, jblock, b);
    if (r) (*env)->ReleaseStringUTFChars(env, jrom, r);
    return rc == 0;
}

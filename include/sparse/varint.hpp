// VByte (variable byte) integer compression.
//
// Small numbers, such as the gaps between document ids in a posting list, take one
// byte; every byte carries 7 bits of payload and a continuation flag.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace sparse {

inline void vbyte_encode(uint32_t value, std::vector<uint8_t>& out) {
    while (value >= 0x80) {
        out.push_back(static_cast<uint8_t>((value & 0x7F) | 0x80));
        value >>= 7;
    }
    out.push_back(static_cast<uint8_t>(value));
}

// Decodes one integer and advances `p` past it.
inline uint32_t vbyte_decode(const uint8_t*& p) {
    uint32_t value = 0;
    int shift = 0;
    for (;;) {
        const uint8_t byte = *p++;
        value |= static_cast<uint32_t>(byte & 0x7F) << shift;
        if ((byte & 0x80) == 0) return value;
        shift += 7;
    }
}

}  // namespace sparse

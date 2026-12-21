// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "window.hpp"

#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace yskn::nano {

// Match PR #140 (tools/nano/serve.py) and Basalt v0.9.0 (basalt/vision/preprocess.hpp).
inline constexpr size_t max_images = 4;
inline constexpr size_t max_image_bytes = 8u << 20;
inline constexpr int64_t max_image_pixels = 64ll << 20;

struct ImageInput {
    size_t offset = 0;  // index of the [IMG] placeholder token in the unexpanded prompt
    std::vector<uint8_t> bytes;
};

struct ImageDimensions {
    int width = 0;
    int height = 0;
};

inline uint32_t read_be32(const uint8_t* p) {
    return (static_cast<uint32_t>(p[0]) << 24) |
           (static_cast<uint32_t>(p[1]) << 16) |
           (static_cast<uint32_t>(p[2]) << 8) |
           static_cast<uint32_t>(p[3]);
}

inline uint16_t read_be16(const uint8_t* p) {
    return static_cast<uint16_t>((static_cast<uint16_t>(p[0]) << 8) | static_cast<uint16_t>(p[1]));
}

inline void check_image_dimensions(int64_t w, int64_t h) {
    if (w <= 0 || h <= 0 || w > std::numeric_limits<int>::max() || h > std::numeric_limits<int>::max())
        throw std::invalid_argument("invalid image dimensions");
    if (w > max_image_pixels / h)
        throw std::invalid_argument("image pixel count exceeds limit");
}

// Validate PNG or JPEG framing and header dimensions before handing bytes to stb_image or lending GPU VRAM.
inline ImageDimensions inspect_image_container(std::span<const uint8_t> data) {
    static constexpr uint8_t kPngHead[16] = {
        0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n',
        0x00, 0x00, 0x00, 0x0d, 'I', 'H', 'D', 'R',
    };
    static constexpr uint8_t kPngEnd[8] = {'I', 'E', 'N', 'D', 0xae, 0x42, 0x60, 0x82};

    if (data.size() >= 33 && std::memcmp(data.data(), kPngHead, sizeof(kPngHead)) == 0) {
        if (std::memcmp(data.data() + data.size() - sizeof(kPngEnd), kPngEnd, sizeof(kPngEnd)) != 0)
            throw std::invalid_argument("truncated or invalid PNG");
        const uint32_t w = read_be32(data.data() + 16);
        const uint32_t h = read_be32(data.data() + 20);
        check_image_dimensions(static_cast<int64_t>(w), static_cast<int64_t>(h));
        return {static_cast<int>(w), static_cast<int>(h)};
    }

    if (data.size() >= 4 && data[0] == 0xff && data[1] == 0xd8 && data[2] == 0xff) {
        if (data[data.size() - 2] != 0xff || data[data.size() - 1] != 0xd9)
            throw std::invalid_argument("truncated or invalid JPEG");
        size_t pos = 2;
        while (pos < data.size()) {
            while (pos < data.size() && data[pos] == 0xff) ++pos;
            if (pos >= data.size()) break;
            const uint8_t marker = data[pos++];
            if (marker == 0xd9 || marker == 0xda) break;  // EOI or SOS before SOF
            if (marker == 0x01 || (marker >= 0xd0 && marker <= 0xd8)) continue;
            if (pos + 2 > data.size()) throw std::invalid_argument("truncated JPEG segment");
            const uint16_t seg_len = read_be16(data.data() + pos);
            if (seg_len < 2 || pos + seg_len > data.size())
                throw std::invalid_argument("invalid JPEG segment length");
            const bool is_sof = (marker >= 0xc0 && marker <= 0xcf) &&
                                marker != 0xc4 && marker != 0xc8 && marker != 0xcc;
            if (is_sof) {
                if (seg_len < 7) throw std::invalid_argument("truncated JPEG SOF segment");
                const uint16_t h = read_be16(data.data() + pos + 3);
                const uint16_t w = read_be16(data.data() + pos + 5);
                check_image_dimensions(static_cast<int64_t>(w), static_cast<int64_t>(h));
                return {static_cast<int>(w), static_cast<int>(h)};
            }
            pos += seg_len;
        }
        throw std::invalid_argument("JPEG missing SOF dimensions");
    }

    throw std::invalid_argument("only PNG and JPEG images are supported");
}

inline int hex_nibble(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

inline ImageInput decode_hex_image(std::string_view spec, size_t remaining_bytes) {
    const auto colon = spec.find(':');
    if (colon == std::string_view::npos || colon == 0 || colon + 1 >= spec.size())
        throw std::invalid_argument("invalid img= specification");
    const std::string_view off_sv = spec.substr(0, colon);
    const std::string_view hex_sv = spec.substr(colon + 1);

    size_t offset = 0;
    const auto [p, ec] = std::from_chars(off_sv.data(), off_sv.data() + off_sv.size(), offset);
    if (ec != std::errc{} || p != off_sv.data() + off_sv.size())
        throw std::invalid_argument("invalid image offset");
    if ((hex_sv.size() & 1u) != 0u)
        throw std::invalid_argument("invalid hex image length");
    const size_t nbytes = hex_sv.size() / 2;
    if (nbytes == 0 || nbytes > remaining_bytes)
        throw std::invalid_argument("image byte budget exceeded");

    ImageInput out;
    out.offset = offset;
    out.bytes.resize(nbytes);
    for (size_t i = 0; i < nbytes; ++i) {
        const int hi = hex_nibble(hex_sv[2 * i]);
        const int lo = hex_nibble(hex_sv[2 * i + 1]);
        if (hi < 0 || lo < 0) throw std::invalid_argument("invalid hex image data");
        out.bytes[i] = static_cast<uint8_t>((hi << 4) | lo);
    }
    inspect_image_container(out.bytes);
    return out;
}

inline std::vector<uint8_t> read_image_file(const std::string& path, size_t remaining_bytes) {
    if (path.empty()) throw std::invalid_argument("empty image path");
    std::FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) throw std::invalid_argument("cannot open image file: " + path);
    std::vector<uint8_t> bytes;
    uint8_t buf[16384];
    for (;;) {
        const size_t got = std::fread(buf, 1, sizeof(buf), fp);
        if (got > 0) {
            if (got > remaining_bytes - bytes.size()) {
                std::fclose(fp);
                throw std::invalid_argument("image byte budget exceeded");
            }
            bytes.insert(bytes.end(), buf, buf + got);
        }
        if (got < sizeof(buf)) {
            const bool err = std::ferror(fp) != 0;
            std::fclose(fp);
            if (err) throw std::invalid_argument("failed reading image file: " + path);
            break;
        }
    }
    if (bytes.empty()) throw std::invalid_argument("empty image file: " + path);
    inspect_image_container(bytes);
    return bytes;
}

inline void validate_request_images(Tokens prompt, const std::vector<ImageInput>& images,
                                    bool vision_enabled, Token img_token) {
    if (!images.empty() && !vision_enabled)
        throw std::invalid_argument("vision is disabled");
    if (images.size() > max_images)
        throw std::invalid_argument("too many images");

    size_t total_bytes = 0;
    for (size_t i = 0; i < images.size(); ++i) {
        const auto& im = images[i];
        if (im.bytes.empty() || im.bytes.size() > max_image_bytes - total_bytes)
            throw std::invalid_argument("image byte budget exceeded");
        total_bytes += im.bytes.size();
        inspect_image_container(im.bytes);
        if (i > 0 && im.offset <= images[i - 1].offset)
            throw std::invalid_argument("image offsets must be strictly increasing");
        if (im.offset >= prompt.size())
            throw std::invalid_argument("image offset out of range");
        if (im.offset + 1 == prompt.size())
            throw std::invalid_argument("prompt must end with text");
        if (img_token < 0 || prompt[im.offset] != img_token)
            throw std::invalid_argument("image offset does not select an image placeholder token");
    }

    if (vision_enabled) {
        if (img_token < 0) throw std::invalid_argument("missing image placeholder token");
        size_t placeholders = 0;
        for (Token t : prompt) {
            if (t == img_token) ++placeholders;
        }
        if (placeholders != images.size())
            throw std::invalid_argument("image count does not match image placeholders in prompt");
    }
}

// Distinguish recoverable client image decode/size errors from fatal GPU/CUDA failures.
inline bool is_recoverable_encode_error(std::string_view msg) {
    // Fatal GPU/runtime keywords from Basalt's mistral5/vision.cpp and session_prompt.cpp.
    static constexpr std::string_view kFatal[] = {
        "cuda", "CUDA", "cuBLAS", "cublas", "stream", "reclaim", "pinning",
        "device", "out of memory", "no room on the card", "reading the image tokens",
        "illegal", "launch failure", "encoder's buffers", "encoder's weights", "streaming a layer",
    };
    for (const auto kw : kFatal) {
        if (msg.find(kw) != std::string_view::npos) return false;
    }
    return true;
}

}  // namespace yskn::nano

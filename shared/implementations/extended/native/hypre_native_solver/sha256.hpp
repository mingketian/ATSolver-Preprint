#ifndef AUTOPCG_HYPRE_NATIVE_SHA256_HPP
#define AUTOPCG_HYPRE_NATIVE_SHA256_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace autopcg {

class Sha256 {
 public:
  using Digest = std::array<unsigned char, 32>;

  Sha256()
      : state_{0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
               0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U} {}

  void update(const void* source, std::size_t size) {
    if (finished_) throw std::runtime_error("SHA-256 update after finish");
    if (size > std::numeric_limits<std::uint64_t>::max() - total_bytes_) {
      throw std::runtime_error("SHA-256 input length overflows");
    }
    const auto* input = static_cast<const unsigned char*>(source);
    total_bytes_ += static_cast<std::uint64_t>(size);
    while (size > 0) {
      const std::size_t take =
          size < block_.size() - block_size_ ? size : block_.size() - block_size_;
      std::memcpy(block_.data() + block_size_, input, take);
      block_size_ += take;
      input += take;
      size -= take;
      if (block_size_ == block_.size()) {
        transform(block_.data());
        block_size_ = 0;
      }
    }
  }

  Digest finish() {
    if (finished_) throw std::runtime_error("SHA-256 finish called twice");
    const std::uint64_t bit_length = total_bytes_ * 8U;
    unsigned char padding[64] = {0x80U};
    const std::size_t padding_size = block_size_ < 56U
        ? 56U - block_size_ : 120U - block_size_;
    update(padding, padding_size);
    unsigned char length[8];
    for (std::size_t index = 0; index < 8; ++index) {
      length[7U - index] = static_cast<unsigned char>(bit_length >> (index * 8U));
    }
    update(length, sizeof(length));
    if (block_size_ != 0) throw std::runtime_error("SHA-256 padding drifted");
    finished_ = true;
    Digest output{};
    for (std::size_t index = 0; index < state_.size(); ++index) {
      output[index * 4U] = static_cast<unsigned char>(state_[index] >> 24U);
      output[index * 4U + 1U] = static_cast<unsigned char>(state_[index] >> 16U);
      output[index * 4U + 2U] = static_cast<unsigned char>(state_[index] >> 8U);
      output[index * 4U + 3U] = static_cast<unsigned char>(state_[index]);
    }
    return output;
  }

 private:
  static std::uint32_t rotate_right(std::uint32_t value, unsigned int count) {
    return (value >> count) | (value << (32U - count));
  }

  static std::uint32_t read_be32(const unsigned char* input) {
    return (static_cast<std::uint32_t>(input[0]) << 24U) |
           (static_cast<std::uint32_t>(input[1]) << 16U) |
           (static_cast<std::uint32_t>(input[2]) << 8U) |
           static_cast<std::uint32_t>(input[3]);
  }

  void transform(const unsigned char* input) {
    static constexpr std::uint32_t constants[64] = {
        0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U,
        0x3956c25bU, 0x59f111f1U, 0x923f82a4U, 0xab1c5ed5U,
        0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U,
        0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U,
        0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU,
        0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
        0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U,
        0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U,
        0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U,
        0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U,
        0xa2bfe8a1U, 0xa81a664bU, 0xc24b8b70U, 0xc76c51a3U,
        0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
        0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U,
        0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
        0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U,
        0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U};
    std::uint32_t words[64];
    for (std::size_t index = 0; index < 16; ++index) {
      words[index] = read_be32(input + index * 4U);
    }
    for (std::size_t index = 16; index < 64; ++index) {
      const std::uint32_t s0 = rotate_right(words[index - 15U], 7U) ^
          rotate_right(words[index - 15U], 18U) ^ (words[index - 15U] >> 3U);
      const std::uint32_t s1 = rotate_right(words[index - 2U], 17U) ^
          rotate_right(words[index - 2U], 19U) ^ (words[index - 2U] >> 10U);
      words[index] = words[index - 16U] + s0 + words[index - 7U] + s1;
    }
    std::uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
    std::uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];
    for (std::size_t index = 0; index < 64; ++index) {
      const std::uint32_t sum1 = rotate_right(e, 6U) ^ rotate_right(e, 11U) ^
          rotate_right(e, 25U);
      const std::uint32_t choose = (e & f) ^ ((~e) & g);
      const std::uint32_t temporary1 = h + sum1 + choose + constants[index] + words[index];
      const std::uint32_t sum0 = rotate_right(a, 2U) ^ rotate_right(a, 13U) ^
          rotate_right(a, 22U);
      const std::uint32_t majority = (a & b) ^ (a & c) ^ (b & c);
      const std::uint32_t temporary2 = sum0 + majority;
      h = g;
      g = f;
      f = e;
      e = d + temporary1;
      d = c;
      c = b;
      b = a;
      a = temporary1 + temporary2;
    }
    state_[0] += a;
    state_[1] += b;
    state_[2] += c;
    state_[3] += d;
    state_[4] += e;
    state_[5] += f;
    state_[6] += g;
    state_[7] += h;
  }

  std::array<std::uint32_t, 8> state_;
  std::array<unsigned char, 64> block_{};
  std::size_t block_size_ = 0;
  std::uint64_t total_bytes_ = 0;
  bool finished_ = false;
};

}  // namespace autopcg

#endif

/*
 * cifrar_r.cpp — Cifrar-R: flood-resistant version of Cifrar (Enc3)
 *
 * Same algorithm as Enc3-R in enc3_lib.cpp (Semantic-Communication-Pipeline
 * repo), packaged as the `cifrar_r` Python module for the GAN-SeCom pipeline:
 *
 *   * keyed per-chunk padding, used by the receiver as a sync pattern to
 *     re-find the data after inserted (flooded) or deleted bits;
 *   * keyed 32-bit MAC (SipHash-2-4) over nonce, stream, chunk index, data;
 *   * fresh padding per frame / session (no replay, no frame alignment).
 *
 * Added here: erasure-aware decoding. A received value of 2 marks an erased
 * bit (e.g. a symbol the demodulator found far too strong or exactly zero —
 * a flooded or nulled symbol). Erasures are skipped in the majority vote and
 * left out of padding matching (a mostly-erased window gives no evidence).
 * Plain 0/1 input decodes exactly as in enc3_lib.cpp. The search budget is
 * 64 comparisons per bit (1000 there): the GAN latent frame is ~50× larger,
 * so a jammed frame would otherwise take tens of seconds to give up on.
 *
 * The original Cifrar (Enc3) lives in cifrar.py; the Enc3 functions below are
 * kept only for the standalone test.
 *
 * Build (Python module):   ./build_cifrar_r.sh
 * Build (standalone test): g++ -O2 -std=c++17 -o cifrar_r_test cifrar_r.cpp -DSTANDALONE_TEST
 */

#include <vector>
#include <string>
#include <random>
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <sstream>
#include <climits>

// =====================================================================
//  Types
// =====================================================================

using Bits = std::vector<int>;

// =====================================================================
//  String <-> Bits
// =====================================================================

static Bits string_to_bits(const std::string &s) {
    Bits b;
    b.reserve(s.size() * 8);
    for (char c : s)
        for (int i = 0; i < 8; i++)
            b.push_back((c >> i) & 1);
    return b;
}

static std::string bits_to_string(const Bits &b) {
    std::string s;
    s.reserve(b.size() / 8 + 1);
    for (size_t i = 0; i < b.size(); i += 8) {
        char c = 0;
        for (int j = 0; j < 8 && i + j < b.size(); j++)
            c |= (b[i + j] << j);
        s.push_back(c);
    }
    return s;
}

// =====================================================================
//  Key
// =====================================================================

struct Key {
    std::vector<uint32_t> constants;
    uint32_t mask;
};

static Key generate_key(uint32_t seed) {
    std::mt19937 rng(seed);
    Key k;
    k.constants.resize(6);
    for (int i = 0; i < 6; i++)
        k.constants[i] = rng();
    k.mask = rng();
    return k;
}

// =====================================================================
//  Bit Operations
// =====================================================================

static Bits xor_bits(Bits a, const Bits &b) {
    for (size_t i = 0; i < a.size(); i++)
        a[i] ^= b[i % b.size()];
    return a;
}

static Bits rotate_left(Bits a, int k) {
    int n = (int)a.size();
    Bits r(n);
    for (int i = 0; i < n; i++)
        r[i] = a[((i - k) % n + n) % n];
    return r;
}

static Bits rotate_right(Bits a, int k) {
    return rotate_left(a, (int)a.size() - k);
}

static Bits reverse_bits(Bits a) {
    std::reverse(a.begin(), a.end());
    return a;
}

static Bits swap_halves(Bits a) {
    size_t mid = a.size() / 2;
    Bits r;
    r.reserve(a.size());
    r.insert(r.end(), a.begin() + mid, a.end());
    r.insert(r.end(), a.begin(), a.begin() + mid);
    return r;
}

// =====================================================================
//  Hash (MAC)
// =====================================================================

static uint32_t simple_hash(const Bits &b) {
    uint32_t h = 0x9e3779b9;
    for (size_t i = 0; i < b.size(); i++)
        h ^= (b[i] + (h << 6) + (h >> 2));
    return h;
}

// =====================================================================
//  Padding — NOW DETERMINISTIC (seeded from key + chunk index)
// =====================================================================

static Bits apply_padding(Bits data, uint32_t pad_seed) {
    std::mt19937 rng(pad_seed);

    int x = rng() % 3 + 8; // CHANGED: Now gives 8, 9, or 10

    Bits result;
    result.reserve(data.size() * (1 + x));

    // Process 1 bit at a time
    for (size_t i = 0; i < data.size(); i++) {
        result.push_back(data[i]);
        for (int j = 0; j < x; j++)
            result.push_back(rng() & 1);
    }

    uint32_t mac = simple_hash(result);

    // Prepend metadata: 4 bits for x, 32 bits for MAC
    Bits meta;
    meta.reserve(36 + result.size());

    for (int i = 0; i < 4; i++) // CHANGED: 4 bits to safely store 8, 9, 10
        meta.push_back((x >> i) & 1);
    for (int i = 0; i < 32; i++)
        meta.push_back((mac >> i) & 1);

    meta.insert(meta.end(), result.begin(), result.end());
    return meta;
}

static Bits remove_padding(const Bits &data, bool &tampered) {
    if (data.size() < 36) { // CHANGED: Metadata is 36 bits long
        tampered = true;
        return {};
    }

    int x = 0;
    for (int i = 0; i < 4; i++) // CHANGED: Read 4 bits
        x |= (data[i] << i);

    uint32_t expected_mac = 0;
    for (int i = 0; i < 32; i++)
        expected_mac |= ((uint32_t)data[4 + i] << i); // CHANGED: offset by 4

    Bits stream(data.begin() + 36, data.end()); // CHANGED: offset by 36

    uint32_t actual_mac = simple_hash(stream);
    tampered = (actual_mac != expected_mac);

    Bits result;
    
    // Grab 1 bit, skip x padding bits
    for (size_t i = 0; i < stream.size();) {
        result.push_back(stream[i++]);
        i += x; 
    }
    return result;
}

// =====================================================================
//  Chunk-level encrypt / decrypt
// =====================================================================

// XOR → rotate → swap → reverse (stages 1-4, shared by Enc3 and Enc3-R)
static Bits scramble_chunk(Bits s, const Key &k) {
    for (int i = 1; i <= 6; i++) {
        if (k.mask & (1u << i)) {
            Bits c(26);
            for (int j = 0; j < 26; j++)
                c[j] = (k.constants[i - 1] >> j) & 1;
            s = xor_bits(s, c);
        }
    }
    s = rotate_left(s, 3);
    s = swap_halves(s);
    s = reverse_bits(s);
    return s;
}

static Bits unscramble_chunk(Bits s, const Key &k) {
    s = reverse_bits(s);
    s = swap_halves(s);
    s = rotate_right(s, 3);

    for (int i = 6; i >= 1; i--) {
        if (k.mask & (1u << i)) {
            Bits c(26);
            for (int j = 0; j < 26; j++)
                c[j] = (k.constants[i - 1] >> j) & 1;
            s = xor_bits(s, c);
        }
    }
    return s;
}

static Bits encrypt_chunk(Bits s, Key &k, uint32_t pad_seed) {
    return apply_padding(scramble_chunk(s, k), pad_seed);
}

static Bits decrypt_chunk(Bits s, Key &k, bool &tampered) {
    s = remove_padding(s, tampered);
    return unscramble_chunk(s, k);
}

// =====================================================================
//  PUBLIC API — called from Python
// =====================================================================

struct EncryptResult {
    std::string ciphertext;     // encrypted bytes
    int         num_bits_orig;  // original bit count (for trimming on decrypt)
    bool        ok;
};

struct DecryptResult {
    std::string plaintext;
    bool        tampered;       // true if any chunk failed MAC
};

/*
 * encrypt_data(data, seed)
 * data : raw bytes (the serialised tensor)
 * seed : symmetric key seed (shared secret)
 * Returns EncryptResult with the ciphertext bytes.
 */
EncryptResult encrypt_data(const std::string &data, uint32_t seed) {
    Key key = generate_key(seed);
    Bits bits = string_to_bits(data);
    int  orig_len = (int)bits.size();

    // Derive per-chunk padding seeds deterministically
    std::mt19937 pad_rng(seed ^ 0xDEADBEEF);

    Bits encrypted_all;

    for (size_t i = 0; i < bits.size(); i += 26) {
        Bits chunk;
        for (size_t j = i; j < i + 26 && j < bits.size(); j++)
            chunk.push_back(bits[j]);
        while (chunk.size() < 26) chunk.push_back(0);

        uint32_t ps = pad_rng();
        Bits enc = encrypt_chunk(chunk, key, ps);
        encrypted_all.insert(encrypted_all.end(), enc.begin(), enc.end());
    }

    EncryptResult r;
    r.ciphertext   = bits_to_string(encrypted_all);
    r.num_bits_orig = orig_len;
    r.ok            = true;
    return r;
}

/*
 * decrypt_data(ciphertext, seed, num_bits_orig, chunk_bit_len)
 * ciphertext     : encrypted bytes from encrypt_data
 * seed           : same seed used for encryption
 * num_bits_orig  : original plaintext bit count
 *
 * Because padding x is random-per-chunk, we need to know the exact
 * encrypted chunk sizes. We re-derive them from the deterministic seed.
 */
DecryptResult decrypt_data(const std::string &ciphertext, uint32_t seed,
                           int num_bits_orig) {
    Key key = generate_key(seed);
    Bits all_bits = string_to_bits(ciphertext);

    // Re-derive padding parameters to know chunk boundaries
    std::mt19937 pad_rng(seed ^ 0xDEADBEEF);

    int num_chunks = (num_bits_orig + 25) / 26;

    DecryptResult result;
    result.tampered = false;

    Bits final_bits;
    size_t offset = 0;

    for (int c = 0; c < num_chunks; c++) {
        // Re-derive x for this chunk (same sequence as encrypt)
        std::mt19937 chunk_rng(pad_rng());  // same seed as used in encrypt
        int x = chunk_rng() % 3 + 8; // CHANGED: Matches the 8, 9, 10 logic

        // Compute this chunk's encrypted bit length
        // 26 data bits. Each individual bit gets x padding bits.
        // padded_len = 26 * (1 + x)
        int padded_stream_len = 26 * (1 + x);
        int chunk_enc_bits = 36 + padded_stream_len; // CHANGED: 36 bit metadata

        if (offset + chunk_enc_bits > all_bits.size()) {
            // Truncated — take what we have
            chunk_enc_bits = (int)all_bits.size() - (int)offset;
        }

        Bits chunk(all_bits.begin() + offset, all_bits.begin() + offset + chunk_enc_bits);
        offset += chunk_enc_bits;

        bool chunk_tampered = false;
        Bits dec = decrypt_chunk(chunk, key, chunk_tampered);
        if (chunk_tampered)
            result.tampered = true;

        final_bits.insert(final_bits.end(), dec.begin(), dec.end());
    }

    // Trim to original length
    if ((int)final_bits.size() > num_bits_orig)
        final_bits.resize(num_bits_orig);

    result.plaintext = bits_to_string(final_bits);
    return result;
}

// =====================================================================
//  Enc3-R — flood-resistant variant
//
//  Enc3 locates chunk i by adding up the lengths of chunks 0..i-1, so a
//  single inserted (flooded) or deleted bit misaligns every later chunk.
//  Enc3-R keeps the same scrambling and 1-to-X padding, but:
//
//    * x and the padding bits of every chunk are derived from
//      (key, nonce, stream, chunk index). The receiver therefore knows
//      every padding bit in advance and uses them as a keyed sync pattern:
//      it tracks the stream group by group and, when the padding stops
//      matching, re-locks after the junk. Inserted bits only shift the
//      stream, so the data around them is recovered, not lost.
//    * The MAC is keyed (SipHash-2-4) and covers nonce, stream, chunk
//      index and data bits, so an attacker cannot recompute it, and chunks
//      from an old frame cannot be replayed into a new one.
//    * MAC bits are interleaved with the data bits, so every payload bit
//      sits next to known padding. x is no longer transmitted.
//
//  Chunk layout (26 groups, same length as Enc3):
//    group i = [d_i][m_i][m_{i+26} if i < 6][pad * x]
// =====================================================================

static const int CHUNK_BITS   = 26;
static const int MAC_BITS     = 32;
static const int PAYLOAD_BITS = CHUNK_BITS + MAC_BITS;

// Payload bits carried by group i; slot q holds payload[i + CHUNK_BITS * q]
// (payload = 26 data bits followed by the 32 MAC bits)
static int group_payload(int i) {
    return i < MAC_BITS - CHUNK_BITS ? 3 : 2;
}

static inline uint64_t rotl64(uint64_t v, int b) {
    return (v << b) | (v >> (64 - b));
}

static uint64_t siphash24(const uint64_t k[2], const uint8_t *in, size_t len) {
    uint64_t v0 = 0x736f6d6570736575ULL ^ k[0];
    uint64_t v1 = 0x646f72616e646f6dULL ^ k[1];
    uint64_t v2 = 0x6c7967656e657261ULL ^ k[0];
    uint64_t v3 = 0x7465646279746573ULL ^ k[1];

    auto sip_round = [&]() {
        v0 += v1; v1 = rotl64(v1, 13); v1 ^= v0; v0 = rotl64(v0, 32);
        v2 += v3; v3 = rotl64(v3, 16); v3 ^= v2;
        v0 += v3; v3 = rotl64(v3, 21); v3 ^= v0;
        v2 += v1; v1 = rotl64(v1, 17); v1 ^= v2; v2 = rotl64(v2, 32);
    };

    size_t end = len - (len % 8);
    for (size_t i = 0; i < end; i += 8) {
        uint64_t m = 0;
        for (int j = 0; j < 8; j++)
            m |= (uint64_t)in[i + j] << (8 * j);
        v3 ^= m; sip_round(); sip_round(); v0 ^= m;
    }

    uint64_t b = (uint64_t)len << 56;
    for (size_t j = 0; j < len % 8; j++)
        b |= (uint64_t)in[end + j] << (8 * j);
    v3 ^= b; sip_round(); sip_round(); v0 ^= b;

    v2 ^= 0xff;
    sip_round(); sip_round(); sip_round(); sip_round();
    return v0 ^ v1 ^ v2 ^ v3;
}

struct MacKey {
    uint64_t k[2];
};

static MacKey derive_mac_key(uint32_t seed) {
    std::mt19937_64 rng((uint64_t)seed ^ 0x656E63335F6D6163ULL);
    MacKey mk;
    mk.k[0] = rng();
    mk.k[1] = rng();
    return mk;
}

static void put_u32(std::vector<uint8_t> &m, uint32_t v) {
    for (int i = 0; i < 4; i++) m.push_back((v >> (8 * i)) & 0xff);
}

static void put_u64(std::vector<uint8_t> &m, uint64_t v) {
    for (int i = 0; i < 8; i++) m.push_back((v >> (8 * i)) & 0xff);
}

static std::vector<uint8_t> chunk_context(char tag, uint64_t nonce,
                                          uint32_t stream, uint32_t idx) {
    std::vector<uint8_t> m = {(uint8_t)tag};
    put_u64(m, nonce);
    put_u32(m, stream);
    put_u32(m, idx);
    return m;
}

// Per-chunk padding plan — identical at TX and RX, never transmitted
struct ChunkPlan {
    int  x;
    Bits pad;   // CHUNK_BITS * x padding bits in transmission order
};

static ChunkPlan plan_chunk(const MacKey &mk, uint64_t nonce,
                            uint32_t stream, uint32_t idx) {
    std::vector<uint8_t> m = chunk_context('P', nonce, stream, idx);
    std::mt19937 rng((uint32_t)siphash24(mk.k, m.data(), m.size()));

    ChunkPlan p;
    p.x = rng() % 3 + 8;
    p.pad.resize(CHUNK_BITS * p.x);
    for (auto &b : p.pad)
        b = rng() & 1;
    return p;
}

static uint32_t chunk_mac(const MacKey &mk, uint64_t nonce, uint32_t stream,
                          uint32_t idx, const Bits &data) {
    std::vector<uint8_t> m = chunk_context('M', nonce, stream, idx);
    uint32_t packed = 0;
    for (int i = 0; i < CHUNK_BITS; i++)
        packed |= (uint32_t)data[i] << i;
    put_u32(m, packed);
    return (uint32_t)siphash24(mk.k, m.data(), m.size());
}

static std::vector<int> resolve_chunk_ids(std::vector<int> ids, int num_bits) {
    int n_chunks = (num_bits + CHUNK_BITS - 1) / CHUNK_BITS;
    if (ids.empty()) {
        for (int c = 0; c < n_chunks; c++) ids.push_back(c);
    }
    for (int c : ids)
        if (c < 0 || c >= n_chunks)
            throw std::out_of_range("chunk id out of range");
    return ids;
}

// One group of the frame template: n_pay payload bits, then x padding bits
struct Group {
    int        chunk;   // position in chunk_ids
    int        index;   // group index inside its chunk (0..25)
    long       start;   // template position of the group's first payload bit
    int        n_pay;
    int        x;
    const int *pad;
};

// Matches a received (possibly flooded) stream against the frame template.
// Erased bits (2) carry no information: they are left out of every count,
// and a window that is mostly erased gives no evidence either way.
// Template bit t occupies coded positions [t*rep + off, t*rep + off + rep).
struct Tracker {
    const Bits               &rx;
    const std::vector<Group> &groups;
    int                       rep;
    long                      budget;     // max bit comparisons spent on searching
    long                      end_off;    // offset that aligns the template end with rx's end
    mutable long              work = 0;

    long pad_pos(const Group &G, long off) const {
        return (G.start + G.n_pay) * rep + off;
    }

    // Mismatching padding bits of group g (first n of them if n >= 0), over
    // the non-erased copies; INT_MAX if they do not fit in rx. Stops early
    // once above `limit`. `seen` receives the number of non-erased copies.
    int group_mismatches(size_t g, long off, int limit, int n = -1, long *seen = nullptr) const {
        const Group &G = groups[g];
        int  len = n < 0 ? G.x : std::min(n, G.x);
        long c0  = pad_pos(G, off);
        if (c0 < 0 || c0 + (long)len * rep > (long)rx.size())
            return INT_MAX;
        int  bad = 0;
        long cnt = 0;
        for (int j = 0; j < len; j++, work += rep)
            for (int r = 0; r < rep; r++) {
                int v = rx[c0 + (long)j * rep + r];
                if (v == 2)
                    continue;
                cnt++;
                if (v != G.pad[j] && ++bad > limit) {
                    if (seen) *seen = cnt;
                    return bad;
                }
            }
        if (seen) *seen = cnt;
        return bad;
    }

    // Mismatches over the padding of groups g, g+1, ... (about `want` coded
    // bits, erased or not). INT_MAX if the window runs off rx or exceeds
    // `limit`. `total` = coded bits covered, `seen` = non-erased among them.
    int window_mismatches(size_t g, long off, long want, int limit, long *total, long *seen) const {
        int bad = 0;
        *total = *seen = 0;
        for (size_t h = g; h < groups.size() && *total < want; h++) {
            long s = 0;
            int  b = group_mismatches(h, off, limit - bad, -1, &s);
            if (b == INT_MAX || (bad += b) > limit)
                return INT_MAX;
            *total += (long)groups[h].x * rep;
            *seen  += s;
        }
        return bad;
    }

    // Full window at min_match, or a shorter prefix almost perfectly — the
    // latter still locks when another burst falls inside the full window
    bool window_ok(size_t g, long off, long want, double min_match) const {
        // Cheap reject first: ≤ 25 % of the first 16 padding bits may differ
        long head, head_seen;
        if (window_mismatches(g, off, 16L * rep, 4 * rep, &head, &head_seen) == INT_MAX)
            return false;

        for (long w : {want, want / 2, want / 4}) {
            double need = w == want ? min_match : w == want / 2 ? 0.9 : 0.95;
            long total, seen;
            int  bad = window_mismatches(g, off, w, (int)((1.0 - need) * w), &total, &seen);
            if (bad == INT_MAX || total == 0 || 2 * seen < total)
                continue;           // mostly erased: no evidence either way
            if (total < w) {
                // Cut short by the end of the template. With too few bits left
                // to tell a lock from chance, only trust the end-aligned offset.
                if (total < 48L * rep && off != end_off)
                    return false;
                need = std::max(need, 0.9);
            }
            if (bad <= (1.0 - need) * seen)
                return true;
        }
        return false;
    }

    // Majority vote over the non-erased copies of template bit t
    int read_bit(long t, long off) const {
        long c0 = t * rep + off;
        if (c0 < 0 || c0 + rep > (long)rx.size())
            return 0;
        int ones = 0, seen = 0;
        for (int r = 0; r < rep; r++) {
            if (rx[c0 + r] == 2)
                continue;
            ones += rx[c0 + r];
            seen++;
        }
        return 2 * ones > seen;
    }

    Bits read_payload(const Group &G, long off) const {
        Bits b(G.n_pay);
        for (int q = 0; q < G.n_pay; q++)
            b[q] = read_bit(G.start + q, off);
        return b;
    }

    // Re-find the offset of group g: try off, off+1, off-1, ... (back bits
    // backwards for deletions, fwd bits forwards for junk). Gives up once
    // the search budget is spent, so a flood storm cannot stall the receiver.
    bool reacquire(size_t g, long off, long back, long fwd, long want,
                   double min_match, long *found) const {
        long hit = LONG_MIN;
        for (long d = 0; d <= fwd && hit == LONG_MIN && work < budget; d++) {
            if (pad_pos(groups[g], off + d) > (long)rx.size() && d > back)
                break;
            if (window_ok(g, off + d, want, min_match))
                hit = off + d;
            else if (d > 0 && d <= back && window_ok(g, off - d, want, min_match))
                hit = off - d;
        }
        if (hit == LONG_MIN)
            return false;

        // With rep > 1, offsets a few coded bits away also partly match — keep
        // the one with the lowest mismatch rate over its non-erased bits
        long   total, seen;
        long   best      = hit;
        int    bad0      = window_mismatches(g, hit, want, INT_MAX, &total, &seen);
        double best_rate = (double)bad0 / std::max(seen, 1L);
        for (long s = hit - rep; s <= hit + rep; s++) {
            if (s == hit)
                continue;
            int bad = window_mismatches(g, s, want, INT_MAX, &total, &seen);
            if (bad == INT_MAX || 2 * seen < total)
                continue;
            double rate = (double)bad / std::max(seen, 1L);
            if (rate < best_rate) {
                best      = s;
                best_rate = rate;
            }
        }
        *found = best;
        return true;
    }
};

// plaintext holds the verified chunks, plus a best-guess (UNVERIFIED) decode
// of chunks that stayed in sync but failed the MAC (chunk_synced && !chunk_ok)
// — usually a few noisy bits; the caller decides whether to use or erase it.
// Chunks where sync was lost, and unrequested chunks, decode as zero bits.
struct Enc3rResult {
    std::string       plaintext;
    std::vector<bool> chunk_ok;        // one flag per requested chunk: MAC verified
    std::vector<bool> chunk_synced;    // tracker stayed in sync through the chunk
    int               chunks_lost;
    long              skipped_bits;    // junk discarded while resynchronising
    long              missing_bits;    // bits deleted from the stream
    long              trailing_bits;   // bits after the last chunk (ignored)
    long              overflow_bits;   // dropped because the receive buffer was full
    long              padding_errors;  // mismatching padding bits while in sync
    bool              tampered;        // any lost chunk, junk, deletion or overflow
};

/*
 * enc3r_encrypt(data, seed, nonce, stream, chunk_ids)
 * nonce     : per-frame / per-session number (need not be secret, must not repeat)
 * stream    : message type, keeps MACs of different messages apart
 * chunk_ids : which 26-bit chunks to send (empty = all) — used for retransmission
 * Returns the Enc3-R bit stream (one int per bit).
 */
Bits enc3r_encrypt(const std::string &data, uint32_t seed, uint64_t nonce,
                   uint32_t stream, std::vector<int> chunk_ids) {
    Key    key  = generate_key(seed);
    MacKey mk   = derive_mac_key(seed);
    Bits   bits = string_to_bits(data);
    chunk_ids   = resolve_chunk_ids(chunk_ids, (int)bits.size());

    Bits out;
    for (int c : chunk_ids) {
        Bits chunk(CHUNK_BITS, 0);
        for (int j = 0; j < CHUNK_BITS && c * CHUNK_BITS + j < (int)bits.size(); j++)
            chunk[j] = bits[c * CHUNK_BITS + j];

        Bits      s   = scramble_chunk(chunk, key);
        ChunkPlan p   = plan_chunk(mk, nonce, stream, c);
        uint32_t  mac = chunk_mac(mk, nonce, stream, c, s);

        Bits payload(s);
        for (int j = 0; j < MAC_BITS; j++)
            payload.push_back((mac >> j) & 1);

        for (int i = 0; i < CHUNK_BITS; i++) {
            for (int q = 0; q < group_payload(i); q++)
                out.push_back(payload[i + CHUNK_BITS * q]);
            out.insert(out.end(), p.pad.begin() + i * p.x, p.pad.begin() + (i + 1) * p.x);
        }
    }
    return out;
}

/*
 * enc3r_decrypt(rx, seed, nonce, stream, num_bits_orig, chunk_ids, rep, ...)
 * rx            : received bits, possibly with junk inserted or bits deleted
 * rep           : repetition factor if rx is still repetition-coded (1 otherwise);
 *                 tracking the coded bits handles insertions of any length
 * max_skip      : junk Enc3-R bits searched past per re-lock (grows after a miss)
 * min_match     : fraction of padding bits that must match to accept a position
 * buffer_factor : receive buffer = buffer_factor × expected size; rest is dropped
 *
 * Where the stream jumped inside a chunk, the few payload bits next to the
 * jump are ambiguous; up to 64 readings are checked against the MAC
 * (costs ≤ 6 of its 32 bits of forgery resistance).
 */
Enc3rResult enc3r_decrypt(Bits rx, uint32_t seed, uint64_t nonce, uint32_t stream,
                          int num_bits_orig, std::vector<int> chunk_ids, int rep,
                          long max_skip, double min_match, double buffer_factor) {
    Key    key   = generate_key(seed);
    MacKey mk    = derive_mac_key(seed);
    chunk_ids    = resolve_chunk_ids(chunk_ids, num_bits_orig);
    rep          = std::max(rep, 1);
    size_t n_req = chunk_ids.size();

    // Frame template: the groups of every requested chunk, back to back
    std::vector<ChunkPlan> plans;
    plans.reserve(n_req);   // Group::pad points into these — no reallocation
    std::vector<Group> groups;
    long t = 0;
    for (size_t k = 0; k < n_req; k++) {
        plans.push_back(plan_chunk(mk, nonce, stream, chunk_ids[k]));
        const ChunkPlan &p = plans.back();
        for (int i = 0; i < CHUNK_BITS; i++) {
            groups.push_back({(int)k, i, t, group_payload(i), p.x, p.pad.data() + i * p.x});
            t += group_payload(i) + p.x;
        }
    }

    Enc3rResult r{};
    long cap = (long)(buffer_factor * t * rep);
    if ((long)rx.size() > cap) {
        r.overflow_bits = (long)rx.size() - cap;
        rx.resize(cap);
    }

    // The rep copies of a bit are identical, so windows are sized in template
    // bits: 192 independent padding bits keep a false lock below ~1e-10 per
    // candidate offset. The search budget allows ~64 comparisons per bit.
    Tracker tr{rx, groups, rep, 64 * t * rep, (long)rx.size() - t * rep};
    long skip = max_skip * rep;
    long back = std::min(skip, 64L * rep);
    long want = 192L * rep;

    // Alternative readings of a group's payload where the stream jumped
    struct Ambiguity {
        int               index;
        std::vector<Bits> options;   // options[0] = most likely
    };
    std::vector<Bits> payload(n_req, Bits(PAYLOAD_BITS, 0));   // most likely reading
    std::vector<std::vector<Ambiguity>> amb(n_req);
    std::vector<bool> synced(n_req, true);

    long off   = 0;      // coded offset of the template inside rx
    long slack = 0;      // extra search room after failed re-locks
    bool lost  = false;  // out of sync: re-lock at the next chunk start

    for (size_t g = 0; g < groups.size(); g++) {
        const Group &G = groups[g];
        int  tol     = std::max(1, (int)(0.15 * G.x * rep));
        bool resync  = lost ? G.index == 0 : tr.group_mismatches(g, off, tol) > tol;
        bool jumped  = false;
        long off_old = off;

        if (resync) {
            long found;
            long fwd = std::min(skip + slack, 4 * skip);
            // Out of sync, the old offset may be off in either direction
            long bk  = lost ? fwd : back;
            bool ok  = tr.reacquire(g, off, bk, fwd, want, min_match, &found);
            // Junk inside this group's own padding can spoil a short window
            // (end of frame) — lock on the next group instead
            if (!ok && !lost && g + 1 < groups.size())
                ok = tr.reacquire(g + 1, off, bk, fwd, want, min_match, &found);
            if (ok) {
                jumped = !lost && found != off;
                if (found > off) r.skipped_bits += found - off;
                else             r.missing_bits += off - found;
                off   = found;
                lost  = false;
                slack = 0;
            } else {
                lost   = true;
                slack += skip;
            }
        }
        if (lost)
            synced[G.chunk] = false;

        Bits got = tr.read_payload(G, off);
        if (!lost) {
            int pe = tr.group_mismatches(g, off, INT_MAX);
            if (pe != INT_MAX) r.padding_errors += pe;
        }

        if (jumped) {
            // The previous group may have passed its check on junk already
            // (only plausible if its padding showed mismatches)
            if (g > 0 && groups[g - 1].chunk == G.chunk &&
                tr.group_mismatches(g - 1, off_old, INT_MAX) > 0) {
                const Group &P = groups[g - 1];
                amb[G.chunk].push_back({P.index, {tr.read_payload(P, off_old),
                                                  tr.read_payload(P, off)}});
            }
            // Split s: payload bits before s sit at the old offset, the rest at
            // the new one. All-old first if the group's leading padding still
            // matches the old offset (junk came after the payload).
            Bits old_read = tr.read_payload(G, off_old);
            std::vector<Bits> opts;
            for (int s = 0; s <= G.n_pay; s++) {
                Bits b = got;
                for (int q = 0; q < s; q++) b[q] = old_read[q];
                opts.push_back(b);
            }
            if (tr.group_mismatches(g, off_old, INT_MAX, 2) < tr.group_mismatches(g, off, INT_MAX, 2))
                std::reverse(opts.begin(), opts.end());
            got = opts[0];
            amb[G.chunk].push_back({G.index, opts});
        }

        for (int q = 0; q < G.n_pay; q++)
            payload[G.chunk][G.index + CHUNK_BITS * q] = got[q];
    }

    int  n_chunks = (num_bits_orig + CHUNK_BITS - 1) / CHUNK_BITS;
    Bits final_bits(n_chunks * CHUNK_BITS, 0);
    r.chunk_ok.assign(n_req, false);

    for (size_t k = 0; k < n_req; k++) {
        Bits P = payload[k];
        const std::vector<Ambiguity> &A = amb[k];
        std::vector<int> pick(A.size(), 0);
        bool ok = false;

        for (int tries = 0; tries < 64 && !ok; tries++) {
            for (size_t a = 0; a < A.size(); a++) {
                const Bits &o = A[a].options[pick[a]];
                for (size_t q = 0; q < o.size(); q++)
                    P[A[a].index + CHUNK_BITS * q] = o[q];
            }
            uint32_t mac = 0;
            for (int j = 0; j < MAC_BITS; j++)
                mac |= (uint32_t)P[CHUNK_BITS + j] << j;
            ok = mac == chunk_mac(mk, nonce, stream, chunk_ids[k],
                                  Bits(P.begin(), P.begin() + CHUNK_BITS));

            // Next combination of readings (mixed-radix counter)
            size_t a = 0;
            while (a < A.size() && ++pick[a] == (int)A[a].options.size())
                pick[a++] = 0;
            if (a == A.size())
                break;
        }

        if (!ok) {
            r.chunks_lost++;
            if (synced[k]) {
                // Unverified best guess (see Enc3rResult)
                Bits guess = unscramble_chunk(Bits(payload[k].begin(), payload[k].begin() + CHUNK_BITS), key);
                std::copy(guess.begin(), guess.end(), final_bits.begin() + chunk_ids[k] * CHUNK_BITS);
            }
            continue;
        }
        r.chunk_ok[k] = true;
        Bits plain = unscramble_chunk(Bits(P.begin(), P.begin() + CHUNK_BITS), key);
        std::copy(plain.begin(), plain.end(), final_bits.begin() + chunk_ids[k] * CHUNK_BITS);
    }

    r.chunk_synced  = synced;
    r.trailing_bits = std::max(0L, (long)rx.size() - (t * rep + off));
    final_bits.resize(num_bits_orig);
    r.plaintext = bits_to_string(final_bits);
    r.tampered  = r.chunks_lost > 0 || r.skipped_bits > 0 ||
                  r.missing_bits > 0 || r.overflow_bits > 0;
    return r;
}

/*
 * keyed_hash(seed, data) — 64-bit SipHash of data under the shared key.
 * Used by the link protocol to derive a fresh session nonce after the handshake.
 */
uint64_t keyed_hash(uint32_t seed, const std::string &data) {
    MacKey mk = derive_mac_key(seed);
    std::vector<uint8_t> m = {'H'};
    m.insert(m.end(), data.begin(), data.end());
    return siphash24(mk.k, m.data(), m.size());
}

// =====================================================================
//  Pybind11 Bindings
// =====================================================================

#ifdef PYBIND11_BUILD

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>
namespace py = pybind11;

PYBIND11_MODULE(cifrar_r, m) {
    m.doc() = "cifrar_r — Cifrar-R flood-resistant cipher (Enc3-R) for GAN-SeCom";

    // Bit streams are numpy uint8 arrays: 0 / 1, and 2 = erased (decrypt input)

    py::class_<Enc3rResult>(m, "DecryptResult")
        .def_property_readonly("plaintext",
            [](const Enc3rResult &r) {
                return py::bytes(r.plaintext);
            })
        .def_readonly("chunk_ok",       &Enc3rResult::chunk_ok)
        .def_readonly("chunk_synced",   &Enc3rResult::chunk_synced)
        .def_readonly("chunks_lost",    &Enc3rResult::chunks_lost)
        .def_readonly("skipped_bits",   &Enc3rResult::skipped_bits)
        .def_readonly("missing_bits",   &Enc3rResult::missing_bits)
        .def_readonly("trailing_bits",  &Enc3rResult::trailing_bits)
        .def_readonly("overflow_bits",  &Enc3rResult::overflow_bits)
        .def_readonly("padding_errors", &Enc3rResult::padding_errors)
        .def_readonly("tampered",       &Enc3rResult::tampered);

    m.def("encrypt",
        [](py::bytes data, uint32_t seed, uint64_t nonce, uint32_t stream,
           std::vector<int> chunk_ids) {
            Bits bits = enc3r_encrypt(std::string(data), seed, nonce, stream, chunk_ids);
            py::array_t<uint8_t> out(bits.size());
            auto o = out.mutable_unchecked<1>();
            for (size_t i = 0; i < bits.size(); i++)
                o(i) = (uint8_t)bits[i];
            return out;
        },
        py::arg("data"), py::arg("seed"), py::arg("nonce"),
        py::arg("stream") = 0, py::arg("chunk_ids") = std::vector<int>{},
        "Cifrar-R encrypt. Returns a uint8 array of bits.");

    m.def("decrypt",
        [](py::array_t<uint8_t, py::array::c_style | py::array::forcecast> rx,
           uint32_t seed, uint64_t nonce, uint32_t stream, int num_bits_orig,
           std::vector<int> chunk_ids, int rep, long max_skip,
           double min_match, double buffer_factor) {
            auto v = rx.unchecked<1>();
            Bits bits(v.shape(0));
            for (py::ssize_t i = 0; i < v.shape(0); i++)
                bits[i] = v(i) >= 2 ? 2 : (v(i) & 1);
            return enc3r_decrypt(bits, seed, nonce, stream, num_bits_orig, chunk_ids,
                                 rep, max_skip, min_match, buffer_factor);
        },
        py::arg("rx"), py::arg("seed"), py::arg("nonce"), py::arg("stream"),
        py::arg("num_bits_orig"), py::arg("chunk_ids") = std::vector<int>{},
        py::arg("rep") = 1, py::arg("max_skip") = 4096,
        py::arg("min_match") = 0.75, py::arg("buffer_factor") = 4.0,
        "Cifrar-R decrypt with resynchronisation. Returns DecryptResult.");

    m.def("keyed_hash",
        [](uint32_t seed, py::bytes data) {
            return keyed_hash(seed, std::string(data));
        },
        py::arg("seed"), py::arg("data"),
        "64-bit keyed hash (SipHash-2-4) under the key derived from seed.");
}

#endif  // PYBIND11_BUILD

// =====================================================================
//  Standalone test (compile with -DSTANDALONE_TEST)
// =====================================================================

#ifdef STANDALONE_TEST
#include <iostream>
#include <cassert>

int main() {
    std::string msg = "Hello, Deep JSCC!";
    uint32_t seed = 12345;

    auto enc = encrypt_data(msg, seed);
    std::cout << "Encrypted " << msg.size() << " bytes → "
              << enc.ciphertext.size() << " bytes\n";

    auto dec = decrypt_data(enc.ciphertext, seed, enc.num_bits_orig);
    std::cout << "Recovered: " << dec.plaintext << "\n";
    std::cout << "Tampered:  " << (dec.tampered ? "YES" : "no") << "\n";

    // Verify round-trip
    assert(dec.plaintext.substr(0, msg.size()) == msg);
    assert(!dec.tampered);
    std::cout << "✓ Round-trip OK\n";

    // Test tampering detection: flip a bit in ciphertext
    std::string corrupted = enc.ciphertext;
    corrupted[5] ^= 0x01;
    auto dec2 = decrypt_data(corrupted, seed, enc.num_bits_orig);
    std::cout << "After corruption — tampered: "
              << (dec2.tampered ? "YES ✓" : "no ✗") << "\n";

    // ── Enc3-R ──
    // SipHash-2-4 reference vector: key 00..0f, message 00..0e
    uint64_t sk[2] = {0x0706050403020100ULL, 0x0f0e0d0c0b0a0908ULL};
    uint8_t  sm[15];
    for (int i = 0; i < 15; i++) sm[i] = (uint8_t)i;
    assert(siphash24(sk, sm, 15) == 0xa129ca6149be45e5ULL);
    std::cout << "✓ SipHash-2-4 reference vector OK\n";

    uint64_t nonce = 7;
    Bits ct = enc3r_encrypt(msg, seed, nonce, 1, {});
    int  nb = (int)msg.size() * 8;

    auto r1 = enc3r_decrypt(ct, seed, nonce, 1, nb, {}, 1, 4096, 0.75, 4.0);
    assert(r1.plaintext == msg && !r1.tampered);
    std::cout << "✓ Enc3-R round-trip OK\n";

    std::mt19937 jr(1);
    Bits flooded = ct;
    Bits junk(500);
    for (auto &b : junk) b = jr() & 1;
    flooded.insert(flooded.begin() + ct.size() / 2, junk.begin(), junk.end());
    auto r2 = enc3r_decrypt(flooded, seed, nonce, 1, nb, {}, 1, 4096, 0.75, 4.0);
    int lost = 0;
    for (bool ok : r2.chunk_ok) lost += !ok;
    std::cout << "Enc3-R after 500-bit flood — chunks lost: " << lost
              << "/" << r2.chunk_ok.size() << ", junk skipped: " << r2.skipped_bits
              << ", tampered: " << (r2.tampered ? "YES" : "no") << "\n";
    assert(lost == 0 && r2.tampered);

    auto r3 = enc3r_decrypt(ct, seed, nonce + 1, 1, nb, {}, 1, 4096, 0.75, 4.0);
    assert(r3.chunks_lost == (int)r3.chunk_ok.size());
    std::cout << "✓ Replay into a different frame rejected\n";

    // 2 of every 5 coded copies erased: majority over the rest still decodes
    Bits coded;
    for (size_t i = 0; i < ct.size(); i++)
        for (int r = 0; r < 5; r++)
            coded.push_back(r < 2 ? 2 : ct[i]);
    auto r4 = enc3r_decrypt(coded, seed, nonce, 1, nb, {}, 5, 4096, 0.75, 4.0);
    assert(r4.plaintext == msg && r4.chunks_lost == 0);
    std::cout << "✓ 40 % erased copies decoded\n";

    return 0;
}
#endif  // STANDALONE_TEST
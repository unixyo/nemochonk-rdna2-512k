// CPU fault-injection regression test compiling the ACTUAL engine/src/nemochonk/ncx/ncx_kvarena.hpp
// against mock HIP VMM calls. Run via ./run_vmm_fault_inject.sh <path/to/ncx_kvarena.hpp>.
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <set>
#include <utility>
#include <vector>

// Always-active check macro (never compiled out under -DNDEBUG)
#define CHECK(cond)                                                                                     \
    do {                                                                                                \
        if (!(cond)) {                                                                                  \
            std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond);             \
            std::exit(1);                                                                               \
        }                                                                                               \
    } while (0)

// Mock minimal HIP VMM types & API before including real ncx_kvarena.hpp
#define STRATA_USE_HIP 1

using hipError_t = int;
constexpr hipError_t hipSuccess = 0;
constexpr hipError_t hipErrorUnknown = 999;

struct hipDeviceProp_t { int integrated = 0; };
struct hipMemLocation { int type = 0; int id = 0; };
constexpr int hipMemLocationTypeDevice = 1;
constexpr int hipMemAllocationTypePinned = 1;
constexpr int hipMemAllocationGranularityRecommended = 0;
constexpr int hipMemAllocationGranularityMinimum = 1;
constexpr int hipMemAccessFlagsProtReadWrite = 3;

struct hipMemAllocationProp {
    int type = 0;
    hipMemLocation location{};
};
struct hipMemAccessDesc {
    hipMemLocation location{};
    int flags = 0;
};
using hipMemGenericAllocationHandle_t = void*;

namespace mock_vmm {
constexpr size_t GRAN = 2ull << 20;
uintptr_t next_va = 0x10000000000ull;
uintptr_t next_handle = 1;
std::map<uintptr_t, uintptr_t> active_va_to_h;         // currently mapped va -> handle
std::map<uintptr_t, uintptr_t> va_ever_mapped_handle;  // lifetime invariant: va -> first bound handle
std::map<uintptr_t, int> handle_map_count;
std::set<uintptr_t> live_handles;
std::set<uintptr_t> reserved_vas;

int fail_unmap_at_call = -1;
int unmap_calls = 0;
int fail_set_access_at_call = -1;
int set_access_calls = 0;
int fail_release_at_call = -1;
int release_calls = 0;
int fail_addr_free_at_call = -1;
int addr_free_calls = 0;
bool fail_next_rollback_unmap = false;

int double_map_violations = 0;
int bad_free_violations = 0;
int double_release_violations = 0;
int released_handle_map_violations = 0;
int va_remap_diff_handle_violations = 0;

void reset() {
    next_va = 0x10000000000ull;
    next_handle = 1;
    active_va_to_h.clear();
    va_ever_mapped_handle.clear();
    handle_map_count.clear();
    live_handles.clear();
    reserved_vas.clear();
    fail_unmap_at_call = -1;
    unmap_calls = 0;
    fail_set_access_at_call = -1;
    set_access_calls = 0;
    fail_release_at_call = -1;
    release_calls = 0;
    fail_addr_free_at_call = -1;
    addr_free_calls = 0;
    fail_next_rollback_unmap = false;
    double_map_violations = 0;
    bad_free_violations = 0;
    double_release_violations = 0;
    released_handle_map_violations = 0;
    va_remap_diff_handle_violations = 0;
}
}  // namespace mock_vmm

inline hipError_t hipGetDeviceProperties(hipDeviceProp_t* p, int) { p->integrated = 0; return hipSuccess; }
inline hipError_t hipGetLastError() { return hipSuccess; }
inline const char* hipGetErrorString(hipError_t e) { return e == hipSuccess ? "hipSuccess" : "injected_vmm_failure"; }
inline hipError_t hipMemGetAllocationGranularity(size_t* g, const hipMemAllocationProp*, int) { *g = mock_vmm::GRAN; return hipSuccess; }
inline hipError_t hipMemAddressReserve(void** ptr, size_t size, size_t, void*, unsigned long long) {
    *ptr = reinterpret_cast<void*>(mock_vmm::next_va);
    mock_vmm::reserved_vas.insert(mock_vmm::next_va);
    mock_vmm::next_va += size + mock_vmm::GRAN;
    return hipSuccess;
}
inline hipError_t hipMemAddressFree(void* ptr, size_t size) {
    ++mock_vmm::addr_free_calls;
    if (mock_vmm::addr_free_calls == mock_vmm::fail_addr_free_at_call) return hipErrorUnknown;
    const uintptr_t base = reinterpret_cast<uintptr_t>(ptr);
    if (!mock_vmm::reserved_vas.count(base)) ++mock_vmm::bad_free_violations;
    for (const auto& kv : mock_vmm::active_va_to_h) {
        if (kv.first >= base && kv.first < base + size) ++mock_vmm::bad_free_violations;
    }
    mock_vmm::reserved_vas.erase(base);
    return hipSuccess;
}
inline hipError_t hipMemCreate(hipMemGenericAllocationHandle_t* h, size_t, const hipMemAllocationProp*, unsigned long long) {
    const uintptr_t id = mock_vmm::next_handle++;
    mock_vmm::live_handles.insert(id);
    *h = reinterpret_cast<void*>(id);
    return hipSuccess;
}
inline hipError_t hipMemRelease(hipMemGenericAllocationHandle_t h) {
    ++mock_vmm::release_calls;
    if (mock_vmm::release_calls == mock_vmm::fail_release_at_call) return hipErrorUnknown;
    const uintptr_t id = reinterpret_cast<uintptr_t>(h);
    if (!mock_vmm::live_handles.count(id)) ++mock_vmm::double_release_violations;
    if (mock_vmm::handle_map_count[id] > 0) ++mock_vmm::bad_free_violations;
    mock_vmm::live_handles.erase(id);
    return hipSuccess;
}
inline hipError_t hipMemMap(void* ptr, size_t, size_t, hipMemGenericAllocationHandle_t h, unsigned long long) {
    const uintptr_t va = reinterpret_cast<uintptr_t>(ptr);
    const uintptr_t id = reinterpret_cast<uintptr_t>(h);
    if (!mock_vmm::live_handles.count(id)) {
        ++mock_vmm::released_handle_map_violations;
        return hipErrorUnknown;
    }
    auto prev = mock_vmm::va_ever_mapped_handle.find(va);
    if (prev != mock_vmm::va_ever_mapped_handle.end() && prev->second != id) {
        ++mock_vmm::va_remap_diff_handle_violations;
    }
    if (mock_vmm::active_va_to_h.count(va) || mock_vmm::handle_map_count[id] > 0) {
        ++mock_vmm::double_map_violations;
    }
    mock_vmm::va_ever_mapped_handle[va] = id;
    mock_vmm::active_va_to_h[va] = id;
    mock_vmm::handle_map_count[id]++;
    return hipSuccess;
}
inline hipError_t hipMemSetAccess(void*, size_t, const hipMemAccessDesc*, size_t) {
    ++mock_vmm::set_access_calls;
    if (mock_vmm::set_access_calls == mock_vmm::fail_set_access_at_call) return hipErrorUnknown;
    return hipSuccess;
}
inline hipError_t hipMemUnmap(void* ptr, size_t) {
    ++mock_vmm::unmap_calls;
    if (mock_vmm::fail_next_rollback_unmap) {
        mock_vmm::fail_next_rollback_unmap = false;
        return hipErrorUnknown;
    }
    if (mock_vmm::unmap_calls == mock_vmm::fail_unmap_at_call) return hipErrorUnknown;
    const uintptr_t va = reinterpret_cast<uintptr_t>(ptr);
    auto it = mock_vmm::active_va_to_h.find(va);
    if (it == mock_vmm::active_va_to_h.end()) return hipErrorUnknown;
    mock_vmm::handle_map_count[it->second]--;
    mock_vmm::active_va_to_h.erase(it);
    return hipSuccess;
}

namespace ncx {
struct ElasticBuf {
    static bool supported(int) { return true; }
};
}  // namespace ncx

#define HIP_INCLUDE_HIP_HIP_RUNTIME_H
#define HIP_RUNTIME_H
#define __HIP_RUNTIME_H__

#include "ncx_kvarena_real.hpp"

static void check_no_violations() {
    CHECK(mock_vmm::double_map_violations == 0);
    CHECK(mock_vmm::bad_free_violations == 0);
    CHECK(mock_vmm::double_release_violations == 0);
    CHECK(mock_vmm::released_handle_map_violations == 0);
    CHECK(mock_vmm::va_remap_diff_handle_violations == 0);
}

int main() {
    // === Test 1: P0-2 exact scenario: 4096 -> 491520 -> reset (1st K unmap fails) -> 16384 ===
    {
        mock_vmm::reset();
        ncx::VmmBank bank;
        ncx::KvArena kv;
        ncx::PoolArena pool;
        constexpr size_t MAXT = 524288, POOL = 3ull << 30, BPT[3] = {272, 144, 132};
        CHECK(kv.init(0, MAXT, 8192, &bank));
        for (int i = 0; i < 24; ++i) CHECK(kv.add(BPT[i % 3]) != nullptr);
        CHECK(kv.ensure(4096) && kv.covers(4096));
        CHECK(pool.init(0, POOL, mock_vmm::GRAN, &bank));

        size_t tr = kv.pool_trim_needed(491520, pool.mapped_bytes(), 0);
        pool.trim_to(pool.mapped_bytes() - tr);
        CHECK(kv.ensure(491520) && kv.covers(491520));

        mock_vmm::unmap_calls = 0;
        mock_vmm::fail_unmap_at_call = 1;
        CHECK(!kv.shrink(4096));
        mock_vmm::fail_unmap_at_call = -1;

        pool.grow_to(pool.reserved_bytes());
        CHECK(kv.mapped_bytes() > kv.bytes_for(16384));
        CHECK(!kv.covers(16384));

        size_t tr2 = kv.pool_trim_needed(16384, pool.mapped_bytes(), 0);
        if (tr2 > 0) pool.trim_to(pool.mapped_bytes() > tr2 ? pool.mapped_bytes() - tr2 : 0);
        CHECK(kv.ensure(16384) && kv.covers(16384));

        kv.release_all();
        pool.release_all();
        CHECK(bank.release_all_handles());
        CHECK(mock_vmm::live_handles.empty() && mock_vmm::reserved_vas.empty());
        check_no_violations();
        std::printf("TEST 1 (P0-2 partial unmap -> covers(16384) -> repair): PASS\n");
    }

    // === Test 2: Rollback unmap failure -> poisoned handle & safe release_all ===
    {
        mock_vmm::reset();
        ncx::VmmBank bank;
        ncx::KvArena kv;
        ncx::PoolArena pool;
        constexpr size_t MAXT = 524288, POOL = 128ull << 20, BPT[3] = {272, 144, 132};
        CHECK(kv.init(0, MAXT, 8192, &bank));
        for (int i = 0; i < 3; ++i) CHECK(kv.add(BPT[i]) != nullptr);
        CHECK(kv.ensure(4096));
        CHECK(pool.init(0, POOL, mock_vmm::GRAN, &bank));

        size_t tr = kv.pool_trim_needed(16384, pool.mapped_bytes(), 0);
        pool.trim_to(pool.mapped_bytes() - tr);

        mock_vmm::set_access_calls = 0;
        mock_vmm::fail_set_access_at_call = 1;
        mock_vmm::fail_next_rollback_unmap = true;
        CHECK(!kv.ensure(16384));
        CHECK(!kv.covers(16384));
        mock_vmm::fail_set_access_at_call = -1;

        pool.grow_to(pool.reserved_bytes());
        CHECK(!kv.ensure(16384));
        kv.release_all();
        pool.release_all();
        CHECK(!bank.release_all_handles());
        check_no_violations();
        std::printf("TEST 2 (rollback unmap failure -> poisoned handle & safe release_all): PASS\n");
    }

    // === Test 3: PoolArena persistent unmap failure -> refused re-init & clean recovery ===
    {
        mock_vmm::reset();
        ncx::VmmBank bank;
        ncx::PoolArena pool;
        CHECK(pool.init(0, 16ull << 20, mock_vmm::GRAN, &bank));
        mock_vmm::unmap_calls = 0;
        mock_vmm::fail_unmap_at_call = 1;
        bool trim_ok = true;
        pool.trim_to(0, &trim_ok);
        CHECK(!trim_ok && pool.mapped_bytes() == (16ull << 20));
        mock_vmm::unmap_calls = 0;
        mock_vmm::fail_unmap_at_call = 1;
        pool.release_all();
        mock_vmm::unmap_calls = 0;
        mock_vmm::fail_unmap_at_call = 1;
        CHECK(!pool.init(0, 16ull << 20, mock_vmm::GRAN, &bank));
        mock_vmm::fail_unmap_at_call = -1;
        pool.release_all();
        CHECK(mock_vmm::live_handles.empty() && mock_vmm::reserved_vas.empty());
        CHECK(pool.init(0, 16ull << 20, mock_vmm::GRAN, &bank));
        pool.release_all();
        CHECK(mock_vmm::live_handles.empty() && mock_vmm::reserved_vas.empty());
        check_no_violations();
        std::printf("TEST 3 (PoolArena persistent unmap failure -> refused re-init & recovery): PASS\n");
    }

    // === Test 4: Audit-3 P1-4 Repro 1 (KV partial release -> Pool re-init refused & 0 leak after recovery) ===
    {
        mock_vmm::reset();
        ncx::VmmBank bank;
        ncx::KvArena kv;
        ncx::PoolArena pool;
        constexpr size_t MAXT = 524288, POOL = 128ull << 20, BPT[3] = {272, 144, 132};
        CHECK(kv.init(0, MAXT, 8192, &bank));
        for (int i = 0; i < 3; ++i) CHECK(kv.add(BPT[i]) != nullptr);
        CHECK(kv.ensure(4096));
        CHECK(pool.init(0, POOL, mock_vmm::GRAN, &bank));
        size_t tr = kv.pool_trim_needed(16384, pool.mapped_bytes(), 0);
        pool.trim_to(pool.mapped_bytes() - tr);
        CHECK(kv.ensure(16384));

        mock_vmm::unmap_calls = 0;
        mock_vmm::fail_unmap_at_call = 1;
        kv.release_all();
        mock_vmm::fail_unmap_at_call = -1;

        pool.release_all();
        CHECK(!bank.release_all_handles());
        CHECK(!pool.init(0, POOL, mock_vmm::GRAN, &bank));
        CHECK(!bank.register_pool(64));

        kv.release_all();
        CHECK(mock_vmm::active_va_to_h.empty() && mock_vmm::live_handles.empty());
        CHECK(pool.init(0, POOL, mock_vmm::GRAN, &bank));
        pool.release_all();
        CHECK(mock_vmm::live_handles.empty() && mock_vmm::reserved_vas.empty());
        check_no_violations();
        std::printf("TEST 4 (Audit-3 P1-4 Repro 1: KV partial release -> Pool re-init refused & 0 leak): PASS\n");
    }

    // === Test 5: Audit-3 P1-4 Repro 2 (KV rollback poison -> bank register_pool refused & poison preserved) ===
    {
        mock_vmm::reset();
        ncx::VmmBank bank;
        ncx::KvArena kv;
        ncx::PoolArena pool;
        constexpr size_t MAXT = 524288, POOL = 128ull << 20, BPT[3] = {272, 144, 132};
        CHECK(kv.init(0, MAXT, 8192, &bank));
        for (int i = 0; i < 3; ++i) CHECK(kv.add(BPT[i]) != nullptr);
        CHECK(kv.ensure(4096));
        CHECK(pool.init(0, POOL, mock_vmm::GRAN, &bank));
        size_t tr = kv.pool_trim_needed(16384, pool.mapped_bytes(), 0);
        pool.trim_to(pool.mapped_bytes() - tr);

        mock_vmm::set_access_calls = 0;
        mock_vmm::fail_set_access_at_call = 1;
        mock_vmm::fail_next_rollback_unmap = true;
        CHECK(!kv.ensure(16384));
        mock_vmm::fail_set_access_at_call = -1;

        size_t poisoned_idx = bank.pool_capacity();
        for (size_t i = 0; i < bank.pool_capacity(); ++i) {
            if (bank.is_poisoned(i)) { poisoned_idx = i; break; }
        }
        CHECK(poisoned_idx < bank.pool_capacity());

        CHECK(!pool.init(0, POOL, mock_vmm::GRAN, &bank));
        CHECK(!bank.register_pool(64));
        CHECK(bank.is_poisoned(poisoned_idx));

        // Pool regrow of unpoisoned chunks must NOT violate VA->PA invariant (P2-V1 check!)
        pool.grow_to(pool.reserved_bytes());
        check_no_violations();

        kv.release_all();
        pool.release_all();
        CHECK(!bank.release_all_handles());
        CHECK(bank.is_poisoned(poisoned_idx));
        check_no_violations();
        std::printf("TEST 5 (Audit-3 P1-4 Repro 2: KV rollback poison -> refused & VA->PA preserved): PASS\n");
    }

    // === Test 6: Audit-3 P1-4 Repro 3 (active KV pairing -> independent Pool re-init refused, 0 dangling handles) ===
    {
        mock_vmm::reset();
        ncx::VmmBank bank;
        ncx::KvArena kv;
        ncx::PoolArena pool;
        constexpr size_t MAXT = 524288, POOL = 128ull << 20, BPT[3] = {272, 144, 132};
        CHECK(kv.init(0, MAXT, 8192, &bank));
        for (int i = 0; i < 3; ++i) CHECK(kv.add(BPT[i]) != nullptr);
        CHECK(kv.ensure(4096));
        CHECK(pool.init(0, POOL, mock_vmm::GRAN, &bank));

        size_t tr = kv.pool_trim_needed(16384, pool.mapped_bytes(), 0);
        pool.trim_to(pool.mapped_bytes() - tr);
        CHECK(kv.ensure(16384));
        CHECK(kv.shrink(4096));
        pool.grow_to(pool.reserved_bytes());

        CHECK(!pool.init(0, POOL, mock_vmm::GRAN, &bank));
        CHECK(!bank.register_pool(64));

        pool.release_all();
        CHECK(!pool.init(0, POOL, mock_vmm::GRAN, &bank));
        CHECK(kv.ensure(16384) && kv.covers(16384));
        check_no_violations();

        kv.release_all();
        pool.release_all();
        CHECK(bank.release_all_handles());
        CHECK(mock_vmm::live_handles.empty() && mock_vmm::reserved_vas.empty());
        CHECK(pool.init(0, POOL, mock_vmm::GRAN, &bank));
        pool.release_all();
        CHECK(mock_vmm::live_handles.empty() && mock_vmm::reserved_vas.empty());
        check_no_violations();
        std::printf("TEST 6 (Audit-3 P1-4 Repro 3: active KV pairing -> refused, 0 dangling): PASS\n");
    }

    // === Test 7: P1-4a (detached Pool A re-release/destruction must NOT disturb new Pool B on same Bank) ===
    {
        mock_vmm::reset();
        ncx::VmmBank bank;
        {
            ncx::PoolArena pool_a;
            CHECK(pool_a.init(0, 16ull << 20, mock_vmm::GRAN, &bank));
            pool_a.release_all();  // cleanly detaches & clears pool_a.bank_

            ncx::PoolArena pool_b;
            CHECK(pool_b.init(0, 16ull << 20, mock_vmm::GRAN, &bank));
            pool_b.trim_to(8ull << 20);  // leave 4 tail handles unmapped

            // Re-releasing pool_a (and its destructor at scope exit) must NOT touch bank or pool_b's tail handles!
            pool_a.release_all();
            CHECK(pool_b.grow_to(16ull << 20) == (16ull << 20));
            check_no_violations();
            pool_b.release_all();
        }
        CHECK(mock_vmm::live_handles.empty() && mock_vmm::reserved_vas.empty());
        check_no_violations();
        std::printf("TEST 7 (P1-4a: detached Pool A re-release/dtor does not disturb Pool B): PASS\n");
    }

    // === Test 8: P1-4b / P2-V1 (atomic register_pool refusal + exclusive Pool owner even when fully trimmed) ===
    {
        mock_vmm::reset();
        ncx::VmmBank bank;
        ncx::PoolArena pool_a, pool_b;
        CHECK(pool_a.init(0, 16ull << 20, mock_vmm::GRAN, &bank));
        pool_a.trim_to(8ull << 20);  // 4 mapped, 4 unmapped tail handles

        // Failed direct register_pool MUST NOT release the 4 unmapped tail handles!
        CHECK(!bank.register_pool(8));
        CHECK(pool_a.grow_to(16ull << 20) == (16ull << 20));
        check_no_violations();

        // Even when pool_a is 100% trimmed (0 mapped), pool_b MUST NOT hijack pool_a's bank!
        pool_a.trim_to(0);
        CHECK(!pool_b.init(0, 16ull << 20, mock_vmm::GRAN, &bank));
        CHECK(pool_a.grow_to(16ull << 20) == (16ull << 20));
        check_no_violations();

        pool_a.release_all();
        CHECK(pool_b.init(0, 16ull << 20, mock_vmm::GRAN, &bank));
        pool_b.release_all();
        CHECK(mock_vmm::live_handles.empty() && mock_vmm::reserved_vas.empty());
        check_no_violations();
        std::printf("TEST 8 (P1-4b/V1: atomic register_pool refusal & exclusive Pool ownership): PASS\n");
    }

    // === Test 9: P1-4c (hipMemRelease & hipMemAddressFree failure preserves tracking & blocks unsafe re-init) ===
    {
        mock_vmm::reset();
        ncx::VmmBank bank;
        ncx::PoolArena pool;
        CHECK(pool.init(0, 8ull << 20, mock_vmm::GRAN, &bank));

        // Fail hipMemAddressFree -> VA preserved, pool still owns bank, re-init refused
        mock_vmm::addr_free_calls = 0;
        mock_vmm::fail_addr_free_at_call = 1;
        pool.release_all();
        CHECK(pool.base() != nullptr);
        mock_vmm::addr_free_calls = 0;
        mock_vmm::fail_addr_free_at_call = 1;
        CHECK(!pool.init(0, 8ull << 20, mock_vmm::GRAN, &bank));
        mock_vmm::fail_addr_free_at_call = -1;

        // Now allow VA free, but fail 1st hipMemRelease -> handle preserved, release_pool_handles returns false
        mock_vmm::release_calls = 0;
        mock_vmm::fail_release_at_call = 1;
        pool.release_all();
        CHECK(pool.base() == nullptr);
        CHECK(mock_vmm::live_handles.size() == 1);
        mock_vmm::fail_release_at_call = -1;
        CHECK(bank.release_all_handles());
        CHECK(mock_vmm::live_handles.empty() && mock_vmm::reserved_vas.empty());
        check_no_violations();
        std::printf("TEST 9 (P1-4c: hipMemAddressFree & hipMemRelease failures tracked cleanly): PASS\n");
    }

    // === Test 10: P1-4d (active shared bank refuses re-init on a different GPU device) ===
    {
        mock_vmm::reset();
        ncx::VmmBank bank;
        ncx::PoolArena pool;
        ncx::KvArena kv;
        CHECK(pool.init(0, 8ull << 20, mock_vmm::GRAN, &bank));
        CHECK(!bank.init(1));
        CHECK(!kv.init(1, 65536, 8192, &bank));
        CHECK(bank.prop().location.id == 0);
        CHECK(!kv.covers(4096));  // empty KvArena must not claim coverage
        pool.release_all();
        CHECK(bank.init(1));
        CHECK(bank.prop().location.id == 1);
        check_no_violations();
        std::printf("TEST 10 (P1-4d: active shared bank refuses GPU switch & empty KvArena covers==false): PASS\n");
    }

    // === Test 11: Audit-5 P1-4a/b/d (KV standalone GPU switch, failed KV init no-dangle, public release_all_handles respects active pool) ===
    {
        mock_vmm::reset();
        {
            ncx::KvArena kv_fail;
            {
                ncx::VmmBank bank;
                ncx::KvArena kv_ok;
                CHECK(kv_ok.init(0, 65536, 8192, &bank));
                CHECK(kv_ok.add(272) != nullptr && kv_ok.ensure(4096));
                CHECK(!bank.init(1));
                CHECK(!kv_fail.init(1, 65536, 8192, &bank));
                kv_ok.release_all();
                CHECK(bank.init(1));
            }
        }
        {
            ncx::VmmBank bank;
            ncx::PoolArena pool;
            CHECK(pool.init(0, 16ull << 20, mock_vmm::GRAN, &bank));
            pool.trim_to(8ull << 20);
            CHECK(!bank.release_all_handles());
            CHECK(pool.grow_to(16ull << 20) == (16ull << 20));
            check_no_violations();
            pool.release_all();
            CHECK(mock_vmm::live_handles.empty() && mock_vmm::reserved_vas.empty());
        }
        check_no_violations();
        std::printf("TEST 11 (Audit-5 P1-4a/b/d: standalone KV GPU guard, failed KV no-dangle, safe release_all_handles): PASS\n");
    }

    std::printf("ALL 11 CPU FAULT-INJECTION TESTS PASSED!\n");
    return 0;
}

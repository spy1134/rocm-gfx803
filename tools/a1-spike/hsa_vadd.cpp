// Vector add through HSA alone, without the HIP runtime: loads the gfx803
// code object built from vadd_kernel.cl, writes the dispatch packets itself,
// copies with the runtime's own copy kernels, and checks every element on the
// host after each dispatch.
//
//   hsa_vadd CODE_OBJECT [DISPATCHES]
//
// One dispatch covers 16M elements; more than one covers 64K elements each.
// Each dispatch adds its own iteration number, so a result left over from an
// earlier dispatch, or a dispatch that never ran, fails the check.
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <vector>

#define CHECK(call)                                                                   \
  do {                                                                                \
    hsa_status_t s_ = (call);                                                         \
    if (s_ != HSA_STATUS_SUCCESS) {                                                   \
      const char* str_ = nullptr;                                                     \
      hsa_status_string(s_, &str_);                                                   \
      std::printf("FAIL %s:%d %s: 0x%x %s\n", __FILE__, __LINE__, #call, s_,          \
                  str_ ? str_ : "");                                                  \
      std::exit(2);                                                                   \
    }                                                                                 \
  } while (0)

static hsa_agent_t g_gpu, g_cpu;
static bool g_have_gpu = false, g_have_cpu = false;
static hsa_amd_memory_pool_t g_vram, g_host;
static bool g_have_vram = false, g_have_host = false;

static hsa_status_t find_agents(hsa_agent_t agent, void*) {
  hsa_device_type_t type;
  hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &type);
  char name[64] = {};
  hsa_agent_get_info(agent, HSA_AGENT_INFO_NAME, name);
  if (type == HSA_DEVICE_TYPE_GPU && std::strcmp(name, "gfx803") == 0 && !g_have_gpu) {
    g_gpu = agent;
    g_have_gpu = true;
  } else if (type == HSA_DEVICE_TYPE_CPU && !g_have_cpu) {
    g_cpu = agent;
    g_have_cpu = true;
  }
  return HSA_STATUS_SUCCESS;
}

static hsa_status_t find_vram(hsa_amd_memory_pool_t pool, void*) {
  hsa_amd_segment_t seg;
  uint32_t flags = 0;
  hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &seg);
  hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags);
  if (seg == HSA_AMD_SEGMENT_GLOBAL && (flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED) &&
      !g_have_vram) {
    g_vram = pool;
    g_have_vram = true;
  }
  return HSA_STATUS_SUCCESS;
}

static hsa_status_t find_host(hsa_amd_memory_pool_t pool, void*) {
  hsa_amd_segment_t seg;
  uint32_t flags = 0;
  hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &seg);
  hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags);
  if (seg == HSA_AMD_SEGMENT_GLOBAL && (flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_KERNARG_INIT) &&
      !g_have_host) {
    g_host = pool;
    g_have_host = true;
  }
  return HSA_STATUS_SUCCESS;
}

static uint64_t ticks(double seconds) {
  uint64_t freq = 0;
  hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY, &freq);
  return uint64_t(double(freq) * seconds);
}

// Waits for `signal` to reach 0; a dispatch or copy that does not finish in 10 s
// is a failure rather than a hang of the test.
static void wait_zero(hsa_signal_t signal, const char* what, long it) {
  if (hsa_signal_wait_scacquire(signal, HSA_SIGNAL_CONDITION_EQ, 0, ticks(10.0),
                                HSA_WAIT_STATE_BLOCKED) != 0) {
    std::printf("FAIL %s of iteration %ld did not complete within 10 s\n", what, it);
    std::exit(2);
  }
}

static void copy(void* dst, hsa_agent_t dst_agent, const void* src, hsa_agent_t src_agent,
                 size_t bytes, hsa_signal_t done, long it) {
  hsa_signal_store_screlease(done, 1);
  CHECK(hsa_amd_memory_async_copy(dst, dst_agent, src, src_agent, bytes, 0, nullptr, done));
  wait_zero(done, "copy", it);
}

static uint32_t value_a(uint32_t i) { return i * 2654435761u; }
static uint32_t value_b(uint32_t i) { return (i ^ 0x5bd1e995u) * 40503u; }

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s CODE_OBJECT [DISPATCHES]\n", argv[0]);
    return 1;
  }
  const long dispatches = argc > 2 ? std::atol(argv[2]) : 1;
  const uint32_t n = dispatches == 1 ? (1u << 24) : (1u << 16);
  const uint32_t wg = 256;

  std::ifstream file(argv[1], std::ios::binary);
  std::vector<char> code((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
  if (code.empty()) {
    std::printf("FAIL cannot read %s\n", argv[1]);
    return 2;
  }

  CHECK(hsa_init());
  hsa_iterate_agents(find_agents, nullptr);
  if (!g_have_gpu || !g_have_cpu) {
    std::printf("FAIL no gfx803 GPU agent or no CPU agent\n");
    return 2;
  }
  hsa_amd_agent_iterate_memory_pools(g_gpu, find_vram, nullptr);
  hsa_amd_agent_iterate_memory_pools(g_cpu, find_host, nullptr);
  if (!g_have_vram || !g_have_host) {
    std::printf("FAIL memory pools not found\n");
    return 2;
  }

  hsa_code_object_reader_t reader;
  CHECK(hsa_code_object_reader_create_from_memory(code.data(), code.size(), &reader));
  hsa_executable_t exe;
  CHECK(hsa_executable_create_alt(HSA_PROFILE_FULL, HSA_DEFAULT_FLOAT_ROUNDING_MODE_DEFAULT,
                                  nullptr, &exe));
  CHECK(hsa_executable_load_agent_code_object(exe, g_gpu, reader, nullptr, nullptr));
  CHECK(hsa_executable_freeze(exe, nullptr));
  hsa_executable_symbol_t sym;
  CHECK(hsa_executable_get_symbol_by_name(exe, "vadd.kd", &g_gpu, &sym));
  uint64_t kernel_object = 0;
  uint32_t kernarg_size = 0, group_size = 0, private_size = 0;
  CHECK(hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT,
                                       &kernel_object));
  CHECK(hsa_executable_symbol_get_info(
      sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_KERNARG_SEGMENT_SIZE, &kernarg_size));
  CHECK(hsa_executable_symbol_get_info(
      sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_GROUP_SEGMENT_SIZE, &group_size));
  CHECK(hsa_executable_symbol_get_info(
      sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_PRIVATE_SEGMENT_SIZE, &private_size));
  std::printf("kernel vadd: kernarg %u B, group %u B, private %u B\n", kernarg_size,
              group_size, private_size);
  if (kernarg_size < 32) {
    std::printf("FAIL kernarg segment of %u bytes is smaller than the 32 bytes of arguments\n",
                kernarg_size);
    return 2;
  }

  hsa_queue_t* queue = nullptr;
  CHECK(hsa_queue_create(g_gpu, 16384, HSA_QUEUE_TYPE_SINGLE, nullptr, nullptr, UINT32_MAX,
                         UINT32_MAX, &queue));
  std::printf("queue of %u packets\n", queue->size);

  const size_t bytes = size_t(n) * sizeof(uint32_t);
  uint32_t *ha, *hb, *hc, *da, *db, *dc;
  void* kernarg;
  CHECK(hsa_amd_memory_pool_allocate(g_host, bytes, 0, reinterpret_cast<void**>(&ha)));
  CHECK(hsa_amd_memory_pool_allocate(g_host, bytes, 0, reinterpret_cast<void**>(&hb)));
  CHECK(hsa_amd_memory_pool_allocate(g_host, bytes, 0, reinterpret_cast<void**>(&hc)));
  CHECK(hsa_amd_memory_pool_allocate(g_host, kernarg_size, 0, &kernarg));
  CHECK(hsa_amd_memory_pool_allocate(g_vram, bytes, 0, reinterpret_cast<void**>(&da)));
  CHECK(hsa_amd_memory_pool_allocate(g_vram, bytes, 0, reinterpret_cast<void**>(&db)));
  CHECK(hsa_amd_memory_pool_allocate(g_vram, bytes, 0, reinterpret_cast<void**>(&dc)));
  for (void* p : {static_cast<void*>(ha), static_cast<void*>(hb), static_cast<void*>(hc), kernarg})
    CHECK(hsa_amd_agents_allow_access(1, &g_gpu, nullptr, p));

  for (uint32_t i = 0; i < n; ++i) {
    ha[i] = value_a(i);
    hb[i] = value_b(i);
  }
  hsa_signal_t done;
  CHECK(hsa_signal_create(1, 0, nullptr, &done));
  copy(da, g_gpu, ha, g_cpu, bytes, done, -1);
  copy(db, g_gpu, hb, g_cpu, bytes, done, -1);

  const uint16_t header =
      (HSA_PACKET_TYPE_KERNEL_DISPATCH << HSA_PACKET_HEADER_TYPE) | (1 << HSA_PACKET_HEADER_BARRIER) |
      (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) |
      (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE);
  const uint16_t setup = 1 << HSA_KERNEL_DISPATCH_PACKET_SETUP_DIMENSIONS;
  auto* ring = static_cast<hsa_kernel_dispatch_packet_t*>(queue->base_address);

  long bad_dispatches = 0;
  for (long it = 0; it < dispatches; ++it) {
    const uint32_t iter = uint32_t(it) + 1;
    std::memset(kernarg, 0, kernarg_size);
    struct Args {
      const uint32_t* a;
      const uint32_t* b;
      uint32_t* c;
      uint32_t n;
      uint32_t iter;
    } args = {da, db, dc, n, iter};
    static_assert(sizeof(Args) == 32, "argument block layout");
    std::memcpy(kernarg, &args, sizeof(args));

    const uint64_t index = hsa_queue_add_write_index_screlease(queue, 1);
    while (index - hsa_queue_load_read_index_scacquire(queue) >= queue->size) {
    }
    hsa_kernel_dispatch_packet_t* p = &ring[index % queue->size];
    std::memset(reinterpret_cast<uint8_t*>(p) + 4, 0, sizeof(*p) - 4);
    p->workgroup_size_x = wg;
    p->workgroup_size_y = 1;
    p->workgroup_size_z = 1;
    p->grid_size_x = (n + wg - 1) / wg * wg;
    p->grid_size_y = 1;
    p->grid_size_z = 1;
    p->private_segment_size = private_size;
    p->group_segment_size = group_size;
    p->kernel_object = kernel_object;
    p->kernarg_address = kernarg;
    hsa_signal_store_screlease(done, 1);
    p->completion_signal = done;
    __atomic_store_n(reinterpret_cast<uint32_t*>(p), uint32_t(header) | (uint32_t(setup) << 16),
                     __ATOMIC_RELEASE);
    hsa_signal_store_screlease(queue->doorbell_signal, index);
    wait_zero(done, "dispatch", it);

    copy(hc, g_cpu, dc, g_gpu, bytes, done, it);
    uint32_t bad = 0, first = 0;
    for (uint32_t i = 0; i < n; ++i) {
      if (hc[i] != ha[i] + hb[i] + iter) {
        if (bad == 0) first = i;
        ++bad;
      }
    }
    if (bad != 0) {
      std::printf("FAIL dispatch %ld: %u of %u elements wrong, first at %u: got %u, want %u\n", it,
                  bad, n, first, hc[first], ha[first] + hb[first] + iter);
      if (++bad_dispatches >= 10) break;
    }
  }

  hsa_signal_destroy(done);
  hsa_queue_destroy(queue);
  for (void* p : {static_cast<void*>(ha), static_cast<void*>(hb), static_cast<void*>(hc), kernarg,
                  static_cast<void*>(da), static_cast<void*>(db), static_cast<void*>(dc)})
    hsa_amd_memory_pool_free(p);
  hsa_executable_destroy(exe);
  hsa_code_object_reader_destroy(reader);
  hsa_shut_down();

  if (bad_dispatches != 0) {
    std::printf("FAIL %ld dispatches with wrong elements\n", bad_dispatches);
    return 1;
  }
  std::printf("PASS %ld dispatch%s x %u elements, every element checked\n", dispatches,
              dispatches == 1 ? "" : "es", n);
  return 0;
}

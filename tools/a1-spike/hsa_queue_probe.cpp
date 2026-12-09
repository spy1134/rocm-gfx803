// Creates AQL queues of every power-of-two size on the gfx803 agent through
// HSA, then fills one queue exactly to its capacity before ringing the
// doorbell once, and waits for all of it to complete.
//
// A GFX7/8 CP masks its pointers to the ring size it is given, so a ring that
// is exactly full looks empty to it unless the ring is mapped twice; the fill
// test is the case that tells a correct double mapping from a ring that only
// happens to be accepted. The wait has a timeout, so a queue the CP never
// reads fails the test instead of blocking it.
//
//   hsa_queue_probe [MAX_PACKETS]    MAX_PACKETS defaults to the agent's limit,
//                                    capped at 131072
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>

static hsa_agent_t g_gpu;
static bool g_found = false;

static const char* status_str(hsa_status_t s) {
  const char* str = nullptr;
  hsa_status_string(s, &str);
  return str ? str : "?";
}

static hsa_status_t find_gpu(hsa_agent_t agent, void*) {
  hsa_device_type_t type;
  hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &type);
  if (type != HSA_DEVICE_TYPE_GPU) return HSA_STATUS_SUCCESS;
  char name[64] = {};
  hsa_agent_get_info(agent, HSA_AGENT_INFO_NAME, name);
  uint32_t feature = 0;
  hsa_agent_get_info(agent, HSA_AGENT_INFO_FEATURE, &feature);
  std::printf("GPU agent %s, kernel dispatch %s\n", name,
              (feature & HSA_AGENT_FEATURE_KERNEL_DISPATCH) ? "yes" : "no");
  if (std::strcmp(name, "gfx803") == 0 && (feature & HSA_AGENT_FEATURE_KERNEL_DISPATCH)) {
    g_gpu = agent;
    g_found = true;
  }
  return HSA_STATUS_SUCCESS;
}

// Writes `count` barrier-AND packets with no dependencies into consecutive
// slots, publishes their headers, then rings the doorbell once with the last
// index. Every packet decrements `done`.
static bool fill_and_drain(hsa_queue_t* q, uint32_t count, hsa_signal_t done) {
  hsa_signal_store_screlease(done, count);
  const uint64_t first = hsa_queue_add_write_index_screlease(q, count);
  if (first - hsa_queue_load_read_index_scacquire(q) != 0) {
    std::printf("FAIL queue not idle before the fill\n");
    return false;
  }
  auto* ring = static_cast<hsa_barrier_and_packet_t*>(q->base_address);
  const uint16_t header =
      (HSA_PACKET_TYPE_BARRIER_AND << HSA_PACKET_HEADER_TYPE) |
      (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) |
      (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE);
  for (uint32_t i = 0; i < count; ++i) {
    hsa_barrier_and_packet_t* p = &ring[(first + i) % q->size];
    std::memset(reinterpret_cast<uint8_t*>(p) + 4, 0, sizeof(*p) - 4);
    p->completion_signal = done;
  }
  for (uint32_t i = 0; i < count; ++i) {
    hsa_barrier_and_packet_t* p = &ring[(first + i) % q->size];
    __atomic_store_n(reinterpret_cast<uint32_t*>(p), uint32_t(header), __ATOMIC_RELEASE);
  }
  hsa_signal_store_screlease(q->doorbell_signal, first + count - 1);

  const uint64_t timeout_ns = 10ull * 1000 * 1000 * 1000;
  uint64_t timeout_ticks = 0;
  uint64_t freq = 0;
  hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY, &freq);
  timeout_ticks = freq * (timeout_ns / 1000000000ull);
  hsa_signal_value_t left = hsa_signal_wait_scacquire(done, HSA_SIGNAL_CONDITION_EQ, 0,
                                                      timeout_ticks, HSA_WAIT_STATE_BLOCKED);
  const uint64_t read = hsa_queue_load_read_index_scacquire(q);
  if (left != 0) {
    std::printf("FAIL full-ring fill of %u packets: %ld not completed after 10 s, read index %lu of %lu\n",
                count, long(left), (unsigned long)(read - first), (unsigned long)count);
    return false;
  }
  std::printf("PASS full-ring fill: %u packets written before one doorbell, all completed, read index +%lu\n",
              count, (unsigned long)(read - first));
  return true;
}

int main(int argc, char** argv) {
  hsa_status_t s = hsa_init();
  if (s != HSA_STATUS_SUCCESS) {
    std::printf("FAIL hsa_init: %s\n", status_str(s));
    return 2;
  }
  hsa_iterate_agents(find_gpu, nullptr);
  if (!g_found) {
    std::printf("FAIL no gfx803 kernel-dispatch agent\n");
    return 2;
  }

  uint32_t qmin = 0, qmax = 0;
  hsa_agent_get_info(g_gpu, HSA_AGENT_INFO_QUEUE_MIN_SIZE, &qmin);
  hsa_agent_get_info(g_gpu, HSA_AGENT_INFO_QUEUE_MAX_SIZE, &qmax);
  std::printf("agent queue size limits: min %u, max %u packets\n", qmin, qmax);
  uint32_t limit = argc > 1 ? uint32_t(std::strtoul(argv[1], nullptr, 0)) : qmax;
  if (limit > 131072) limit = 131072;
  if (limit > qmax) limit = qmax;

  int failures = 0;
  uint32_t largest = 0;
  for (uint32_t size = 64; size <= limit; size *= 2) {
    hsa_queue_t* q = nullptr;
    s = hsa_queue_create(g_gpu, size, HSA_QUEUE_TYPE_SINGLE, nullptr, nullptr, UINT32_MAX,
                         UINT32_MAX, &q);
    if (s != HSA_STATUS_SUCCESS) {
      std::printf("FAIL hsa_queue_create %u packets: %s\n", size, status_str(s));
      ++failures;
      continue;
    }
    std::printf("queue %6u packets: created, size field %u\n", size, q->size);
    if (q->size != size) ++failures;
    largest = size;
    hsa_queue_destroy(q);
  }
  std::printf("largest queue created: %u packets\n", largest);

  hsa_signal_t done;
  hsa_signal_create(0, 0, nullptr, &done);
  for (uint32_t size : {64u, 128u, 1024u}) {
    if (size > largest) continue;
    hsa_queue_t* q = nullptr;
    if (hsa_queue_create(g_gpu, size, HSA_QUEUE_TYPE_SINGLE, nullptr, nullptr, UINT32_MAX,
                         UINT32_MAX, &q) != HSA_STATUS_SUCCESS) {
      ++failures;
      continue;
    }
    // Twice round the ring: the second fill starts where the first wrapped.
    if (!fill_and_drain(q, size, done) || !fill_and_drain(q, size, done)) ++failures;
    hsa_queue_destroy(q);
  }
  hsa_signal_destroy(done);
  hsa_shut_down();

  if (failures) {
    std::printf("FAIL %d queue checks failed\n", failures);
    return 1;
  }
  std::printf("PASS every queue size from 64 to %u packets, full-ring fills completed\n", limit);
  return 0;
}

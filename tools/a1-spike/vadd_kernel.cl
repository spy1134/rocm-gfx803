// The kernel hsa_vadd dispatches. Built without the device libraries and
// with a fixed workgroup size, so that it needs no implicit kernel arguments
// and the dispatch packet and argument block can be written by hand.
#define WG 256

__attribute__((reqd_work_group_size(WG, 1, 1)))
__kernel void vadd(__global const unsigned int* a, __global const unsigned int* b,
                   __global unsigned int* c, unsigned int n, unsigned int iter) {
  unsigned int i = __builtin_amdgcn_workgroup_id_x() * WG + __builtin_amdgcn_workitem_id_x();
  if (i < n) c[i] = a[i] + b[i] + iter;
}

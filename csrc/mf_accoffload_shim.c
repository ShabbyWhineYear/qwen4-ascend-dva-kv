/* Pure-C, SoC-agnostic shim for stock 0-byte libmf_hybm_accoffload.so.
 *
 * Some vllm-ascend container images ship an empty (0-byte) placeholder for
 * memfabric_hybrid/lib/libmf_hybm_accoffload.so, causing dlopen() to fail
 * during memfabric_hybrid.offload.initialize().
 *
 * qwen4-ascend-dva-kv only uses MemFabric's host hugepage allocation and NPU
 * DVA address mapping (libmf_acc_offload.so + libmf_hybm_core.so) and executes
 * all KV store/gather transfers with its own custom AscendC AIV kernels
 * (qsa_dva_ops). This zero-fatbin shim exports the 4 symbol entry points
 * expected by dlopen/dlsym so MemFabric host-DRAM DVA works seamlessly across
 * all Ascend 910B1/B2/B2C/B3/B4/B4-1 and 910_93 (A3) chips on aarch64 & x86_64.
 */
#include <stdint.h>

int32_t AccOffloadSparseCopy(void *a, void *b, void *c, void *d, uint8_t e, void *s) {
    (void)a; (void)b; (void)c; (void)d; (void)e; (void)s;
    return -1;
}

int32_t AccOffloadEntryGather(uint64_t a, uint64_t b, uint64_t c, uint8_t d, void *s) {
    (void)a; (void)b; (void)c; (void)d; (void)s;
    return -1;
}

int32_t AccOffloadGroupPackCopy(void *a, void *b, void *c, void *d, void *e, void *f, uint8_t g, void *s) {
    (void)a; (void)b; (void)c; (void)d; (void)e; (void)f; (void)g; (void)s;
    return -1;
}

int32_t AccOffloadKvExchange(void *a, uint8_t b, void *s) {
    (void)a; (void)b; (void)s;
    return -1;
}

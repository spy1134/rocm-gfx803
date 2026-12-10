# Repro of the gfx803 CLAP crash under ONNX Runtime (rocm-6.4.4 branch images
# only: the 10.2 images ship no ONNX Runtime), WITHOUT the ConvActivationFusion
# workaround: ROCMExecutionProvider gets the fused Conv+Bias+Activation nodes
# ORT's default optimizer produces, same as any other arch.
#
# Session churn is the amplifier, not the cause: a churn loop usually dies
# within a handful of iterations, a crash on the very first session of a fresh
# process was also seen, and one long-lived session survived 180 consecutive
# inferences. So this churns sessions, not just inferences within one
# (docs/history/KERNEL_BUGS-6.4.4.md has the investigation).
import sys
import time
import numpy as np
import onnxruntime as ort

MODEL = "/model/model_epoch_36.onnx"
N_SESSIONS = 40

print("ORT", ort.__version__, "providers avail:", ort.get_available_providers(), flush=True)

so = ort.SessionOptions()
# Deliberately NOT setting optimization.disable_specified_optimizers here --
# that is exactly the line being reverted.

rng = np.random.default_rng(0)

for i in range(N_SESSIONS):
    t0 = time.time()
    sess = ort.InferenceSession(
        MODEL, sess_options=so,
        providers=["ROCMExecutionProvider", "CPUExecutionProvider"],
    )
    active = sess.get_providers()
    x = rng.standard_normal((1, 1, 128, 400), dtype=np.float32)
    out = sess.run(None, {"mel_spectrogram": x})[0]
    dt = time.time() - t0
    print(f"session {i:3d}: providers={active[0]:24s} out_shape={out.shape} "
          f"out[0,:3]={out[0,:3]} nan={np.isnan(out).any()} {dt:.3f}s", flush=True)
    del sess

print("ALL SESSIONS COMPLETED WITHOUT CRASH", flush=True)

"""Peak RSS + latency of one ONNX variant on ORT CPU. Usage: python -I rss.py <model.onnx> <threads>"""
import resource, sys, time
import numpy as np, onnxruntime as ort
so = ort.SessionOptions(); so.intra_op_num_threads = int(sys.argv[2])
s = ort.InferenceSession(sys.argv[1], so, providers=["CPUExecutionProvider"])
shape = s.get_inputs()[0].shape
x = np.random.rand(*shape).astype(np.float32)
ts = []
for _ in range(3):
    t = time.time(); s.run(None, {"image": x}); ts.append(time.time() - t)
print(f"{sys.argv[1].split('/')[-1]} threads={sys.argv[2]} best={min(ts):.2f}s peak_rss={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024:.0f}MB")

import os
import time

import torch
import torch.nn as nn
import tensorrt as trt


class _LinearEntropyCalibrator(trt.IInt8EntropyCalibrator2):
    """为全连接层提供随机校准数据（演示用；生产环境应使用真实数据分布）。"""

    def __init__(self, cache_file, batch_size, dim, num_batches):
        trt.IInt8EntropyCalibrator2.__init__(self)
        self.cache_file = cache_file
        self.batch_size = batch_size
        self.dim = dim
        self.num_batches = num_batches
        self._i = 0
        if not torch.cuda.is_available():
            raise RuntimeError("TensorRT INT8 校准需要 CUDA。")
        self._device_input = torch.zeros(
            (batch_size, dim), dtype=torch.float32, device="cuda"
        )

    def get_batch_size(self):
        return self.batch_size

    def get_batch(self, names):
        if self._i >= self.num_batches:
            return None
        self._device_input.normal_(mean=0.0, std=0.02)
        self._i += 1
        return [int(self._device_input.data_ptr())]

    def read_calibration_cache(self):
        if self.cache_file and os.path.isfile(self.cache_file):
            with open(self.cache_file, "rb") as f:
                return f.read()
        return None

    def write_calibration_cache(self, cache):
        if self.cache_file:
            with open(self.cache_file, "wb") as f:
                f.write(cache)

class DemoLayerNorm(nn.Module):
    def __init__(self, dim=3072, eps=1e-5, device=torch.device("cuda")):
        super(DemoLayerNorm, self).__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim).to(device))

    def forward(self, x):
        return  x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight

class DemoLinear(nn.Module):
    def __init__(self, dim=3072, device=torch.device("cuda"), normalize=False):
        super(DemoLinear, self).__init__()
        self.dim = dim
        self.q = nn.Linear(dim, dim)
        self.device = device
        self.q.to(device)
        self.normalize = normalize
        if normalize:
            self.norm = DemoLayerNorm(dim, device=device)

    def forward(self, x):
        x = self.q(x.to(self.device))
        if self.normalize:
            x = self.norm(x)
        return x

    def to_onnx(self, x, path="linear.onnx"):
        torch.onnx.export(
            self,
            x,
            path,
            input_names=["x"],
            output_names=["y"],
            opset_version=17,
            dynamo=False,
        )
        return path

    def to_trt(
        self,
        x,
        onnx_path="linear.onnx",
        engine_path="linear_int8.plan",
        cache_path="linear_calib.cache",
        workspace_gb=1,
        calib_batches=200,
        calib_batch_size=None,
    ):
        """
        导出 ONNX 并用 TensorRT 构建 INT8 engine（EntropyCalibrator2）。
        需要：CUDA、支持 INT8 的 GPU、已安装 tensorrt。
        """
        if calib_batch_size is None:
            calib_batch_size = int(x.shape[0])

        logger = trt.Logger(trt.Logger.WARNING)
        builder = trt.Builder(logger)
        flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
        network = builder.create_network(flags)
        parser = trt.OnnxParser(network, logger)
        with open(onnx_path, "rb") as f:
            ok = parser.parse(f.read())
        if not ok:
            errs = []
            for i in range(parser.num_errors):
                try:
                    errs.append(str(parser.get_error(i)))
                except AttributeError:
                    errs.append(str(parser.get_error_msg(i)))
            raise RuntimeError("ONNX 解析失败:\n" + "\n".join(errs))

        config = builder.create_builder_config()
        ws_bytes = int(workspace_gb * (2**30))
        if hasattr(trt, "MemoryPoolType"):
            config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, ws_bytes)
        else:
            config.max_workspace_size = ws_bytes

        config.set_flag(trt.BuilderFlag.FP16)
        # if hasattr(builder, "platform_has_fast_int8") and not builder.platform_has_fast_int8:
        #     raise RuntimeError("当前设备不支持 TensorRT INT8（platform_has_fast_int8=False）。")
        # config.set_flag(trt.BuilderFlag.INT8)

        # config.int8_calibrator = _LinearEntropyCalibrator(
        #     cache_path,
        #     calib_batch_size,
        #     self.dim,
        #     calib_batches,
        # )

        profile = builder.create_optimization_profile()
        inp = network.get_input(0)
        shape = x.shape
        profile.set_shape(inp.name, shape, shape, shape)
        config.add_optimization_profile(profile)

        if not hasattr(builder, "build_serialized_network"):
            engine = builder.build_engine(network, config)
            if engine is None:
                raise RuntimeError("TensorRT engine 构建失败。")
            serialized = engine.serialize()
        else:
            serialized = builder.build_serialized_network(network, config)
            if serialized is None:
                raise RuntimeError("TensorRT engine 构建失败（build_serialized_network 返回 None）。")

        with open(engine_path, "wb") as f:
            f.write(serialized)
        return engine_path

class profile_linear:
    @staticmethod
    def torch(x, model, loop=10):
        model.eval()
        with torch.no_grad():
            for _ in range(loop):
                model(x)
            torch.cuda.synchronize()
            t0 = time.time()
            for _ in range(loop):
                model(x)
            torch.cuda.synchronize()
            t1 = time.time()
        print(f"Torch quant time: {(t1 - t0)/loop*1000} ms")

    @staticmethod
    def trt_quant(x, engine_path, loop=10):
        """对已序列化的 engine 计时推理；INT8 在构建阶段已写入 plan，见 `DemoLinear.to_trt`。"""
        if isinstance(x, torch.Tensor):
            x_dev = x.detach().contiguous()
            if not x_dev.is_cuda:
                x_dev = x_dev.cuda()
        else:
            x_dev = torch.as_tensor(x, dtype=torch.float32, device="cuda").contiguous()

        logger = trt.Logger(trt.Logger.WARNING)
        runtime = trt.Runtime(logger)
        with open(engine_path, "rb") as f:
            engine = runtime.deserialize_cuda_engine(f.read())
        context = engine.create_execution_context()

        # TensorRT 10+：tensor 名称 API
        in_name = out_name = None
        for i in range(engine.num_io_tensors):
            name = engine.get_tensor_name(i)
            if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                in_name = name
            else:
                out_name = name
        if in_name is None or out_name is None:
            raise RuntimeError("期望单输入、单输出 engine。")

        context.set_input_shape(in_name, tuple(x_dev.shape))
        odt = engine.get_tensor_dtype(out_name)
        if odt == trt.DataType.HALF:
            out_dtype = torch.float16
        else:
            out_dtype = torch.float32
        out_shape = tuple(context.get_tensor_shape(out_name))
        out = torch.empty(out_shape, dtype=out_dtype, device="cuda")

        stream = torch.cuda.current_stream()
        stream_handle = stream.cuda_stream

        def _run_once():
            context.set_tensor_address(in_name, int(x_dev.data_ptr()))
            context.set_tensor_address(out_name, int(out.data_ptr()))
            context.execute_async_v3(stream_handle)

        for _ in range(max(1, loop // 10)):
            _run_once()
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(loop):
            _run_once()
            torch.cuda.synchronize()
        t1 = time.time()
        print(f"TRT quant time: {(t1 - t0)/loop*1000} ms")
        return out


if __name__ == "__main__":
    dim = 3072
    sq_len = 6912
    device = torch.device("cuda")
    onnx_path = f"linear_{sq_len}_{dim}.onnx"
    engine_path = f"linear_{sq_len}_{dim}_int8.plan"
    x = torch.randn(1, sq_len, dim).to(device)
    # model = DemoLinear(dim, device, normalize=True)
    # model.to_onnx(x, onnx_path)
    # model.to_trt(x, onnx_path, engine_path)
    out = profile_linear.trt_quant(x, engine_path, loop=100) # 0.832ms
    # profile_linear.torch(x, model, loop=100) # 7.917
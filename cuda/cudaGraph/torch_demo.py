import time
import torch
import torch.nn as nn
import nvtx
import copy

class TwoLayerFC(nn.Module):
    """两层全连接：in -> hidden -> out。"""

    def __init__(self, in_dim: int = 512, hidden_dim: int = 1024, out_dim: int = 10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.net(x) * 3
        b = self.net(x) * 2
        c = a * b + x
        return c

def demo_graph():
    device = torch.device("cuda")
    batch, in_dim = 64, 512
    # 1. 构建模型
    model = TwoLayerFC(in_dim=in_dim, out_dim=in_dim).to(device)
    model.eval()
    static_x = torch.randn(batch, in_dim, device=device)

    # 2. 预热：让 cuBLAS 等选好算法，并满足捕获前「在同一 stream 上先跑过」的常见要求
    model(static_x)
    torch.cuda.synchronize()

    # 3. 构建 CUDA Graph
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        static_y = model(static_x)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    n = 1
    # 4. 计时 CUDA Graph
    with nvtx.annotate("graph_replay"):
        for _ in range(n):
            g.replay()
        torch.cuda.synchronize()
    graph_ms = (time.perf_counter() - t0) * 1000 / n

    # 5. 对比：同模型 eager 前向（每次新 tensor，不做 graph）
    t1 = time.perf_counter()
    for i in range(n):
        with nvtx.annotate(f"eager_forward_{i}"):
            golden = model(static_x)
    torch.cuda.synchronize()
    eager_ms = (time.perf_counter() - t1) * 1000 / n
    print(f"CUDA Graph replay 平均: {graph_ms:.4f} ms / iter ({n} 次)")
    print(f"Eager 前向 平均:       {eager_ms:.4f} ms / iter ({n} 次)")
    print(f"最大误差: {((golden-static_y).abs().max()):.4f}")

def demo_graphed_callables():
    device = torch.device("cuda")
    batch, in_dim = 64, 512
    model = TwoLayerFC(in_dim=in_dim, out_dim=in_dim).to(device).eval()
    model_eager= copy.deepcopy(model)   # 深拷贝，make_graphed_callables会修改原始模型

    static_x = torch.randn(batch, in_dim, device=device)
    n = 1
    graphed_model = torch.cuda.make_graphed_callables(model, (static_x,))
    t0 = time.perf_counter()
    with nvtx.annotate("graph_replay"):
        for _ in range(n):
            static_y = graphed_model(static_x)
        torch.cuda.synchronize()
    graph_ms = (time.perf_counter() - t0) * 1000 / n

    t1 = time.perf_counter()
    for i in range(n):
        with nvtx.annotate(f"eager_forward_{i}"):
            golden = model_eager(static_x)
    torch.cuda.synchronize()
    eager_ms = (time.perf_counter() - t1) * 1000 / n
    print(f"CUDA Graph replay 平均: {graph_ms:.4f} ms / iter ({n} 次)")
    print(f"Eager 前向 平均:       {eager_ms:.4f} ms / iter ({n} 次)")
    print(f"最大误差: {((golden-static_y).abs().max()):.4f}")


def main():
    demo_graph()
    # demo_graphed_callables()

if __name__ == "__main__":
    main()

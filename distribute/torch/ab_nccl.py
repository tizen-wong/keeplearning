import os
import time
import nvtx
import torch
import torch.distributed as dist

def complete_requests(reqs: list):
    if len(reqs) == 0:
        return
    completed_idx = next(
                    (i for i, w in enumerate(reqs) if w.is_completed()) ,
                    None)
    if completed_idx is None:
        completed = reqs.pop(0)
    else:
        completed = reqs.pop(completed_idx)
    completed.wait()

def simulate_compute_rank1(tensor: torch.Tensor, layer: int, chunk: int) -> torch.Tensor:
    return tensor + 1000 + layer * 10 + chunk

def simulate_compute_rank0(tensor: torch.Tensor, layer: int, chunk: int) -> torch.Tensor:
    return tensor * 2 + layer + chunk

def run_runk_0(tensor, a2b_group, b2a_group, num_chunks: int = 10, num_layers: int = 3):
    b, s, h = tensor.shape
    cs = (s+num_chunks-1) // num_chunks
    for chunk_id in range(num_chunks):
        start = chunk_id * cs
        end = min(start + cs, s)
        tensor_chunk = tensor[:, start:end, :]
        dist.send(tensor_chunk, dst=1, group=a2b_group)
    dist.barrier()

    for layer in range(num_layers):
        reqs = []
        print(f"[rank0] layer={layer}", flush=True)
        nvtx.push_range(f"rank0_layer_{layer}")
        for chunk_id in range(num_chunks):
            start = chunk_id * cs
            end = min(start + cs, s)
            tensor_chunk = torch.empty(b, end-start, h, device=tensor.device)
            req = dist.irecv(tensor_chunk, src=1, group=b2a_group)
            req.wait()
            tensor_chunk = simulate_compute_rank0(tensor_chunk, layer, chunk_id)
            if layer != num_layers - 1:
                req_send = dist.isend(tensor_chunk, dst=1, group=a2b_group)
                reqs.append(req_send)
                if len(reqs) == 4:  
                    complete_requests(reqs)
        if len(reqs) > 0:
            for req in reqs:
                req.wait()
        nvtx.pop_range()
        # dist.barrier(group=a2b_group)

def run_runk_1(tensor, a2b_group, b2a_group, num_chunks: int = 10, num_layers: int = 3):
    b, s, h = tensor.shape
    cs = (s+num_chunks-1) // num_chunks
    device = tensor.device
    h_states = [torch.empty(b,s,h,device=device), torch.empty(b,s,h,device=device)]
    stream1 = torch.cuda.Stream(device=device)
    stream2 = torch.cuda.Stream(device=device)
    for chunk_id in range(num_chunks):
        start = chunk_id * cs
        end = min(start + cs, s)
        tensor = h_states[0][:, start:end, :]
        dist.recv(tensor, src=0, group=a2b_group)
    dist.barrier()

    for layer in range(num_layers):
        print(f"[rank1] layer={layer}", flush=True)
        reqs = []
        with torch.cuda.stream(stream1):
            nvtx.push_range(f"rank1_layer_send_{layer}")
            ping = layer % 2
            h_tensor = h_states[ping]  # h_tensor is the tensor to be processed
            for chunk_id in range(num_chunks):
                start = chunk_id * cs
                end = min(start + cs, s)
                tensor_chunk = h_tensor[:, start:end, :]
                tensor_chunk = simulate_compute_rank1(tensor_chunk, layer, chunk_id)
                req = dist.isend(tensor_chunk, dst=0, group=b2a_group)
                reqs.append(req)
                if len(reqs) == 4:
                    complete_requests(reqs)
        if len(reqs) > 0:
            for req in reqs:
                req.wait()

            nvtx.pop_range()

        with torch.cuda.stream(stream2):
            nvtx.push_range(f"rank1_layer_recv_{layer}")
            if layer != num_layers - 1:
                pong = (layer+1)%2
                h_tensor_next = h_states[pong]
                for chunk_id in range(num_chunks):
                    start = chunk_id * cs
                    end = min(start + cs, s)
                    tensor_chunk_next =  torch.empty(b, end-start, h, device=tensor.device)
                    req = dist.irecv(tensor_chunk_next, src=0, group=a2b_group)
                    req.wait()
                    h_tensor_next[:, start:end, :].copy_(tensor_chunk_next, True)
            nvtx.pop_range()
        # dist.barrier(group=a2b_group)

class AbNCCL:
    def __init__(self, rank: int, world_size: int, device: torch.device):
        self.rank = rank
        self.world_size = world_size
        self.device = device

    def run(self, num_chunks: int = 10, num_layers: int = 3):
        if self.world_size != 2:
            raise RuntimeError(f"Only world_size=2 is supported, got {self.world_size}")
        tensor = torch.randn(1, 27280, 3072, device=self.device)
        a2b_group = dist.new_group([0, 1], backend='nccl')
        b2a_group = dist.new_group([0, 1], backend='nccl')
        if self.rank == 0:
            run_runk_0(tensor, a2b_group, b2a_group, num_chunks, num_layers)
        else:
            run_runk_1(tensor, a2b_group, b2a_group, num_chunks, num_layers)     

        dist.barrier()
        if self.rank == 0:
            print("[rank0] pipeline finished", flush=True)
        else:
            print("[rank1] pipeline finished", flush=True)


if __name__ == "__main__":
    world_size = 2
    backend = "nccl"
    assert torch.cuda.is_available()
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend=backend, device_id=local_rank)
    device = torch.device("cuda", local_rank)

    rank = dist.get_rank()
    world_size = dist.get_world_size()

    runner = AbNCCL(rank=rank, world_size=world_size, device=device)
    runner.run(num_chunks=10, num_layers=3)

    dist.destroy_process_group()
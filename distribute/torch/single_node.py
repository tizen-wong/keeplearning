import torch
import time
import torch.distributed as dist

class send_recv:
    def __init__(self, backend='gloo'):
        self.backend = backend
        dist.init_process_group(backend=backend)
        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()

    def send(self, tensor: torch.Tensor, dst: int, group=None):
        dist.send(tensor, dst, group)
        print(f"[rank {self.rank}] sent tensor to rank {dst}")

    def recv(self, tensor: torch.Tensor, src: int, group=None):
        dist.recv(tensor, src, group)
        time.sleep(1)
        print(f"[rank {self.rank}] received tensor from rank {src}, tensor value: {tensor.tolist()}")

    def isend(self, tensor: torch.Tensor, dst: int):        
        return dist.isend(tensor, dst)
    
    def irecv(self, tensor: torch.Tensor, src: int):
        return dist.irecv(tensor, src)
    
    def barrier(self):
        dist.barrier()
        print(f"[rank {self.rank}] barrier")

    def demo_send_recv(self):
        # 收发数据为的阻塞操作，不能并发执行，需要等待上一个任务完成
        for i in range(10):
            if self.rank == 0:
                self.send(torch.tensor([i]), 1)
            else:
                recv_tensor = torch.empty(1, dtype=torch.int64)
                self.recv(recv_tensor, 0)

    def demo_send_recv_group(self):
        group = [dist.new_group([0, 1]), dist.new_group([0, 1])]
        for i in range(10):
            if self.rank == 0:
                self.send(torch.tensor([i]), 1, group[i&1])
            else:
                recv_tensor = torch.empty(1, dtype=torch.int64)
                self.recv(recv_tensor, 0, group[i&1])

    def demo_isend_irecv(self):
        # 收发数据为的非阻塞操作
        send_queue = [] # 发送队列，控制长度，避免任务积压  
        for i in range(10):
            if self.rank == 0:
                req = self.isend(torch.tensor([i]), 1)      # 提交任务，不保证发送完成
                send_queue.append(req)
                print(f"[rank {self.rank}] sent tensor to rank 1")
                if len(send_queue) > 4:
                    send_queue.pop(0).wait()
            else:
                recv_tensor = torch.empty(1, dtype=torch.int64)
                req = self.irecv(recv_tensor, 0)
                req.wait()
                time.sleep(1)
                print(f"[rank {self.rank}] received tensor from rank {0}, tensor value: {recv_tensor.tolist()}")
        self.barrier()
    
    def demo(self):
        self.demo_send_recv()
        self.demo_send_recv_group()
        self.demo_isend_irecv()

class all2one:
    def __init__(self, backend='gloo'):
        self.backend = backend
        dist.init_process_group(backend=backend)
        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()
        dist.barrier()
    
    def demo_gather(self):
        local_tensor = torch.tensor([self.rank+1]).float()
        if self.rank == 0:
            recv_list = [torch.zeros(1).float() for _ in range(self.world_size)]
        else:
            recv_list = None

        dist.gather(local_tensor, recv_list, dst=0)

        if self.rank == 0:
            print(recv_list)  # [0,1,2,3]

    def demo_scatter(self):
        local_tensor = torch.zeros(1).float()
        if self.rank == 0:
            send_list = [torch.tensor([self.rank]).float() for _ in range(self.world_size)]
        else:
            send_list = None
        dist.scatter(local_tensor, send_list, src=0)
        print(f"[rank {self.rank}] received tensor: {local_tensor}")

    def demo_broadcast(self):
        if self.rank == 0:
            tensor = torch.tensor([42]).float()
        else:
            tensor = torch.tensor([self.rank]).float()
        dist.broadcast(tensor, src=0)
        print(f"[rank {self.rank}] received tensor: {tensor}")

    def demo_reduce(self):
        local_tensor = torch.tensor([self.rank]).float()
        dist.reduce(local_tensor, dst=0, op=dist.ReduceOp.SUM)
        print(f"[rank {self.rank}] received tensor: {local_tensor}")
    
    def demo_batch_isend_irecv(self):
        # rank 0 send/recv others
        group = dist.new_group([i for i in range(self.world_size)], backend='gloo')
        if self.rank == 0:
            ops = []
            for t in range(1, self.world_size):
                ops.append(dist.P2POp(
                    dist.isend,
                    torch.tensor([t]),
                    t,
                    group
                ))
            reqs = dist.batch_isend_irecv(ops)
            for req in reqs:
                req.wait()
        else:
            ops = []
            recv_tensor = torch.empty(1, dtype=torch.int64)
            ops.append(dist.P2POp(
                dist.irecv,
                recv_tensor,
                0,
                group
            ))
            reqs = dist.batch_isend_irecv(ops)
            for req in reqs:
                req.wait()
            print(f"[rank {self.rank}] received tensor from rank {0}, tensor value: {recv_tensor.tolist()}")

    
    def demo(self):
        # self.demo_gather()
        # self.demo_scatter()
        # self.demo_broadcast()
        # self.demo_reduce()
        self.demo_batch_isend_irecv()

class all2all:
    def __init__(self, backend='gloo'):
        self.backend = backend
        dist.init_process_group(backend=backend)
        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()
        dist.barrier()
    
    def demo_all_reduce(self):
        local_tensor = torch.tensor([self.rank]).float()
        dist.all_reduce(local_tensor, op=dist.ReduceOp.SUM)
        print(f"[rank {self.rank}] received tensor: {local_tensor}")

    def demo_all_gather(self):
        local_tensor = torch.tensor([self.rank]).float()
        output_list = [torch.zeros(1).float() for _ in range(self.world_size)]
        dist.all_gather(output_list, local_tensor)
        print(f"[rank {self.rank}] received tensor: {output_list}")

    def demo_all_to_all(self):
        assert self.backend == 'nccl', "all_to_all only supports nccl backend"
        input_list = [torch.tensor([self.rank]).float() for _ in range(self.world_size)]
        output_list = [torch.zeros(1).float() for _ in range(self.world_size)]
        dist.all_to_all(output_list, input_list)
        print(f"[rank {self.rank}] received tensor: {output_list}")
    
    def demo(self):
        self.demo_all_reduce()
        self.demo_all_gather()
        self.demo_all_to_all()

if __name__ == "__main__":
    # collect = send_recv()
    collect = all2one()
    # collect = all2all()
    collect.demo()
"""Store frozen encoder matrices on idle peers between rank-zero forwards."""

import torch
import torch.distributed as dist

from inference.infra import parallel


class PeerWeights:
    def __init__(self, model, device):
        self.device = device
        self.entries = []
        sizes = [0] * parallel.world_size()
        layout = []
        parameters = []
        if parallel.is_main():
            for parameter in model.parameters():
                if parameter.dtype != torch.bfloat16 or parameter.ndim < 2 or not parameter.is_contiguous():
                    continue
                owner = min(range(1, len(sizes)), key=sizes.__getitem__)
                sizes[owner] += parameter.nbytes
                layout.append((owner, parameter.shape))
                parameters.append(parameter)
        layout, sizes = parallel.broadcast_object((layout, sizes))
        rank = parallel.rank()
        free, _ = torch.cuda.mem_get_info(device)
        enough = torch.tensor(int(not rank or free >= sizes[rank] + (24 << 30)), device=device)
        dist.all_reduce(enough, op=dist.ReduceOp.MIN)
        if not enough.item():
            return

        for index, (owner, shape) in enumerate(layout):
            if rank == 0:
                parameter = parameters[index]
                dist.send(parameter.detach().to(device), dst=owner)
                self.entries.append((owner, parameter))
            elif rank == owner:
                weight = torch.empty(shape, dtype=torch.bfloat16, device=device)
                dist.recv(weight, src=0)
                self.entries.append((0, weight))

    def restore(self):
        """Materialize rank-zero parameters; normal encoder offload releases them."""
        if not self.entries:
            return
        transfers = []
        for peer, weight in self.entries:
            if parallel.is_main():
                weight.data = torch.empty_like(weight, device=self.device)
                transfers.append(dist.P2POp(dist.irecv, weight.detach(), peer))
            else:
                transfers.append(dist.P2POp(dist.isend, weight, peer))
        for request in dist.batch_isend_irecv(transfers):
            request.wait()

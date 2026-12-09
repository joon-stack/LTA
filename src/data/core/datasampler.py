from torch.utils.data import Sampler

class ContiguousSampler(Sampler):
    def __init__(self, rank: int, world_size: int, local_batch_size: int, base_id: int = 0):
        self.rank = rank
        self.world_size = world_size
        self.local_batch_size = local_batch_size
        self.global_batch_size = world_size * local_batch_size
        self.base_id = base_id

    def __iter__(self):
        batch_count = 0
        while True:
            global_offset = batch_count * self.global_batch_size
            local_offset = self.rank * self.local_batch_size

            start = self.base_id + global_offset + local_offset
            for i in range(self.local_batch_size):
                yield start + i
            batch_count += 1

    def __len__(self):
        raise NotImplementedError
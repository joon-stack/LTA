import datetime
import logging
import os

import torch
import torch.distributed as dist

from .seed import generate_seed as _generate_seed
from .seed import set_seed as _set_seed

__all__ = [
    "DistributedHandle",
]

logger = logging.getLogger(__name__)

_SINGLETON = {}


def get_num_cores(logical: bool = True) -> int:
    import psutil

    assigned_logical_cpus = len(psutil.Process().cpu_affinity())
    if logical:
        return assigned_logical_cpus

    logical_cpu_mult = psutil.cpu_count(logical=True) // psutil.cpu_count(logical=False)
    assigned_physical_cpus = assigned_logical_cpus // logical_cpu_mult
    return assigned_physical_cpus


class DistributedHandle:
    def __init__(
        self,
    ) -> None:
        if _SINGLETON.get(self.__class__.__name__, None) is not None:
            raise RuntimeError(f"Singleton object {self.__class__.__name__} already exists.")

        self.LOCAL_RANK = int(os.environ.get("LOCAL_RANK", 0))
        self.RANK = int(os.environ.get("RANK", 0))
        self.LOCAL_WORLD_SIZE = int(os.environ.get("LOCAL_WORLD_SIZE", 1))
        self.WORLD_SIZE = int(os.environ.get("WORLD_SIZE", 1))
        self.MASTER_ADDR = os.environ.get("MASTER_ADDR", "localhost")
        self.MASTER_PORT = int(os.environ.get("MASTER_PORT", 57913))
        self.TORCHELASTIC_MAX_RESTARTS=int(os.environ.get("TORCHELASTIC_MAX_RESTARTS", 0))
        self.TORCHELASTIC_RESTART_COUNT=int(os.environ.get("TORCHELASTIC_RESTART_COUNT", 0))
        # self.TORCHELASTIC_RUN_ID=int(os.environ.get("TORCHELASTIC_RUN_ID", 34512))
        self._device = torch.device(f"cuda:{self.LOCAL_RANK}")
        self._global_seed = None
        self._local_seed = None

        if self.local_world_size > 1:
            recommended_omp_num_threads = int(get_num_cores(logical=False) // self.local_world_size)
            omp_num_threads = int(os.environ.get("OMP_NUM_THREADS", "1"))
            if omp_num_threads == recommended_omp_num_threads:
                logger.info(f"[rank{self.rank}]: Using {omp_num_threads} for OMP_NUM_THREADS")
            else:
                omp_num_threads = int(os.environ["OMP_NUM_THREADS"])
                logger.warning(f"[rank{self.rank}]: Using {omp_num_threads} (recommended: {recommended_omp_num_threads}) for OMP_NUM_THREADS")

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable, cannot set device")
        torch.cuda.set_device(self._device)
        _SINGLETON[self.__class__.__name__] = self

    @property
    def local_rank(self) -> int:
        return self.LOCAL_RANK

    @property
    def rank(self) -> int:
        return self.RANK

    @property
    def local_world_size(self) -> int:
        return self.LOCAL_WORLD_SIZE

    @property
    def world_size(self) -> int:
        return self.WORLD_SIZE

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def global_seed(self) -> int:
        if self._global_seed is None:
            raise ValueError("Global seed has not been initialized. Call self.distribute_seed() first.")
        return self._global_seed

    @property
    def local_seed(self) -> int:
        if self._local_seed is None:
            raise ValueError("Local seed has not been initialized. Call self.distribute_seed() first.")
        return self._local_seed

    # ==============================================================================
    # Init & Cleanup
    # ==============================================================================
    def init(
        self,
        *,
        timeout: float | None = 3600.0
    ) -> None:
        assert self._is_the_singleton(), "Internal Error: Not the singleton instance."
        if dist.is_initialized():
            raise RuntimeError("torch.distributed is already initialized.")

        timeout = datetime.timedelta(seconds=float(timeout)) if timeout is not None else None
        dist.init_process_group(
            backend="nccl",
            init_method=f"tcp://{self.MASTER_ADDR}:{self.MASTER_PORT}",
            rank=self.RANK,
            world_size=self.WORLD_SIZE,
            device_id=self.device,
            timeout=timeout
        )
        logger.info(
            f"Initialized process group: rank={self.RANK}/{self.WORLD_SIZE}, "
            f"local_rank={self.LOCAL_RANK}"
        )
        self.barrier()

    def cleanup(self) -> None:
        assert self._is_the_singleton(), "Internal Error: Not the singleton instance."
        if dist.is_initialized():
            dist.destroy_process_group()

    def distribute_seed(self, *seeds: int) -> tuple[int, int]:
        # Generate a candidate global seed.
        if not all(isinstance(seed, int) for seed in seeds):
            raise ValueError("All seeds must be integers.")
        if len(seeds) == 1:
            seed = seeds[0]
            if not (0 <= seed < 2**32):
                raise ValueError(f"Seed must be between 0 and 2**32 - 1, but {seed} given.")
        else:
            seed = _generate_seed(*seeds, max=2**32-1)

        # Broadcast the global seed to all processes
        global_seed = seed
        if dist.is_initialized():
            global_seed=torch.tensor(global_seed, device=self.device)
            dist.broadcast(global_seed, src=0)
            global_seed=global_seed.item()
        self._global_seed = global_seed

        # Generate local seed for each process.
        # The main process uses the global seed as is.
        if self.is_main():
            local_seed=_set_seed(global_seed)
        else:
            local_seed=_set_seed(global_seed, self.rank)
        self._local_seed = local_seed

        return global_seed, local_seed

    # ==============================================================================
    # Utils
    # ==============================================================================
    def is_initialized(self) -> bool:
        if dist.is_initialized():
            return True
        return False

    def is_main(self) -> bool:
        return self.RANK == 0

    def barrier(self) -> None:
        if dist.is_initialized():
            torch.distributed.barrier()

    def get_local_batch_size(self, global_batch_size: int) -> int:
        """
        Data parallel local batch size given the global batch size.
        """
        if global_batch_size % self.WORLD_SIZE != 0:
            raise ValueError(
                f"Global batch size {global_batch_size} is not divisible by world size {self.WORLD_SIZE}."
            )
        return global_batch_size // self.WORLD_SIZE
    
    def print_rank0(self, *args, **kwargs) -> None:
        print_fn = kwargs.pop("print_fn", print)
        if self.is_main():
            print_fn(*args, **kwargs)

    def print_all(self, msg, *, print_fn=None) -> None:
        print_fn = print_fn if print_fn is not None else print
        print_fn(f"[Rank {self.RANK}] "+msg)

    # ==============================================================================
    # Internal
    # ==============================================================================
    def _is_the_singleton(self) -> None:
        return _SINGLETON.get(self.__class__.__name__, None) is self

    def __del__(self):
        if self._is_the_singleton():
            try:
                if dist.is_initialized():
                    dist.destroy_process_group()
            finally:
                logger.info("Cleaned up Distributed handle.")
                _SINGLETON.pop(self.__class__.__name__, None)



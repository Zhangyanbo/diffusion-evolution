from abc import ABC, abstractmethod


class BaseScheduler(ABC):
    @abstractmethod
    def __init__(self, num_step: int, **kwargs):
        self.num_step = num_step

    @abstractmethod
    def __next__(self):
        raise NotImplementedError

    @abstractmethod
    def __len__(self):
        raise NotImplementedError

    @abstractmethod
    def __iter__(self):
        raise NotImplementedError

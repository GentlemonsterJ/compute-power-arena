"""Public protocol. These value objects never contain simulator or data-source handles."""
from dataclasses import dataclass
from typing import Protocol
from .calendar_ops import Span

@dataclass(frozen=True, slots=True)
class Task:
    id: str
    owner: int
    arrival: float
    model: str
    gpu: int
    cpu: int
    est: float
    reserve: float
    contract: float
    due: float
    hard: float
    customer: float
    late_rate: float
    termination: float
    tier: str
    mobile: bool
    input_gb: float
    output_gb: float
    samples: tuple[float,...] = ()

    @property
    def hours(self):
        return self.contract*self.gpu

    def penalty(self, delivery):
        if delivery > self.hard:
            return self.termination
        return max(0., delivery-self.due)*self.late_rate

@dataclass(frozen=True, slots=True)
class Request:
    id: str
    owner: int
    model: str
    gpu: int
    cpu: int
    est: float
    reserve: float
    hours: float
    earliest: float
    return_h: float
    due: float
    cutoff: float
    hard: float
    transfer: float
    input_gb: float
    output_gb: float
    samples: tuple[float,...] = ()

@dataclass(frozen=True, slots=True)
class Offer:
    unit: float
    start: float
    booking: str = "firm"

@dataclass(frozen=True, slots=True)
class Terms:
    id: str
    seller: int
    unit: float
    start: float
    finish: float
    hours: float
    transfer: float
    late: float
    booking: str = "firm"
    @property
    def payment(self): return self.unit*self.hours
    @property
    def cost(self): return self.payment+self.transfer+self.late

@dataclass(frozen=True, slots=True)
class Dispatch:
    # None explicitly selects first available standby service in the local queue.
    start: float | None
    ask: bool
    # Optional private diagnostics, ignored by matching and settlement.
    fallback: float | None = None
    expected: float | None = None
    risk_aud: float | None = None
    service_est: float | None = None
    predicted_default: float | None = None

@dataclass(frozen=True, slots=True)
class Notice:
    id: str
    now: float
    owner: int
    registered: tuple
    winner: int | None
    price: float | None
    start: float | None

@dataclass(frozen=True, slots=True)
class Work:
    id: str
    gpu: int
    cpu: int
    ready: float
    booked: float | None
    start: float | None
    est: float
    reserve: float
    due: float
    hard: float
    firm: bool
    local_contract: Task | None
    booking: str = "local"
    # No client contract is revealed to a remote executor.

@dataclass(frozen=True, slots=True)
class View:
    dc: int
    bus: int
    model: str
    now: float
    quarter: int
    capacity: int
    cpu_capacity: int
    idle: float
    beta: float
    free_gpu: int
    free_cpu: int
    slots: tuple[Span,...]
    work: tuple[Work,...]
    prices: tuple[float,...]
    published: tuple
    notices: tuple[Notice,...]
    own_ledger: tuple
    recent_demand: float
    recent_outcomes: tuple
    # Worst-case reservations of running and already promised work only.
    firm_guard: tuple[Span,...] | None = None


class Policy(Protocol):
    def dispatch(self, v:View, job:Task) -> Dispatch: ...
    def register(self, v:View, request:Request) -> bool: ...
    def quote(self, v:View, request:Request, registered:tuple[int,...]) -> Offer|None: ...
    def accept(self, v:View, job:Task, fallback:Dispatch, proposals:tuple[Terms,...], best:Terms) -> bool: ...
    def notice(self, outcome:Notice, own:Offer|None) -> None: ...
    def revise(self, v:View) -> tuple[str,float]|None: ...

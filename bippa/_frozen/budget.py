"""One charged-solve deadline shared by Phase I, hierarchy and Phase II.

Independent audits and validation-only shadow work extend the wall deadline.
All numerical setup, iterations, stopping checks and required transfers count.
The numeric protocol lets existing LP/root routines share the live deadline
without changing their numerical updates or creating a new phase allowance.
"""
import time


class SolveDeadline:
    def __init__(self, seconds, start=None, clock=time.monotonic):
        self.clock = clock
        self.start = clock() if start is None else start
        self.seconds = float(seconds)
        self.audit_seconds = 0.
        self.validation_seconds = 0.

    @property
    def excluded(self):
        return self.audit_seconds + self.validation_seconds

    def elapsed(self):
        return self.clock() - self.start - self.excluded

    def remaining(self):
        return max(0., self.seconds - self.elapsed())

    def exclude(self, seconds, category='audit'):
        assert seconds >= 0 and category in ('audit', 'validation')
        if category == 'audit':
            self.audit_seconds += seconds
        else:
            self.validation_seconds += seconds

    def __float__(self):
        return self.start + self.seconds + self.excluded

    def __sub__(self, other):
        return float(self) - float(other)

    def __rsub__(self, other):
        return float(other) - float(self)

    def __lt__(self, other):
        return float(self) < float(other)

    def __le__(self, other):
        return float(self) <= float(other)

    def __gt__(self, other):
        return float(self) > float(other)

    def __ge__(self, other):
        return float(self) >= float(other)


def credit_audit(deadline, seconds):
    if isinstance(deadline, SolveDeadline):
        deadline.exclude(seconds, 'audit')

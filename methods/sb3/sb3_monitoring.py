"""Install a synchronous, removable SB3 post-train-call boundary for mechanistic monitors."""
from __future__ import annotations

from collections import defaultdict
from contextlib import ExitStack, contextmanager
from functools import wraps
from time import monotonic


class LearnTimings:
    """Exclusive wall times for nested learning phases, without synchronizing CUDA."""

    def __init__(self):
        self.seconds = defaultdict(float)
        self._active = None
        self._started = 0.0

    @contextmanager
    def phase(self, name):
        parent = self._active
        started = monotonic()
        if parent is not None:
            self.seconds[parent] += started - self._started
        self._active, self._started = name, started
        try:
            yield
        finally:
            ended = monotonic()
            self.seconds[name] += ended - self._started
            self._active, self._started = parent, ended

    @contextmanager
    def profile_method(self, instance, method, phase):
        original = getattr(instance, method)
        had_override = method in vars(instance)
        previous = vars(instance).get(method)

        @wraps(original)
        def measured(*args, **kwargs):
            with self.phase(phase):
                return original(*args, **kwargs)

        setattr(instance, method, measured)
        try:
            yield
        finally:
            if had_override:
                setattr(instance, method, previous)
            else:
                delattr(instance, method)


class UpdateProfiler:
    """Profile PPO updates 2..N+1 with torch.profiler; the first update is warm-up.

    Profiled updates are bracketed by device synchronization so their wall time is exact.
    Unprofiled updates run unchanged. ``summary`` reports per-update means and ``table``
    lists the operators and runtime calls by self time.
    """

    SYNCS = ("cudaStreamSynchronize", "cudaDeviceSynchronize", "cudaEventSynchronize")

    def __init__(self, algorithm, updates):
        self.algorithm, self.updates = algorithm, int(updates)
        self.calls = 0
        self.walls = []
        self.events = defaultdict(lambda: [0, 0.0, 0.0])  # key -> count, self CPU us, self device us

    @contextmanager
    def installed(self):
        import torch
        from torch.profiler import ProfilerActivity, profile

        original = self.algorithm.train
        cuda = self.algorithm.device.type == "cuda"
        activities = [ProfilerActivity.CPU, *([ProfilerActivity.CUDA] if cuda else [])]

        @wraps(original)
        def train(*args, **kwargs):
            self.calls += 1
            if not 2 <= self.calls <= self.updates + 1:
                return original(*args, **kwargs)
            if cuda:
                torch.cuda.synchronize(self.algorithm.device)
            started = monotonic()
            with profile(activities=activities) as prof:
                result = original(*args, **kwargs)
                if cuda:
                    torch.cuda.synchronize(self.algorithm.device)
            self.walls.append(monotonic() - started)
            for event in prof.key_averages():
                entry = self.events[event.key]
                entry[0] += event.count
                entry[1] += event.self_cpu_time_total
                entry[2] += event.self_device_time_total
            return result

        self.algorithm.train = train
        try:
            yield self
        finally:
            del self.algorithm.train

    @property
    def summary(self):
        n = len(self.walls)
        if not n:
            return None
        def per_update(predicate, index):
            return sum(entry[index] for key, entry in self.events.items() if predicate(key)) / n
        return {
            "profiled_updates": n,
            "wall_ms": round(1000 * sum(self.walls) / n, 3),
            "operator_calls": round(per_update(lambda key: key.startswith("aten::"), 0), 1),
            "kernel_launches": round(per_update(lambda key: key in ("cudaLaunchKernel", "cuLaunchKernel"), 0), 1),
            "host_syncs": round(per_update(lambda key: key in self.SYNCS, 0), 1),
            "device_copies": round(per_update(lambda key: key == "cudaMemcpyAsync", 0), 1),
            "device_busy_ms": round(per_update(lambda key: True, 2) / 1000, 3),
            "operator_self_cpu_ms": round(per_update(lambda key: key.startswith("aten::"), 1) / 1000, 3),
        }

    def table(self, rows=40):
        n = max(1, len(self.walls))
        ranked = sorted(self.events.items(), key=lambda item: max(item[1][1], item[1][2]), reverse=True)[:rows]
        lines = [f"{'event':<60} {'calls/update':>13} {'self CPU ms/update':>19} {'self device ms/update':>22}"]
        lines += [f"{key[:60]:<60} {count / n:>13.1f} {cpu / n / 1000:>19.3f} {device / n / 1000:>22.3f}"
                  for key, (count, cpu, device) in ranked]
        return "\n".join(lines) + "\n"


class PostUpdateHook:
    def __init__(self, algorithm, manager):
        self.algorithm, self.manager = algorithm, manager
        self.had_override = "train" in algorithm.__dict__
        self.previous_override = algorithm.__dict__.get("train")
        self.original = algorithm.train
        self.closed = False
        self.updates = max((entry["last"] or 0 for entry in getattr(manager, "entries", [])), default=0)
        optimizer = getattr(algorithm.policy, "optimizer", None)
        if optimizer is None or not hasattr(optimizer, "register_step_post_hook"):
            raise ValueError("Post-update diagnostics require an optimizer with step post hooks")
        def stepped(*_):
            self.updates += 1
        self.optimizer_handle = optimizer.register_step_post_hook(stepped)

        def train(*args, **kwargs):
            previous = self.updates
            result = self.original(*args, **kwargs)
            current = self.updates
            if current > previous:
                manager.collect(int(algorithm.num_timesteps), current)
            return result

        self.wrapper = train
        algorithm.train = train

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.optimizer_handle.remove()
        if self.algorithm.__dict__.get("train") is self.wrapper:
            if self.had_override:
                self.algorithm.train = self.previous_override
            else:
                del self.algorithm.train


def monitored_learn(algorithm, manager, *, timings=None, **kwargs):
    with ExitStack() as stack:
        stack.callback(manager.close)
        if timings is not None:
            stack.enter_context(timings.profile_method(algorithm, "collect_rollouts", "rollout_seconds"))
            stack.enter_context(timings.profile_method(algorithm.env, "step_wait", "simulator_seconds"))
            stack.enter_context(timings.profile_method(algorithm, "train", "update_seconds"))
            if manager.entries:
                stack.enter_context(timings.profile_method(manager, "collect", "monitor_seconds"))
        hook = PostUpdateHook(algorithm, manager) if manager.entries else None
        if hook is not None:
            stack.callback(hook.close)
        result = algorithm.learn(**kwargs)
        if hook is not None:
            manager.collect(int(algorithm.num_timesteps), hook.updates, final=True)
        return result

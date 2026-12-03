"""Process pool that evaluates the genomes of a generation (forkserver workers, recycled after a fixed number of tasks)."""
import os
import threading
import multiprocessing
from multiprocessing import Pool
from multiprocessing.connection import wait


def _worker_init():
    # Workers exit automatically when the main process exits or is SIGKILLed (e.g. OOM), leaving no orphans that hold memory.
    # They watch parent_process().sentinel (a pipe whose write end only the main process holds: EOF once it dies), for any start method;
    # PDEATHSIG does not work: in forkserver mode the parent of a worker is the forkserver, and the worker also holds
    # the write end of the forkserver's alive pipe, so after the main process dies the two keep each other alive.
    parent = multiprocessing.parent_process()
    if parent is None or parent.sentinel is None:
        return

    def _watch():
        wait([parent.sentinel])
        os._exit(0)

    threading.Thread(target=_watch, daemon=True).start()


# TODO the process allocation needs management: allocate processes for scheduling and monitoring
class ParallelEvaluator(object):
    def __init__(self, num_workers, eval_function, timeout=None, maxtasksperchild=None):

        self.eval_function = eval_function
        self.timeout = timeout
        self.pool = Pool(
            processes=num_workers,
            initializer=_worker_init,
            maxtasksperchild=maxtasksperchild,
        )

    def close(self):
        self.pool.terminate()
        self.pool.join()

    def __del__(self):
        try:
            self.pool.terminate()
            self.pool.join()
        except Exception:
            pass

    def evaluate(self, genomes, config):
        jobs = []
        for genome in genomes:
            # a single argument must be written as (xx,)
            jobs.append(self.pool.apply_async(self.eval_function, (genome, config)))

        # assign the fitness back to each genome
        for job, genome in zip(jobs, genomes):
            fitness, behavior,output = job.get(timeout=self.timeout)
            genome.fitness = fitness
            genome.behavior = behavior
            genome.output=output

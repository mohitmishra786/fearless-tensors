//! Threads that wait for work.
#![allow(unsafe_code)]

use std::any::Any;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::{self, JoinHandle};

// ANCHOR: state
/// A function that every thread calls with its own number.
type Job<'a> = &'a (dyn Fn(usize) + Sync);

/// What the threads tell each other, behind a lock
#[derive(Default)]
struct State {
    /// Jobs so far. A worker sees by it that there is a new one.
    round: usize,
    job: Option<Job<'static>>,
    /// Workers that have not finished the job
    running: usize,
    /// What a worker panicked with
    panic: Option<Box<dyn Any + Send>>,
    stop: bool,
}
// ANCHOR_END: state

#[derive(Default)]
struct Shared {
    state: Mutex<State>,
    start: Condvar,
    done: Condvar,
    /// Copies of `round` and `running`, to look at without the lock
    round: AtomicUsize,
    running: AtomicUsize,
    /// How often a thread looks before it goes to sleep
    spins: usize,
}

/// The data behind a lock. A panic does not make ours wrong.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

// ANCHOR: work
/// What a worker does until the pool is dropped.
fn work(shared: &Shared, thread: usize) {
    let mut seen = 0;
    loop {
        shared.spin(|| shared.round.load(Ordering::Relaxed) != seen);
        let mut state = lock(&shared.state);
        while state.round == seen && !state.stop {
            state = shared
                .start
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
        }
        if state.stop {
            return;
        }
        seen = state.round;
        let job = state.job;
        drop(state);
        let result = catch_unwind(AssertUnwindSafe(|| {
            if let Some(job) = job {
                job(thread);
            }
        }));
        shared.finish(result.err());
    }
}
// ANCHOR_END: work

impl Shared {
    /// Look a few times if `ready` is true. The caller looks again.
    fn spin(&self, ready: impl Fn() -> bool) {
        for _ in 0..self.spins {
            if ready() {
                return;
            }
            std::hint::spin_loop();
        }
    }

    /// A worker is done with the job and will not use it again.
    fn finish(&self, panic: Option<Box<dyn Any + Send>>) {
        let mut state = lock(&self.state);
        if panic.is_some() {
            state.panic = panic;
        }
        state.running -= 1;
        self.running.store(state.running, Ordering::Relaxed);
        if state.running == 0 {
            self.done.notify_one();
        }
    }
}

struct Inner {
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
    /// Held by the thread whose job is running
    turn: Mutex<()>,
}

/// A few threads that wait for work. A clone is another handle to the
/// same threads. They end with the last handle.
#[derive(Clone)]
pub struct Pool {
    inner: Arc<Inner>,
}

impl Default for Pool {
    /// A pool with the calling thread only
    fn default() -> Pool {
        Pool::new(1)
    }
}

/// How often a thread looks for work before it sleeps
const SPINS: usize = 1000;

impl Pool {
    /// A pool with this many threads. The thread that has a job counts,
    /// too, so one less is started. If the system refuses to start one,
    /// the pool is smaller.
    pub fn new(threads: usize) -> Pool {
        Pool::with_spins(threads, SPINS)
    }

    /// The same, where a thread without work looks `spins` times for a
    /// new job before it sleeps.
    pub fn with_spins(threads: usize, spins: usize) -> Pool {
        let shared = Arc::new(Shared { spins, ..Shared::default() });
        let start = |thread| {
            let shared = Arc::clone(&shared);
            thread::Builder::new()
                .name(format!("tensor {thread}"))
                .spawn(move || work(&shared, thread))
                .ok()
        };
        let workers = (1..threads).map_while(start).collect();
        let turn = Mutex::new(());
        Pool { inner: Arc::new(Inner { shared, workers, turn }) }
    }

    /// A pool with a thread for each processor that the system offers
    pub fn all() -> Pool {
        Pool::new(
            thread::available_parallelism().map_or(1, usize::from),
        )
    }

    /// The number of threads, with the one that calls
    pub fn threads(&self) -> usize {
        self.inner.workers.len() + 1
    }

    // ANCHOR: run
    /// Call `f(0)` here and `f(1)`, `f(2)` and so on in the workers,
    /// and wait for all of them. If the workers have a job already,
    /// only `f(0)` is called. A panic in one of the calls comes out
    /// here.
    pub fn run(&self, f: &(dyn Fn(usize) + Sync)) {
        let Inner { shared, workers, turn } = &*self.inner;
        let turn = turn.try_lock();
        if turn.is_err() || workers.is_empty() {
            return f(0);
        }
        // SAFETY: the workers use `job` until `running` is 0. We wait
        // for that before we return or panic, and `f` lives longer than
        // this call. Nothing between here and there can panic.
        let job =
            unsafe { std::mem::transmute::<Job<'_>, Job<'static>>(f) };
        shared.begin(job, workers.len());
        let ours = catch_unwind(AssertUnwindSafe(|| f(0)));
        let theirs = shared.wait();
        drop(turn);
        if let Some(panic) = ours.err().or(theirs) {
            resume_unwind(panic);
        }
    }
    // ANCHOR_END: run

    // ANCHOR: each
    /// Call `f` for each item, with the number of the thread. A thread
    /// that is free takes the next item. After an error a thread stops,
    /// and one of the errors is returned.
    pub fn each<I, E>(
        &self,
        items: I,
        f: impl Fn(usize, I::Item) -> Result<(), E> + Sync,
    ) -> Result<(), E>
    where
        I: Iterator + Send,
        E: Send,
    {
        let items = Mutex::new(items);
        let error = Mutex::new(None);
        self.run(&|thread| {
            loop {
                let item = lock(&items).next();
                let Some(item) = item else { break };
                if let Err(e) = f(thread, item) {
                    *lock(&error) = Some(e);
                    break;
                }
            }
        });
        let error = lock(&error).take();
        error.map_or(Ok(()), Err)
    }
    // ANCHOR_END: each
}

impl Shared {
    /// Give the job to all workers.
    fn begin(&self, job: Job<'static>, workers: usize) {
        let mut state = lock(&self.state);
        state.job = Some(job);
        state.running = workers;
        state.round = state.round.wrapping_add(1);
        self.running.store(workers, Ordering::Relaxed);
        self.round.store(state.round, Ordering::Relaxed);
        drop(state);
        self.start.notify_all();
    }

    /// Wait until no worker uses the job any more.
    fn wait(&self) -> Option<Box<dyn Any + Send>> {
        self.spin(|| self.running.load(Ordering::Relaxed) == 0);
        let mut state = lock(&self.state);
        while state.running > 0 {
            state = self
                .done
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
        }
        state.job = None;
        state.panic.take()
    }
}

impl Drop for Inner {
    fn drop(&mut self) {
        lock(&self.shared.state).stop = true;
        self.shared.start.notify_all();
        for worker in self.workers.drain(..) {
            // A worker catches all panics, so there is no error here.
            let _ = worker.join();
        }
    }
}

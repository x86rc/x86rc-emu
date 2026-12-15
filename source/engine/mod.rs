pub(crate) mod block;
mod build;
pub(crate) mod hook;
mod memory;
mod registers;
mod run;
#[cfg(all(any(windows, target_os = "linux"), target_arch = "x86_64"))]
mod translator;
#[cfg(not(all(any(windows, target_os = "linux"), target_arch = "x86_64")))]
#[path = "translator_absent.rs"]
mod translator;

use std::time::{Duration, Instant};

use crate::arch::cpu::{Cpu, Mode};
use crate::arch::cpuid;
use crate::engine::block::{BlockCache, Cause};
use crate::engine::hook::Hooks;
use crate::error::Result;
use crate::memory::Memory;

pub(crate) const STOP: u32 = 1;
pub(crate) const REDIRECT: u32 = 2;
pub(crate) const LEAVE_BLOCK: u32 = 4;
pub(crate) const HALT: u32 = 8;
const RESUMED: u32 = 16;

const OSXSAVE: u64 = 1 << 18;

pub struct Engine<D> {
    pub(crate) cpu: Cpu,
    pub(crate) memory: Memory,
    pub(crate) hooks: Hooks<D>,
    pub(crate) pending: u32,
    origin: u64,
    blocks: BlockCache<D>,
    exits: Vec<u64>,
    until: Option<u64>,
    running: bool,
    instrumented: bool,
    cause: Option<Cause>,
    block_hook_epoch: u64,
    translator: translator::Slot,
    data: D,
}

#[derive(Clone)]
pub struct Context(Box<Cpu>);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum StopReason {
    Exit,
    Requested,
    Halted,
    Timeout,
    Limit,
}

impl<D> Engine<D> {
    pub fn new(mode: Mode, data: D) -> Engine<D> {
        Engine {
            cpu: Cpu::new(mode),
            memory: Memory::new(),
            hooks: Hooks::new(),
            pending: 0,
            origin: 0,
            blocks: BlockCache::new(),
            exits: Vec::new(),
            until: None,
            running: false,
            instrumented: false,
            cause: None,
            block_hook_epoch: 1,
            translator: translator::Slot::new(),
            data,
        }
    }

    pub fn data(&self) -> &D {
        &self.data
    }

    pub fn data_mut(&mut self) -> &mut D {
        &mut self.data
    }

    pub fn set_exits(&mut self, exits: &[u64]) {
        let mut exits = exits.to_vec();
        exits.sort_unstable();
        exits.dedup();
        if exits != self.exits {
            self.exits = exits;
            self.flush_blocks();
        }
    }

    pub fn context_save(&self) -> Context {
        Context(Box::new(self.cpu.clone()))
    }

    pub fn context_restore(&mut self, context: &Context) {
        self.cpu = (*context.0).clone();
        self.redirect();
    }

    pub(crate) fn redirect(&mut self) {
        if self.pending & RESUMED != 0 && self.cpu.rip == self.origin {
            self.pending &= !REDIRECT;
        } else {
            self.pending |= REDIRECT;
        }
    }

    pub fn cpuid(&self, leaf: u32, subleaf: u32) -> [u32; 4] {
        cpuid::query(
            leaf,
            subleaf,
            self.cpu.control[4] & OSXSAVE != 0,
            self.cpu.xcr0,
        )
    }

    pub fn emu_stop(&mut self) {
        if self.running {
            self.pending |= STOP;
        }
    }

    pub fn emu_start(
        &mut self,
        begin: u64,
        until: Option<u64>,
        timeout: Option<Duration>,
        count: Option<usize>,
    ) -> Result<StopReason> {
        let outer = self.running.then(|| {
            let origin = if self.pending & RESUMED != 0 {
                self.origin
            } else {
                self.cpu.rip
            };
            (self.until, self.instrumented, self.pending, origin)
        });
        self.sync_blocks(until, count.is_some() || !self.hooks.code.is_empty());
        self.cpu.rip = begin;
        self.pending = 0;
        self.running = true;
        let deadline = timeout.map(|timeout| Instant::now() + timeout);
        let outcome = {
            let _cutoff = timeout
                .filter(|_| !self.instrumented)
                .and_then(|timeout| self.translator_deadline(timeout));
            self.run(deadline, count)
        };
        match outer {
            Some((until, instrumented, pending, origin)) => {
                self.sync_blocks(until, instrumented);
                self.pending = pending | LEAVE_BLOCK | RESUMED;
                self.origin = origin;
                self.redirect();
            }
            None => self.running = false,
        }
        self.blocks.current = u32::MAX;
        outcome
    }

    fn sync_blocks(&mut self, until: Option<u64>, instrumented: bool) {
        if until != self.until || instrumented != self.instrumented {
            self.until = until;
            self.instrumented = instrumented;
            self.flush_blocks();
        }
    }

    fn is_exit(&self, address: u64) -> bool {
        self.until == Some(address) || self.exits.binary_search(&address).is_ok()
    }
}

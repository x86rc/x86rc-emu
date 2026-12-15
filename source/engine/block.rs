use std::cell::{Cell, RefCell};
use std::rc::{Rc, Weak};

use iced_x86::Code;

use crate::engine::{Engine, LEAVE_BLOCK};
use crate::error::Error;
use crate::memory::region::Permission;
use crate::memory::{CodeWrite, FastMap, PAGE_SIZE};

const JUMP_ENTRIES: usize = 1 << 14;
const NO_BLOCK: u32 = u32::MAX;

pub(crate) struct Trap;

pub(crate) enum Cause {
    Error(Error),
    Interrupt(u8),
    Exit,
}

pub(crate) type Handler<D> = fn(&mut Engine<D>, &Op<D>) -> Result<(), Trap>;

#[derive(Clone, Copy)]
pub(crate) struct Mem {
    pub displacement: u64,
    pub mask: u64,
    pub base: u8,
    pub index: u8,
    pub scale: u8,
    pub segment: u8,
}

pub(crate) struct Op<D> {
    pub run: Handler<D>,
    pub ip: u64,
    pub next: u64,
    pub immediate: u64,
    pub memory: Mem,
    pub first: u8,
    pub second: u8,
    pub third: u8,
    pub extra: u8,
    pub evex: u8,
    pub code: Code,
}

const _: () = assert!(std::mem::size_of::<Op<()>>() == 64);

#[derive(Clone, Copy)]
pub(crate) enum Translation {
    Untried,
    Refused,
    Ready(u64),
}

type Link<D> = Option<(u64, Weak<Block<D>>)>;

pub(crate) struct Block<D> {
    pub start: u64,
    pub end: u64,
    pub bits: u32,
    pub exit: bool,
    pub ops: Box<[Op<D>]>,
    pub pages: Vec<(u64, u32)>,
    pub generation: Cell<u64>,
    pub hook_epoch: Cell<u64>,
    pub hooked: Cell<bool>,
    pub id: Cell<u32>,
    pub valid: Cell<bool>,
    pub links: RefCell<[Link<D>; 2]>,
    pub replaced: Cell<bool>,
    pub translation: Cell<Translation>,
    pub heat: Cell<u32>,
}

impl<D> Block<D> {
    #[inline(always)]
    pub fn linked(&self, address: u64) -> Option<Rc<Block<D>>> {
        let links = self.links.borrow();
        let (_, block) = links
            .iter()
            .flatten()
            .find(|(target, _)| *target == address)?;
        block.upgrade().filter(|block| block.valid.get())
    }

    pub fn link(&self, address: u64, block: &Rc<Block<D>>) {
        let mut links = self.links.borrow_mut();
        let same = links
            .iter()
            .position(|link| link.as_ref().is_some_and(|(target, _)| *target == address));
        let slot = same
            .or_else(|| links.iter().position(Option::is_none))
            .unwrap_or_else(|| {
                self.replaced.set(!self.replaced.get());
                usize::from(self.replaced.get())
            });
        links[slot] = Some((address, Rc::downgrade(block)));
    }
}

pub(crate) struct BlockCache<D> {
    blocks: Vec<Option<Rc<Block<D>>>>,
    starts: FastMap<u64, u32>,
    frames: FastMap<u32, Vec<u32>>,
    jump: Box<[(u64, u32)]>,
    pub current: u32,
}

fn jump_slot(address: u64) -> usize {
    (address ^ (address >> 14)) as usize & (JUMP_ENTRIES - 1)
}

impl<D> BlockCache<D> {
    pub fn new() -> BlockCache<D> {
        BlockCache {
            blocks: Vec::new(),
            starts: FastMap::default(),
            frames: FastMap::default(),
            jump: vec![(u64::MAX, NO_BLOCK); JUMP_ENTRIES].into_boxed_slice(),
            current: NO_BLOCK,
        }
    }

    #[inline(always)]
    pub fn find(&mut self, address: u64) -> Option<(u32, Rc<Block<D>>)> {
        let slot = jump_slot(address);
        let (cached, id) = self.jump[slot];
        if cached == address {
            if let Some(Some(block)) = self.blocks.get(id as usize) {
                return Some((id, block.clone()));
            }
        }
        let id = *self.starts.get(&address)?;
        let block = self.blocks.get(id as usize)?.as_ref()?.clone();
        self.jump[slot] = (address, id);
        Some((id, block))
    }

    pub fn get(&self, id: u32) -> Option<Rc<Block<D>>> {
        self.blocks.get(id as usize)?.clone()
    }

    pub fn forget_translations(&self) {
        for block in self.blocks.iter().flatten() {
            block.translation.set(Translation::Untried);
        }
    }

    pub fn insert(&mut self, block: Block<D>) -> (u32, Rc<Block<D>>) {
        let id = self.blocks.len() as u32;
        for (_, frame) in &block.pages {
            self.frames.entry(*frame).or_default().push(id);
        }
        if let Some(previous) = self.starts.insert(block.start, id) {
            self.remove(previous);
            self.starts.insert(block.start, id);
        }
        block.id.set(id);
        let block = Rc::new(block);
        self.blocks.push(Some(block.clone()));
        (id, block)
    }

    pub fn remove(&mut self, id: u32) -> Vec<u32> {
        let Some(block) = self.blocks.get_mut(id as usize).and_then(Option::take) else {
            return Vec::new();
        };
        block.valid.set(false);
        if self.starts.get(&block.start) == Some(&id) {
            self.starts.remove(&block.start);
        }
        let mut emptied = Vec::new();
        for (_, frame) in &block.pages {
            if let Some(ids) = self.frames.get_mut(frame) {
                ids.retain(|other| *other != id);
                if ids.is_empty() {
                    self.frames.remove(frame);
                    emptied.push(*frame);
                }
            }
        }
        emptied
    }

    pub fn clear(&mut self) -> Vec<u32> {
        let frames = self.frames.keys().copied().collect();
        for block in self.blocks.iter().flatten() {
            block.valid.set(false);
        }
        self.blocks.clear();
        self.starts.clear();
        self.frames.clear();
        self.jump.fill((u64::MAX, NO_BLOCK));
        self.current = NO_BLOCK;
        frames
    }

    pub fn on_frame(&self, frame: u32) -> Vec<u32> {
        self.frames.get(&frame).cloned().unwrap_or_default()
    }

    pub fn touched(&self, write: &CodeWrite) -> Vec<u32> {
        let Some(ids) = self.frames.get(&write.frame) else {
            return Vec::new();
        };
        ids.iter()
            .copied()
            .filter(|id| {
                let Some(Some(block)) = self.blocks.get(*id as usize) else {
                    return false;
                };
                block.pages.iter().any(|(page, frame)| {
                    let base = page * PAGE_SIZE;
                    let first = block.start.max(base) - base;
                    let last = block.end.min(base + PAGE_SIZE) - base;
                    *frame == write.frame
                        && first < u64::from(write.end)
                        && u64::from(write.start) < last
                })
            })
            .collect()
    }
}

impl<D> Engine<D> {
    #[inline(always)]
    pub(super) fn block_hooked(&self, block: &Block<D>, address: u64) -> bool {
        if block.hook_epoch.get() != self.block_hook_epoch {
            let hooked = self.hooks.block.iter().any(|hook| hook.covers(address));
            block.hooked.set(hooked);
            block.hook_epoch.set(self.block_hook_epoch);
        }
        block.hooked.get()
    }

    pub(super) fn flush_blocks(&mut self) {
        for frame in self.blocks.clear() {
            self.memory.clear_code(frame);
        }
        self.translator_reset();
        self.pending |= LEAVE_BLOCK;
    }

    pub(super) fn drop_block(&mut self, id: u32) {
        if id == self.blocks.current {
            self.pending |= LEAVE_BLOCK;
        }
        for frame in self.blocks.remove(id) {
            self.memory.clear_code(frame);
        }
        self.translator_stale();
    }

    pub(super) fn invalidate_written(&mut self) {
        while let Some(write) = self.memory.code_writes.pop() {
            let touched = self.blocks.touched(&write);
            for id in touched {
                self.drop_block(id);
            }
            if self.blocks.on_frame(write.frame).is_empty() {
                self.memory.clear_code(write.frame);
            }
        }
    }

    #[inline(always)]
    pub(super) fn next_block(
        &mut self,
        previous: Option<&Block<D>>,
        address: u64,
    ) -> Result<Rc<Block<D>>, Cause> {
        let Some(previous) = previous else {
            return self.block(address);
        };
        if let Some(block) = previous.linked(address) {
            if block.bits == self.cpu.bits && block.generation.get() == self.memory.generation {
                self.blocks.current = block.id.get();
                return Ok(block);
            }
        }
        let block = self.block(address)?;
        previous.link(address, &block);
        Ok(block)
    }

    pub(super) fn block(&mut self, address: u64) -> Result<Rc<Block<D>>, Cause> {
        if let Some((id, block)) = self.blocks.find(address) {
            if block.bits == self.cpu.bits
                && (block.generation.get() == self.memory.generation || self.still_valid(&block))
            {
                self.blocks.current = id;
                return Ok(block);
            }
            self.drop_block(id);
        }
        let block = self.build(address)?;
        let (id, block) = self.blocks.insert(block);
        self.blocks.current = id;
        Ok(block)
    }

    fn still_valid(&self, block: &Block<D>) -> bool {
        let valid = block.pages.iter().all(|(page, frame)| {
            let base = page * PAGE_SIZE;
            self.memory.frame_of(base) == Some(*frame)
                && self
                    .memory
                    .permission(base)
                    .is_some_and(|permission| permission.contains(Permission::EXEC))
        });
        if valid {
            block.generation.set(self.memory.generation);
        }
        valid
    }
}

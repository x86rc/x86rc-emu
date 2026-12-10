use crate::engine::block::{Cause, Op, Trap};
use crate::engine::hook::{invalid_hooks, read_hooks, write_hooks, Access};
use crate::engine::Engine;
use crate::error::{Error, Result};
use crate::memory::region::{Permission, Region, SharedMemory};
use crate::memory::{Fault, FaultKind};

impl<D> Engine<D> {
    pub fn mem_map(&mut self, address: u64, size: u64, permission: Permission) -> Result<()> {
        self.memory.map(address, size, permission)
    }

    pub fn shared_memory(&mut self, size: u64) -> SharedMemory {
        self.memory.create_shared(size)
    }

    pub fn mem_map_shared(
        &mut self,
        address: u64,
        size: u64,
        permission: Permission,
        shared: SharedMemory,
        offset: u64,
    ) -> Result<()> {
        self.memory
            .map_shared(address, size, permission, shared, offset)
    }

    pub fn mem_unmap(&mut self, address: u64, size: u64) -> Result<()> {
        self.memory.unmap(address, size)?;
        for frame in std::mem::take(&mut self.memory.released_code) {
            for id in self.blocks.on_frame(frame) {
                self.drop_block(id);
            }
        }
        Ok(())
    }

    pub fn mem_protect(&mut self, address: u64, size: u64, permission: Permission) -> Result<()> {
        self.memory.protect(address, size, permission)
    }

    pub fn mem_regions(&self) -> Vec<Region> {
        self.memory.regions()
    }

    pub fn mem_dirty(&self, address: u64) -> bool {
        self.memory.dirty(address)
    }

    pub fn mem_dirty_pages(&self) -> Vec<u64> {
        self.memory.dirty_pages()
    }

    pub fn mem_read(&self, address: u64, buffer: &mut [u8]) -> Result<()> {
        if let Some(gap) = self.memory.gap(address, buffer.len() as u64) {
            return Err(Error::ReadUnmapped(gap));
        }
        self.memory.copy_out(address, buffer);
        Ok(())
    }

    pub fn mem_read_as_vec(&self, address: u64, size: usize) -> Result<Vec<u8>> {
        let mut buffer = vec![0u8; size];
        self.mem_read(address, &mut buffer)?;
        Ok(buffer)
    }

    pub fn mem_write(&mut self, address: u64, data: &[u8]) -> Result<()> {
        if let Some(gap) = self.memory.gap(address, data.len() as u64) {
            return Err(Error::WriteUnmapped(gap));
        }
        self.memory.copy_in(address, data);
        self.invalidate_written();
        Ok(())
    }

    pub(super) fn invalid_access(
        &mut self,
        access: Access,
        address: u64,
        size: usize,
        value: i64,
    ) -> Result<bool> {
        let mut handled = false;
        self.dispatch(invalid_hooks, 0, Some(address), |engine, callback| {
            handled |= callback(engine, access, address, size, value)?;
            Ok(())
        })?;
        Ok(handled)
    }

    fn access_fault(
        &mut self,
        fault: Fault,
        write: bool,
        size: usize,
        value: i64,
    ) -> Result<(), Cause> {
        let address = fault.address;
        let (access, error) = match (fault.kind, write) {
            (FaultKind::Unmapped, false) => (Access::ReadUnmapped, Error::ReadUnmapped(address)),
            (FaultKind::Unmapped, true) => (Access::WriteUnmapped, Error::WriteUnmapped(address)),
            (FaultKind::Protected, false) => (Access::ReadProtected, Error::ReadProtected(address)),
            (FaultKind::Protected, true) => {
                (Access::WriteProtected, Error::WriteProtected(address))
            }
        };
        let handled = self
            .invalid_access(access, address, size, value)
            .map_err(Cause::Error)?;
        if !handled {
            return Err(Cause::Error(error));
        }
        if fault.kind == FaultKind::Unmapped && self.memory.permission(address).is_none() {
            return Err(Cause::Error(error));
        }
        Ok(())
    }

    pub(crate) fn check_access(
        &mut self,
        address: u64,
        size: usize,
        write: bool,
    ) -> Result<(), Trap> {
        let permission = if write {
            Permission::WRITE
        } else {
            Permission::READ
        };
        if let Err(fault) = self.memory.check(address, size, permission) {
            if let Err(cause) = self.access_fault(fault, write, size, 0) {
                return Err(self.raise(cause));
            }
        }
        Ok(())
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn guest_read(&mut self, address: u64, buffer: &mut [u8]) -> Result<(), Trap> {
        let size = buffer.len();
        if !self.hooks.read.is_empty() {
            let outcome = self.dispatch(read_hooks, 0, Some(address), |engine, callback| {
                callback(engine, Access::Read, address, size, 0).map(drop)
            });
            self.trapped(outcome)?;
        }
        if let Err(fault) = self.memory.check(address, size, Permission::READ) {
            if let Err(cause) = self.access_fault(fault, false, size, 0) {
                return Err(self.raise(cause));
            }
        }
        self.memory.copy_out(address, buffer);
        Ok(())
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn guest_write(
        &mut self,
        address: u64,
        data: &[u8],
        value: i64,
    ) -> Result<(), Trap> {
        let size = data.len();
        if !self.hooks.write.is_empty() {
            let outcome = self.dispatch(write_hooks, 0, Some(address), |engine, callback| {
                callback(engine, Access::Write, address, size, value).map(drop)
            });
            self.trapped(outcome)?;
        }
        if let Err(fault) = self.memory.check(address, size, Permission::WRITE) {
            if let Err(cause) = self.access_fault(fault, true, size, value) {
                return Err(self.raise(cause));
            }
        }
        self.memory.copy_in(address, data);
        self.memory.mark_dirty(address, size as u64);
        if !self.memory.code_writes.is_empty() {
            self.invalidate_written();
        }
        Ok(())
    }

    #[inline(always)]
    pub(crate) fn read<const N: usize>(&mut self, address: u64) -> Result<[u8; N], Trap> {
        if let Some(bytes) = self.memory.read::<N>(address) {
            return Ok(bytes);
        }
        let mut bytes = [0u8; N];
        self.guest_read(address, &mut bytes)?;
        Ok(bytes)
    }

    #[inline(always)]
    pub(crate) fn write<const N: usize>(
        &mut self,
        address: u64,
        bytes: [u8; N],
        value: u64,
    ) -> Result<(), Trap> {
        if self.memory.write::<N>(address, bytes) {
            return Ok(());
        }
        self.guest_write(address, &bytes, value as i64)
    }

    #[inline(always)]
    pub(crate) fn effective(&self, op: &Op<D>) -> u64 {
        let memory = &op.memory;
        let base = self.cpu.regs[(memory.base & 31) as usize];
        let index = self.cpu.regs[(memory.index & 31) as usize];
        memory
            .displacement
            .wrapping_add(base)
            .wrapping_add(index << memory.scale)
            & memory.mask
    }

    #[inline(always)]
    pub(crate) fn linear(&self, op: &Op<D>) -> u64 {
        self.effective(op)
            .wrapping_add(self.cpu.bases[(op.memory.segment & 7) as usize])
            & self.cpu.linear_mask
    }
}

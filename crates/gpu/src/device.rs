//! wgpu device/queue initialization for native and wasm.
//!
//! The UI crate normally passes in a `Device`+`Queue` it already owns via
//! `eframe::CreationContext::wgpu_render_state`, so egui and compute share
//! one device. `DeviceCtx::request_headless` exists for tests and headless
//! bakes.

use std::sync::Arc;

/// The wgpu handles the baker needs. Cheap to clone.
#[derive(Clone)]
pub struct DeviceCtx {
    pub adapter: Arc<wgpu::Adapter>,
    pub device: Arc<wgpu::Device>,
    pub queue: Arc<wgpu::Queue>,
    /// Runs around every submission, for a host that must keep the queue quiet at times (Bevy
    /// configuring a window's surface while a bake submits from another thread fails).
    submit_gate: Option<SubmitGate>,
}

/// Called with the submission to run; it must call it exactly once.
pub type SubmitGate = fn(&mut dyn FnMut());

impl DeviceCtx {
    /// Every later [`DeviceCtx::submit`] goes through `gate`.
    pub fn with_submit_gate(mut self, gate: SubmitGate) -> Self {
        self.submit_gate = Some(gate);
        self
    }

    /// Submits on the queue, through the gate if there is one.
    pub fn submit(&self, commands: wgpu::CommandBuffer) -> wgpu::SubmissionIndex {
        let mut commands = Some(commands);
        let mut index = None;
        let mut run = || index = commands.take().map(|commands| self.queue.submit([commands]));
        match self.submit_gate {
            Some(gate) => gate(&mut run),
            None => run(),
        }
        index.unwrap_or_else(|| panic!("a submit gate did not run its submission"))
    }

    /// Wrap handles the caller already owns, e.g. from eframe's
    /// `CreationContext::wgpu_render_state`. No `Instance` is needed.
    pub fn from_shared(
        adapter: Arc<wgpu::Adapter>,
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
    ) -> Self {
        log_device("shared", &adapter, &device);
        Self { adapter, device, queue, submit_gate: None }
    }

    /// Picks a high-performance adapter with no surface.
    pub async fn request_headless() -> Result<Self, DeviceInitError> {
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends = wgpu::Backends::PRIMARY;
        let instance = wgpu::Instance::new(desc);
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                compatible_surface: None,
                ..Default::default()
            })
            .await
            .map_err(|e| {
                log::debug!("request_adapter failed err={e}");
                DeviceInitError::NoAdapter
            })?;
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("texture-graph headless device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                memory_hints: wgpu::MemoryHints::Performance,
                trace: wgpu::Trace::Off,
                ..Default::default()
            })
            .await
            .map_err(|e| {
                log::debug!("request_device failed err={e}");
                DeviceInitError::RequestDevice(e)
            })?;
        log_device("headless", &adapter, &device);
        Ok(Self {
            adapter: Arc::new(adapter),
            device: Arc::new(device),
            queue: Arc::new(queue),
            submit_gate: None,
        })
    }
}

fn log_device(source: &str, adapter: &wgpu::Adapter, device: &wgpu::Device) {
    let info = adapter.get_info();
    let limits = device.limits();
    log::info!(
        "gpu device source={source} adapter={:?} backend={:?} type={:?} driver={:?} \
         max_texture_2d={} max_texture_3d={} max_storage_textures_per_stage={} \
         max_buffer_size={}",
        info.name,
        info.backend,
        info.device_type,
        info.driver,
        limits.max_texture_dimension_2d,
        limits.max_texture_dimension_3d,
        limits.max_storage_textures_per_shader_stage,
        limits.max_buffer_size,
    );
}

#[derive(Debug)]
pub enum DeviceInitError {
    NoAdapter,
    RequestDevice(wgpu::RequestDeviceError),
}

impl std::fmt::Display for DeviceInitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DeviceInitError::NoAdapter => f.write_str("no suitable GPU adapter"),
            DeviceInitError::RequestDevice(e) => write!(f, "request_device: {e}"),
        }
    }
}

impl std::error::Error for DeviceInitError {}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static PASSED: AtomicUsize = AtomicUsize::new(0);

    fn counting(run: &mut dyn FnMut()) {
        PASSED.fetch_add(1, Ordering::SeqCst);
        run();
    }

    #[test]
    fn every_submission_goes_through_the_gate() {
        let Ok(ctx) = pollster::block_on(DeviceCtx::request_headless()) else { return };
        let ctx = ctx.with_submit_gate(counting);
        let encoder = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        ctx.submit(encoder.finish());
        assert_eq!(PASSED.load(Ordering::SeqCst), 1);
    }
}

//! GPU compute pipeline for `texture-graph`.
//!
//! Baker consumes a `Graph` and dispatches one compute shader per layer in
//! topological order, ping-ponging results through a small pool of
//! `Rgba32Float` textures assigned by the "pebble game" scheduler
//! (`schedule.rs`). Everything intermediate stays on the GPU as unclamped
//! Oklcha; only the four final PBR channels are packed to `Rgba8UnormSrgb`
//! and handed back for display.
//!
//! This crate does not depend on eframe/egui; the UI crate registers the
//! returned `wgpu::Texture`s with `egui_wgpu::Renderer::register_native_texture`.
//! `examples/bake.rs` compiles under `cargo test`, so an editor dependency
//! added here breaks the build.

pub mod baker;
pub mod device;
pub mod maps;
pub mod readback;
pub mod scene;
pub mod schedule;
mod sphere;

pub use baker::{
    BakeError, BakeOutput, Baker, ColorCube, ScalarCube, ScalarFormat, ScalarVolume, SolidBump, VolumeJob,
    VolumeOutput,
};
pub use device::{DeviceCtx, SubmitGate};
pub use maps::{MaterialMapper, MaterialMaps, mip_level_count};

/// What every `Rgba8Unorm` texture this crate makes may also be viewed as.
/// Those textures hold sRGB-encoded bytes, since wgpu forbids storage writes
/// to sRGB formats. egui-wgpu draws the bytes as they are; a host that blends
/// in linear space, such as bevy_egui, views them as `Rgba8UnormSrgb` so the
/// GPU decodes them.
pub const SRGB_VIEW: &[wgpu::TextureFormat] = &[wgpu::TextureFormat::Rgba8UnormSrgb];
pub use readback::{
    Image, ScalarImage, read_rgba8, read_rgba8_async, read_rgba8_mip, read_rgba8_layers, read_rgba8_layers_async, read_scalar, read_scalar_async,
    read_scalar_volume, read_scalar_volume_async,
};
pub use scene::{SceneBackground, SceneCamera, SceneLayer, SceneMaterial, SceneRenderer, SceneShape};
pub use schedule::{
    OutputSlots, ScalarSlot, Schedule, ScheduleError, schedule, schedule_layer,
    schedule_no_reuse,
};

#[cfg(test)]
mod bake_test;
#[cfg(test)]
mod maps_test;

#[cfg(test)]
mod smoke_test;

#[cfg(test)]
mod scene_test;

#[cfg(test)]
mod sphere_test;

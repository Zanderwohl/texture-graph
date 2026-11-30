//! End-to-end bake tests. Every variant should have one here comparing the
//! GPU output against `core`'s CPU evaluator.

use std::collections::HashSet;

use texture_graph_core::{
    BlendMode, BlendSpace, Color, ColorInput, ColorRamp, ColorStop, CoordMode, Criterion,
    EdgeMode, EvalCtx, Fractal, FractalMode, Graph, HeightToNormal, LayerId, LayerKind, Map,
    MinMax, MinMaxMode, Mix, Noise, NoiseDims, NoiseKernel, NoiseOutput, NoiseRange, Output,
    ParamDecl, ParamValue, ScalarInput, Transform, Warp, WarpMode, Wave, WaveShape,
    color::to_srgb8,
};

use crate::{Baker, DeviceCtx, ScalarFormat};

const SIZE: (u32, u32) = (8, 8);

fn add_mix(g: &mut Graph, name: &str, a: LayerId, b: LayerId) -> LayerId {
    g.add_layer(
        name,
        LayerKind::Mix(Mix {
            a: Some(a),
            b: Some(b),
            mode: BlendMode::Add,
            factor: ScalarInput::Const(0.5),
            space: BlendSpace::Oklch,
        }),
    )
    .unwrap()
}

fn add_transform(
    g: &mut Graph,
    name: &str,
    src: LayerId,
    scale: [f32; 3],
    edge_mode: EdgeMode,
) -> LayerId {
    g.add_layer(
        name,
        LayerKind::Transform(Transform {
            source: Some(src),
            offset: [0.0; 3],
            rotate_uv: 0.0,
            scale,
            coord_mode: CoordMode::Passthrough,
            edge_mode,
        }),
    )
    .unwrap()
}

/// Uses the public [`crate::readback::read_rgba8`], so tests exercise the
/// headless caller's path.
fn readback_all_pixels(ctx: &DeviceCtx, tex: &wgpu::Texture, size: (u32, u32)) -> Vec<[u8; 4]> {
    crate::readback::read_rgba8(ctx, tex, size)
        .pixels
        .as_chunks::<4>()
        .0
        .iter()
        .map(|p| [p[0], p[1], p[2], p[3]])
        .collect()
}

fn readback_first_pixel(ctx: &DeviceCtx, tex: &wgpu::Texture) -> [u8; 4] {
    let bytes_per_row = 256u32;
    let readback = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size: (bytes_per_row * SIZE.1) as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("readback-enc"),
    });
    enc.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bytes_per_row),
                rows_per_image: Some(SIZE.1),
            },
        },
        wgpu::Extent3d { width: SIZE.0, height: SIZE.1, depth_or_array_layers: 1 },
    );
    ctx.queue.submit([enc.finish()]);

    let slice = readback.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
    ctx.device.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
    rx.recv().expect("chan").expect("map");
    let data = slice.get_mapped_range().expect("buffer was mapped");
    let px = [data[0], data[1], data[2], data[3]];
    drop(data);
    readback.unmap();
    px
}

#[test]
fn color_layer_matches_cpu_to_srgb8() {
    let ctx = pollster::block_on(DeviceCtx::request_headless()).expect("headless");
    let mut baker = Baker::new(ctx.clone());

    let mut graph = Graph::new();
    let base = graph.output.color;
    graph
        .set_kind(base.unwrap(), LayerKind::Color(Color::new(0.6, 0.15, 40.0, 1.0)))
        .unwrap();
    graph
        .set_output(Output {
            color: base,
            roughness: ScalarInput::Const(0.5),
            metallic: ScalarInput::Const(0.0),
            normal: None,
        })
        .unwrap();

    let out = baker
        .bake_output(&graph, SIZE, &EvalCtx::default(), false)
        .expect("bake");

    let cpu = to_srgb8(Color::new(0.6, 0.15, 40.0, 1.0));
    let gpu = readback_first_pixel(&ctx, &out.color);
    for i in 0..4 {
        let d = (cpu[i] as i32 - gpu[i] as i32).abs();
        assert!(
            d <= 1,
            "channel {i}: cpu {} gpu {} (delta {d})",
            cpu[i], gpu[i],
        );
    }

    let rough_expected_lin = 0.5f32;
    let rough_expected_srgb = if rough_expected_lin <= 0.0031308 {
        12.92 * rough_expected_lin
    } else {
        1.055 * rough_expected_lin.powf(1.0 / 2.4) - 0.055
    };
    let rough_expected = (rough_expected_srgb * 255.0 + 0.5) as u8;
    let rough = readback_first_pixel(&ctx, &out.roughness);
    for i in 0..3 {
        let d = (rough_expected as i32 - rough[i] as i32).abs();
        assert!(d <= 1, "rough channel {i}: expect {rough_expected} got {} (delta {d})", rough[i]);
    }

    let metal = readback_first_pixel(&ctx, &out.metallic);
    assert!(metal[0] <= 1 && metal[1] <= 1 && metal[2] <= 1);

    let normal = readback_first_pixel(&ctx, &out.normal);
    for (i, want) in [128u8, 128, 255, 255].iter().enumerate() {
        let d = (*want as i32 - normal[i] as i32).abs();
        assert!(d <= 1, "normal channel {i}: expect {want} got {} (delta {d})", normal[i]);
    }
}

#[test]
fn noise_layer_has_variance_and_is_deterministic() {
    let ctx = pollster::block_on(DeviceCtx::request_headless()).expect("headless");
    let mut baker = Baker::new(ctx.clone());
    let size = (32u32, 32u32);

    let mut graph = Graph::new();
    let base = graph.output.color;
    graph
        .set_kind(
            base.unwrap(),
            LayerKind::Noise(Noise {
                dims: NoiseDims::D2,
                seed_offset: 0,
                frequency: 4.0,
                range: NoiseRange::Unsigned,
                output: NoiseOutput::Grayscale,
                ..Noise::default()
            }),
        )
        .unwrap();

    let out = baker
        .bake_output(&graph, size, &EvalCtx::default(), false)
        .expect("bake noise");
    let px = readback_all_pixels(&ctx, &out.color, size);

    let (mut min, mut max) = (255u8, 0u8);
    for p in &px {
        min = min.min(p[0]);
        max = max.max(p[0]);
    }
    assert!(max as i32 - min as i32 > 40, "noise output has too little variance (min={min} max={max})");

    let out2 = baker
        .bake_output(&graph, size, &EvalCtx::default(), false)
        .expect("bake noise 2");
    let px2 = readback_all_pixels(&ctx, &out2.color, size);
    assert_eq!(px, px2, "noise output changed across identical bakes");
}

#[test]
fn mix_add_of_two_colors_matches_cpu() {
    let ctx = pollster::block_on(DeviceCtx::request_headless()).expect("headless");
    let mut baker = Baker::new(ctx.clone());
    let mut graph = Graph::new();
    let a = graph.output.color;
    graph.set_kind(a.unwrap(), LayerKind::Color(Color::new(0.4, 0.0, 0.0, 1.0))).unwrap();
    let b = graph.add_layer("b", LayerKind::Color(Color::new(0.3, 0.05, 30.0, 1.0))).unwrap();
    let mix = graph
        .add_layer(
            "mix",
            LayerKind::Mix(Mix {
                a: Some(a.unwrap()),
                b: Some(b),
                mode: BlendMode::Add,
                factor: ScalarInput::Const(0.5),
                space: BlendSpace::Oklch,
            }),
        )
        .unwrap();
    graph.set_output(Output {
        color: Some(mix),
        roughness: ScalarInput::Const(0.5),
        metallic: ScalarInput::Const(0.0),
        normal: None,
    }).unwrap();

    let out = baker.bake_output(&graph, SIZE, &EvalCtx::default(), false).expect("bake");
    let gpu = readback_first_pixel(&ctx, &out.color);

    let cpu_material = texture_graph_core::evaluate_material(
        &graph, texture_graph_core::Sample::uv(0.5, 0.5), &EvalCtx::default(),
    );
    let cpu = to_srgb8(cpu_material.color);
    for i in 0..4 {
        let d = (cpu[i] as i32 - gpu[i] as i32).abs();
        assert!(d <= 2, "mix add channel {i}: cpu {} gpu {} (delta {d})", cpu[i], gpu[i]);
    }
}

#[test]
fn ramp_black_to_white_at_midpoint_is_gray() {
    let ctx = pollster::block_on(DeviceCtx::request_headless()).expect("headless");
    let mut baker = Baker::new(ctx.clone());
    let mut graph = Graph::new();
    let ramp = graph
        .add_layer(
            "ramp",
            LayerKind::ColorRamp(ColorRamp {
                stops: vec![
                    ColorStop { t: 0.0, color: ColorInput::Const(Color::new(0.0, 0.0, 0.0, 1.0)) },
                    ColorStop { t: 1.0, color: ColorInput::Const(Color::new(1.0, 0.0, 0.0, 1.0)) },
                ],
                space: BlendSpace::Oklch,
            }),
        )
        .unwrap();
    graph.set_output(Output {
        color: Some(ramp),
        roughness: ScalarInput::Const(0.5),
        metallic: ScalarInput::Const(0.0),
        normal: None,
    }).unwrap();

    let out = baker.bake_output(&graph, SIZE, &EvalCtx::default(), false).expect("bake ramp");
    let px = readback_all_pixels(&ctx, &out.color, SIZE);
    // Pixel centers: column 4 is u = 4.5 / 8 = 0.5625.
    let mid_col = 4;
    let mid_pixel = px[(SIZE.1 / 2) as usize * SIZE.0 as usize + mid_col];
    let expected = to_srgb8(Color::new(0.5625, 0.0, 0.0, 1.0));
    for i in 0..3 {
        let d = (expected[i] as i32 - mid_pixel[i] as i32).abs();
        assert!(d <= 3, "ramp mid pixel channel {i}: expect {} got {} (delta {d})", expected[i], mid_pixel[i]);
    }
    let left = px[0][0];
    let right = px[SIZE.0 as usize - 1][0];
    assert!(left < right, "ramp left {left} not < right {right}");
}

#[test]
fn ramp_with_layer_ref_stops_reads_from_source_layers() {
    let ctx = pollster::block_on(DeviceCtx::request_headless()).expect("headless");
    let mut baker = Baker::new(ctx.clone());
    let mut graph = Graph::new();
    let black = graph.output.color;
    graph.set_kind(black.unwrap(), LayerKind::Color(Color::new(0.0, 0.0, 0.0, 1.0))).unwrap();
    let white = graph
        .add_layer("white", LayerKind::Color(Color::new(1.0, 0.0, 0.0, 1.0)))
        .unwrap();
    let ramp = graph
        .add_layer(
            "ramp",
            LayerKind::ColorRamp(ColorRamp {
                stops: vec![
                    ColorStop { t: 0.0, color: ColorInput::Layer(black.unwrap()) },
                    ColorStop { t: 1.0, color: ColorInput::Layer(white) },
                ],
                space: BlendSpace::Oklch,
            }),
        )
        .unwrap();
    graph.set_output(Output {
        color: Some(ramp),
        roughness: ScalarInput::Const(0.5),
        metallic: ScalarInput::Const(0.0),
        normal: None,
    }).unwrap();

    let out = baker.bake_output(&graph, (16, 16), &EvalCtx::default(), false).expect("bake");
    let px = readback_all_pixels(&ctx, &out.color, (16, 16));
    // Column 8 is u = 8.5/16 = 0.53125.
    let mid_pixel = px[16 * 8 + 8];
    let expected = to_srgb8(Color::new(0.53125, 0.0, 0.0, 1.0));
    for i in 0..3 {
        let d = (expected[i] as i32 - mid_pixel[i] as i32).abs();
        assert!(d <= 3, "layer-ref ramp mid channel {i}: expect {} got {} (delta {d})", expected[i], mid_pixel[i]);
    }
    let left = px[16 * 8][0];
    let right = px[16 * 8 + 15][0];
    assert!(left < 30, "left edge should read black layer, got {left}");
    assert!(right > 220, "right edge should read white layer, got {right}");
}

#[test]
fn ramp_rejects_more_than_eight_unique_layer_stops() {
    let ctx = pollster::block_on(DeviceCtx::request_headless()).expect("headless");
    let mut baker = Baker::new(ctx.clone());
    let mut graph = Graph::new();
    // Base color + 8 more = 9 layers, one over MAX_RAMP_INPUTS.
    let mut layer_ids = vec![graph.output.color];
    for i in 0..8u32 {
        layer_ids.push(
            Some(graph
                .add_layer(
                    &format!("c{i}"),
                    LayerKind::Color(Color::new(0.1 * i as f32, 0.0, 0.0, 1.0)),
                )
                .unwrap()),
        );
    }
    let stops: Vec<_> = layer_ids
        .iter()
        .enumerate()
        .map(|(i, &id)| ColorStop {
            t: i as f32 / 8.0,
            color: ColorInput::Layer(id.unwrap()),
        })
        .collect();
    let ramp = graph
        .add_layer(
            "ramp",
            LayerKind::ColorRamp(ColorRamp { stops, space: BlendSpace::Oklch }),
        )
        .unwrap();
    graph.set_output(Output {
        color: Some(ramp),
        roughness: ScalarInput::Const(0.5),
        metallic: ScalarInput::Const(0.0),
        normal: None,
    }).unwrap();
    match baker.bake_output(&graph, (8, 8), &EvalCtx::default(), false) {
        Ok(_) => panic!("expected 9-layer ramp to be rejected"),
        Err(crate::BakeError::Unsupported(msg)) => assert!(msg.contains(">8")),
        Err(other) => panic!("unexpected error: {other}"),
    }
}

#[test]
fn transform_passthrough_of_color_is_identity() {
    let ctx = pollster::block_on(DeviceCtx::request_headless()).expect("headless");
    let mut baker = Baker::new(ctx.clone());
    let mut graph = Graph::new();
    let c = graph.output.color;
    graph.set_kind(c.unwrap(), LayerKind::Color(Color::new(0.5, 0.1, 20.0, 1.0))).unwrap();
    let t = graph.add_layer(
        "t",
        LayerKind::Transform(Transform {
            source: Some(c.unwrap()),
            offset: [0.0, 0.0, 0.0],
            rotate_uv: 0.0,
            scale: [1.0, 1.0, 1.0],
            coord_mode: CoordMode::Passthrough,
                edge_mode: EdgeMode::default(),
        }),
    ).unwrap();
    graph.set_output(Output {
        color: Some(t),
        roughness: ScalarInput::Const(0.5),
        metallic: ScalarInput::Const(0.0),
        normal: None,
    }).unwrap();
    let out = baker.bake_output(&graph, SIZE, &EvalCtx::default(), false).expect("bake xform");
    let px = readback_first_pixel(&ctx, &out.color);
    let expected = to_srgb8(Color::new(0.5, 0.1, 20.0, 1.0));
    for i in 0..4 {
        let d = (expected[i] as i32 - px[i] as i32).abs();
        assert!(d <= 1, "xform identity channel {i}: expect {} got {} (delta {d})", expected[i], px[i]);
    }
}

#[test]
fn map_gray_value_through_bw_ramp_matches_ramp_lookup() {
    let ctx = pollster::block_on(DeviceCtx::request_headless()).expect("headless");
    let mut baker = Baker::new(ctx.clone());
    let mut graph = Graph::new();
    let value = graph.output.color;
    graph.set_kind(value.unwrap(), LayerKind::Color(Color::new(0.5, 0.0, 0.0, 1.0))).unwrap();
    let palette = graph.add_layer(
        "palette",
        LayerKind::ColorRamp(ColorRamp {
            stops: vec![
                ColorStop { t: 0.0, color: ColorInput::Const(Color::new(0.0, 0.0, 0.0, 1.0)) },
                ColorStop { t: 1.0, color: ColorInput::Const(Color::new(1.0, 0.0, 0.0, 1.0)) },
            ],
            space: BlendSpace::Oklch,
        }),
    ).unwrap();
    let map = graph.add_layer(
        "map",
        LayerKind::Map(Map { value: Some(value.unwrap()), palette: Some(palette) }),
    ).unwrap();
    graph.set_output(Output {
        color: Some(map),
        roughness: ScalarInput::Const(0.5),
        metallic: ScalarInput::Const(0.0),
        normal: None,
    }).unwrap();
    let out = baker.bake_output(&graph, (16, 16), &EvalCtx::default(), false).expect("bake map");
    let px = readback_first_pixel(&ctx, &out.color);
    // t = 0.5 is halfway between the centers of palette columns 7 and 8.
    let expected = to_srgb8(Color::new(0.5, 0.0, 0.0, 1.0));
    for i in 0..3 {
        let d = (expected[i] as i32 - px[i] as i32).abs();
        assert!(d <= 1, "map channel {i}: expect {} got {} (delta {d})", expected[i], px[i]);
    }
}

/// Prints timing; asserts nothing.
/// `cargo test -p texture-graph-gpu perf_fractal -- --nocapture`
#[test]
fn perf_fractal_stack_1024() {
    let ctx = pollster::block_on(DeviceCtx::request_headless()).expect("headless");
    let mut baker = Baker::new(ctx.clone());

    let mut graph = Graph::new();
    let base = graph.output.color;
    graph
        .set_kind(
            base.unwrap(),
            LayerKind::Noise(Noise {
                dims: NoiseDims::D2,
                seed_offset: 0,
                frequency: 1.0,
                range: NoiseRange::Signed,
                output: NoiseOutput::Grayscale,
                ..Noise::default()
            }),
        )
        .unwrap();

    let mut cur = base;
    for octave in 1..15 {
        let freq = (1u32 << octave) as f32;
        let n = graph
            .add_layer(
                &format!("noise-{octave}"),
                LayerKind::Noise(Noise {
                    dims: NoiseDims::D2,
                    seed_offset: octave as u32,
                    frequency: freq,
                    range: NoiseRange::Signed,
                    output: NoiseOutput::Grayscale,
                    ..Noise::default()
                }),
            )
            .unwrap();
        cur = Some(graph
            .add_layer(
                &format!("sum-{octave}"),
                LayerKind::Mix(Mix {
                    a: Some(cur.unwrap()),
                    b: Some(n),
                    mode: BlendMode::Add,
                    factor: ScalarInput::Const(0.5),
                    space: BlendSpace::Oklch,
                }),
            )
            .unwrap());
    }
    graph
        .set_output(Output {
            color: cur,
            roughness: ScalarInput::Const(0.5),
            metallic: ScalarInput::Const(0.0),
            normal: None,
        })
        .unwrap();

    // Some drivers compile pipelines on the first bake.
    let _ = baker
        .bake_output(&graph, (1024, 1024), &EvalCtx::default(), false)
        .expect("warmup bake");

    let mut times: Vec<std::time::Duration> = Vec::new();
    for _ in 0..5 {
        let t0 = std::time::Instant::now();
        let _ = baker
            .bake_output(&graph, (1024, 1024), &EvalCtx::default(), false)
            .expect("bake");
        ctx.device.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
        times.push(t0.elapsed());
    }
    times.sort();
    let median = times[times.len() / 2];
    let layers = graph.layers.len();
    eprintln!("perf_fractal_stack_1024: layers={} median={:?}", layers, median);
}

#[test]
fn min_max_by_luma_picks_brighter_pixel_whole() {
    // The winner's chroma and hue must come through, not only its L.
    let ctx = pollster::block_on(DeviceCtx::request_headless()).expect("headless");
    let mut baker = Baker::new(ctx.clone());
    let mut graph = Graph::new();
    let dark = graph.output.color;
    graph.set_kind(dark.unwrap(), LayerKind::Color(Color::new(0.2, 0.0, 0.0, 1.0))).unwrap();
    let bright = graph
        .add_layer("bright", LayerKind::Color(Color::new(0.8, 0.15, 200.0, 1.0)))
        .unwrap();
    let mm = graph
        .add_layer(
            "mm",
            LayerKind::MinMax(MinMax {
                a: Some(dark.unwrap()),
                b: Some(bright),
                mode: MinMaxMode::Max,
                criterion: Criterion::Luma,
            }),
        )
        .unwrap();
    graph.set_output(Output {
        color: Some(mm),
        roughness: ScalarInput::Const(0.5),
        metallic: ScalarInput::Const(0.0),
        normal: None,
    }).unwrap();
    let out = baker.bake_output(&graph, SIZE, &EvalCtx::default(), false).expect("bake");
    let gpu = readback_first_pixel(&ctx, &out.color);
    let expect = to_srgb8(Color::new(0.8, 0.15, 200.0, 1.0));
    for i in 0..4 {
        let d = (expect[i] as i32 - gpu[i] as i32).abs();
        assert!(d <= 2, "MinMax(Max, Luma) channel {i}: expect {} got {} (delta {d})", expect[i], gpu[i]);
    }
}

#[test]
fn min_max_matches_cpu_over_all_criteria() {
    // Opaque colors only: alpha < 1 is composited over the checker, so Alpha
    // has its own test.
    let ctx = pollster::block_on(DeviceCtx::request_headless()).expect("headless");
    let mut baker = Baker::new(ctx.clone());
    let a_col = Color::new(0.3, 0.2, 100.0, 1.0);
    let b_col = Color::new(0.7, 0.05, 20.0, 1.0);
    let criteria = [
        Criterion::Red,
        Criterion::Green,
        Criterion::Blue,
        Criterion::Saturation,
        Criterion::Value,
        Criterion::Luma,
        Criterion::Chroma,
    ];
    for &crit in &criteria {
        for &mode in &[MinMaxMode::Min, MinMaxMode::Max] {
            let mut graph = Graph::new();
            let a = graph.output.color;
            graph.set_kind(a.unwrap(), LayerKind::Color(a_col)).unwrap();
            let b = graph.add_layer("b", LayerKind::Color(b_col)).unwrap();
            let mm = graph
                .add_layer(
                    "mm",
                    LayerKind::MinMax(MinMax { a: Some(a.unwrap()), b: Some(b), mode, criterion: crit }),
                )
                .unwrap();
            graph.set_output(Output {
                color: Some(mm),
                roughness: ScalarInput::Const(0.5),
                metallic: ScalarInput::Const(0.0),
                normal: None,
            }).unwrap();
            let out = baker.bake_output(&graph, SIZE, &EvalCtx::default(), false).expect("bake");
            let gpu = readback_first_pixel(&ctx, &out.color);
            let cpu_material = texture_graph_core::evaluate_material(
                &graph,
                texture_graph_core::Sample::uv(0.0, 0.0),
                &EvalCtx::default(),
            );
            let cpu = to_srgb8(cpu_material.color);
            for i in 0..3 {
                let d = (cpu[i] as i32 - gpu[i] as i32).abs();
                assert!(
                    d <= 3,
                    "criterion={crit:?} mode={mode:?} channel {i}: cpu {} gpu {} (delta {d})",
                    cpu[i], gpu[i],
                );
            }
        }
    }
}

#[test]
fn min_max_by_alpha_picks_correct_layer() {
    // Alphas near 1 so the checker barely changes the displayed L.
    let ctx = pollster::block_on(DeviceCtx::request_headless()).expect("headless");
    let mut baker = Baker::new(ctx.clone());
    let low = Color::new(0.2, 0.0, 0.0, 0.98);
    let high = Color::new(0.8, 0.0, 0.0, 1.0);
    for (mode, expected_l) in [(MinMaxMode::Max, 0.8), (MinMaxMode::Min, 0.2)] {
        let mut graph = Graph::new();
        let a = graph.output.color;
        graph.set_kind(a.unwrap(), LayerKind::Color(low)).unwrap();
        let b = graph.add_layer(&format!("b-{mode:?}"), LayerKind::Color(high)).unwrap();
        let mm = graph
            .add_layer(
                &format!("mm-{mode:?}"),
                LayerKind::MinMax(MinMax {
                    a: Some(a.unwrap()), b: Some(b), mode,
                    criterion: Criterion::Alpha,
                }),
            )
            .unwrap();
        graph.set_output(Output {
            color: Some(mm),
            roughness: ScalarInput::Const(0.5),
            metallic: ScalarInput::Const(0.0),
            normal: None,
        }).unwrap();
        let out = baker.bake_output(&graph, SIZE, &EvalCtx::default(), false).expect("bake");
        let gpu = readback_first_pixel(&ctx, &out.color);
        // Slack for the checker showing through alpha 0.98.
        let expect = to_srgb8(Color::new(expected_l, 0.0, 0.0, 1.0));
        let d = (expect[0] as i32 - gpu[0] as i32).abs();
        assert!(d <= 5, "MinMax(Alpha, {mode:?}) expect~{} got {} (delta {d})", expect[0], gpu[0]);
    }
}

#[test]
fn alpha_lt_one_shows_gray_checker_backing() {
    let ctx = pollster::block_on(DeviceCtx::request_headless()).expect("headless");
    let mut baker = Baker::new(ctx.clone());
    let mut graph = Graph::new();
    let base = graph.output.color;
    graph.set_kind(base.unwrap(), LayerKind::Color(Color::new(0.5, 0.0, 0.0, 0.5))).unwrap();
    graph.set_output(Output {
        color: base,
        roughness: ScalarInput::Const(0.5),
        metallic: ScalarInput::Const(0.0),
        normal: None,
    }).unwrap();
    let size = (24u32, 24u32);
    let out = baker.bake_output(&graph, size, &EvalCtx::default(), false).expect("bake");
    let px = readback_all_pixels(&ctx, &out.color, size);
    let solid = to_srgb8(Color::new(0.5, 0.0, 0.0, 1.0))[0];
    for p in &px {
        assert!(
            !(p[0] == 255 && p[1] == 0 && p[2] == 255),
            "alpha < 1 should not trip the out-of-range checker: {:?}",
            p,
        );
        assert_eq!(p[3], 255, "output alpha should be 1 after alpha compositing");
    }
    let unique: std::collections::HashSet<u8> = px.iter().map(|p| p[0]).collect();
    assert!(unique.len() >= 2, "expected multiple values from checker blend, got {unique:?}");
    let light_end = ((solid as f32) * 0.5 + 0.75 * 255.0 * 0.5).round() as i32;
    let dark_end  = ((solid as f32) * 0.5 + 0.55 * 255.0 * 0.5).round() as i32;
    let lo = light_end.min(dark_end) - 4;
    let hi = light_end.max(dark_end) + 4;
    for p in &px {
        let v = p[0] as i32;
        assert!(
            v >= lo && v <= hi,
            "pixel red channel {v} outside expected checker range [{lo}, {hi}]",
        );
    }
}

#[test]
fn out_of_range_l_paints_magenta_black_checker() {
    let ctx = pollster::block_on(DeviceCtx::request_headless()).expect("headless");
    let mut baker = Baker::new(ctx.clone());
    let mut graph = Graph::new();
    let base = graph.output.color;
    graph
        .set_kind(base.unwrap(), LayerKind::Color(Color::new(-0.5, 0.0, 0.0, 1.0)))
        .unwrap();
    graph.set_output(Output {
        color: base,
        roughness: ScalarInput::Const(0.5),
        metallic: ScalarInput::Const(0.0),
        normal: None,
    }).unwrap();
    let size = (40u32, 40u32);
    let out = baker.bake_output(&graph, size, &EvalCtx::default(), false).expect("bake");
    let px = readback_all_pixels(&ctx, &out.color, size);
    let mut magentas = 0usize;
    let mut blacks = 0usize;
    for p in &px {
        let is_magenta = p[0] == 255 && p[1] == 0 && p[2] == 255;
        let is_black = p[0] == 0 && p[1] == 0 && p[2] == 0;
        assert!(
            is_magenta || is_black,
            "unexpected non-checker pixel {:?}",
            p,
        );
        if is_magenta { magentas += 1; }
        if is_black { blacks += 1; }
    }
    assert!(magentas > 0, "no magenta cells");
    assert!(blacks > 0, "no black cells");
    // 10-px cells on a 40-px image: 16 cells.
    assert!(magentas > 500, "too few magenta pixels: {magentas}");
    assert!(blacks > 500, "too few black pixels: {blacks}");
}

#[test]
fn in_range_color_does_not_trigger_checker() {
    let ctx = pollster::block_on(DeviceCtx::request_headless()).expect("headless");
    let mut baker = Baker::new(ctx.clone());
    let mut graph = Graph::new();
    let base = graph.output.color;
    graph
        .set_kind(base.unwrap(), LayerKind::Color(Color::new(0.6, 0.15, 40.0, 1.0)))
        .unwrap();
    graph.set_output(Output {
        color: base,
        roughness: ScalarInput::Const(0.5),
        metallic: ScalarInput::Const(0.0),
        normal: None,
    }).unwrap();
    let out = baker.bake_output(&graph, (16, 16), &EvalCtx::default(), false).expect("bake");
    let px = readback_all_pixels(&ctx, &out.color, (16, 16));
    for p in &px {
        assert!(
            !(p[0] == 255 && p[1] == 0 && p[2] == 255),
            "in-range color unexpectedly hit the checker: {:?}",
            p,
        );
    }
}

#[test]
fn bake_previews_returns_one_texture_per_authored_layer() {
    // Includes layers not wired to Output.
    let ctx = pollster::block_on(DeviceCtx::request_headless()).expect("headless");
    let mut baker = Baker::new(ctx.clone());
    let mut graph = Graph::new();
    let base = graph.output.color;
    graph.set_kind(base.unwrap(), LayerKind::Color(Color::new(0.5, 0.0, 0.0, 1.0))).unwrap();
    let _b = graph.add_layer("b", LayerKind::Color(Color::new(0.3, 0.1, 60.0, 1.0))).unwrap();
    let _unreachable = graph
        .add_layer("dead", LayerKind::Color(Color::new(0.9, 0.05, 200.0, 1.0)))
        .unwrap();
    let previews =
        baker.bake_previews(&graph, &EvalCtx::default(), None).expect("bake previews");
    assert_eq!(previews.len(), 3, "expected one preview per authored layer");
    for (_, tex) in &previews {
        assert_eq!(tex.width(), 128);
        assert_eq!(tex.height(), 128);
        assert_eq!(tex.format(), wgpu::TextureFormat::Rgba8Unorm);
    }
}

/// A layer dispatched only because a wanted layer reads it must not be
/// returned; the caller would leak the texture it already holds.
#[test]
fn bake_previews_returns_only_the_layers_that_were_asked_for() {
    let ctx = pollster::block_on(DeviceCtx::request_headless()).expect("headless");
    let mut baker = Baker::new(ctx.clone());
    let mut graph = Graph::new();
    let base = graph.output.color.unwrap();
    graph.set_kind(base, LayerKind::Color(Color::new(0.5, 0.0, 0.0, 1.0))).unwrap();
    let b = graph.add_layer("b", LayerKind::Color(Color::new(0.3, 0.1, 60.0, 1.0))).unwrap();
    let mixed = add_mix(&mut graph, "mixed", base, b);
    let untouched = graph
        .add_layer("untouched", LayerKind::Color(Color::new(0.9, 0.05, 200.0, 1.0)))
        .unwrap();

    let wanted: HashSet<LayerId> = [mixed].into_iter().collect();
    let previews = baker
        .bake_previews(&graph, &EvalCtx::default(), Some(&wanted))
        .expect("bake previews");
    assert_eq!(previews.keys().copied().collect::<Vec<_>>(), vec![mixed]);
    assert!(!previews.contains_key(&untouched), "an unrelated layer was baked");
}

/// A subset bake must use domains from the whole graph, or a layer widened
/// by an unwanted consumer gets a different thumbnail.
#[test]
fn a_subset_bake_gives_the_same_picture_as_a_full_one() {
    use texture_graph_core::EdgeMode;
    let ctx = pollster::block_on(DeviceCtx::request_headless()).expect("headless");
    let mut baker = Baker::new(ctx.clone());
    let mut graph = Graph::new();
    let src = graph.output.color.unwrap();
    graph
        .set_kind(
            src,
            LayerKind::Noise(Noise {
                dims: NoiseDims::D2,
                seed_offset: 7,
                frequency: 8.0,
                range: NoiseRange::Unsigned,
                output: NoiseOutput::Grayscale,
                ..Noise::default()
            }),
        )
        .unwrap();
    // Widens `src`'s domain; not in `wanted`.
    let _zoom = add_transform(&mut graph, "zoom", src, [0.25, 0.25, 1.0], EdgeMode::Extend);

    let full = baker.bake_previews(&graph, &EvalCtx::default(), None).expect("full");
    let wanted: HashSet<LayerId> = [src].into_iter().collect();
    let subset = baker
        .bake_previews(&graph, &EvalCtx::default(), Some(&wanted))
        .expect("subset");

    let a = readback_all_pixels(&ctx, &full[&src], (128, 128));
    let b = readback_all_pixels(&ctx, &subset[&src], (128, 128));
    assert_eq!(a, b, "the same layer baked two ways gave two different pictures");
}

#[test]
fn h2n_on_flat_source_gives_flat_normal() {
    let ctx = pollster::block_on(DeviceCtx::request_headless()).expect("headless");
    let mut baker = Baker::new(ctx.clone());
    let mut graph = Graph::new();
    let source = graph.output.color;
    graph.set_kind(source.unwrap(), LayerKind::Color(Color::new(0.5, 0.0, 0.0, 1.0))).unwrap();
    let n = graph
        .add_layer("n", LayerKind::HeightToNormal(HeightToNormal { source: Some(source.unwrap()), strength: 1.0 }))
        .unwrap();
    graph.set_output(Output {
        color: graph.output.color,
        roughness: ScalarInput::Const(0.5),
        metallic: ScalarInput::Const(0.0),
        normal: Some(n),
    }).unwrap();
    let out = baker.bake_output(&graph, (16, 16), &EvalCtx::default(), false).expect("bake h2n");
    let px = readback_all_pixels(&ctx, &out.normal, (16, 16));
    let interior = px[8 * 16 + 8];
    for (i, want) in [128u8, 128, 255, 255].iter().enumerate() {
        let d = (*want as i32 - interior[i] as i32).abs();
        assert!(d <= 2, "flat-normal channel {i}: expect {want} got {} (delta {d})", interior[i]);
    }
}

#[test]
fn h2n_on_horizontal_ramp_tilts_normal_toward_negative_u() {
    let ctx = pollster::block_on(DeviceCtx::request_headless()).expect("headless");
    let mut baker = Baker::new(ctx.clone());
    let mut graph = Graph::new();
    let ramp = graph
        .add_layer(
            "ramp",
            LayerKind::ColorRamp(ColorRamp {
                stops: vec![
                    ColorStop { t: 0.0, color: ColorInput::Const(Color::new(0.0, 0.0, 0.0, 1.0)) },
                    ColorStop { t: 1.0, color: ColorInput::Const(Color::new(1.0, 0.0, 0.0, 1.0)) },
                ],
                space: BlendSpace::Oklch,
            }),
        )
        .unwrap();
    let n = graph
        .add_layer("n", LayerKind::HeightToNormal(HeightToNormal { source: Some(ramp), strength: 1.0 }))
        .unwrap();
    graph.set_output(Output {
        color: graph.output.color,
        roughness: ScalarInput::Const(0.5),
        metallic: ScalarInput::Const(0.0),
        normal: Some(n),
    }).unwrap();
    let out = baker.bake_output(&graph, (32, 32), &EvalCtx::default(), false).expect("bake h2n ramp");
    let px = readback_all_pixels(&ctx, &out.normal, (32, 32));
    let interior = px[16 * 32 + 16];
    // L rises along u, so nx < 0 and r < 128; g ≈ 128; nz ≥ 0 so b ≥ 128.
    assert!(interior[0] < 120, "expected r < 120 (tilted normal), got {}", interior[0]);
    assert!(interior[1] >= 125 && interior[1] <= 130, "g ≈ 128, got {}", interior[1]);
    assert!(interior[2] >= 128, "b >= 128, got {}", interior[2]);
}

#[test]
fn noise_signed_range_lifts_grays_around_50pct() {
    let ctx = pollster::block_on(DeviceCtx::request_headless()).expect("headless");
    let mut baker = Baker::new(ctx.clone());
    let size = (32u32, 32u32);
    let mut graph = Graph::new();
    let base = graph.output.color;
    graph
        .set_kind(
            base.unwrap(),
            LayerKind::Noise(Noise {
                dims: NoiseDims::D2,
                seed_offset: 7,
                frequency: 2.0,
                range: NoiseRange::Signed,
                output: NoiseOutput::Grayscale,
                ..Noise::default()
            }),
        )
        .unwrap();
    let out = baker.bake_output(&graph, size, &EvalCtx::default(), false).expect("bake");
    let px = readback_all_pixels(&ctx, &out.color, size);
    let (mut min, mut max) = (255u8, 0u8);
    for p in &px { min = min.min(p[0]); max = max.max(p[0]); }
    assert!(min < 140 && max > 100, "range spread looks wrong (min={min} max={max})");
}


#[test]
fn null_inputs_render_missing_texture_grid() {
    // Inputs must default to None, not to the only layer (itself), which
    // would be a cycle.
    let ctx = pollster::block_on(DeviceCtx::request_headless()).expect("headless");
    let mut baker = Baker::new(ctx.clone());

    let mut graph = Graph::new();
    let base = graph.output.color;
    graph
        .set_kind(base.unwrap(), LayerKind::Map(Map { value: None, palette: None }))
        .expect("null-input Map must not trip the cycle check");
    baker
        .bake_output(&graph, (64, 64), &EvalCtx::default(), false)
        .expect("null-input Map bakes");

    // 16 cells across [0,1]² → 4-px cells at 64².
    graph
        .set_kind(
            base.unwrap(),
            LayerKind::Transform(Transform {
                source: None,
                offset: [0.0; 3],
                rotate_uv: 0.0,
                scale: [1.0; 3],
                coord_mode: CoordMode::Passthrough,
                edge_mode: EdgeMode::default(),
            }),
        )
        .unwrap();
    let out = baker
        .bake_output(&graph, (64, 64), &EvalCtx::default(), false)
        .expect("null-input Transform bakes");
    let px = readback_all_pixels(&ctx, &out.color, (64, 64));
    let is_magenta = |p: &[u8; 4]| p[0] > 235 && p[1] < 20 && p[3] == 255;
    let is_black = |p: &[u8; 4]| p[0] < 20 && p[1] < 20 && p[2] < 20 && p[3] == 255;
    let magenta = px.iter().filter(|p| is_magenta(p)).count();
    let black = px.iter().filter(|p| is_black(p)).count();
    assert_eq!(
        magenta + black,
        px.len(),
        "missing grid must be only magenta/black (magenta={magenta} black={black})"
    );
    assert!(magenta > 0 && black > 0, "grid should contain both colors");
    let a = px[1 * 64 + 1];
    let b = px[1 * 64 + 5];
    assert_ne!(is_magenta(&a), is_magenta(&b), "adjacent 4-px cells must alternate");

    let cpu = texture_graph_core::evaluate(
        &graph,
        base.unwrap(),
        texture_graph_core::Sample::new(1.5 / 64.0, 1.5 / 64.0, 0.5),
        &EvalCtx::default(),
    );
    let cpu_px = texture_graph_core::color::to_srgb8(cpu);
    assert_eq!(
        is_magenta(&a),
        cpu_px[0] > 235,
        "CPU and GPU disagree on cell color at (1,1): gpu={a:?} cpu={cpu_px:?}"
    );
}

#[test]
fn null_output_color_bakes_missing_grid() {
    // An unconnected Output color is the missing grid, not an error.
    let ctx = pollster::block_on(DeviceCtx::request_headless()).expect("headless");
    let mut baker = Baker::new(ctx.clone());

    let mut graph = Graph::new();
    graph.output.color = None;
    let out = baker
        .bake_output(&graph, (64, 64), &EvalCtx::default(), false)
        .expect("null output color bakes");

    let px = readback_all_pixels(&ctx, &out.color, (64, 64));
    let is_magenta = |p: &[u8; 4]| p[0] > 235 && p[1] < 20 && p[3] == 255;
    let is_black = |p: &[u8; 4]| p[0] < 20 && p[1] < 20 && p[2] < 20 && p[3] == 255;
    let magenta = px.iter().filter(|p| is_magenta(p)).count();
    let black = px.iter().filter(|p| is_black(p)).count();
    assert_eq!(
        magenta + black,
        px.len(),
        "null output color must bake the magenta/black grid (magenta={magenta} black={black})"
    );
    assert!(magenta > 0 && black > 0, "grid should contain both colors");

    let m = texture_graph_core::evaluate_material(
        &graph,
        texture_graph_core::Sample::new(1.5 / 64.0, 1.5 / 64.0, 0.5),
        &EvalCtx::default(),
    );
    let cpu_px = texture_graph_core::color::to_srgb8(m.color);
    assert_eq!(
        is_magenta(&px[1 * 64 + 1]),
        cpu_px[0] > 235,
        "CPU and GPU disagree on the null-output grid at (1,1)"
    );
}

/// Extend samples outside [0,1] must hit baked data and match CPU eval. The
/// inner radial transform makes Clamp give a different image.
#[test]
fn extend_transform_matches_cpu_beyond_unit_square() {
    let ctx = pollster::block_on(DeviceCtx::request_headless()).expect("headless");
    let mut baker = Baker::new(ctx.clone());
    let mut graph = Graph::new();
    let ramp = graph.output.color.unwrap();
    graph
        .set_kind(
            ramp,
            LayerKind::ColorRamp(ColorRamp {
                stops: vec![
                    ColorStop { t: 0.0, color: ColorInput::Const(Color::new(0.05, 0.0, 0.0, 1.0)) },
                    ColorStop { t: 1.0, color: ColorInput::Const(Color::new(0.95, 0.0, 0.0, 1.0)) },
                ],
                space: BlendSpace::Oklch,
            }),
        )
        .unwrap();
    let inner = graph
        .add_layer(
            "radial",
            LayerKind::Transform(Transform {
                source: Some(ramp),
                offset: [0.0; 3],
                rotate_uv: 0.0,
                scale: [0.35, 0.35, 1.0],
                coord_mode: CoordMode::Radial {
                    dim: texture_graph_core::RadialDim::D2,
                    into: texture_graph_core::Axis::U,
                },
                edge_mode: EdgeMode::Clamp,
            }),
        )
        .unwrap();
    let outer = graph
        .add_layer(
            "spread",
            LayerKind::Transform(Transform {
                source: Some(inner),
                offset: [0.0; 3],
                rotate_uv: 0.0,
                scale: [2.0, 2.0, 1.0],
                coord_mode: CoordMode::Passthrough,
                edge_mode: EdgeMode::Extend,
            }),
        )
        .unwrap();
    graph
        .set_output(Output {
            color: Some(outer),
            roughness: ScalarInput::Const(0.5),
            metallic: ScalarInput::Const(0.0),
            normal: None,
        })
        .unwrap();

    const RES: u32 = 64;
    let out = baker
        .bake_output(&graph, (RES, RES), &EvalCtx::default(), false)
        .expect("bake extend");
    let px = readback_all_pixels(&ctx, &out.color, (RES, RES));
    let ctx_eval = EvalCtx::default();
    let mut max_delta = 0i32;
    for y in 0..RES {
        for x in 0..RES {
            let u = (x as f32 + 0.5) / RES as f32;
            let v = (y as f32 + 0.5) / RES as f32;
            let m = texture_graph_core::evaluate_material(&graph, texture_graph_core::Sample::uv(u, v), &ctx_eval);
            let expected = to_srgb8(m.color);
            let got = px[(y * RES + x) as usize];
            for i in 0..3 {
                max_delta = max_delta.max((expected[i] as i32 - got[i] as i32).abs());
            }
        }
    }
    // Nearest-texel resampling of the widened domain costs a few steps;
    // clamp vs extend differs by 100+ mid-frame.
    assert!(max_delta <= 14, "extend parity max delta {max_delta}");

    graph
        .set_kind(
            outer,
            LayerKind::Transform(Transform {
                source: Some(inner),
                offset: [0.0; 3],
                rotate_uv: 0.0,
                scale: [2.0, 2.0, 1.0],
                coord_mode: CoordMode::Passthrough,
                edge_mode: EdgeMode::Clamp,
            }),
        )
        .unwrap();
    let out_clamp = baker
        .bake_output(&graph, (RES, RES), &EvalCtx::default(), false)
        .expect("bake clamp");
    let px_clamp = readback_all_pixels(&ctx, &out_clamp.color, (RES, RES));
    let mid = ((RES / 2) * RES + RES - 4) as usize;
    let diff = (px[mid][0] as i32 - px_clamp[mid][0] as i32).abs();
    assert!(diff > 20, "extend and clamp should differ off the unit square (diff {diff})");
}

/// An affine extend at scale 40 is not capped and must match CPU eval.
#[test]
fn affine_extend_is_unbounded_and_matches_cpu() {
    let ctx = pollster::block_on(DeviceCtx::request_headless()).expect("headless");
    let mut baker = Baker::new(ctx.clone());
    let mut graph = Graph::new();
    let ramp = graph.output.color.unwrap();
    graph
        .set_kind(
            ramp,
            LayerKind::ColorRamp(ColorRamp {
                stops: vec![
                    ColorStop { t: 0.0, color: ColorInput::Const(Color::new(0.05, 0.0, 0.0, 1.0)) },
                    ColorStop { t: 1.0, color: ColorInput::Const(Color::new(0.95, 0.0, 0.0, 1.0)) },
                ],
                space: BlendSpace::Oklch,
            }),
        )
        .unwrap();
    let t = graph
        .add_layer(
            "wide",
            LayerKind::Transform(Transform {
                source: Some(ramp),
                offset: [0.0; 3],
                rotate_uv: 0.0,
                scale: [40.0, 1.0, 1.0],
                coord_mode: CoordMode::Passthrough,
                edge_mode: EdgeMode::Extend,
            }),
        )
        .unwrap();
    graph
        .set_output(Output {
            color: Some(t),
            roughness: ScalarInput::Const(0.5),
            metallic: ScalarInput::Const(0.0),
            normal: None,
        })
        .unwrap();
    let out = baker.bake_output(&graph, SIZE, &EvalCtx::default(), false).expect("bake");
    let px = readback_all_pixels(&ctx, &out.color, SIZE);
    let ctx_eval = EvalCtx::default();
    // The first columns hold the ramp's whole [0, 1] span, between texels
    // of the 40-wide bake. Past it is the held end color, not the grid.
    for y in 0..SIZE.1 {
        for x in 4..SIZE.0 {
            let u = (x as f32 + 0.5) / SIZE.0 as f32;
            let v = (y as f32 + 0.5) / SIZE.1 as f32;
            let m = texture_graph_core::evaluate_material(&graph, texture_graph_core::Sample::uv(u, v), &ctx_eval);
            let expected = to_srgb8(m.color);
            let got = px[(y * SIZE.0 + x) as usize];
            for i in 0..3 {
                let d = (expected[i] as i32 - got[i] as i32).abs();
                assert!(
                    d <= 2,
                    "affine extend parity at ({x},{y}) ch{i}: expect {} got {}",
                    expected[i], got[i]
                );
            }
        }
    }
}

/// Radial extend past EXTEND_LIMIT must show the missing grid, as CPU eval
/// does.
#[test]
fn radial_extend_past_limit_shows_missing_grid_like_cpu() {
    let ctx = pollster::block_on(DeviceCtx::request_headless()).expect("headless");
    let mut baker = Baker::new(ctx.clone());
    let mut graph = Graph::new();
    let c = graph.output.color.unwrap();
    let t = graph
        .add_layer(
            "wild",
            LayerKind::Transform(Transform {
                source: Some(c),
                offset: [0.0; 3],
                rotate_uv: 0.0,
                scale: [40.0, 1.0, 1.0],
                coord_mode: CoordMode::Radial {
                    dim: texture_graph_core::RadialDim::D2,
                    into: texture_graph_core::Axis::U,
                },
                edge_mode: EdgeMode::Extend,
            }),
        )
        .unwrap();
    graph
        .set_output(Output {
            color: Some(t),
            roughness: ScalarInput::Const(0.5),
            metallic: ScalarInput::Const(0.0),
            normal: None,
        })
        .unwrap();
    let out = baker.bake_output(&graph, SIZE, &EvalCtx::default(), false).expect("bake");
    let px = readback_all_pixels(&ctx, &out.color, SIZE);
    let ctx_eval = EvalCtx::default();
    // The right half samples past the cap.
    for y in 0..SIZE.1 {
        for x in (SIZE.0 / 2)..SIZE.0 {
            let u = (x as f32 + 0.5) / SIZE.0 as f32;
            let v = (y as f32 + 0.5) / SIZE.1 as f32;
            let m = texture_graph_core::evaluate_material(&graph, texture_graph_core::Sample::uv(u, v), &ctx_eval);
            let expected = to_srgb8(m.color);
            let got = px[(y * SIZE.0 + x) as usize];
            for i in 0..3 {
                let d = (expected[i] as i32 - got[i] as i32).abs();
                assert!(
                    d <= 2,
                    "missing-grid parity at ({x},{y}) ch{i}: expect {} got {}",
                    expected[i], got[i]
                );
            }
        }
    }
}

/// A histogram, because a few ±1 steps are Oklch→sRGB rounding while a long
/// tail means the kernels diverged.
///
/// Skips L outside `[0, 1]`, where `to_srgb8` clamps and `pack_srgb8` draws
/// the checker.
///
/// Returns `(histogram, worst, compared, skipped)`.
fn noise_parity_histogram(n: Noise) -> (Vec<u32>, u32, u32, u32) {
    let ctx = pollster::block_on(DeviceCtx::request_headless()).expect("headless");
    let mut baker = Baker::new(ctx.clone());
    let mut graph = Graph::new();
    let id = graph.output.color.unwrap();
    graph.set_kind(id, LayerKind::Noise(n)).unwrap();

    const RES: u32 = 64;
    let eval = EvalCtx::default();
    let out = baker.bake_output(&graph, (RES, RES), &eval, false).expect("bake");
    let px = readback_all_pixels(&ctx, &out.color, (RES, RES));

    let mut hist = vec![0u32; 6];
    let (mut worst, mut compared, mut skipped) = (0u32, 0u32, 0u32);
    for y in 0..RES {
        for x in 0..RES {
            let u = (x as f32 + 0.5) / RES as f32;
            let v = (y as f32 + 0.5) / RES as f32;
            let m = texture_graph_core::evaluate_material(
                &graph,
                // A flat GPU bake slices at w = 0.5; `Sample::uv` uses 0.0.
                texture_graph_core::Sample::new(u, v, 0.5),
                &eval,
            );
            if !(0.0..=1.0).contains(&m.color.l) {
                skipped += 1;
                continue;
            }
            compared += 1;
            let expected = to_srgb8(m.color);
            let got = px[(y * RES + x) as usize];
            for i in 0..3 {
                let d = (expected[i] as i32 - got[i] as i32).unsigned_abs();
                worst = worst.max(d);
                hist[(d as usize).min(5)] += 1;
            }
        }
    }
    (hist, worst, compared, skipped)
}

#[test]
fn cpu_and_gpu_noise_agree() {
    let plain = |dims, range, frequency| Noise {
        dims,
        seed_offset: 3,
        frequency,
        range,
        output: NoiseOutput::Grayscale,
        ..Noise::default()
    };
    let value = |dims, range, frequency, period| Noise {
        kernel: NoiseKernel::Value,
        period,
        ..plain(dims, range, frequency)
    };
    let cell = |kernel, dims, frequency, period| Noise {
        kernel,
        period,
        ..plain(dims, NoiseRange::Unsigned, frequency)
    };
    let cases: [(&str, Noise); 20] = [
        ("cell distance D2", cell(NoiseKernel::CellDistance, NoiseDims::D2, 6.0, [0; 3])),
        ("cell edge D2", cell(NoiseKernel::CellEdge, NoiseDims::D2, 6.0, [0; 3])),
        ("cell value D2", cell(NoiseKernel::CellValue, NoiseDims::D2, 6.0, [0; 3])),
        ("cell edge D1", cell(NoiseKernel::CellEdge, NoiseDims::D1, 7.0, [0; 3])),
        ("cell edge D3", cell(NoiseKernel::CellEdge, NoiseDims::D3, 5.0, [0; 3])),
        ("cell edge D2 tiling", cell(NoiseKernel::CellEdge, NoiseDims::D2, 8.0, [8, 8, 0])),
        // Color, because the channels must share cells on both backends.
        (
            "cell value color",
            Noise {
                output: NoiseOutput::Color,
                ..cell(NoiseKernel::CellValue, NoiseDims::D2, 6.0, [0; 3])
            },
        ),
        (
            "cell distance ridged x3 tiling",
            Noise {
                fractal: Fractal {
                    octaves: 3,
                    lacunarity: 2.0,
                    gain: 0.5,
                    mode: FractalMode::Ridged,
                    normalize: true,
                },
                ..cell(NoiseKernel::CellDistance, NoiseDims::D2, 4.0, [4, 4, 0])
            },
        ),
        ("simplex D2 unsigned", plain(NoiseDims::D2, NoiseRange::Unsigned, 4.0)),
        ("simplex D2 signed", plain(NoiseDims::D2, NoiseRange::Signed, 9.0)),
        ("simplex D1 unsigned", plain(NoiseDims::D1, NoiseRange::Unsigned, 6.0)),
        ("simplex D3 unsigned", plain(NoiseDims::D3, NoiseRange::Unsigned, 5.0)),
        ("simplex D3 signed", plain(NoiseDims::D3, NoiseRange::Signed, 2.0)),
        ("value D1 unsigned", value(NoiseDims::D1, NoiseRange::Unsigned, 6.0, [0; 3])),
        ("value D2 unsigned", value(NoiseDims::D2, NoiseRange::Unsigned, 4.0, [0; 3])),
        ("value D2 signed", value(NoiseDims::D2, NoiseRange::Signed, 9.0, [0; 3])),
        ("value D3 unsigned", value(NoiseDims::D3, NoiseRange::Unsigned, 5.0, [0; 3])),
        ("value D2 tiling", value(NoiseDims::D2, NoiseRange::Unsigned, 8.0, [8, 8, 0])),
        (
            "value ridged x4",
            Noise {
                fractal: Fractal {
                    octaves: 4,
                    lacunarity: 2.0,
                    gain: 0.5,
                    mode: FractalMode::Ridged,
                    normalize: true,
                },
                ..value(NoiseDims::D3, NoiseRange::Unsigned, 3.0, [0; 3])
            },
        ),
        (
            "simplex turbulence x5",
            Noise {
                fractal: Fractal {
                    octaves: 5,
                    lacunarity: 2.13,
                    gain: 0.55,
                    mode: FractalMode::Turbulence,
                    normalize: true,
                },
                ..plain(NoiseDims::D2, NoiseRange::Unsigned, 3.0)
            },
        ),
    ];
    for (label, n) in cases {
        let (hist, worst, compared, skipped) = noise_parity_histogram(n);
        println!(
            "{label}: worst={worst} hist={hist:?} compared={compared} skipped={skipped}"
        );
        // A test that skipped everything would pass on an empty
        // comparison. Signed noise spends a good third of its range below
        // zero, so the floor is a quarter of the image rather than half.
        assert!(compared * 4 > 64 * 64, "{label}: only {compared} samples were in range");
        assert!(worst <= 1, "{label}: worst sRGB delta {worst}, histogram {hist:?}");
    }
}

/// The claim §1 of the consumer doc is built on, checked where it matters:
/// on the GPU, in a real bake, not only in the CPU kernel.
///
/// `period / frequency` is the repeat length in sample space. At
/// `period = 4`, `frequency = 16` that is a quarter of a unit, so a bake of
/// the unit square is four identical tiles across and down. Exact pixel
/// equality is the right bar: same shader, same lattice cells, same integer
/// corner hashes.
const TILE_PERIOD: u32 = 4;
const TILES_ACROSS: u32 = 4;
const TILE_RES: u32 = 64;

fn tiling_noise(kernel: NoiseKernel, period: [u32; 3]) -> Noise {
    Noise {
        dims: NoiseDims::D2,
        seed_offset: 1,
        frequency: (TILE_PERIOD * TILES_ACROSS) as f32,
        range: NoiseRange::Unsigned,
        output: NoiseOutput::Grayscale,
        kernel,
        period,
        fractal: Fractal::default(),
    }
}

fn bake_noise_pixels(n: Noise) -> Vec<[u8; 4]> {
    let ctx = pollster::block_on(DeviceCtx::request_headless()).expect("headless");
    let mut baker = Baker::new(ctx.clone());
    let mut graph = Graph::new();
    let id = graph.output.color.unwrap();
    graph.set_kind(id, LayerKind::Noise(n)).unwrap();
    let size = (TILE_RES, TILE_RES);
    let out = baker.bake_output(&graph, size, &EvalCtx::default(), false).expect("bake");
    readback_all_pixels(&ctx, &out.color, size)
}

#[test]
fn periodic_lattice_bakes_tile_exactly_on_the_gpu() {
    for kernel in [NoiseKernel::Value, NoiseKernel::CellDistance, NoiseKernel::CellEdge, NoiseKernel::CellValue] {
        assert_bake_tiles(kernel);
    }
}

fn assert_bake_tiles(kernel: NoiseKernel) {
    let px = bake_noise_pixels(tiling_noise(kernel, [TILE_PERIOD, TILE_PERIOD, 0]));
    let tile = TILE_RES / TILES_ACROSS;
    let mut varied = false;
    for y in 0..tile {
        for x in 0..tile {
            let first = px[(y * TILE_RES + x) as usize];
            if first != px[0] {
                varied = true;
            }
            for ty in 0..TILES_ACROSS {
                for tx in 0..TILES_ACROSS {
                    let (sx, sy) = (x + tx * tile, y + ty * tile);
                    assert_eq!(
                        first,
                        px[(sy * TILE_RES + sx) as usize],
                        "{kernel:?}: tile ({tx},{ty}) differs at ({x},{y})"
                    );
                }
            }
        }
    }
    assert!(varied, "{kernel:?}: the field is constant, so tiling proves nothing");
}

/// Without a period the field must not repeat, or the test above proves
/// nothing.
#[test]
fn an_aperiodic_bake_does_not_tile() {
    let tile = TILE_RES / TILES_ACROSS;
    let repeats = |px: &[[u8; 4]]| {
        (0..tile).all(|y| {
            (0..tile).all(|x| {
                px[(y * TILE_RES + x) as usize] == px[(y * TILE_RES + x + tile) as usize]
            })
        })
    };
    for kernel in [NoiseKernel::Simplex, NoiseKernel::Value, NoiseKernel::CellEdge] {
        let px = bake_noise_pixels(tiling_noise(kernel, [0; 3]));
        assert!(!repeats(&px), "{kernel:?} repeated across a tile boundary");
    }
}

/// A gray Output plus a noise layer deliberately not wired to it.
fn scalar_fixture(kernel: NoiseKernel) -> (Graph, LayerId) {
    let mut graph = Graph::new();
    let field = graph
        .add_layer(
            "field",
            LayerKind::Noise(Noise {
                dims: NoiseDims::D3,
                seed_offset: 7,
                frequency: 5.0,
                range: NoiseRange::Unsigned,
                output: NoiseOutput::Grayscale,
                kernel,
                period: [0; 3],
                fractal: Fractal { octaves: 3, ..Fractal::default() },
            }),
        )
        .unwrap();
    (graph, field)
}

fn cpu_scalar(graph: &Graph, layer: LayerId, u: f32, v: f32, w: f32) -> f32 {
    texture_graph_core::color::scalar_of(texture_graph_core::evaluate(
        graph,
        layer,
        texture_graph_core::Sample::new(u, v, w),
        &EvalCtx::default(),
    ))
}

/// Each format must match the CPU field to its precision, for the layer
/// asked for rather than the Output.
#[test]
fn scalar_bake_matches_the_cpu_field_in_every_format() {
    const RES: u32 = 32;
    let (graph, field) = scalar_fixture(NoiseKernel::Value);
    let ctx = pollster::block_on(DeviceCtx::request_headless()).expect("headless");
    let mut baker = Baker::new(ctx.clone());

    for (format, tol) in [
        // Quantization plus the CPU/GPU kernel difference.
        (ScalarFormat::R8Unorm, 1.0 / 255.0 + 2e-3),
        (ScalarFormat::R16Float, 1e-3 + 2e-3),
        (ScalarFormat::R32Float, 2e-3),
    ] {
        let tex = baker
            .bake_scalar(&graph, field, (RES, RES), format, &EvalCtx::default())
            .expect("bake_scalar");
        let img = crate::readback::read_scalar(&ctx, &tex, (RES, RES), format);
        assert_eq!((img.width, img.height, img.depth), (RES, RES, 1));
        assert_eq!(
            img.bytes.len() as u32,
            RES * RES * format.bytes_per_texel(),
            "{format:?}: one texel per pixel, no row padding"
        );

        let mut worst = 0.0f32;
        for y in 0..RES {
            for x in 0..RES {
                let u = (x as f32 + 0.5) / RES as f32;
                let v = (y as f32 + 0.5) / RES as f32;
                let expected = cpu_scalar(&graph, field, u, v, texture_graph_core::FLAT_W);
                let got = img.value(x, y, 0).unwrap();
                worst = worst.max((expected - got).abs());
            }
        }
        assert!(worst <= tol, "{format:?}: worst scalar delta {worst} > {tol}");
    }
}

/// `R8Unorm` clamps; the float formats must keep a signed field.
#[test]
fn scalar_formats_differ_on_out_of_range_values() {
    const RES: u32 = 16;
    let mut graph = Graph::new();
    let signed = graph
        .add_layer(
            "signed",
            LayerKind::Noise(Noise {
                dims: NoiseDims::D2,
                seed_offset: 2,
                frequency: 6.0,
                range: NoiseRange::Signed,
                output: NoiseOutput::Grayscale,
                kernel: NoiseKernel::Value,
                ..Noise::default()
            }),
        )
        .unwrap();
    let ctx = pollster::block_on(DeviceCtx::request_headless()).expect("headless");
    let mut baker = Baker::new(ctx.clone());
    let read = |baker: &mut Baker, format| {
        let tex = baker
            .bake_scalar(&graph, signed, (RES, RES), format, &EvalCtx::default())
            .expect("bake_scalar");
        crate::readback::read_scalar(&ctx, &tex, (RES, RES), format)
    };

    let unorm = read(&mut baker, ScalarFormat::R8Unorm);
    let float = read(&mut baker, ScalarFormat::R32Float);
    let mut saw_negative = false;
    for y in 0..RES {
        for x in 0..RES {
            let f = float.value(x, y, 0).unwrap();
            if f < -1e-3 {
                saw_negative = true;
                assert_eq!(
                    unorm.value(x, y, 0).unwrap(),
                    0.0,
                    "R8Unorm should have clamped {f} at ({x},{y})"
                );
            }
        }
    }
    assert!(saw_negative, "signed noise produced nothing below zero to clamp");
}

/// Must match the CPU field at slice centers and vary along w.
#[test]
fn scalar_volume_matches_the_cpu_field_through_w() {
    const RES: u32 = 16;
    const DEPTH: u32 = 8;
    let (graph, field) = scalar_fixture(NoiseKernel::Value);
    let ctx = pollster::block_on(DeviceCtx::request_headless()).expect("headless");
    let mut baker = Baker::new(ctx.clone());
    let vol = baker
        .bake_scalar_volume(
            &graph, field, RES, DEPTH, ScalarFormat::R32Float, &EvalCtx::default(),
        )
        .expect("bake_scalar_volume");
    assert_eq!(vol.size, (RES, RES, DEPTH));
    let img = crate::readback::read_scalar_volume(&ctx, &vol.texture, vol.size, vol.format);

    let mut worst = 0.0f32;
    let mut varies_through_w = false;
    for z in 0..DEPTH {
        let w = (z as f32 + 0.5) / DEPTH as f32;
        for y in 0..RES {
            for x in 0..RES {
                let u = (x as f32 + 0.5) / RES as f32;
                let v = (y as f32 + 0.5) / RES as f32;
                let expected = cpu_scalar(&graph, field, u, v, w);
                let got = img.value(x, y, z).unwrap();
                worst = worst.max((expected - got).abs());
            }
        }
        if z > 0 && img.value(0, 0, z) != img.value(0, 0, 0) {
            varies_through_w = true;
        }
    }
    assert!(worst <= 2e-3, "worst scalar delta through the volume: {worst}");
    assert!(varies_through_w, "the volume is the same slice repeated");
}

/// `bake_scalar` must not schedule the unrelated Output branch.
#[test]
fn scalar_bake_ignores_layers_its_field_does_not_read() {
    let (mut graph, field) = scalar_fixture(NoiseKernel::Simplex);
    let mut chain = graph.output.color.unwrap();
    for i in 0..4 {
        chain = add_mix(&mut graph, &format!("unrelated-{i}"), chain, chain);
    }
    graph
        .set_output(Output {
            color: Some(chain),
            roughness: ScalarInput::Const(0.5),
            metallic: ScalarInput::Const(0.0),
            normal: None,
        })
        .unwrap();
    let sched = crate::schedule::schedule_layer(&graph, field).expect("schedule");
    assert_eq!(sched.order, vec![field], "only the field should be dispatched");
    // The Output schedule does include the branch.
    assert!(crate::schedule::schedule(&graph, &EvalCtx::default()).unwrap().order.len() > 1);
}

/// The async readers, wasm's only path, must return the same bytes as the
/// blocking ones.
#[test]
fn async_readback_agrees_with_the_blocking_one() {
    const RES: u32 = 16;
    let (graph, field) = scalar_fixture(NoiseKernel::Value);
    let ctx = pollster::block_on(DeviceCtx::request_headless()).expect("headless");
    let mut baker = Baker::new(ctx.clone());

    let tex = baker
        .bake_scalar(&graph, field, (RES, RES), ScalarFormat::R16Float, &EvalCtx::default())
        .expect("bake_scalar");
    let blocking =
        crate::readback::read_scalar(&ctx, &tex, (RES, RES), ScalarFormat::R16Float);
    let asynced = drive(
        &ctx,
        crate::readback::read_scalar_async(&ctx, &tex, (RES, RES), ScalarFormat::R16Float),
    );
    assert_eq!(blocking.bytes, asynced.bytes);

    let color = baker
        .bake_output(&graph, (RES, RES), &EvalCtx::default(), false)
        .expect("bake")
        .color;
    let blocking_rgba = crate::readback::read_rgba8(&ctx, &color, (RES, RES));
    let async_rgba = drive(&ctx, crate::readback::read_rgba8_async(&ctx, &color, (RES, RES)));
    assert_eq!(blocking_rgba.pixels, async_rgba.pixels);
}

/// Alternates polling the future and the device, as a frame loop would.
/// `pollster::block_on` alone deadlocks: it parks the only thread that could
/// call `Device::poll`.
fn drive<F: std::future::Future>(ctx: &DeviceCtx, fut: F) -> F::Output {
    use std::sync::Arc;
    use std::task::{Context, Poll, Wake, Waker};

    struct Noop;
    impl Wake for Noop {
        fn wake(self: Arc<Self>) {}
    }
    let waker = Waker::from(Arc::new(Noop));
    let mut cx = Context::from_waker(&waker);
    let mut fut = Box::pin(fut);
    loop {
        if let Poll::Ready(v) = fut.as_mut().poll(&mut cx) {
            return v;
        }
        let _ = ctx.device.poll(wgpu::PollType::Poll);
    }
}

/// Within one sRGB step, not bit-exact: `sin` differs between backends.
#[test]
fn cpu_and_gpu_wave_agree_within_one_srgb_step() {
    const RES: u32 = 64;
    let ctx = pollster::block_on(DeviceCtx::request_headless()).expect("headless");
    let mut baker = Baker::new(ctx.clone());

    for shape in [WaveShape::Sine, WaveShape::Triangle, WaveShape::Square, WaveShape::Sawtooth] {
        for range in [NoiseRange::Unsigned, NoiseRange::Signed] {
            let mut graph = Graph::new();
            let ramp = graph.output.color.unwrap();
            graph
                .set_kind(
                    ramp,
                    LayerKind::ColorRamp(ColorRamp {
                        stops: vec![
                            ColorStop {
                                t: 0.0,
                                color: ColorInput::Const(Color::new(0.0, 0.0, 0.0, 1.0)),
                            },
                            ColorStop {
                                t: 1.0,
                                color: ColorInput::Const(Color::new(1.0, 0.0, 0.0, 1.0)),
                            },
                        ],
                        space: BlendSpace::Oklch,
                    }),
                )
                .unwrap();
            let wave = graph
                .add_layer(
                    "wave",
                    LayerKind::Wave(Wave {
                        input: ScalarInput::Layer(ramp),
                        shape,
                        frequency: 5.0,
                        phase: 0.125,
                        range,
                    }),
                )
                .unwrap();
            graph
                .set_output(Output {
                    color: Some(wave),
                    roughness: ScalarInput::Const(0.5),
                    metallic: ScalarInput::Const(0.0),
                    normal: None,
                })
                .unwrap();

            let eval = EvalCtx::default();
            let out = baker.bake_output(&graph, (RES, RES), &eval, false).expect("bake");
            let px = readback_all_pixels(&ctx, &out.color, (RES, RES));
            let (mut worst, mut compared) = (0u32, 0u32);
            for y in 0..RES {
                for x in 0..RES {
                    let u = (x as f32 + 0.5) / RES as f32;
                    let v = (y as f32 + 0.5) / RES as f32;
                    let m = texture_graph_core::evaluate_material(
                        &graph,
                        texture_graph_core::Sample::new(u, v, texture_graph_core::FLAT_W),
                        &eval,
                    );
                    // `to_srgb8` clamps here; `pack_srgb8` draws the checker.
                    if !(0.0..=1.0).contains(&m.color.l) {
                        continue;
                    }
                    compared += 1;
                    let expected = to_srgb8(m.color);
                    let got = px[(y * RES + x) as usize];
                    for i in 0..3 {
                        worst = worst
                            .max((expected[i] as i32 - got[i] as i32).unsigned_abs());
                    }
                }
            }
            assert!(compared * 4 > RES * RES, "{shape:?} {range:?}: only {compared} in range");
            assert!(worst <= 1, "{shape:?} {range:?}: worst sRGB delta {worst}");
        }
    }
}

/// A `Const` input must bake flat, not read the placeholder texture.
#[test]
fn a_const_input_wave_bakes_flat() {
    const RES: u32 = 16;
    let ctx = pollster::block_on(DeviceCtx::request_headless()).expect("headless");
    let mut baker = Baker::new(ctx.clone());
    let mut graph = Graph::new();
    let id = graph.output.color.unwrap();
    graph
        .set_kind(
            id,
            LayerKind::Wave(Wave {
                input: ScalarInput::Const(0.125),
                shape: WaveShape::Sine,
                frequency: 2.0,
                phase: 0.0,
                range: NoiseRange::Unsigned,
            }),
        )
        .unwrap();
    let out = baker.bake_output(&graph, (RES, RES), &EvalCtx::default(), false).expect("bake");
    let px = readback_all_pixels(&ctx, &out.color, (RES, RES));
    assert!(px.iter().all(|p| *p == px[0]), "a constant input gave a varying field");
    // 0.125 × 2 cycles is sine's peak, L = 1.
    assert!(px[0][0] > 250, "expected the peak of the wave, got {:?}", px[0]);
}

/// A ramp warped by noise, through a wave, CPU against GPU. A source domain
/// grown too little shows the missing grid where the CPU has data.
#[test]
fn cpu_and_gpu_warp_agree() {
    const RES: u32 = 64;
    let ctx = pollster::block_on(DeviceCtx::request_headless()).expect("headless");
    let mut baker = Baker::new(ctx.clone());

    for mode in [WarpMode::Scalar, WarpMode::Vector] {
        let mut graph = Graph::new();
        let ramp = graph.output.color.unwrap();
        graph
            .set_kind(
                ramp,
                LayerKind::ColorRamp(ColorRamp {
                    stops: vec![
                        ColorStop {
                            t: 0.0,
                            color: ColorInput::Const(Color::new(0.05, 0.0, 0.0, 1.0)),
                        },
                        ColorStop {
                            t: 1.0,
                            color: ColorInput::Const(Color::new(0.95, 0.0, 0.0, 1.0)),
                        },
                    ],
                    space: BlendSpace::Oklch,
                }),
            )
            .unwrap();
        let driver = graph
            .add_layer(
                "driver",
                LayerKind::Noise(Noise {
                    dims: NoiseDims::D2,
                    seed_offset: 4,
                    frequency: 5.0,
                    range: NoiseRange::Signed,
                    output: match mode {
                        WarpMode::Scalar => NoiseOutput::Grayscale,
                        WarpMode::Vector => NoiseOutput::Color,
                    },
                    kernel: NoiseKernel::Value,
                    ..Noise::default()
                }),
            )
            .unwrap();
        let warp = graph
            .add_layer(
                "warp",
                LayerKind::Warp(Warp {
                    source: Some(ramp),
                    by: Some(driver),
                    mode,
                    // The GPU baker cannot displace w.
                    amount: [0.15, 0.15, 0.0],
                }),
            )
            .unwrap();
        graph
            .set_output(Output {
                color: Some(warp),
                roughness: ScalarInput::Const(0.5),
                metallic: ScalarInput::Const(0.0),
                normal: None,
            })
            .unwrap();

        let eval = EvalCtx::default();
        let out = baker.bake_output(&graph, (RES, RES), &eval, false).expect("bake");
        let px = readback_all_pixels(&ctx, &out.color, (RES, RES));
        let mut worst = 0u32;
        for y in 0..RES {
            for x in 0..RES {
                let u = (x as f32 + 0.5) / RES as f32;
                let v = (y as f32 + 0.5) / RES as f32;
                let m = texture_graph_core::evaluate_material(
                    &graph,
                    texture_graph_core::Sample::new(u, v, texture_graph_core::FLAT_W),
                    &eval,
                );
                let expected = to_srgb8(m.color);
                let got = px[(y * RES + x) as usize];
                for i in 0..3 {
                    worst = worst.max((expected[i] as i32 - got[i] as i32).unsigned_abs());
                }
            }
        }
        // The GPU reads the nearest texel of the displaced UV, up to half a
        // texel from where the CPU evaluates.
        assert!(worst <= 6, "{mode:?}: worst sRGB delta {worst}");
    }
}

/// Without growing the source by `|amount|`, the frame edges show the
/// missing grid.
#[test]
fn a_warp_widens_its_sources_bake_domain() {
    let mut graph = Graph::new();
    let src = graph.output.color.unwrap();
    let driver = add_mix(&mut graph, "driver", src, src);
    let warp = graph
        .add_layer(
            "warp",
            LayerKind::Warp(Warp {
                source: Some(src),
                by: Some(driver),
                mode: WarpMode::Scalar,
                amount: [0.3, 0.2, 0.0],
            }),
        )
        .unwrap();
    graph
        .set_output(Output {
            color: Some(warp),
            roughness: ScalarInput::Const(0.5),
            metallic: ScalarInput::Const(0.0),
            normal: None,
        })
        .unwrap();
    let sched = crate::schedule::schedule(&graph, &EvalCtx::default()).expect("schedule");
    let d = sched.domain_of[&src];
    assert!((d.min[0] + 0.3).abs() < 1e-6, "u min {}", d.min[0]);
    assert!((d.max[0] - 1.3).abs() < 1e-6, "u max {}", d.max[0]);
    assert!((d.min[1] + 0.2).abs() < 1e-6, "v min {}", d.min[1]);
    assert!((d.max[1] - 1.2).abs() < 1e-6, "v max {}", d.max[1]);
    assert_eq!(sched.domain_of[&driver], crate::schedule::Domain::UNIT);
    assert_eq!(sched.domain_of[&warp], crate::schedule::Domain::UNIT);
}

/// Different parameter bindings must give different pictures, each matching
/// the CPU evaluator.
#[test]
fn one_graph_bakes_differently_under_different_bindings() {
    const RES: u32 = 32;
    let ctx = pollster::block_on(DeviceCtx::request_headless()).expect("headless");
    let mut baker = Baker::new(ctx.clone());

    let mut graph = Graph::new();
    graph
        .declare_param(ParamDecl::color("tint", Color::new(0.2, 0.0, 0.0, 1.0)))
        .unwrap();
    graph
        .declare_param(ParamDecl::scalar("contrast", 0.0, 1.0, 0.25))
        .unwrap();
    let ramp = graph.output.color.unwrap();
    graph
        .set_kind(
            ramp,
            LayerKind::ColorRamp(ColorRamp {
                stops: vec![
                    ColorStop {
                        t: 0.0,
                        color: ColorInput::Const(Color::new(0.05, 0.0, 0.0, 1.0)),
                    },
                    ColorStop { t: 1.0, color: ColorInput::Param("tint".into()) },
                ],
                space: BlendSpace::Oklch,
            }),
        )
        .unwrap();
    let dark = graph
        .add_layer("dark", LayerKind::Color(Color::new(0.0, 0.0, 0.0, 1.0)))
        .unwrap();
    let mixed = graph
        .add_layer(
            "mixed",
            LayerKind::Mix(Mix {
                a: Some(dark),
                b: Some(ramp),
                mode: BlendMode::Blend,
                factor: ScalarInput::Param("contrast".into()),
                space: BlendSpace::Oklch,
            }),
        )
        .unwrap();
    graph
        .set_output(Output {
            color: Some(mixed),
            // Resolved by the scheduler, not a dispatch.
            roughness: ScalarInput::Param("contrast".into()),
            metallic: ScalarInput::Const(0.0),
            normal: None,
        })
        .unwrap();

    let bindings: [(&str, EvalCtx); 3] = [
        ("defaults", EvalCtx::default()),
        (
            "bright teal",
            EvalCtx::default()
                .with_param("tint", ParamValue::Color(Color::new(0.85, 0.1, 190.0, 1.0)))
                .with_param("contrast", ParamValue::Scalar(1.0)),
        ),
        (
            "dim rust",
            EvalCtx::default()
                .with_param("tint", ParamValue::Color(Color::new(0.45, 0.12, 40.0, 1.0)))
                .with_param("contrast", ParamValue::Scalar(0.6)),
        ),
    ];

    let mut frames = Vec::new();
    for (label, eval) in &bindings {
        let out = baker.bake_output(&graph, (RES, RES), eval, false).expect("bake");
        let px = readback_all_pixels(&ctx, &out.color, (RES, RES));
        let mut worst = 0u32;
        for y in 0..RES {
            for x in 0..RES {
                let u = (x as f32 + 0.5) / RES as f32;
                let v = (y as f32 + 0.5) / RES as f32;
                let m = texture_graph_core::evaluate_material(
                    &graph,
                    texture_graph_core::Sample::new(u, v, texture_graph_core::FLAT_W),
                    eval,
                );
                let expected = to_srgb8(m.color);
                let got = px[(y * RES + x) as usize];
                for i in 0..3 {
                    worst = worst.max((expected[i] as i32 - got[i] as i32).unsigned_abs());
                }
            }
        }
        assert!(worst <= 1, "{label}: worst sRGB delta {worst}");

        let rough = readback_all_pixels(&ctx, &out.roughness, (RES, RES));
        let want = texture_graph_core::evaluate_material(
            &graph,
            texture_graph_core::Sample::flat(0.5, 0.5),
            eval,
        )
        .roughness;
        let got = rough[0][0] as f32 / 255.0;
        let want_srgb = if want <= 0.0031308 {
            12.92 * want
        } else {
            1.055 * want.powf(1.0 / 2.4) - 0.055
        };
        assert!(
            (got - want_srgb).abs() <= 2.0 / 255.0,
            "{label}: roughness {got} vs {want_srgb}"
        );
        frames.push((label, px));
    }

    for i in 0..frames.len() {
        for j in (i + 1)..frames.len() {
            assert_ne!(
                frames[i].1, frames[j].1,
                "{} and {} baked the same picture",
                frames[i].0, frames[j].0
            );
        }
    }
}

/// A parameterized graph must schedule the same as its constant equivalent.
#[test]
fn a_parameter_costs_the_same_as_the_constant_it_stands_in_for() {
    let mut param_graph = Graph::new();
    param_graph
        .declare_param(ParamDecl::scalar("k", 0.0, 1.0, 0.3))
        .unwrap();
    let base = param_graph.output.color.unwrap();
    let other = param_graph
        .add_layer("other", LayerKind::Color(Color::new(0.9, 0.0, 0.0, 1.0)))
        .unwrap();
    let mix = |factor: ScalarInput| {
        LayerKind::Mix(Mix {
            a: Some(base),
            b: Some(other),
            mode: BlendMode::Blend,
            factor,
            space: BlendSpace::Oklch,
        })
    };
    let m = param_graph
        .add_layer("m", mix(ScalarInput::Param("k".into())))
        .unwrap();
    param_graph
        .set_output(Output {
            color: Some(m),
            roughness: ScalarInput::Param("k".into()),
            metallic: ScalarInput::Const(0.0),
            normal: None,
        })
        .unwrap();

    let mut const_graph = param_graph.clone();
    const_graph.remove_param("k").unwrap();

    let eval = EvalCtx::default();
    let a = crate::schedule::schedule(&param_graph, &eval).expect("schedule");
    let b = crate::schedule::schedule(&const_graph, &eval).expect("schedule");
    assert_eq!(a.order, b.order);
    assert_eq!(a.peak_slots, b.peak_slots);
    // `remove_param` froze the channel at the declared 0.3.
    let (crate::ScalarSlot::Const(x), crate::ScalarSlot::Const(y)) =
        (a.output_slots.roughness, b.output_slots.roughness)
    else {
        panic!("both should have resolved to a constant")
    };
    assert_eq!(x, y);
    assert_eq!(x, 0.3);
}

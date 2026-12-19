// gpu information

use gfxinfo::active_gpu;

pub fn show_gpu_info() {
    let gpu = active_gpu().expect("no active GPU found");
    let info = gpu.info();

    println!("GPU vendor: {}", gpu.vendor());
    println!("GPU model: {}", gpu.model());
    println!("GPU family: {}", gpu.family());
    println!("GPU device ID: {}", gpu.device_id());

    // And with `gpu_info` feature enabled
    println!("Total VRAM: {} bytes", info.total_vram());
    println!("Used VRAM: {} bytes", info.used_vram());
    println!("Load: {}%", info.load_pct());
    println!("Temperature: {} C", info.temperature() / 1000);
}

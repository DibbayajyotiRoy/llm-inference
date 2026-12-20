// gpu information

use gpu_info::os::GpuMemInfo;

// returns gpu information for the system to use
pub fn gpu_memory() -> Option<GpuMemInfo> {
    gpu_info::os::query()
}

// prints gpu information
pub fn return_gpu_stats() {
    match gpu_info::stats::query() {
        Some(stats) => println!("GPU stats: {:?}", stats),
        None => println!("No GPU stats available using gpu-info crate"),
    }
}

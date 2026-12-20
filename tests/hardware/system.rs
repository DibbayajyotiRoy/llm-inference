use llm_inference::hardware::system::gpu_memory;

#[test]
fn gpu_memory_test() {
    let gpu = gpu_memory().expect("no active GPU found");
    println!("{gpu:#?}");

    assert!(!gpu.name.is_empty());
    assert!(gpu.dedicated_vram > 0);
    assert!(gpu.free_vram <= gpu.dedicated_vram);
}

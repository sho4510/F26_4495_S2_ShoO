"""Fixed registry for the component models shipped with the application."""

SELECTION = {
    "cpu_cinebench_r23_singleScore": (
        "cpu_single",
        "Cinebench R23 single-thread prediction.",
    ),
    "cpu_cinebench_r23_multiScore": (
        "cpu_multi",
        "Cinebench R23 multi-thread prediction.",
    ),
    "blender_cpu_samples_per_minute": (
        "cpu_render",
        "CPU Cycles rendering prediction for a matching Blender context.",
    ),
    "blender_gpu_samples_per_minute": (
        "gpu_render",
        "GPU Cycles rendering prediction for a matching Blender context.",
    ),
    "gpu_geekbench_2022": (
        "gpu_compute",
        "Geekbench 5 GPU compute prediction by backend.",
    ),
    "ram_latency": ("ram_latency", "Experimental memory latency prediction."),
    "ram_readUncached": ("ram_read", "Experimental memory read prediction."),
    "ram_write": ("ram_write", "Experimental memory write prediction."),
    "storage_ssd_diskmark": ("ssd_diskmark", "SSD Disk Mark prediction."),
    "storage_hdd_diskmark": ("hdd_diskmark", "HDD Disk Mark prediction."),
}

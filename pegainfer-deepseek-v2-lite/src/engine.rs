use std::path::Path;
use std::time::Instant;

use anyhow::Result;
use log::info;
use pegainfer_frontend::engine::Engine;
use pegainfer_frontend::engine::EngineInfo;
use pegainfer_frontend::engine::EngineLoadOptions;
use pegainfer_frontend::engine::RequestFeatures;
use pegainfer_frontend::engine::spawn_scheduler;

use crate::runtime::DeepSeekV2LiteEp2Generator;
use crate::scheduler::MixedRequestScheduler;

pub(crate) fn start_engine(model_path: &Path, options: EngineLoadOptions) -> Result<Engine> {
    let started = Instant::now();
    info!("starting DeepSeek-V2-Lite EP2 engine");
    let generator = DeepSeekV2LiteEp2Generator::load(model_path, options)?;
    let servable_len = generator.config().supported_plain_rope_context() as u32;
    let scheduler = spawn_scheduler(
        "deepseek-v2-lite-ep2",
        MixedRequestScheduler::new(generator),
    );
    info!(
        "DeepSeek-V2-Lite EP2 engine started cost {:.2}s",
        started.elapsed().as_secs_f64()
    );
    Ok(Engine {
        schedulers: vec![scheduler],
        info: EngineInfo {
            kv_capacity: None,
            servable_len: Some(servable_len),
            features: RequestFeatures {
                request_stop_ids: true,
                ..RequestFeatures::default()
            },
            max_num_seqs: None,
        },
        lora: None,
    })
}

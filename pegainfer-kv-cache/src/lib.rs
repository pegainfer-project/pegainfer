//! Physical KV memory for the full-attention models: the page buffer, its
//! layout, and the page list one forward pass reads. Which pages a request
//! holds is decided by `pegainfer_kv_store::BlockPool`.

mod buffer;
mod layout;
mod view;

pub use buffer::KvBuffer;
pub use layout::KvLayout;
pub use view::KvView;

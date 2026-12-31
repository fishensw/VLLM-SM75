use crate::auth::AuthPrincipal;
use crate::config::{
    now_ms, random_hex, set_private_dir_perms, set_private_file_perms, AppError, AppResult,
};
use crate::db::{AttachmentRow, Db};
use crate::rt_schema::MediaLimits;
use base64::engine::general_purpose::STANDARD as B64_STD;
use base64::Engine as _;
use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub const MAX_IMAGE_BYTES: usize = 20 * 1024 * 1024;
pub const MAX_VIDEO_BYTES: usize = 100 * 1024 * 1024;
const MAX_IMAGE_PIXELS: u64 = 40_000_000;

const STILL_IMAGE_FTYP_BRANDS: &[&str] = &[
    "avif", "avis", "heic", "heix", "hevc", "hevx", "heim", "heis", "hevm", "hevs", "mif1",
    "msf1", "miaf",
];

#[derive(Debug, Clone)]
pub struct InspectedImage {
    pub mime: &'static str,
    pub width: u32,
    pub height: u32,
}

#[derive(Debug, Clone)]
pub struct InspectedVideo {
    pub mime: &'static str,
    pub format: &'static str,
}

pub fn inspect_image(buf: &[u8]) -> AppResult<InspectedImage> {
    if buf.len() < 12 {
        return Err(AppError::BadRequest("无效的图片数据".to_string()));
    }
    // PNG
    if buf.len() >= 24 && &buf[0..8] == b"\x89PNG\r\n\x1a\n" {
        let width = u32::from_be_bytes([buf[16], buf[17], buf[18], buf[19]]);
        let height = u32::from_be_bytes([buf[20], buf[21], buf[22], buf[23]]);
        return validate_dims("image/png", width, height);
    }
    // GIF
    if buf.len() >= 10 && (&buf[0..6] == b"GIF87a" || &buf[0..6] == b"GIF89a") {
        let width = u16::from_le_bytes([buf[6], buf[7]]) as u32;
        let height = u16::from_le_bytes([buf[8], buf[9]]) as u32;
        return validate_dims("image/gif", width, height);
    }
    // WebP
    if buf.len() >= 30 && &buf[0..4] == b"RIFF" && &buf[8..12] == b"WEBP" {
        let chunk = &buf[12..16];
        if chunk == b"VP8X" {
            let width = 1 + (buf[24] as u32 | ((buf[25] as u32) << 8) | ((buf[26] as u32) << 16));
            let height = 1 + (buf[27] as u32 | ((buf[28] as u32) << 8) | ((buf[29] as u32) << 16));
            return validate_dims("image/webp", width, height);
        }
        if chunk == b"VP8L" && buf[20] == 0x2f {
            let b0 = buf[21] as u32;
            let b1 = buf[22] as u32;
            let b2 = buf[23] as u32;
            let b3 = buf[24] as u32;
            let width = 1 + (((b1 & 0x3f) << 8) | b0);
            let height = 1 + (((b3 & 0x0f) << 10) | (b2 << 2) | ((b1 & 0xc0) >> 6));
            return validate_dims("image/webp", width, height);
        }
        if chunk == b"VP8 " && buf[23] == 0x9d && buf[24] == 0x01 && buf[25] == 0x2a {
            let width = (u16::from_le_bytes([buf[26], buf[27]]) & 0x3fff) as u32;
            let height = (u16::from_le_bytes([buf[28], buf[29]]) & 0x3fff) as u32;
            return validate_dims("image/webp", width, height);
        }
    }
    // JPEG
    if buf[0] == 0xff && buf[1] == 0xd8 {
        let mut i = 2usize;
        while i + 4 <= buf.len() {
            if buf[i] != 0xff {
                i += 1;
                continue;
            }
            while i < buf.len() && buf[i] == 0xff {
                i += 1;
            }
            if i >= buf.len() {
                break;
            }
            let marker = buf[i];
            i += 1;
            if marker == 0xd8
                || marker == 0xd9
                || marker == 0x01
                || (0xd0..=0xd7).contains(&marker)
            {
                continue;
            }
            if i + 2 > buf.len() {
                break;
            }
            let len = u16::from_be_bytes([buf[i], buf[i + 1]]) as usize;
            if len < 2 || i + len > buf.len() {
                break;
            }
            if matches!(
                marker,
                0xc0..=0xc3 | 0xc5..=0xc7 | 0xc9..=0xcb | 0xcd..=0xcf
            ) {
                if len < 7 {
                    return Err(AppError::BadRequest("JPEG SOF 段不完整".to_string()));
                }
                let height = u16::from_be_bytes([buf[i + 3], buf[i + 4]]) as u32;
                let width = u16::from_be_bytes([buf[i + 5], buf[i + 6]]) as u32;
                return validate_dims("image/jpeg", width, height);
            }
            i += len;
        }
    }
    Err(AppError::BadRequest(
        "图片无法解码或格式不支持，请使用 PNG/JPEG/WebP/GIF（最多 4000 万像素）".to_string(),
    ))
}

fn validate_dims(mime: &'static str, width: u32, height: u32) -> AppResult<InspectedImage> {
    if width == 0 || height == 0 || (width as u64) * (height as u64) > MAX_IMAGE_PIXELS {
        return Err(AppError::BadRequest(
            "图片分辨率无效或超过 4000 万像素上限".to_string(),
        ));
    }
    Ok(InspectedImage {
        mime,
        width,
        height,
    })
}

pub fn inspect_video(buf: &[u8]) -> AppResult<InspectedVideo> {
    if buf.len() < 12 {
        return Err(AppError::BadRequest("无效的视频数据".to_string()));
    }
    // MP4 / MOV ISO BMFF ftyp
    if &buf[4..8] == b"ftyp" {
        let box_size = u32::from_be_bytes([buf[0], buf[1], buf[2], buf[3]]);
        if box_size != 0 && box_size != 1 && box_size < 12 {
            return Err(AppError::BadRequest("视频 ftyp 头无效".to_string()));
        }
        let brand = std::str::from_utf8(&buf[8..12])
            .unwrap_or("")
            .to_ascii_lowercase();
        if brand.len() != 4 || STILL_IMAGE_FTYP_BRANDS.contains(&brand.as_str()) {
            return Err(AppError::BadRequest("不支持的 ftyp 静态图容器".to_string()));
        }
        if brand == "qt  " {
            return Ok(InspectedVideo {
                mime: "video/quicktime",
                format: "mov",
            });
        }
        return Ok(InspectedVideo {
            mime: "video/mp4",
            format: "mp4",
        });
    }
    // WebM / MKV EBML
    if &buf[0..4] == b"\x1a\x45\xdf\xa3" {
        let probe_len = buf.len().min(4096);
        let probe = String::from_utf8_lossy(&buf[..probe_len]).to_ascii_lowercase();
        if probe.contains("matroska") {
            return Ok(InspectedVideo {
                mime: "video/x-matroska",
                format: "mkv",
            });
        }
        return Ok(InspectedVideo {
            mime: "video/webm",
            format: "webm",
        });
    }
    // AVI
    if &buf[0..4] == b"RIFF" && &buf[8..12] == b"AVI " {
        return Ok(InspectedVideo {
            mime: "video/x-msvideo",
            format: "avi",
        });
    }
    Err(AppError::BadRequest(
        "视频格式不支持，请使用 MP4/MOV/WebM/MKV/AVI（最大 100 MiB）".to_string(),
    ))
}

pub struct AttachmentStore {
    dir: PathBuf,
    db: Arc<Db>,
}

impl AttachmentStore {
    pub fn new(root_dir: &Path, db: Arc<Db>) -> AppResult<Self> {
        let dir = root_dir.join("attachments");
        fs::create_dir_all(&dir)
            .map_err(|e| AppError::Internal(format!("创建附件目录失败: {e}")))?;
        set_private_dir_perms(&dir);
        Ok(Self { dir, db })
    }

    pub fn validate_id(id: &str) -> AppResult<()> {
        if id.len() != 32 || !id.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
            return Err(AppError::BadRequest("附件 ID 格式无效".to_string()));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn save(
        &self,
        principal: &AuthPrincipal,
        bytes: &[u8],
        kind: &str,
        filename: &str,
        workspace_id: Option<String>,
        conversation_id: Option<String>,
    ) -> AppResult<AttachmentRow> {
        if kind != "image" && kind != "video" {
            return Err(AppError::BadRequest("不支持的附件类型".to_string()));
        }
        if bytes.is_empty() {
            return Err(AppError::BadRequest("附件内容为空".to_string()));
        }
        let max_bytes = if kind == "video" {
            MAX_VIDEO_BYTES
        } else {
            MAX_IMAGE_BYTES
        };
        if bytes.len() > max_bytes {
            return Err(AppError::PayloadTooLarge(if kind == "video" {
                "单个视频不能超过 100 MiB".to_string()
            } else {
                "单张图片不能超过 20 MiB".to_string()
            }));
        }

        if let Some(ref ws) = workspace_id {
            if !self
                .db
                .user_can_access_workspace(ws, &principal.user_id, principal.is_admin())?
            {
                return Err(AppError::forbidden(
                    "workspace_forbidden",
                    "无权向该工作区上传附件",
                ));
            }
        }

        let (mime, width, height, format) = if kind == "video" {
            let v = inspect_video(bytes)?;
            (v.mime.to_string(), None, None, Some(v.format.to_string()))
        } else {
            let img = inspect_image(bytes)?;
            (
                img.mime.to_string(),
                Some(img.width),
                Some(img.height),
                None,
            )
        };

        let id = random_hex(16);
        let file_path = self.dir.join(&id);
        fs::write(&file_path, bytes)
            .map_err(|e| AppError::Internal(format!("写入附件文件失败: {e}")))?;
        set_private_file_perms(&file_path);

        let clean_name = Path::new(filename)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .chars()
            .take(128)
            .collect::<String>();

        let row = AttachmentRow {
            id,
            user_id: principal.user_id.clone(),
            workspace_id,
            conversation_id,
            kind: kind.to_string(),
            mime,
            filename: clean_name,
            size_bytes: bytes.len() as i64,
            width,
            height,
            format,
            file_path: file_path.to_string_lossy().to_string(),
            created_at: now_ms(),
        };

        if let Err(err) = self.db.insert_attachment(&row) {
            let _ = fs::remove_file(&file_path);
            return Err(err);
        }
        Ok(row)
    }

    pub fn check_access(&self, principal: &AuthPrincipal, row: &AttachmentRow) -> AppResult<()> {
        if principal.is_admin() || row.user_id == principal.user_id {
            return Ok(());
        }
        if let Some(ref ws_id) = row.workspace_id {
            if self
                .db
                .user_can_access_workspace(ws_id, &principal.user_id, false)?
            {
                return Ok(());
            }
        }
        Err(AppError::forbidden(
            "attachment_forbidden",
            "无权访问其他用户的附件",
        ))
    }

    pub fn read(
        &self,
        principal: &AuthPrincipal,
        id: &str,
    ) -> AppResult<(AttachmentRow, Vec<u8>)> {
        Self::validate_id(id)?;
        let row = self
            .db
            .get_attachment(id)?
            .ok_or_else(|| AppError::NotFound("附件不存在".to_string()))?;
        self.check_access(principal, &row)?;
        let safe_path = self.dir.join(&row.id);
        let data = fs::read(&safe_path)
            .map_err(|_| AppError::NotFound("附件文件已丢失".to_string()))?;
        Ok((row, data))
    }

    pub fn delete(&self, principal: &AuthPrincipal, id: &str) -> AppResult<()> {
        Self::validate_id(id)?;
        let row = self
            .db
            .get_attachment(id)?
            .ok_or_else(|| AppError::NotFound("附件不存在".to_string()))?;
        if !principal.is_admin() && row.user_id != principal.user_id {
            return Err(AppError::forbidden(
                "attachment_forbidden",
                "仅附件上传者或管理员可删除",
            ));
        }
        self.db.delete_attachment(id)?;
        let _ = fs::remove_file(self.dir.join(&row.id));
        Ok(())
    }

    /// Expand chat message multimodal `attachmentId` parts into OpenAI data URLs while enforcing ACL.
    pub fn expand_messages(
        &self,
        principal: &AuthPrincipal,
        messages: &[Value],
        limits: &MediaLimits,
    ) -> AppResult<Vec<Value>> {
        if messages.len() > 200 {
            return Err(AppError::BadRequest("会话消息数量超限".to_string()));
        }
        let mut out = Vec::with_capacity(messages.len());
        for msg in messages {
            let Some(obj) = msg.as_object() else {
                return Err(AppError::BadRequest("无效消息对象".to_string()));
            };
            let content = obj.get("content").cloned().unwrap_or(Value::String(String::new()));
            let Value::Array(parts) = content else {
                out.push(msg.clone());
                continue;
            };
            let mut image_count = 0u32;
            let mut video_count = 0u32;
            let mut expanded_parts = Vec::with_capacity(parts.len());
            for part in parts {
                let ptype = part.get("type").and_then(Value::as_str).unwrap_or("");
                match ptype {
                    "text" | "image_url" | "video_url" => expanded_parts.push(part),
                    "image" => {
                        if !limits.allow_image {
                            return Err(AppError::Unprocessable("当前模型未启用图片输入".to_string()));
                        }
                        image_count += 1;
                        if image_count > limits.max_images {
                            return Err(AppError::BadRequest(format!(
                                "单条消息图片数量超过上限 ({})",
                                limits.max_images
                            )));
                        }
                        let att_id = part
                            .get("attachmentId")
                            .or_else(|| part.get("id"))
                            .and_then(Value::as_str)
                            .ok_or_else(|| AppError::BadRequest("无效图片附件引用".to_string()))?;
                        let (meta, data) = self.read(principal, att_id)?;
                        if meta.kind != "image" {
                            return Err(AppError::BadRequest("附件类型不是图片".to_string()));
                        }
                        let data_url = format!("data:{};base64,{}", meta.mime, B64_STD.encode(&data));
                        expanded_parts.push(json!({
                            "type": "image_url",
                            "image_url": { "url": data_url }
                        }));
                    }
                    "video" => {
                        if !limits.allow_video {
                            return Err(AppError::Unprocessable("当前模型未启用视频输入".to_string()));
                        }
                        video_count += 1;
                        if video_count > limits.max_videos {
                            return Err(AppError::BadRequest(format!(
                                "单条消息视频数量超过上限 ({})",
                                limits.max_videos
                            )));
                        }
                        let att_id = part
                            .get("attachmentId")
                            .or_else(|| part.get("id"))
                            .and_then(Value::as_str)
                            .ok_or_else(|| AppError::BadRequest("无效视频附件引用".to_string()))?;
                        let (meta, data) = self.read(principal, att_id)?;
                        if meta.kind != "video" {
                            return Err(AppError::BadRequest("附件类型不是视频".to_string()));
                        }
                        let data_url = format!("data:{};base64,{}", meta.mime, B64_STD.encode(&data));
                        expanded_parts.push(json!({
                            "type": "video_url",
                            "video_url": { "url": data_url }
                        }));
                    }
                    "video_frames" => {
                        if !limits.allow_video {
                            return Err(AppError::Unprocessable("当前模型未启用视频输入".to_string()));
                        }
                        video_count += 1;
                        if video_count > limits.max_videos {
                            return Err(AppError::BadRequest(format!(
                                "单条消息视频数量超过上限 ({})",
                                limits.max_videos
                            )));
                        }
                        let frame_ids = part
                            .get("frames")
                            .and_then(Value::as_array)
                            .ok_or_else(|| AppError::BadRequest("无效视频帧列表".to_string()))?;
                        if frame_ids.is_empty() || frame_ids.len() > limits.video_max_frames as usize {
                            return Err(AppError::BadRequest(format!(
                                "视频帧数量超出范围 (1..={})",
                                limits.video_max_frames
                            )));
                        }
                        let mut frames = Vec::with_capacity(frame_ids.len());
                        for fid_val in frame_ids {
                            let fid = fid_val
                                .as_str()
                                .ok_or_else(|| AppError::BadRequest("无效视频帧附件 ID".to_string()))?;
                            let (meta, data) = self.read(principal, fid)?;
                            if meta.kind != "image" {
                                return Err(AppError::BadRequest("视频帧必须为图片附件".to_string()));
                            }
                            frames.push(format!("data:{};base64,{}", meta.mime, B64_STD.encode(&data)));
                        }
                        let mut item = json!({
                            "type": "video",
                            "video": frames,
                        });
                        if let Some(fps) = part.get("fps").and_then(Value::as_f64) {
                            item["fps"] = json!(fps);
                        }
                        expanded_parts.push(item);
                    }
                    _ => return Err(AppError::BadRequest("不支持的多模态内容块类型".to_string())),
                }
            }
            let mut next = obj.clone();
            next.insert("content".to_string(), Value::Array(expanded_parts));
            out.push(Value::Object(next));
        }
        Ok(out)
    }
}

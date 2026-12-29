use super::format::ChunkImage;
use super::{round_up_4k, K_BLOCK};
use sm75_core::{Result, Sm75Error};
use std::fs::{self, File, OpenOptions};
use std::io;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

/* ========================================================================= */
/* Cross-platform OS file primitives (`O_DIRECT`, `flock`, `futimens`)       */
/* ========================================================================= */

pub(super) fn pread_exact(file: &File, mut buf: &mut [u8], mut offset: u64) -> io::Result<()> {
    while !buf.is_empty() {
        let n = read_at_once(file, buf, offset)?;
        if n == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "short pread",
            ));
        }
        buf = &mut buf[n..];
        offset = offset.saturating_add(n as u64);
    }
    Ok(())
}

pub(super) fn pread_at_least(file: &File, buf: &mut [u8], min_bytes: usize, mut offset: u64) -> io::Result<usize> {
    let mut got = 0usize;
    while got < buf.len() {
        let n = read_at_once(file, &mut buf[got..], offset)?;
        if n == 0 {
            break;
        }
        got += n;
        offset = offset.saturating_add(n as u64);
    }
    if got >= min_bytes {
        Ok(got)
    } else {
        Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "short O_DIRECT pread",
        ))
    }
}

fn read_at_once(file: &File, buf: &mut [u8], offset: u64) -> io::Result<usize> {
    loop {
        #[cfg(unix)]
        let res = {
            use std::os::unix::fs::FileExt;
            file.read_at(buf, offset)
        };
        #[cfg(windows)]
        let res = {
            use std::os::windows::fs::FileExt;
            file.seek_read(buf, offset)
        };
        #[cfg(not(any(unix, windows)))]
        let res: io::Result<usize> = Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "positional read unsupported",
        ));
        match res {
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            other => return other,
        }
    }
}

pub(super) fn pwrite_all(file: &File, mut buf: &[u8], mut offset: u64) -> io::Result<()> {
    while !buf.is_empty() {
        #[cfg(unix)]
        let res = {
            use std::os::unix::fs::FileExt;
            file.write_at(buf, offset)
        };
        #[cfg(windows)]
        let res = {
            use std::os::windows::fs::FileExt;
            file.seek_write(buf, offset)
        };
        #[cfg(not(any(unix, windows)))]
        let res: io::Result<usize> = Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "positional write unsupported",
        ));
        match res {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::WriteZero,
                    "pwrite returned 0",
                ));
            }
            Ok(n) => {
                buf = &buf[n..];
                offset = offset.saturating_add(n as u64);
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

pub(super) fn write_chunk_at(file: &File, image: &ChunkImage<'_>, offset: u64) -> io::Result<()> {
    static ZEROS: [u8; K_BLOCK as usize] = [0u8; K_BLOCK as usize];
    pwrite_all(file, &image.header, offset)?;
    let mut cur = offset.saturating_add(image.header.len() as u64);
    for (_, payload, _) in &image.blobs {
        pwrite_all(file, payload, cur)?;
        let padded = round_up_4k(payload.len() as u64);
        let pad = (padded - payload.len() as u64) as usize;
        if pad > 0 {
            pwrite_all(file, &ZEROS[..pad], cur.saturating_add(payload.len() as u64))?;
        }
        cur = cur.saturating_add(padded);
    }
    Ok(())
}

pub(super) fn fdatasync_file(file: &File) -> io::Result<()> {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::io::AsRawFd;
        // SAFETY: valid open file descriptor.
        let rc = unsafe { libc::fdatasync(file.as_raw_fd()) };
        if rc != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }
    #[cfg(not(target_os = "linux"))]
    {
        file.sync_data()
    }
}

pub(super) fn sync_dir(dir: &Path) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;
        let c_dir = CString::new(dir.as_os_str().as_bytes())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "invalid dir path"))?;
        // SAFETY: valid NUL-terminated path; O_RDONLY | O_DIRECTORY | O_CLOEXEC.
        let fd = unsafe {
            libc::open(
                c_dir.as_ptr(),
                libc::O_RDONLY | libc::O_DIRECTORY | libc::O_CLOEXEC,
            )
        };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: fd is valid; always closed before returning.
        let rc = unsafe { libc::fsync(fd) };
        let err = io::Error::last_os_error();
        unsafe {
            libc::close(fd);
        }
        if rc != 0 {
            return Err(err);
        }
        Ok(())
    }
    #[cfg(not(unix))]
    {
        let _ = dir;
        Ok(())
    }
}

pub(super) fn open_exclusive_lock(path: &Path) -> Result<File> {
    let mut opts = OpenOptions::new();
    opts.read(true).write(true).create(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let file = opts.open(path)?;
    #[cfg(unix)]
    {
        use std::os::unix::io::AsRawFd;
        // SAFETY: valid open fd for exclusive non-blocking flock.
        let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
        if rc != 0 {
            return Err(Sm75Error::Internal(format!(
                "v5_lock_held: another process holds {}",
                path.display()
            )));
        }
    }
    Ok(file)
}

pub(super) fn open_data_file(path: &Path, create_new: bool) -> io::Result<File> {
    let mut opts = OpenOptions::new();
    opts.read(true).write(true);
    if create_new {
        opts.create_new(true);
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    opts.open(path)
}

pub(super) fn open_read_file_direct(path: &Path, want_direct: bool) -> io::Result<(File, bool)> {
    static WARNED_DIRECT_FALLBACK: AtomicBool = AtomicBool::new(false);

    #[cfg(target_os = "linux")]
    {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;
        use std::os::unix::io::{AsRawFd, FromRawFd};
        if want_direct {
            if let Ok(c_path) = CString::new(path.as_os_str().as_bytes()) {
                // SAFETY: NUL-terminated path with read-only flags.
                let fd = unsafe {
                    libc::open(
                        c_path.as_ptr(),
                        libc::O_RDONLY | libc::O_CLOEXEC | libc::O_DIRECT,
                    )
                };
                if fd >= 0 {
                    // SAFETY: newly acquired fd owned solely by returned File.
                    return Ok((unsafe { File::from_raw_fd(fd) }, true));
                }
                let err = io::Error::last_os_error();
                if !WARNED_DIRECT_FALLBACK.swap(true, Ordering::Relaxed) {
                    tracing::warn!(
                        path = %path.display(),
                        error = %err,
                        "O_DIRECT unavailable; falling back to buffered pread"
                    );
                }
            }
        }
        let file = File::open(path)?;
        // SAFETY: valid open fd; advisory sequential hint only.
        unsafe {
            libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_SEQUENTIAL);
        }
        return Ok((file, false));
    }

    #[cfg(not(target_os = "linux"))]
    {
        if want_direct && !WARNED_DIRECT_FALLBACK.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                path = %path.display(),
                "O_DIRECT unsupported on this OS; falling back to buffered pread"
            );
        }
        Ok((File::open(path)?, false))
    }
}

pub(super) fn physical_bytes_of_file(file: &File) -> u64 {
    let Ok(meta) = file.metadata() else {
        return 0;
    };
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        meta.blocks().saturating_mul(512)
    }
    #[cfg(not(unix))]
    {
        meta.len()
    }
}

pub(super) fn physical_bytes_of_path(path: &Path) -> u64 {
    let Ok(meta) = fs::symlink_metadata(path) else {
        return 0;
    };
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        meta.blocks().saturating_mul(512)
    }
    #[cfg(not(unix))]
    {
        meta.len()
    }
}

#[cfg(unix)]
pub(super) fn capture_mtime(file: &File) -> Option<(i64, i64)> {
    use std::os::unix::fs::MetadataExt;
    let meta = file.metadata().ok()?;
    Some((meta.mtime(), meta.mtime_nsec()))
}

#[cfg(not(unix))]
pub(super) fn capture_mtime(_file: &File) -> Option<(i64, i64)> {
    None
}

#[cfg(target_os = "linux")]
pub(super) fn restore_mtime(file: &File, mtime: Option<(i64, i64)>) {
    use std::os::unix::io::AsRawFd;
    let Some((sec, nsec)) = mtime else { return };
    let times = [
        libc::timespec {
            tv_sec: 0,
            tv_nsec: libc::UTIME_OMIT,
        },
        libc::timespec {
            tv_sec: sec as libc::time_t,
            tv_nsec: nsec as libc::c_long,
        },
    ];
    // SAFETY: valid open fd and 2-element timespec array.
    unsafe {
        let _ = libc::futimens(file.as_raw_fd(), times.as_ptr());
    }
}

#[cfg(not(target_os = "linux"))]
pub(super) fn restore_mtime(_file: &File, _mtime: Option<(i64, i64)>) {}

pub(super) fn remove_file_and_sync(path: &Path) {
    let _ = match fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e),
    };
    if let Some(parent) = path.parent() {
        let _ = sync_dir(parent);
    }
}


// SPDX-FileCopyrightText: 2026 Seifelden Abdelmonem
// SPDX-License-Identifier: MIT

//! Fork-only (branch npu-lemonade): with "Start and stop Lemonade
//! automatically" on, Handy starts Lemonade Server (`lemond`) when a
//! dictation needs it and nothing answers on the server URL, and after the
//! model-unload timeout it unloads the one speech model it used. It stops
//! `lemond` again only if Handy started it and Lemonade has nothing else
//! loaded, so a server the user runs, and every other model in it, is left
//! alone.

use log::{info, warn};
use serde::Deserialize;
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{self, Sender};
use std::sync::{Mutex, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

/// How long a freshly started `lemond` gets to accept connections.
const START_TIMEOUT: Duration = Duration::from_secs(20);
/// `/health` and `/unload` answer at once; this only bounds a hung server.
const HTTP_TIMEOUT: Duration = Duration::from_secs(10);
/// How long `lemond` gets to exit after SIGINT before it is killed.
const STOP_TIMEOUT: Duration = Duration::from_secs(10);

/// The checkpoint Lemonade named in its last transcription reply (e.g.
/// `cohere-transcribe2:nano`), kept until the next idle unload. `None` means
/// the server was not used since then, so idle ticks do nothing.
static LAST_SERVED: Mutex<Option<String>> = Mutex::new(None);

static SUPERVISOR: OnceLock<Mutex<Sender<Cmd>>> = OnceLock::new();

enum Cmd {
    /// Start `lemond` on this port unless our child still runs; reply whether
    /// a child of ours runs afterwards.
    Start { port: u16, done: Sender<bool> },
    /// Reply whether a `lemond` started by Handy is running.
    Running(Sender<bool>),
    /// Stop the `lemond` Handy started, if any.
    Stop,
}

/// Remember which model the server used, from a transcription reply.
pub(super) fn note_served(model: Option<String>) {
    if let Some(model) = model.filter(|m| !m.is_empty()) {
        *LAST_SERVED.lock().unwrap() = Some(model);
    }
}

/// Make sure something answers on `base_url`, starting `lemond` when the URL
/// is on this machine and nothing does. Blocks until the server accepts
/// connections or [`START_TIMEOUT`] passes; returns whether it is reachable.
pub(super) fn ensure_running(base_url: &str) -> bool {
    if super::remote_server_reachable(base_url) {
        return true;
    }
    let Some(port) = local_port(base_url) else {
        return false;
    };
    let (done, started) = mpsc::channel();
    if !send(Cmd::Start { port, done }) || !started.recv().unwrap_or(false) {
        return false;
    }
    let deadline = Instant::now() + START_TIMEOUT;
    while Instant::now() < deadline {
        if super::remote_server_reachable(base_url) {
            info!("Lemonade is up on port {}", port);
            return true;
        }
        thread::sleep(Duration::from_millis(250));
    }
    warn!(
        "Lemonade did not accept connections on port {} within {}s",
        port,
        START_TIMEOUT.as_secs()
    );
    false
}

/// After the idle timeout: unload the speech model Handy used, then stop
/// `lemond` if Handy started it and nothing else is loaded. Does nothing
/// when the server was not used since the last call, or is not on this
/// machine (the switch is on by default: a shared server elsewhere is left
/// alone).
pub(super) fn release_if_used(base_url: &str, api_key: &str) {
    let Some(served) = LAST_SERVED.lock().unwrap().take() else {
        return;
    };
    if local_port(base_url).is_none() {
        return;
    }
    let base = base_url.trim().trim_end_matches('/').to_string();
    let health = match get_health(&base, api_key) {
        Ok(health) => health,
        Err(e) => {
            // Lemonade is gone already: nothing left to unload.
            info!("Lemonade not reachable for the idle unload: {}", e);
            return;
        }
    };
    let plan = idle_plan(&health.all_models_loaded, &served, running_ours());
    if let Some(name) = &plan.unload {
        match post_unload(&base, api_key, name) {
            Ok(()) => info!("Unloaded idle speech model {} from Lemonade", name),
            Err(e) => warn!("Could not unload {} from Lemonade: {}", name, e),
        }
    }
    if plan.stop_server {
        info!("Stopping the Lemonade server Handy started");
        send(Cmd::Stop);
    }
}

#[derive(Debug, PartialEq)]
struct IdlePlan {
    /// Lemonade's name of the speech model to unload.
    unload: Option<String>,
    /// Stop `lemond`: Handy started it and no other model is loaded.
    stop_server: bool,
}

fn idle_plan(loaded: &[LoadedModel], served: &str, we_started: bool) -> IdlePlan {
    IdlePlan {
        unload: loaded
            .iter()
            .find(|m| m.checkpoint == served)
            .map(|m| m.model_name.clone()),
        stop_server: we_started && loaded.iter().all(|m| m.checkpoint == served),
    }
}

/// The port to start `lemond` on, only for a URL on this machine.
fn local_port(base_url: &str) -> Option<u16> {
    let url = reqwest::Url::parse(base_url.trim()).ok()?;
    match url.host_str()? {
        "localhost" | "127.0.0.1" | "[::1]" => url.port_or_known_default(),
        _ => None,
    }
}

#[derive(Deserialize)]
struct Health {
    #[serde(default)]
    all_models_loaded: Vec<LoadedModel>,
}

#[derive(Deserialize)]
struct LoadedModel {
    model_name: String,
    #[serde(default)]
    checkpoint: String,
}

fn get_health(base: &str, api_key: &str) -> anyhow::Result<Health> {
    let request = with_key(client()?.get(format!("{}/health", base)), api_key);
    block_on_thread(async move { Ok(request.send().await?.error_for_status()?.json().await?) })
}

fn post_unload(base: &str, api_key: &str, model_name: &str) -> anyhow::Result<()> {
    let request = with_key(client()?.post(format!("{}/unload", base)), api_key)
        .json(&serde_json::json!({ "model_name": model_name }));
    block_on_thread(async move {
        request.send().await?.error_for_status()?;
        Ok(())
    })
}

fn client() -> anyhow::Result<reqwest::Client> {
    Ok(reqwest::Client::builder().timeout(HTTP_TIMEOUT).build()?)
}

fn with_key(request: reqwest::RequestBuilder, api_key: &str) -> reqwest::RequestBuilder {
    if api_key.is_empty() {
        request
    } else {
        request.bearer_auth(api_key)
    }
}

/// reqwest is async and these calls come from plain threads and from the
/// idle watcher; like `send_remote_request`, run each on a thread of its own
/// so blocking on the runtime never happens inside one of its tasks.
fn block_on_thread<T: Send + 'static>(
    future: impl std::future::Future<Output = anyhow::Result<T>> + Send + 'static,
) -> anyhow::Result<T> {
    thread::spawn(move || tauri::async_runtime::block_on(future))
        .join()
        .map_err(|_| anyhow::anyhow!("Lemonade request thread panicked"))?
}

fn running_ours() -> bool {
    let (reply, answer) = mpsc::channel();
    send(Cmd::Running(reply)) && answer.recv().unwrap_or(false)
}

fn send(cmd: Cmd) -> bool {
    supervisor().lock().unwrap().send(cmd).is_ok()
}

/// The one thread that owns the `lemond` child. PR_SET_PDEATHSIG fires when
/// the *thread* that spawned a child exits, not the whole process, so the
/// child must come from a thread that lives as long as Handy: this one
/// (its sender sits in a static, so its loop never ends).
fn supervisor() -> &'static Mutex<Sender<Cmd>> {
    SUPERVISOR.get_or_init(|| {
        let (sender, commands) = mpsc::channel::<Cmd>();
        thread::Builder::new()
            .name("lemonade".to_string())
            .spawn(move || {
                let mut child: Option<Child> = None;
                for cmd in commands {
                    // Forget a child that exited on its own (crash, kill).
                    if child
                        .as_mut()
                        .is_some_and(|c| !matches!(c.try_wait(), Ok(None)))
                    {
                        child = None;
                    }
                    match cmd {
                        Cmd::Start { port, done } => {
                            if child.is_none() {
                                child = spawn_lemond(port);
                            }
                            let _ = done.send(child.is_some());
                        }
                        Cmd::Running(reply) => {
                            let _ = reply.send(child.is_some());
                        }
                        Cmd::Stop => {
                            if let Some(mut c) = child.take() {
                                stop(&mut c);
                            }
                        }
                    }
                }
            })
            .expect("failed to start the Lemonade supervisor thread");
        Mutex::new(sender)
    })
}

fn spawn_lemond(port: u16) -> Option<Child> {
    let mut command = Command::new("lemond");
    command
        .args(["--no-broadcast", "--port", &port.to_string()])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::process::CommandExt;
        // SAFETY: prctl is async-signal-safe, so it may run between fork and exec.
        unsafe {
            command.pre_exec(|| {
                // lemond dies with Handy; SIGINT is its normal stop signal.
                if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGINT) == -1 {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(())
            });
        }
    }
    match command.spawn() {
        Ok(child) => {
            info!("Started lemond (pid {}) on port {}", child.id(), port);
            Some(child)
        }
        Err(e) => {
            warn!("Could not start lemond: {}", e);
            None
        }
    }
}

fn stop(child: &mut Child) {
    #[cfg(unix)]
    // SAFETY: plain kill(2) on our own child's pid, which it still holds (not yet waited for).
    unsafe {
        libc::kill(child.id() as libc::pid_t, libc::SIGINT);
    }
    #[cfg(not(unix))]
    let _ = child.kill();
    let deadline = Instant::now() + STOP_TIMEOUT;
    while Instant::now() < deadline {
        if let Ok(Some(status)) = child.try_wait() {
            info!("lemond exited ({})", status);
            return;
        }
        thread::sleep(Duration::from_millis(100));
    }
    warn!("lemond did not exit after SIGINT; killing it");
    let _ = child.kill();
    let _ = child.wait();
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model(name: &str, checkpoint: &str) -> LoadedModel {
        LoadedModel {
            model_name: name.to_string(),
            checkpoint: checkpoint.to_string(),
        }
    }

    #[test]
    fn unloads_only_the_served_model_and_stops_an_idle_server_we_started() {
        let loaded = [model(
            "cohere-transcribe2-nano-FLM",
            "cohere-transcribe2:nano",
        )];
        assert_eq!(
            idle_plan(&loaded, "cohere-transcribe2:nano", true),
            IdlePlan {
                unload: Some("cohere-transcribe2-nano-FLM".to_string()),
                stop_server: true
            }
        );
    }

    #[test]
    fn never_stops_a_server_the_user_started() {
        let loaded = [model(
            "cohere-transcribe2-nano-FLM",
            "cohere-transcribe2:nano",
        )];
        assert!(!idle_plan(&loaded, "cohere-transcribe2:nano", false).stop_server);
    }

    #[test]
    fn keeps_the_server_while_another_model_is_loaded() {
        let loaded = [
            model("cohere-transcribe2-nano-FLM", "cohere-transcribe2:nano"),
            model("embed-gemma-300m-FLM", "embed-gemma:300m"),
        ];
        let plan = idle_plan(&loaded, "cohere-transcribe2:nano", true);
        assert_eq!(plan.unload.as_deref(), Some("cohere-transcribe2-nano-FLM"));
        assert!(!plan.stop_server);
    }

    #[test]
    fn nothing_to_unload_when_the_model_is_gone_already() {
        let loaded = [model("embed-gemma-300m-FLM", "embed-gemma:300m")];
        let plan = idle_plan(&loaded, "cohere-transcribe2:nano", true);
        assert_eq!(plan.unload, None);
        assert!(!plan.stop_server);
    }

    #[test]
    fn the_switch_is_on_for_new_and_existing_settings() {
        let defaults = crate::settings::get_default_settings();
        assert!(defaults.remote_transcription_manage_lemonade);
        // A settings file written before the switch existed lacks the field.
        let mut old = serde_json::to_value(defaults).unwrap();
        old.as_object_mut()
            .unwrap()
            .remove("remote_transcription_manage_lemonade");
        let loaded: crate::settings::AppSettings = serde_json::from_value(old).unwrap();
        assert!(loaded.remote_transcription_manage_lemonade);
    }

    #[test]
    fn starts_lemond_only_for_urls_on_this_machine() {
        assert_eq!(local_port("http://127.0.0.1:13305/api/v1"), Some(13305));
        assert_eq!(local_port("http://localhost:8000/v1"), Some(8000));
        assert_eq!(local_port("http://[::1]:13305/api/v1"), Some(13305));
        assert_eq!(local_port("http://192.168.1.5:13305/api/v1"), None);
        assert_eq!(local_port("not a url"), None);
    }

    #[test]
    fn reads_loaded_models_from_health() {
        let health: Health = serde_json::from_str(
            r#"{"status":"ok","all_models_loaded":[{"model_name":"cohere-transcribe2-nano-FLM",
            "checkpoint":"cohere-transcribe2:nano","recipe":"flm","type":"transcription"}]}"#,
        )
        .unwrap();
        assert_eq!(health.all_models_loaded.len(), 1);
        assert_eq!(
            health.all_models_loaded[0].checkpoint,
            "cohere-transcribe2:nano"
        );
        let empty: Health = serde_json::from_str(r#"{"status":"ok"}"#).unwrap();
        assert!(empty.all_models_loaded.is_empty());
    }

    /// Needs `lemond` installed and port 13399 free:
    /// `cargo test --lib lemonade -- --ignored`
    #[test]
    #[ignore]
    fn starts_and_stops_a_real_lemond() {
        let url = "http://127.0.0.1:13399/api/v1";
        assert!(ensure_running(url));
        assert!(running_ours());
        let health = get_health(url, "").expect("health of the started lemond");
        assert!(health.all_models_loaded.is_empty());
        // Stop runs on the supervisor thread before it answers the next command.
        send(Cmd::Stop);
        assert!(!running_ours());
        assert!(!crate::managers::transcription::remote_server_reachable(
            url
        ));
    }
}

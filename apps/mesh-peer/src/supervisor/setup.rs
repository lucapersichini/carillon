//! SETTING UP A PC (roadmap R8): what has to be there on a PC for its supervisor to start by itself and join the others, made so that a person sets up a PC with a few lines and nothing is changed on it without being
//! shown first. The pieces, all in this user's own folder (`ring_access::default_key_file`'s: `%LOCALAPPDATA%\mesh-moe` on Windows):
//!
//! * the ring's **secret** (`ring-secret`: 64 hexadecimal digits, the same on every PC, made on the first PC by `new-ring` and carried to the others in a **join file** that `join` reads); its fingerprint (eight hexadecimal digits
//!   of a hash) is shown on every PC so that a person can see they hold the same one;
//! * a **configuration file** (`ring.json`) that holds what a supervisor is started with (`qwen-ring-supervisor --config FILE`; flags given as well win): the folder of the node files, where the secret is, the
//!   other PCs' addresses where broadcasts do not reach, the address people ask from. The secret is not in it;
//! * the **builder's key** (`builder-key`, made by `new-ring`, **kept only on the PC that builds the node files**): the secret half signs the list of the node files (`sign`); the public half goes in the join file and the configuration of every PC
//!   (`--builder-key`), and a PC then holds, gives and copies only files that are what that list says (`manifest`). Without it the seals alone keep out what a disk and a copy do to a file;
//! * the steps that make the supervisor **start when the user logs in** and the PC's firewall let it talk to the **local network** only (`install`), listed as they are and run only when asked (`--apply`); the same taken back
//!   (`uninstall`);
//! * a **check** (`check`) of what is wrong on this PC, which changes nothing.
//!
//! Nothing here is on the data path of a ring. What each step does on Windows and Linux is below, in `install_steps`.
use super::files;
use super::manifest::{self, Entry};
use super::plan::FILES;
use super::run::RING_NUMBERS;
use super::seal;
use crate::ring_access;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::io::{self, Write};
use std::net::{IpAddr, Ipv4Addr, SocketAddr, TcpListener, ToSocketAddrs, UdpSocket};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// The name of the task that starts the supervisor, and of the group of the firewall's rules.
pub const TASK: &str = "mesh-moe ring";
pub const FIREWALL_GROUP: &str = "mesh-moe";
/// The supervisors' port (UDP between them, TCP for files) and the first of the nodes' (256 from it) when nothing is configured.
pub const SUPERVISOR_PORT: u16 = 47500;
pub const NODE_BASE_PORT: u16 = 47000;
/// The address people ask a ring from when this PC is the one they ask from.
pub const ASK_HERE: &str = "127.0.0.1:7000";
/// What a pair of the 16 files of the model takes of the disk (PERF-351); below this the PC cannot hold the pair it is dealt, and room for more is wanted for the others' copies.
pub const PAIR_BYTES: u64 = 11_000_000_000;

/// Where everything of this setup is, on one PC.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Paths {
    pub home: PathBuf,
    pub config: PathBuf,
    pub secret: PathBuf,
    /// The builder's secret key: on the PC that builds the node files only.
    pub builder_key: PathBuf,
    pub join: PathBuf,
    pub logs: PathBuf,
    pub files: PathBuf,
    pub script: PathBuf,
    pub supervisor: PathBuf,
    pub node: PathBuf,
}

impl Paths {
    /// Under `home`, with the programs in `programs`.
    pub fn under(home: &Path, programs: &Path) -> Paths {
        let exe = |name: &str| {
            programs.join(if cfg!(windows) {
                format!("{name}.exe")
            } else {
                name.to_string()
            })
        };
        Paths {
            home: home.to_path_buf(),
            config: home.join("ring.json"),
            secret: home.join("ring-secret"),
            builder_key: home.join("builder-key"),
            join: home.join("join-ring.json"),
            logs: home.join("logs"),
            files: home.join("node-files"),
            script: home.join(if cfg!(windows) {
                "run-supervisor.ps1"
            } else {
                "mesh-moe-ring.service"
            }),
            supervisor: exe("qwen-ring-supervisor"),
            node: exe("qwen-ring-node"),
        }
    }

    /// This user's, with the programs beside the running one.
    pub fn of_this_user() -> Result<Paths, String> {
        let home = ring_access::default_key_file()
            .and_then(|k| k.parent().map(Path::to_path_buf))
            .ok_or("this system names no folder for this user's data: --home FOLDER")?;
        let programs = std::env::current_exe()
            .map_err(|e| e.to_string())?
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_default();
        Ok(Paths::under(&home, &programs))
    }
}

/// Eight hexadecimal digits that tell two PCs hold the same secret (and nothing of it a person could use: 32 bits of a hash of 256).
pub fn fingerprint(secret: &str) -> String {
    let mut hash = Sha256::new();
    hash.update(b"mesh-moe ring fingerprint\0");
    hash.update(secret.trim().to_ascii_lowercase().as_bytes());
    let digest = hash.finalize();
    format!(
        "{:02x}{:02x}-{:02x}{:02x}",
        digest[0], digest[1], digest[2], digest[3]
    )
}

fn is_secret(text: &str) -> bool {
    text.len() == 64 && text.bytes().all(|b| b.is_ascii_hexdigit())
}

/// This PC's address on the network it reaches others by (nothing is sent: a UDP socket is only pointed at an address to find which interface would be used).
pub fn lan_address() -> Option<Ipv4Addr> {
    let socket = UdpSocket::bind((Ipv4Addr::UNSPECIFIED, 0)).ok()?;
    socket.connect((Ipv4Addr::new(192, 0, 2, 1), 9)).ok()?;
    match socket.local_addr().ok()?.ip() {
        IpAddr::V4(ip) if !ip.is_loopback() && !ip.is_unspecified() => Some(ip),
        _ => None,
    }
}

/// `HOST` or `HOST:PORT` as a supervisor's address, the port being the supervisors' unless given.
pub fn peer_address(text: &str) -> Result<String, String> {
    let with_port = if text.contains(':') {
        text.to_string()
    } else {
        format!("{text}:{SUPERVISOR_PORT}")
    };
    let found = with_port
        .to_socket_addrs()
        .map_err(|e| format!("{text}: {e}"))?
        .find(SocketAddr::is_ipv4);
    found
        .map(|a| format!("{}:{}", a.ip(), a.port()))
        .ok_or_else(|| format!("{text}: no IPv4 address"))
}

/// The ring's secret of this PC, made if the PC has none (`created`), and its fingerprint.
pub fn make_secret(paths: &Paths) -> io::Result<(String, bool)> {
    let existed = paths.secret.exists();
    let secret = ring_access::local_key(&paths.secret)?;
    Ok((fingerprint(&secret), !existed))
}

/// What the join file says: the secret, the addresses of the PCs to find the others by where broadcasts do not reach, and the public key of the ring's builder (none: the seals alone).
pub fn join_file_text(secret: &str, peers: &[String], builder: Option<&str>) -> String {
    let mut value = json!({"mesh_moe_join": 1, "secret": secret, "fingerprint": fingerprint(secret), "peers": peers});
    if let Some(key) = builder {
        value["builder_key"] = json!(key);
    }
    value.to_string() + "\n"
}

/// The secret, the peers and the builder's public key of a join file.
pub fn read_join_file(text: &str) -> Result<(String, Vec<String>, Option<String>), String> {
    let value: Value =
        serde_json::from_str(text).map_err(|e| format!("this is not a join file: {e}"))?;
    if value["mesh_moe_join"] != json!(1) {
        return Err("this is not a join file of this version (mesh_moe_join 1)".into());
    }
    let secret = value["secret"]
        .as_str()
        .filter(|s| is_secret(s))
        .ok_or("the join file holds no secret of 64 hexadecimal digits")?
        .to_ascii_lowercase();
    if let Some(said) = value["fingerprint"].as_str()
        && said != fingerprint(&secret)
    {
        return Err(
            "the join file's fingerprint is not that of its secret: it was changed or cut".into(),
        );
    }
    let peers = match &value["peers"] {
        Value::Null => Vec::new(),
        Value::Array(list) => list
            .iter()
            .map(|p| {
                p.as_str()
                    .ok_or("a peer of the join file is not text")
                    .map(str::to_string)
            })
            .collect::<Result<_, _>>()?,
        _ => return Err("the join file's peers are not a list".into()),
    };
    let builder = match &value["builder_key"] {
        Value::Null => None,
        Value::String(key) => Some(manifest::key_text(
            &manifest::parse_key(key).map_err(|e| format!("the join file's builder key: {e}"))?,
        )),
        _ => return Err("the join file's builder key is not text".into()),
    };
    Ok((secret, peers, builder))
}

/// Writes the join file, readable by its owner alone where the system has such rights, and says where.
pub fn write_join_file(
    path: &Path,
    secret: &str,
    peers: &[String],
    builder: Option<&str>,
) -> io::Result<()> {
    if let Some(folder) = path.parent().filter(|f| !f.as_os_str().is_empty()) {
        ring_access::private_folder(folder)?;
    }
    let mut out = ring_access::private_file(path)?;
    out.write_all(join_file_text(secret, peers, builder).as_bytes())?;
    out.sync_all()
}

/// A PC takes the secret of a join file: written to its own secret file (readable by its owner alone); another secret already there is not replaced unless `replace`.
pub fn take_secret(paths: &Paths, secret: &str, replace: bool) -> Result<bool, String> {
    if let Ok(existing) = std::fs::read_to_string(&paths.secret) {
        if existing.trim().eq_ignore_ascii_case(secret) {
            return Ok(false);
        }
        if !replace {
            return Err(format!(
                "this PC already holds another ring's secret (fingerprint {}); --replace to take this one",
                fingerprint(existing.trim())
            ));
        }
    }
    if let Some(folder) = paths.secret.parent() {
        ring_access::private_folder(folder).map_err(|e| e.to_string())?;
    }
    let mut out = ring_access::private_file(&paths.secret).map_err(|e| e.to_string())?;
    out.write_all(secret.as_bytes())
        .and_then(|()| out.sync_all())
        .map_err(|e| e.to_string())?;
    Ok(true)
}

fn hex_of(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// The builder's secret key of this PC.
pub fn read_builder_key(paths: &Paths) -> Result<Vec<u8>, String> {
    let text = std::fs::read_to_string(&paths.builder_key)
        .map_err(|e| format!("{}: {e}", paths.builder_key.display()))?;
    let text = text.trim();
    if text.is_empty() || text.len() % 2 != 0 || !text.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!(
            "{} does not hold a builder's key",
            paths.builder_key.display()
        ));
    }
    (0..text.len() / 2)
        .map(|i| u8::from_str_radix(&text[2 * i..2 * i + 2], 16).map_err(|e| e.to_string()))
        .collect()
}

/// This PC's builder's key, made (readable by its owner alone where the system has such rights) if there is none: its public half as text, and whether it was made now.
pub fn make_builder_key(paths: &Paths) -> io::Result<(String, bool)> {
    let existed = paths.builder_key.exists();
    if !existed {
        let (secret, _) = manifest::new_key()?;
        if let Some(folder) = paths.builder_key.parent() {
            ring_access::private_folder(folder)?;
        }
        let mut out = ring_access::private_file(&paths.builder_key)?;
        out.write_all((hex_of(&secret) + "\n").as_bytes())?;
        out.sync_all()?;
    }
    let secret = read_builder_key(paths).map_err(io::Error::other)?;
    Ok((
        manifest::key_text(&manifest::public_of(&secret).map_err(io::Error::other)?),
        !existed,
    ))
}

/// The folder of node files this PC's configuration names (the default folder where it names none).
pub fn files_folder(paths: &Paths) -> PathBuf {
    let flags = std::fs::read_to_string(&paths.config)
        .ok()
        .and_then(|text| config_args(&text).ok())
        .map(|(flags, _)| flags)
        .unwrap_or_default();
    flags
        .iter()
        .position(|f| f == "--files")
        .and_then(|at| flags.get(at + 1))
        .map_or_else(|| paths.files.clone(), PathBuf::from)
}

/// Signs the list of the 16 node files in `folder` with this PC's builder's key and keeps it beside them (`node-files.manifest`), for the other PCs to take. Every file is read through, so a file that is not whole, or is of
/// another model than the others, is not signed. `say` is told each file as it is read (the 16 are about 91 GB with the real model).
pub fn sign_files(
    paths: &Paths,
    folder: &Path,
    made: u64,
    mut say: impl FnMut(&str),
) -> Result<manifest::Manifest, String> {
    let secret = read_builder_key(paths).map_err(|e| format!("this PC holds no builder's key ({e}): the files are signed on the PC that built them, with the key `new-ring` made there"))?;
    let public = manifest::public_of(&secret)?;
    let held = files::scan(folder, None);
    if held.mask != u16::MAX || !held.unused.is_empty() {
        let missing: Vec<String> = (0..FILES)
            .filter(|f| held.mask & 1 << f == 0)
            .map(files::name)
            .collect();
        let mut why = if missing.is_empty() {
            String::new()
        } else {
            format!("not here whole: {}", missing.join(", "))
        };
        if !held.unused.is_empty() {
            why.push_str(&format!(
                "{}not used: {}",
                if why.is_empty() { "" } else { "; " },
                held.unused.join("; ")
            ));
        }
        return Err(format!(
            "the 16 node files in {} are not all there and of one model ({why})",
            folder.display()
        ));
    }
    let mut entries = [Entry {
        digest: [0; 32],
        size: 0,
    }; FILES];
    for (file, entry) in entries.iter_mut().enumerate() {
        say(&format!("reading {}", files::name(file)));
        let (digest, size) = seal::hash_file(&folder.join(files::name(file)), |_| {})
            .map_err(|e| format!("{}: {e}", files::name(file)))?;
        *entry = Entry { digest, size };
    }
    let text = manifest::sign(&secret, made, &entries)?;
    manifest::keep(folder, &text)
        .map_err(|e| format!("{}: {e}", folder.join(manifest::NAME).display()))?;
    manifest::verify(&text, &public)
}

/// What a PC's configuration holds (see `config_args`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Settings {
    pub files: Option<PathBuf>,
    pub peers: Vec<String>,
    pub name: Option<String>,
    pub converse: Option<String>,
    /// The public key of the ring's builder (64 hexadecimal digits).
    pub builder: Option<String>,
    /// The PC only asks (`--guest`): the coding agent's PC, which may join the ring later (`{"supervisor": "join"}`).
    pub guest: bool,
}

/// The configuration file's text for these settings, over `paths` (the secret's place, not the secret).
pub fn config_text(paths: &Paths, s: &Settings) -> String {
    let mut value = json!({"files": s.files.clone().unwrap_or_else(|| paths.files.clone()).display().to_string(), "secret_file": paths.secret.display().to_string()});
    if !s.peers.is_empty() {
        value["peers"] = json!(s.peers);
    }
    if let Some(name) = &s.name {
        value["name"] = json!(name);
    }
    if let Some(address) = &s.converse {
        value["converse"] = json!(address);
    }
    if let Some(key) = &s.builder {
        value["builder_key"] = json!(key);
    }
    if s.guest {
        value["guest"] = json!(true);
    }
    serde_json::to_string_pretty(&value).expect("a value is text") + "\n"
}

/// Keeps in the configuration file whether the PC only asks (the rest of it as it is), replacing it whole: a configuration is never left half written.
pub fn set_guest(config: &Path, guest: bool) -> Result<(), String> {
    let text = std::fs::read_to_string(config).map_err(|e| format!("{}: {e}", config.display()))?;
    let mut value: Value =
        serde_json::from_str(&text).map_err(|e| format!("{}: not JSON: {e}", config.display()))?;
    let object = value
        .as_object_mut()
        .ok_or_else(|| format!("{}: not an object", config.display()))?;
    if guest {
        object.insert("guest".into(), json!(true));
    } else {
        object.remove("guest");
    }
    let part = config.with_extension("json.part");
    std::fs::write(
        &part,
        serde_json::to_string_pretty(&value).expect("a value is text") + "\n",
    )
    .and_then(|()| std::fs::rename(&part, config))
    .map_err(|e| format!("{}: {e}", config.display()))
}

/// The flags a configuration file stands for, and the flags it passes to the node (those go after `--`). A key that is not known is an error, so that a misspelt one is not silently ignored.
pub fn config_args(text: &str) -> Result<(Vec<String>, Vec<String>), String> {
    let value: Value =
        serde_json::from_str(text).map_err(|e| format!("the configuration is not JSON: {e}"))?;
    let object = value
        .as_object()
        .ok_or("the configuration is not an object")?;
    let (mut flags, mut node) = (Vec::new(), Vec::new());
    let text_of = |key: &str, v: &Value| {
        v.as_str()
            .map(str::to_string)
            .ok_or(format!("{key} is text"))
    };
    let number_of = |key: &str, v: &Value| {
        v.as_u64()
            .map(|n| n.to_string())
            .ok_or(format!("{key} is a whole number"))
    };
    for (key, v) in object {
        match key.as_str() {
            "files" | "secret_file" | "local_key_file" | "converse" | "name" | "node" | "bind"
            | "builder_key" => {
                flags.extend([format!("--{}", key.replace('_', "-")), text_of(key, v)?])
            }
            "port" | "base_port" | "copy_limit_mb" => flags.extend([
                format!("--{}", key.replace("_mb", "").replace('_', "-")),
                number_of(key, v)?,
            ]),
            "peers" => {
                for p in v.as_array().ok_or("peers is a list")? {
                    flags.extend(["--peer".to_string(), text_of("a peer", p)?]);
                }
            }
            "no_broadcast" | "no_copy" | "no_local_key" | "guest" => {
                if v.as_bool().ok_or(format!("{key} is true or false"))? {
                    flags.push(format!("--{}", key.replace('_', "-")));
                }
            }
            "node_args" => {
                for a in v.as_array().ok_or("node_args is a list")? {
                    node.push(text_of("a node argument", a)?);
                }
            }
            other => return Err(format!("the configuration has no setting {other:?}")),
        }
    }
    Ok((flags, node))
}

/// One step of an installation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Step {
    pub what: String,
    /// Needs the right to change the system for every user (the firewall's rules); the others change this user's own things.
    pub admin: bool,
    /// Files this step writes first (path, text).
    pub files: Vec<(PathBuf, String)>,
    /// The commands it then runs, in the system's own shell (PowerShell on Windows, sh elsewhere).
    pub commands: Vec<String>,
    /// Said, not run: what a person with the right to do it may do.
    pub hint_only: bool,
}

fn quote(text: &str) -> String {
    format!("'{}'", text.replace('\'', "''"))
}

/// The script the task runs on Windows: the supervisor with its configuration, its words in a log of their own (the last eight kept), and again ten seconds after it ends.
fn run_script(paths: &Paths) -> String {
    format!(
        "# Written by qwen-ring-setup; the task '{TASK}' runs it when its user logs in. `qwen-ring-setup uninstall` takes the task away.\r\n\
         $ErrorActionPreference = 'Continue'\r\n\
         $logs = {logs}\r\n\
         New-Item -ItemType Directory -Force -Path $logs | Out-Null\r\n\
         while ($true) {{\r\n\
         \x20 $stamp = Get-Date -Format 'yyyyMMdd-HHmmss'\r\n\
         \x20 Get-ChildItem -LiteralPath $logs -Filter 'supervisor-*.log' | Sort-Object Name -Descending | Select-Object -Skip 7 | Remove-Item -Force -ErrorAction SilentlyContinue\r\n\
         \x20 Get-ChildItem -LiteralPath $logs -Filter 'supervisor-*.err' | Sort-Object Name -Descending | Select-Object -Skip 7 | Remove-Item -Force -ErrorAction SilentlyContinue\r\n\
         \x20 Start-Process -FilePath {exe} -ArgumentList @('--config', ('\"' + {config} + '\"')) -WorkingDirectory {home} -WindowStyle Hidden -Wait -RedirectStandardOutput (Join-Path $logs ('supervisor-' + $stamp + '.log')) -RedirectStandardError (Join-Path $logs ('supervisor-' + $stamp + '.err'))\r\n\
         \x20 Start-Sleep -Seconds 10\r\n\
         }}\r\n",
        logs = quote(&paths.logs.display().to_string()),
        exe = quote(&paths.supervisor.display().to_string()),
        config = quote(&paths.config.display().to_string()),
        home = quote(&paths.home.display().to_string()),
    )
}

fn unit_text(paths: &Paths) -> String {
    format!(
        "# Written by qwen-ring-setup; `qwen-ring-setup uninstall` takes it away.\n[Unit]\nDescription=mesh-moe ring supervisor\nAfter=network-online.target\nWants=network-online.target\n\n[Service]\nExecStart=\"{exe}\" --config \"{config}\"\nRestart=on-failure\nRestartSec=10\n\n[Install]\nWantedBy=default.target\n",
        exe = paths.supervisor.display(),
        config = paths.config.display()
    )
}

/// The steps that make this PC's supervisor start when its user logs in and be heard on the local network, for Windows (`windows`) or Linux. Taken back by `uninstall_steps`.
pub fn install_steps(windows: bool, paths: &Paths) -> Vec<Step> {
    if windows {
        let program_rules: String = [("supervisor", &paths.supervisor, "UDP"), ("supervisor", &paths.supervisor, "TCP"), ("node", &paths.node, "UDP")]
            .iter()
            .map(|(what, exe, protocol)| {
                format!(
                    "New-NetFirewallRule -DisplayName {name} -Group {group} -Direction Inbound -Action Allow -Program {exe} -Protocol {protocol} -Profile Private,Domain -RemoteAddress LocalSubnet | Out-Null",
                    name = quote(&format!("mesh-moe {what} ({protocol})")),
                    group = quote(FIREWALL_GROUP),
                    exe = quote(&exe.display().to_string()),
                )
            })
            .collect::<Vec<_>>()
            .join("\n");
        vec![
            Step {
                what: format!(
                    "Start the supervisor when this user logs in: a task '{TASK}' of Task Scheduler for this account (no administrator needed) that runs {}, which keeps the supervisor running with its words in {}",
                    paths.script.display(),
                    paths.logs.display()
                ),
                admin: false,
                files: vec![(paths.script.clone(), run_script(paths))],
                commands: vec![format!(
                    "$action = New-ScheduledTaskAction -Execute 'powershell.exe' -Argument ('-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File \"' + {script} + '\"')\n\
                     $trigger = New-ScheduledTaskTrigger -AtLogOn -User ([Security.Principal.WindowsIdentity]::GetCurrent().Name)\n\
                     $settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable -ExecutionTimeLimit ([TimeSpan]::Zero)\n\
                     Register-ScheduledTask -TaskName {task} -Action $action -Trigger $trigger -Settings $settings -Description 'Starts the mesh-moe ring supervisor' -Force | Out-Null\n\
                     Start-ScheduledTask -TaskName {task}\n\
                     $until = (Get-Date).AddSeconds(15)\n\
                     do {{ Start-Sleep -Milliseconds 500; $running = (Get-ScheduledTask -TaskName {task}).State -eq 'Running'; $up = [bool](Get-CimInstance Win32_Process | Where-Object {{ $_.ExecutablePath -eq {sup} }}) }} until (($running -and $up) -or (Get-Date) -gt $until)\n\
                     if (-not $running) {{ $result = (Get-ScheduledTaskInfo -TaskName {task}).LastTaskResult; $said = 'the task started and ended at once (result 0x{{0:X}}): this PC may not let a task run a script from ' -f $result; [Console]::Error.WriteLine($said + {script_dir} + ' (a security product or a policy may forbid it, or the script is not there for the task); see the Task Scheduler history of the task'); exit 1 }}\n\
                     if (-not $up) {{ [Console]::Error.WriteLine('the task runs, but the supervisor is not up: read the newest .err and .log in ' + {logs}); exit 1 }}",
                    script = quote(&paths.script.display().to_string()),
                    script_dir = quote(
                        &paths
                            .script
                            .parent()
                            .unwrap_or(&paths.home)
                            .display()
                            .to_string()
                    ),
                    sup = quote(&paths.supervisor.display().to_string()),
                    logs = quote(&paths.logs.display().to_string()),
                    task = quote(TASK)
                )],
                hint_only: false,
            },
            Step {
                what: format!(
                    "Let the supervisor (UDP and TCP) and the node (UDP) be reached from this network only: three inbound rules of Windows Firewall for these two programs, group '{FIREWALL_GROUP}', on the Private and Domain profiles and from the local subnet (not on a Public network, not from outside it). Ports in use: UDP/TCP {SUPERVISOR_PORT}, UDP {NODE_BASE_PORT}-{}. Needs an administrator",
                    NODE_BASE_PORT + 2 * RING_NUMBERS - 1
                ),
                admin: true,
                files: vec![],
                commands: vec![format!(
                    "Remove-NetFirewallRule -Group {} -ErrorAction SilentlyContinue\n{program_rules}",
                    quote(FIREWALL_GROUP)
                )],
                hint_only: false,
            },
        ]
    } else {
        let unit = PathBuf::from(std::env::var_os("HOME").unwrap_or_default())
            .join(".config/systemd/user/mesh-moe-ring.service");
        vec![
            Step {
                what: format!(
                    "Start the supervisor when this user's session starts: the user unit {} (systemd), enabled and started",
                    unit.display()
                ),
                admin: false,
                files: vec![(unit, unit_text(paths))],
                commands: vec![
                    "systemctl --user daemon-reload".into(),
                    "systemctl --user enable --now mesh-moe-ring.service".into(),
                ],
                hint_only: false,
            },
            Step {
                what: format!(
                    "Let the others reach the supervisor and the node from the local network only (not run here: a firewall differs from PC to PC). With ufw, as root, for your own subnet: ufw allow from 192.0.2.0/24 to any port {SUPERVISOR_PORT} proto udp; the same proto tcp; ufw allow from 192.0.2.0/24 to any port {NODE_BASE_PORT}:{} proto udp",
                    NODE_BASE_PORT + 2 * RING_NUMBERS - 1
                ),
                admin: true,
                files: vec![],
                commands: vec![],
                hint_only: true,
            },
        ]
    }
}

/// The steps that take back what `install_steps` did.
pub fn uninstall_steps(windows: bool, paths: &Paths) -> Vec<Step> {
    if windows {
        vec![
            Step {
                what: format!(
                    "Stop and remove the task '{TASK}' and the supervisor and node it started"
                ),
                admin: false,
                files: vec![],
                commands: vec![format!(
                    "Stop-ScheduledTask -TaskName {task} -ErrorAction SilentlyContinue\n\
                     Unregister-ScheduledTask -TaskName {task} -Confirm:$false -ErrorAction SilentlyContinue\n\
                     Get-CimInstance Win32_Process | Where-Object {{ $_.CommandLine -like ('*' + {script} + '*') }} | ForEach-Object {{ Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }}\n\
                     Get-CimInstance Win32_Process | Where-Object {{ $_.ExecutablePath -in @({sup}, {node}) }} | ForEach-Object {{ Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }}",
                    task = quote(TASK),
                    sup = quote(&paths.supervisor.display().to_string()),
                    node = quote(&paths.node.display().to_string()),
                    script = quote(&paths.script.display().to_string())
                )],
                hint_only: false,
            },
            Step {
                what: format!(
                    "Remove the firewall's rules of the group '{FIREWALL_GROUP}'. Needs an administrator"
                ),
                admin: true,
                files: vec![],
                commands: vec![format!(
                    "Remove-NetFirewallRule -Group {} -ErrorAction SilentlyContinue",
                    quote(FIREWALL_GROUP)
                )],
                hint_only: false,
            },
        ]
    } else {
        vec![Step {
            what: "Stop and remove the user unit mesh-moe-ring.service".into(),
            admin: false,
            files: vec![],
            commands: vec![
                "systemctl --user disable --now mesh-moe-ring.service".into(),
                "rm -f \"$HOME/.config/systemd/user/mesh-moe-ring.service\"".into(),
                "systemctl --user daemon-reload".into(),
            ],
            hint_only: false,
        }]
    }
}

/// Runs a script in the system's shell and gives what it printed, or what went wrong; nothing runs longer than `limit`.
pub fn run_script_text(script: &str, limit: Duration) -> Result<String, String> {
    let mut command = if cfg!(windows) {
        let mut c = Command::new("powershell.exe");
        c.args([
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-Command",
            "-",
        ]);
        c
    } else {
        let mut c = Command::new("sh");
        c.args(["-e", "-s"]);
        c
    };
    // a command of the script that fails ends the script (PowerShell goes on past an error unless told)
    let script = if cfg!(windows) {
        format!("$ErrorActionPreference = 'Stop'\n{script}")
    } else {
        script.to_string()
    };
    let mut child = command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("the shell did not start: {e}"))?;
    if let Some(mut stdin) = child.stdin.take() {
        std::thread::spawn(move || {
            let _ = stdin.write_all(script.as_bytes());
        });
    }
    let began = Instant::now();
    loop {
        match child.try_wait().map_err(|e| e.to_string())? {
            Some(status) => {
                let out = child.wait_with_output().map_err(|e| e.to_string())?;
                let (said, wrong) = (
                    String::from_utf8_lossy(&out.stdout).trim().to_string(),
                    String::from_utf8_lossy(&out.stderr).trim().to_string(),
                );
                return if status.success() {
                    Ok(said)
                } else {
                    Err(if wrong.is_empty() { said } else { wrong })
                };
            }
            None if began.elapsed() > limit => {
                let _ = child.kill();
                return Err(format!("it did not finish within {} s", limit.as_secs()));
            }
            None => std::thread::sleep(Duration::from_millis(50)),
        }
    }
}

/// Whether this process may change the system for every user (Windows: an administrator's; elsewhere: root).
pub fn elevated() -> bool {
    if cfg!(windows) {
        run_script_text("([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)", Duration::from_secs(30)).is_ok_and(|s| s.trim().eq_ignore_ascii_case("true"))
    } else {
        run_script_text("id -u", Duration::from_secs(10)).is_ok_and(|s| s.trim() == "0")
    }
}

/// What `apply` did with each step.
#[derive(Debug, PartialEq, Eq)]
pub enum Outcome {
    Done,
    /// Not run, and why (it needs an administrator and this is not one; it is a hint; a file could not be written).
    Skipped(String),
    Failed(String),
}

/// Runs the steps: the files of each are written and its commands run, in order. A step that needs an administrator when this is not one is skipped (said), and so is a hint. One that fails does not stop the others.
pub fn apply(steps: &[Step], is_elevated: bool) -> Vec<Outcome> {
    steps
        .iter()
        .map(|step| {
            if step.hint_only {
                return Outcome::Skipped("it is a hint, not something to run here".into());
            }
            if step.admin && !is_elevated {
                return Outcome::Skipped("it needs an administrator: run this program again from an administrator's PowerShell".into());
            }
            for (path, text) in &step.files {
                if let Some(folder) = path.parent()
                    && let Err(e) = std::fs::create_dir_all(folder)
                {
                    return Outcome::Failed(format!("{}: {e}", folder.display()));
                }
                if let Err(e) = std::fs::write(path, text) {
                    return Outcome::Failed(format!("{}: {e}", path.display()));
                }
            }
            if step.commands.is_empty() {
                return Outcome::Done;
            }
            match run_script_text(&step.commands.join("\n"), Duration::from_secs(120)) {
                Ok(_) => Outcome::Done,
                Err(e) => Outcome::Failed(e),
            }
        })
        .collect()
}

/// How serious a finding of `check` is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Level {
    Ok,
    Warn,
    Problem,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Finding {
    pub level: Level,
    pub text: String,
}

fn found(level: Level, text: impl Into<String>) -> Finding {
    Finding {
        level,
        text: text.into(),
    }
}

/// The bytes this user may still write on the disk of `path` (none when the system does not say).
#[cfg(windows)]
pub fn free_bytes(path: &Path) -> Option<u64> {
    use std::os::windows::ffi::OsStrExt;
    unsafe extern "system" {
        fn GetDiskFreeSpaceExW(
            folder: *const u16,
            available: *mut u64,
            total: *mut u64,
            free: *mut u64,
        ) -> i32;
    }
    let wide: Vec<u16> = path
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    let (mut available, mut total, mut free) = (0_u64, 0_u64, 0_u64);
    // SAFETY: `wide` ends with a zero and the three outputs are what the call fills.
    let ok = unsafe { GetDiskFreeSpaceExW(wide.as_ptr(), &mut available, &mut total, &mut free) };
    (ok != 0).then_some(available)
}

#[cfg(not(windows))]
pub fn free_bytes(path: &Path) -> Option<u64> {
    let out = Command::new("df").args(["-Pk"]).arg(path).output().ok()?;
    let line = String::from_utf8_lossy(&out.stdout)
        .lines()
        .nth(1)?
        .to_string();
    line.split_whitespace()
        .nth(3)?
        .parse::<u64>()
        .ok()
        .map(|k| k * 1024)
}

/// The first existing folder on the way up from `path`, for the questions a folder that is not made yet cannot answer.
fn existing_part(path: &Path) -> PathBuf {
    path.ancestors()
        .find(|p| p.exists())
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."))
}

/// Whether a port can be listened on here (`udp` or TCP), and if not, what holds it.
fn port_free(port: u16, udp: bool) -> bool {
    if udp {
        UdpSocket::bind((Ipv4Addr::UNSPECIFIED, port)).is_ok()
    } else {
        TcpListener::bind((Ipv4Addr::UNSPECIFIED, port)).is_ok()
    }
}

/// What is wrong, or only worth knowing, on this PC. Changes nothing; reads this user's setup, asks the system a few questions (disk, ports and, on Windows, the network's kind and the firewall's rules through PowerShell).
pub fn check(paths: &Paths) -> Vec<Finding> {
    let mut all = Vec::new();
    let programs = [
        ("the supervisor", &paths.supervisor),
        ("the node program", &paths.node),
    ];
    for (what, path) in programs {
        all.push(if path.is_file() { found(Level::Ok, format!("{what} is there: {}", path.display())) } else { found(Level::Problem, format!("{what} is not there: {} (build it, or run this program from the folder that holds it)", path.display())) });
    }
    let secret = std::fs::read_to_string(&paths.secret).map(|t| t.trim().to_string());
    all.push(match &secret {
        Ok(s) if is_secret(s) => found(Level::Ok, format!("the ring's secret is there, fingerprint {} (the same on every PC of the ring)", fingerprint(s))),
        Ok(_) => found(Level::Problem, format!("{} does not hold a secret of 64 hexadecimal digits", paths.secret.display())),
        Err(_) => found(Level::Problem, "this PC has no ring secret: `new-ring` on the first PC of a ring, `join FILE` on the others".to_string()),
    });
    let config = std::fs::read_to_string(&paths.config);
    let mut files = paths.files.clone();
    let mut builder = None::<String>;
    match &config {
        Ok(text) => match config_args(text) {
            Ok((flags, _)) => {
                all.push(found(
                    Level::Ok,
                    format!(
                        "the configuration is there and well formed: {}",
                        paths.config.display()
                    ),
                ));
                if let Some(at) = flags.iter().position(|f| f == "--files") {
                    files = PathBuf::from(&flags[at + 1]);
                }
                builder = flags
                    .iter()
                    .position(|f| f == "--builder-key")
                    .map(|at| flags[at + 1].clone());
            }
            Err(e) => all.push(found(
                Level::Problem,
                format!("{}: {e}", paths.config.display()),
            )),
        },
        Err(_) => all.push(found(
            Level::Problem,
            format!(
                "no configuration at {}: `new-ring` or `join FILE` makes it",
                paths.config.display()
            ),
        )),
    }
    match &builder {
        None => all.push(found(Level::Ok, "no builder's key is set: the node files are believed as they are first seen, and by their seals after that (a ring made by `new-ring` has a builder's key and a signed list of the files)")),
        Some(text) => match manifest::parse_key(text) {
            Err(e) => all.push(found(Level::Problem, format!("the builder's key in the configuration: {e}"))),
            Ok(public) => {
                all.push(found(Level::Ok, format!("the node files are held to a list signed by this ring's builder (key {})", manifest::fingerprint(&public))));
                all.push(match manifest::read(&files, &public) {
                    Ok(Some(list)) => found(Level::Ok, format!("a signed list of the node files is there (made at unix time {})", list.made)),
                    Ok(None) => found(Level::Warn, "no signed list of the node files is here yet: no file is held until one comes from another PC, or `qwen-ring-setup sign` makes one on the PC that built the files"),
                    Err(e) => found(Level::Problem, e),
                });
                if paths.builder_key.exists() {
                    all.push(match read_builder_key(paths).and_then(|secret| manifest::public_of(&secret)) {
                        Ok(own) if own == public => found(Level::Ok, "this PC holds the builder's secret key (it signs the list with `sign`; keep that key on this PC alone)"),
                        Ok(_) => found(Level::Problem, format!("the builder's key on this PC ({}) is not the one of the configuration", paths.builder_key.display())),
                        Err(e) => found(Level::Problem, e),
                    });
                }
            }
        },
    }
    match free_bytes(&existing_part(&files)) {
        Some(free) if free >= PAIR_BYTES + 1_000_000_000 => all.push(found(Level::Ok, format!("the folder of node files {} has {:.0} GB free on its disk (a pair of the 16 files is about 11 GB)", files.display(), free as f64 / 1e9))),
        Some(free) => all.push(found(Level::Problem, format!("the folder of node files {} has only {:.1} GB free on its disk: a pair of the 16 files is about 11 GB", files.display(), free as f64 / 1e9))),
        None => all.push(found(Level::Warn, "the free space of the disk could not be read")),
    }
    for (what, port, udp) in [
        ("UDP", SUPERVISOR_PORT, true),
        ("TCP", SUPERVISOR_PORT, false),
        ("UDP", NODE_BASE_PORT, true),
    ] {
        all.push(if port_free(port, udp) { found(Level::Ok, format!("{what} port {port} is free")) } else { found(Level::Warn, format!("{what} port {port} is in use (the supervisor itself, if it is running; another program if not)")) });
    }
    match lan_address() {
        Some(ip) => all.push(found(
            Level::Ok,
            format!("this PC's address on the network is {ip}"),
        )),
        None => all.push(found(
            Level::Problem,
            "this PC has no network address to reach others by",
        )),
    }
    if cfg!(windows) {
        match run_script_text(
            "Get-NetConnectionProfile | ForEach-Object { 'profile|' + $_.NetworkCategory }\n\
             $rules = @(Get-NetFirewallRule -Group 'mesh-moe' -ErrorAction SilentlyContinue)\n\
             'rules|' + $rules.Count\n\
             $task = Get-ScheduledTask -TaskName 'mesh-moe ring' -ErrorAction SilentlyContinue\n\
             if ($task) { 'task|' + $task.State } else { 'task|none' }",
            Duration::from_secs(60),
        ) {
            Ok(text) => {
                let lines: Vec<&str> = text.lines().map(str::trim).collect();
                let kinds: Vec<&str> = lines
                    .iter()
                    .filter_map(|l| l.strip_prefix("profile|"))
                    .collect();
                if kinds.contains(&"Public") {
                    all.push(found(Level::Warn, "a network of this PC is marked Public: the firewall rules of `install` apply to Private and Domain networks only, so a ring cannot be reached over a Public one; set the office network to Private in Windows' network settings"));
                } else if kinds.is_empty() {
                    all.push(found(
                        Level::Warn,
                        "the kind of this PC's network could not be read",
                    ));
                } else {
                    all.push(found(
                        Level::Ok,
                        format!("the network is of the kind {}", kinds.join(", ")),
                    ));
                }
                let rules = lines
                    .iter()
                    .find_map(|l| l.strip_prefix("rules|"))
                    .and_then(|n| n.parse::<u32>().ok())
                    .unwrap_or(0);
                all.push(if rules >= 3 { found(Level::Ok, format!("the firewall has the {rules} rules of the group '{FIREWALL_GROUP}'")) } else { found(Level::Warn, "the firewall has no rules for the supervisor and the node: Windows will ask at the first start, or other PCs will not reach this one (`install --apply`, as an administrator)") });
                let task = lines
                    .iter()
                    .find_map(|l| l.strip_prefix("task|"))
                    .unwrap_or("none");
                all.push(if task == "none" { found(Level::Warn, "the supervisor does not start by itself when this user logs in (`install --apply`)") } else { found(Level::Ok, format!("the task '{TASK}' is there ({task})")) });
            }
            Err(e) => all.push(found(
                Level::Warn,
                format!(
                    "the network's kind, the firewall's rules and the task could not be read: {e}"
                ),
            )),
        }
    }
    all
}

#[cfg(test)]
mod tests {
    use super::*;

    fn paths() -> Paths {
        Paths::under(Path::new("HOME"), Path::new("PROGRAMS"))
    }

    fn folder(name: &str) -> PathBuf {
        let path =
            std::env::temp_dir().join(format!("mesh-moe-setup-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap();
        path
    }

    #[test]
    fn a_fingerprint_tells_two_secrets_apart_and_is_not_the_secret() {
        let a = "00112233445566778899aabbccddeeff00112233445566778899aabbccddeeff";
        let b = "ff112233445566778899aabbccddeeff00112233445566778899aabbccddeeff";
        assert_eq!(fingerprint(a), fingerprint(&a.to_ascii_uppercase()));
        assert_ne!(fingerprint(a), fingerprint(b));
        assert_eq!(fingerprint(a).len(), 9);
    }

    #[test]
    fn a_join_file_reads_back_and_a_changed_one_is_refused() {
        let secret = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
        let text = join_file_text(secret, &["192.0.2.10:47500".to_string()], None);
        assert_eq!(
            read_join_file(&text).unwrap(),
            (
                secret.to_string(),
                vec!["192.0.2.10:47500".to_string()],
                None
            )
        );
        // one digit of the secret changed: the fingerprint no longer fits
        let changed = text.replace("0123456789abcdef0123", "1123456789abcdef0123");
        assert!(
            read_join_file(&changed)
                .unwrap_err()
                .contains("fingerprint")
        );
        for wrong in [
            "",
            "{}",
            "{\"mesh_moe_join\": 2}",
            "{\"mesh_moe_join\":1,\"secret\":\"abc\"}",
            "{\"mesh_moe_join\":1,\"secret\":\"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef\",\"peers\":5}",
        ] {
            assert!(read_join_file(wrong).is_err(), "{wrong}");
        }
        // no peers is fine (the others are found by broadcast)
        assert_eq!(
            read_join_file(&format!("{{\"mesh_moe_join\":1,\"secret\":\"{secret}\"}}"))
                .unwrap()
                .1,
            Vec::<String>::new()
        );
        // the builder's public key goes with it, and a key that is not one is refused
        let (_, public) = manifest::new_key().unwrap();
        let with = join_file_text(secret, &[], Some(&manifest::key_text(&public)));
        assert_eq!(
            read_join_file(&with).unwrap().2,
            Some(manifest::key_text(&public))
        );
        assert!(
            read_join_file(&join_file_text(secret, &[], Some("abc")))
                .unwrap_err()
                .contains("builder")
        );
        assert!(
            read_join_file(&with.replace("\"builder_key\":\"", "\"builder_key\":5,\"x\":\""))
                .is_err()
        );
    }

    #[test]
    fn a_secret_is_made_once_and_taken_from_a_join_file_without_replacing_another() {
        let home = folder("secret");
        let paths = Paths::under(&home, &home);
        let (first, created) = make_secret(&paths).unwrap();
        let (again, created_again) = make_secret(&paths).unwrap();
        assert!(created && !created_again && first == again);
        let made = std::fs::read_to_string(&paths.secret).unwrap();
        assert!(is_secret(made.trim()));
        // another PC takes the one in a join file; a second secret is not taken over the first
        let other = folder("secret-other");
        let theirs = Paths::under(&other, &other);
        write_join_file(&theirs.join, made.trim(), &[], None).unwrap();
        let (secret, _, _) =
            read_join_file(&std::fs::read_to_string(&theirs.join).unwrap()).unwrap();
        assert_eq!(take_secret(&theirs, &secret, false), Ok(true));
        assert_eq!(take_secret(&theirs, &secret, false), Ok(false));
        assert_eq!(
            std::fs::read_to_string(&theirs.secret).unwrap().trim(),
            made.trim()
        );
        let another = "ab".repeat(32);
        assert!(
            take_secret(&theirs, &another, false)
                .unwrap_err()
                .contains("another ring")
        );
        assert_eq!(take_secret(&theirs, &another, true), Ok(true));
        std::fs::remove_dir_all(home).unwrap();
        std::fs::remove_dir_all(other).unwrap();
    }

    #[test]
    fn a_configuration_stands_for_the_flags_of_the_supervisor_and_holds_no_secret() {
        let paths = paths();
        let text = config_text(
            &paths,
            &Settings {
                files: None,
                peers: vec!["192.0.2.10:47500".into()],
                name: Some("office-3".into()),
                converse: Some(ASK_HERE.into()),
                builder: Some("ab".repeat(32)),
                guest: false,
            },
        );
        assert!(
            text.contains("ring-secret") && !text.contains("secret\": \""),
            "{text}"
        );
        let (flags, node) = config_args(&text).unwrap();
        assert!(node.is_empty() && !flags.iter().any(|f| f == "--guest"));
        let pair = |flag: &str| {
            flags
                .iter()
                .position(|f| f == flag)
                .map(|i| flags[i + 1].clone())
        };
        assert_eq!(
            pair("--files").as_deref(),
            Some(paths.files.to_str().unwrap())
        );
        assert_eq!(
            pair("--secret-file").as_deref(),
            Some(paths.secret.to_str().unwrap())
        );
        assert_eq!(pair("--peer").as_deref(), Some("192.0.2.10:47500"));
        assert_eq!(pair("--name").as_deref(), Some("office-3"));
        assert_eq!(pair("--converse").as_deref(), Some(ASK_HERE));
        assert_eq!(
            pair("--builder-key").as_deref(),
            Some("ab".repeat(32).as_str())
        );
        let (flags, node) = config_args(r#"{"files":"D:\\nodes","port":47600,"base_port":47100,"copy_limit_mb":50,"no_broadcast":true,"no_copy":false,"node_args":["--busy-poll","0"]}"#).unwrap();
        // (the settings come in the order of their names)
        assert_eq!(
            flags,
            [
                "--base-port",
                "47100",
                "--copy-limit",
                "50",
                "--files",
                "D:\\nodes",
                "--no-broadcast",
                "--port",
                "47600"
            ]
        );
        assert_eq!(node, ["--busy-poll", "0"]);
    }

    #[test]
    fn a_pc_that_only_asks_is_kept_so_in_its_configuration_and_can_be_changed() {
        let home = folder("guest");
        let paths = Paths::under(&home, &home);
        let text = config_text(
            &paths,
            &Settings {
                converse: Some(ASK_HERE.into()),
                guest: true,
                ..Settings::default()
            },
        );
        std::fs::write(&paths.config, &text).unwrap();
        assert!(config_args(&text).unwrap().0.iter().any(|f| f == "--guest"));
        // joined: the setting goes, everything else stays
        set_guest(&paths.config, false).unwrap();
        let joined = std::fs::read_to_string(&paths.config).unwrap();
        let (flags, _) = config_args(&joined).unwrap();
        assert!(
            !flags.iter().any(|f| f == "--guest") && flags.iter().any(|f| f == "--converse"),
            "{joined}"
        );
        set_guest(&paths.config, true).unwrap();
        assert!(
            config_args(&std::fs::read_to_string(&paths.config).unwrap())
                .unwrap()
                .0
                .iter()
                .any(|f| f == "--guest")
        );
        assert!(!paths.config.with_extension("json.part").exists());
        // a configuration that is not one is left as it is
        std::fs::write(&paths.config, "not JSON").unwrap();
        assert!(set_guest(&paths.config, false).is_err());
        assert_eq!(std::fs::read_to_string(&paths.config).unwrap(), "not JSON");
        std::fs::remove_dir_all(home).unwrap();
    }

    #[test]
    fn a_configuration_with_a_misspelt_or_mistyped_setting_is_refused() {
        for wrong in [
            "",
            "[]",
            r#"{"fils":"x"}"#,
            r#"{"files":3}"#,
            r#"{"port":"47500"}"#,
            r#"{"peers":"192.0.2.1"}"#,
            r#"{"no_copy":"yes"}"#,
            r#"{"node_args":[1]}"#,
        ] {
            assert!(config_args(wrong).is_err(), "{wrong}");
        }
    }

    #[test]
    fn a_peer_gets_the_supervisors_port_unless_it_has_one() {
        assert_eq!(peer_address("192.0.2.10").unwrap(), "192.0.2.10:47500");
        assert_eq!(
            peer_address("192.0.2.10:47600").unwrap(),
            "192.0.2.10:47600"
        );
        assert!(peer_address("not a host name at all").is_err());
    }

    // Windows program names (`.exe`) and `C:\` paths: the steps are checked where they are built for.
    #[cfg(windows)]
    #[test]
    fn the_windows_steps_are_these_and_reach_the_local_network_only() {
        let steps = install_steps(true, &paths());
        assert_eq!(steps.len(), 2);
        let (task, firewall) = (&steps[0], &steps[1]);
        assert!(!task.admin && firewall.admin);
        // a task of this user's account that starts a script, which runs the supervisor with its configuration and keeps its logs
        let script = &task.files[0].1;
        assert!(
            script.contains("qwen-ring-supervisor.exe")
                && script.contains("ring.json")
                && script.contains("-Wait")
                && script.contains("Select-Object -Skip 7")
                && script.contains("Start-Sleep -Seconds 10"),
            "{script}"
        );
        let make = &task.commands[0];
        assert!(
            make.contains("-AtLogOn")
                && make.contains("Register-ScheduledTask")
                && make.contains("'mesh-moe ring'")
                && !make.contains("RunLevel Highest")
                && !make.contains("SYSTEM"),
            "{make}"
        );
        // the install says so when the task does not stay running or the supervisor is not up (a task that ended at once was silent before)
        assert!(
            make.contains("(Get-ScheduledTask -TaskName 'mesh-moe ring').State -eq 'Running'")
                && make.contains("ended at once")
                && make.contains("the supervisor is not up")
                && make.contains("exit 1"),
            "{make}"
        );
        // three rules, by program, never on the Public profile and never from outside the subnet; no rule by port number alone, no "Any" address
        let rules = &firewall.commands[0];
        assert_eq!(rules.matches("New-NetFirewallRule").count(), 3, "{rules}");
        assert_eq!(rules.matches("-Profile Private,Domain").count(), 3);
        assert_eq!(rules.matches("-RemoteAddress LocalSubnet").count(), 3);
        assert!(
            rules.contains("-Direction Inbound")
                && !rules.contains("Public")
                && !rules.contains("-LocalPort")
                && !rules.contains("Any"),
            "{rules}"
        );
        assert!(rules.contains("qwen-ring-supervisor.exe") && rules.contains("qwen-ring-node.exe"));
        // run twice, it ends with the same rules: the group's are removed first
        assert!(rules.starts_with("Remove-NetFirewallRule -Group 'mesh-moe'"));
    }

    // Windows program names (`.exe`) and `C:\` paths: the steps are checked where they are built for.
    #[cfg(windows)]
    #[test]
    fn what_install_does_uninstall_takes_back() {
        let steps = uninstall_steps(true, &paths());
        assert!(
            steps[0].commands[0].contains("Unregister-ScheduledTask")
                && steps[0].commands[0].contains("qwen-ring-node.exe")
        );
        assert!(
            steps[1].admin
                && steps[1].commands[0].contains("Remove-NetFirewallRule -Group 'mesh-moe'")
        );
        let linux = install_steps(false, &paths());
        assert!(
            linux[0].files[0].1.contains("ExecStart=\"PROGRAMS")
                && linux[0].files[0].1.contains("--config \"HOME"),
            "{}",
            linux[0].files[0].1
        );
        assert!(linux[1].hint_only && linux[1].commands.is_empty());
        assert!(
            uninstall_steps(false, &paths())[0]
                .commands
                .iter()
                .any(|c| c.contains("disable --now"))
        );
    }

    // Windows program names (`.exe`) and `C:\` paths: the steps are checked where they are built for.
    #[cfg(windows)]
    #[test]
    fn a_path_with_a_quote_is_quoted_for_powershell() {
        assert_eq!(quote("C:\\Users\\O'Neil\\x"), "'C:\\Users\\O''Neil\\x'");
        let steps = install_steps(
            true,
            &Paths::under(
                Path::new("C:\\Users\\O'Neil\\mesh"),
                Path::new("C:\\Program Files\\mesh"),
            ),
        );
        assert!(
            steps[0].commands[0].contains("O''Neil")
                && steps[1].commands[0]
                    .contains("'C:\\Program Files\\mesh\\qwen-ring-supervisor.exe'")
        );
    }

    #[test]
    fn apply_writes_files_runs_nothing_that_needs_an_administrator_without_one_and_says_so() {
        let home = folder("apply");
        let file = home.join("deep").join("written.txt");
        let steps = vec![
            Step {
                what: "a file".into(),
                admin: false,
                files: vec![(file.clone(), "hello".into())],
                commands: vec![],
                hint_only: false,
            },
            Step {
                what: "a rule".into(),
                admin: true,
                files: vec![(home.join("never.txt"), "no".into())],
                commands: vec!["exit 1".into()],
                hint_only: false,
            },
            Step {
                what: "a hint".into(),
                admin: false,
                files: vec![],
                commands: vec!["exit 1".into()],
                hint_only: true,
            },
        ];
        let done = apply(&steps, false);
        assert_eq!(done[0], Outcome::Done);
        assert_eq!(std::fs::read_to_string(&file).unwrap(), "hello");
        assert!(matches!(&done[1], Outcome::Skipped(why) if why.contains("administrator")));
        assert!(!home.join("never.txt").exists());
        assert!(matches!(done[2], Outcome::Skipped(_)));
        // a command that fails is a failure, said with what it said; one that works is done
        let ran = apply(
            &[Step {
                what: "fails".into(),
                admin: false,
                files: vec![],
                commands: vec![if cfg!(windows) {
                    "Write-Error 'it went wrong'; exit 3".into()
                } else {
                    "echo it went wrong >&2; exit 3".into()
                }],
                hint_only: false,
            }],
            false,
        );
        assert!(
            matches!(&ran[0], Outcome::Failed(why) if why.contains("it went wrong")),
            "{ran:?}"
        );
        assert_eq!(
            apply(
                &[Step {
                    what: "works".into(),
                    admin: false,
                    files: vec![],
                    commands: vec!["exit 0".into()],
                    hint_only: false
                }],
                false
            ),
            vec![Outcome::Done]
        );
        std::fs::remove_dir_all(home).unwrap();
    }

    /// The script a task runs, run for real with a stand-in for the supervisor, in a folder whose name has a space and a quote: the supervisor is started with the configuration, its words go to a log of their own, and
    /// it is started again after it ends.
    #[cfg(windows)]
    #[test]
    fn the_windows_script_starts_the_supervisor_keeps_its_log_and_starts_it_again() {
        let home = folder("script").join("O'Neil dir");
        std::fs::create_dir_all(&home).unwrap();
        let mut paths = Paths::under(&home, &home);
        paths.supervisor = home.join("stand-in supervisor.cmd");
        std::fs::write(
            &paths.supervisor,
            "@echo the supervisor was started with %*\r\n@exit /b 1\r\n",
        )
        .unwrap();
        std::fs::write(&paths.script, run_script(&paths)).unwrap();
        let mut script = Command::new("powershell.exe")
            .args([
                "-NoProfile",
                "-NonInteractive",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
            ])
            .arg(&paths.script)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let began = Instant::now();
        let logs = || -> Vec<String> {
            std::fs::read_dir(&paths.logs)
                .map(|d| {
                    d.flatten()
                        .filter(|e| e.file_name().to_string_lossy().ends_with(".log"))
                        .filter_map(|e| std::fs::read_to_string(e.path()).ok())
                        .collect()
                })
                .unwrap_or_default()
        };
        while began.elapsed() < Duration::from_secs(40)
            && logs()
                .iter()
                .filter(|l| l.contains("the supervisor was started with"))
                .count()
                < 1
        {
            std::thread::sleep(Duration::from_millis(200));
        }
        let first = logs();
        let _ = script.kill();
        let _ = script.wait();
        assert_eq!(first.len(), 1, "{first:?}");
        assert!(
            first[0].contains("--config") && first[0].contains(&paths.config.display().to_string()),
            "{first:?}"
        );
        // it is started again after ten seconds: a second log (the names of the logs are of the second)
        std::thread::sleep(Duration::from_millis(1200));
        let mut again = Command::new("powershell.exe")
            .args([
                "-NoProfile",
                "-NonInteractive",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
            ])
            .arg(&paths.script)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let began = Instant::now();
        while began.elapsed() < Duration::from_secs(60) && logs().len() < 3 {
            std::thread::sleep(Duration::from_millis(500));
        }
        let all = logs();
        let _ = again.kill();
        let _ = again.wait();
        // the first run's log, and two more from this one (the second is the restart): a log for each start, never one shared
        assert!(all.len() >= 3, "{} logs: {all:?}", all.len());
        // a stand-in started by the killed script may still hold a file for a moment: the folder is taken away when it lets go, and left (a temporary folder) if it does not
        for _ in 0..20 {
            if std::fs::remove_dir_all(home.parent().unwrap()).is_ok() {
                break;
            }
            std::thread::sleep(Duration::from_millis(250));
        }
    }

    #[test]
    fn a_shell_that_does_not_end_is_stopped() {
        let began = Instant::now();
        let ran = run_script_text(
            if cfg!(windows) {
                "Start-Sleep -Seconds 60"
            } else {
                "sleep 60"
            },
            Duration::from_millis(500),
        );
        assert!(ran.unwrap_err().contains("did not finish"));
        assert!(began.elapsed() < Duration::from_secs(20));
    }

    #[test]
    fn the_check_names_what_is_missing_and_changes_nothing() {
        let home = folder("check");
        let paths = Paths::under(&home, &home);
        let findings = check(&paths);
        let problems: Vec<&str> = findings
            .iter()
            .filter(|f| f.level == Level::Problem)
            .map(|f| f.text.as_str())
            .collect();
        assert!(
            problems
                .iter()
                .any(|p| p.contains("supervisor is not there"))
                && problems.iter().any(|p| p.contains("no ring secret"))
                && problems.iter().any(|p| p.contains("no configuration")),
            "{problems:?}"
        );
        // it made nothing
        assert_eq!(std::fs::read_dir(&home).unwrap().count(), 0);
        // with the pieces there, the three problems are gone
        make_secret(&paths).unwrap();
        std::fs::write(&paths.config, config_text(&paths, &Settings::default())).unwrap();
        std::fs::write(&paths.supervisor, "x").unwrap();
        std::fs::write(&paths.node, "x").unwrap();
        let findings = check(&paths);
        assert!(
            !findings.iter().any(|f| f.level == Level::Problem
                && (f.text.contains("not there")
                    || f.text.contains("no ring secret")
                    || f.text.contains("no configuration"))),
            "{findings:?}"
        );
        assert!(
            findings
                .iter()
                .any(|f| f.level == Level::Ok && f.text.contains("fingerprint"))
        );
        std::fs::remove_dir_all(home).unwrap();
    }

    #[test]
    fn a_builder_s_key_is_made_once_and_only_its_public_half_travels() {
        let home = folder("builder");
        let paths = Paths::under(&home, &home);
        let (public, created) = make_builder_key(&paths).unwrap();
        let (again, created_again) = make_builder_key(&paths).unwrap();
        assert!(created && !created_again && public == again);
        assert_eq!(public.len(), 64);
        let kept = std::fs::read_to_string(&paths.builder_key).unwrap();
        assert!(
            !join_file_text(&"ab".repeat(32), &[], Some(&public)).contains(kept.trim()),
            "the join file does not hold the secret half"
        );
        std::fs::write(&paths.builder_key, "nonsense").unwrap();
        assert!(read_builder_key(&paths).is_err());
        std::fs::remove_dir_all(home).unwrap();
    }

    #[test]
    fn the_node_files_are_signed_only_when_all_sixteen_are_there_whole_and_of_one_model() {
        let home = folder("sign");
        let paths = Paths::under(&home, &home);
        let (public, _) = make_builder_key(&paths).unwrap();
        let nodes = home.join("nodes");
        std::fs::create_dir_all(&nodes).unwrap();
        for file in 0..FILES - 1 {
            files::pretend(&nodes, file, "LLLF", 5000 + file);
        }
        let why = sign_files(&paths, &nodes, 5, |_| {}).unwrap_err();
        assert!(why.contains(&files::name(15)), "{why}");
        assert!(!nodes.join(manifest::NAME).exists());
        files::pretend(&nodes, 15, "LLLF", 5000 + 15);
        let mut told = Vec::new();
        let list = sign_files(&paths, &nodes, 5, |line| told.push(line.to_string())).unwrap();
        assert_eq!((told.len(), list.made), (FILES, 5));
        let kept = manifest::read(&nodes, &manifest::parse_key(&public).unwrap())
            .unwrap()
            .unwrap();
        assert_eq!(kept, list);
        let (digest, size) = seal::hash_file(&nodes.join(files::name(7)), |_| {}).unwrap();
        assert_eq!(kept.entry(7), Entry { digest, size });
        // a file of another model among them is not signed
        files::pretend(&nodes, 4, "another", 5004);
        assert!(
            sign_files(&paths, &nodes, 6, |_| {})
                .unwrap_err()
                .contains("another model")
        );
        // a PC with no builder's key says so
        let other = folder("sign-other");
        assert!(
            sign_files(&Paths::under(&other, &other), &nodes, 6, |_| {})
                .unwrap_err()
                .contains("no builder's key")
        );
        std::fs::remove_dir_all(home).unwrap();
        std::fs::remove_dir_all(other).unwrap();
    }

    #[test]
    fn the_check_tells_of_the_builder_s_key_and_the_signed_list() {
        let home = folder("check-builder");
        let paths = Paths::under(&home, &home);
        let (public, _) = make_builder_key(&paths).unwrap();
        std::fs::write(
            &paths.config,
            config_text(
                &paths,
                &Settings {
                    builder: Some(public),
                    ..Settings::default()
                },
            ),
        )
        .unwrap();
        std::fs::create_dir_all(&paths.files).unwrap();
        let findings = check(&paths);
        assert!(
            findings
                .iter()
                .any(|f| f.level == Level::Warn && f.text.contains("no signed list")),
            "{findings:?}"
        );
        assert!(
            findings
                .iter()
                .any(|f| f.level == Level::Ok && f.text.contains("holds the builder's secret key")),
            "{findings:?}"
        );
        for file in 0..FILES {
            files::pretend(&paths.files, file, "LLLF", 5000 + file);
        }
        sign_files(&paths, &files_folder(&paths), 9, |_| {}).unwrap();
        let findings = check(&paths);
        assert!(
            findings.iter().any(|f| f.level == Level::Ok
                && f.text.contains("a signed list of the node files is there")),
            "{findings:?}"
        );
        assert!(!findings.iter().any(|f| f.text.contains("no signed list")));
        // a builder's key on this PC that is not the configuration's is a problem
        std::fs::write(&paths.builder_key, hex_of(&manifest::new_key().unwrap().0)).unwrap();
        assert!(
            check(&paths).iter().any(|f| f.level == Level::Problem
                && f.text.contains("is not the one of the configuration"))
        );
        // a list that is not the builder's is a problem too
        std::fs::write(paths.files.join(manifest::NAME), "garbage").unwrap();
        assert!(
            check(&paths)
                .iter()
                .any(|f| f.level == Level::Problem && f.text.contains(manifest::NAME))
        );
        std::fs::remove_dir_all(home).unwrap();
    }
}
